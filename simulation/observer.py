"""Classify scenario evidence through the harness evaluator and retain its findings."""
from __future__ import annotations

from asyncio import CancelledError
from datetime import datetime, timezone
from enum import StrEnum
from pathlib import Path
from threading import Event, Timer
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, model_validator
from typing import Literal, Self

from pm.utils.llm_validation import format_error
from pm.host.durable_files import atomic_json
from pm.context_render.compiler import BuildSnapshot, Candidate, ResolvedSpec, TaskContract
from pm.context_render.turns import Role, Turn
from pm.llm.completion import AnswerAttemptsExhausted
from pm.llm.config import LlmPreset
from pm.llm.generation import GenerationSettings, ResponseFormat
from pm.llm.prompt_compiler import CompilerRuntime
from pm.llm.session import ModelSession
from pm.runs.review import FindingSeverity
from pm.llm.http_client import ModelRequestRejected


class ObservationTrigger(StrEnum):
    GoalEvidence = "goal_evidence"
    Waiting = "waiting"
    Failure = "failure"


class RunFinding(StrEnum):
    GateMismatch = "harness_gate_mismatch"
    GoalUnmet = "goal_unmet"
    MissingReply = "missing_reply"
    RetryingWorker = "repeated_worker_retries"
    ActiveDrain = "active_shutdown_drain"
    ProcessExit = "process_exit"
    Progress = "work_in_progress"
    Unclear = "insufficient_evidence"


class ObservationEvidence(BaseModel):
    id: str
    text: str


class Observation(BaseModel):
    trigger: ObservationTrigger
    situation: str
    goal: str
    world_time: datetime
    evidence: list[ObservationEvidence] = Field(min_length=1)


class EvidenceQuote(BaseModel):
    model_config = ConfigDict(extra="forbid")
    label: str
    quote: str = Field(min_length=1)


class ObservationFinding(BaseModel):
    classification: RunFinding
    evidence_ids: list[str] = Field(min_length=1)
    explanation: str = Field(min_length=1)
    suggested_action: str = Field(min_length=1)
    evidence_quote: str | None = None
    severity: FindingSeverity | None = None


class GoalCheck(BaseModel):
    model_config = ConfigDict(extra="forbid")
    final_quote: str | None
    explanation: str = Field(min_length=1)
    suggested_action: str = Field(min_length=1)
    assessment: Literal["fulfilled", "unmet", "progress", "insufficient"]
    severity: FindingSeverity | None

    @model_validator(mode="after")
    def check_final_row(self, info: ValidationInfo) -> Self:
        request = info.context
        if not isinstance(request, Observation) or request.trigger is not ObservationTrigger.GoalEvidence:
            raise TypeError("Goal review requires a final candidate evidence item.")
        if self.final_quote is not None and (not self.final_quote.strip() or self.final_quote not in request.evidence[-1].text):
            raise ValueError("Copy the exact supporting passage from the final row.")
        if self.assessment != "insufficient" and not self.final_quote:
            raise ValueError("A decided or in-progress goal needs an exact quote from the final row.")
        if self.assessment == "unmet" and (self.severity is None or not self.severity.material):
            raise ValueError("Only a material final-row problem establishes unmet. Use fulfilled, progress or insufficient as supported.")
        if self.assessment != "unmet" and self.severity is not None and self.severity.material:
            raise ValueError("A material goal failure requires a demonstrated unmet requirement.")
        return self

    def finding(self, final_id: str) -> ObservationFinding:
        if self.assessment == "fulfilled":
            classification = RunFinding.GateMismatch
        elif self.assessment == "unmet":
            classification = RunFinding.GoalUnmet
        elif self.assessment == "progress":
            classification = RunFinding.Progress
        else:
            classification = RunFinding.Unclear
        return ObservationFinding(classification=classification, severity=self.severity, evidence_ids=[final_id],
            explanation=self.explanation, suggested_action=self.suggested_action, evidence_quote=self.final_quote)


class RuntimeCheck(BaseModel):
    model_config = ConfigDict(extra="forbid")
    citations: tuple[EvidenceQuote, ...] = Field(min_length=1)
    explanation: str = Field(min_length=1)
    suggested_action: str = Field(min_length=1)
    classification: RunFinding
    severity: FindingSeverity | None

    @model_validator(mode="after")
    def check_diagnostic(self, info: ValidationInfo) -> Self:
        request = info.context
        if not isinstance(request, Observation) or request.trigger is ObservationTrigger.GoalEvidence:
            raise TypeError("Runtime diagnosis requires a waiting or failure observation.")
        sources = {f"E{i}": item.text for i, item in enumerate(request.evidence, 1)}
        for citation in self.citations:
            if citation.label not in sources or not citation.quote.strip() or citation.quote not in sources[citation.label]:
                raise ValueError(f"Cite short verbatim spans from the displayed labels {list(sources)}.")
        if self.classification in (RunFinding.GateMismatch, RunFinding.GoalUnmet):
            raise ValueError("Goal dispositions require a final candidate review.")
        if self.classification in (RunFinding.Unclear, RunFinding.Progress, RunFinding.ActiveDrain):
            if self.severity is not None and self.severity.material:
                raise ValueError("Uncertainty, normal progress and an active drain are not material failures.")
        return self

    def finding(self, request: Observation) -> ObservationFinding:
        sources = {f"E{i}": item.id for i, item in enumerate(request.evidence, 1)}
        cited = list(dict.fromkeys(sources[row.label] for row in self.citations))
        return ObservationFinding(classification=self.classification, severity=self.severity, evidence_ids=cited,
            explanation=self.explanation, suggested_action=self.suggested_action, evidence_quote=self.citations[0].quote)


GOAL = TaskContract(prompt_id="run_goal_review", contract_version="1",
    required_sources=("rules", "context", "evidence"), optional_sources=(), citation_fields=())
DIAGNOSTIC = TaskContract(prompt_id="run_diagnostic_review", contract_version="1",
    required_sources=("rules", "context", "evidence"), optional_sources=(), citation_fields=())
RECIPES = Path(__file__).with_name("review_recipes")


class ObserverReceipt(BaseModel):
    observed_at: datetime
    input: Observation
    build_id: str | None = None
    finding: ObservationFinding | None = None
    error: str | None = None


class RunObserver:
    def __init__(self, config: Path, evidence: Path) -> None:
        from simulation.agents import Agents, SimulationAgentSettings

        self.evidence = evidence
        self.agents = Agents(str(config), evidence,
                             settings=SimulationAgentSettings(preset=LlmPreset.UnitTestEvaluator))

    def observe(self, request: Observation, *, recipe: ResolvedSpec | None = None,
                seed: int | None = None) -> ObservationFinding | None:
        invocation = uuid4().hex
        path = self.evidence / f"observation-{invocation}.json"
        receipt = ObserverReceipt(observed_at=datetime.now(timezone.utc), input=request)
        cancel = Event()
        timer = Timer(75, cancel.set)  # pm-lint: allow PM003 -- bound the entire evaluator operation
        timer.start()
        try:
            is_goal = request.trigger is ObservationTrigger.GoalEvidence
            contract = GOAL if is_goal else DIAGNOSTIC
            schema = GoalCheck if is_goal else RuntimeCheck
            runtime = CompilerRuntime(ModelSession(self.agents.model, cancel), self.evidence / "simulation.db")
            settings = GenerationSettings(max_tokens=1024, response_format=ResponseFormat(type="json_object"))
            binding = runtime.bind(contract.prompt_id, schema, settings, seed=seed)
            if recipe is None:
                source = ResolvedSpec.load(RECIPES / f"{contract.prompt_id}.yaml")
                plan = runtime.pin(contract, source, binding, "run observer")
            else:
                plan = runtime.candidate_plan(contract, recipe, binding)
            rules = ("Return JSON with final_quote, explanation, suggested_action, assessment "
                     "(fulfilled, unmet, progress, insufficient) and severity (null, info, warning, error, critical). "
                     "Only the final eligible row can establish the goal. Copy its shortest decisive passage exactly. "
                     "Set final_quote null if that row offers no relevant passage.") if is_goal else (
                     "Return JSON with citations (objects with label and exact quote), explanation, suggested_action, "
                     "classification and severity (null, info, warning, error, critical). Classifications: "
                     "missing_reply, repeated_worker_retries, active_shutdown_drain, process_exit, work_in_progress, "
                     "insufficient_evidence. Cite E labels and short verbatim excerpts of actual supporting rows.")
            rules += " Give a brief explanation and one short suggested action for the harness operator."
            context = (f"Trigger: {request.trigger.value}\nSituation: {request.situation}\nGoal: {request.goal}"
                       f"\nWorld time: {request.world_time.isoformat()}")
            rows = [Candidate(key="rules", source="rules", required=True, turn=Turn(Role.System, rules)),
                    Candidate(key="context", source="context", required=True, turn=Turn(Role.User, context))]
            for i, item in enumerate(request.evidence, 1):
                label = f"E{i}"
                heading = "final eligible evidence" if is_goal and i == len(request.evidence) else "evidence"
                rows.append(Candidate(key=label, source="evidence", required=True,
                    turn=Turn(Role.User, f"{label} | {heading} | source {item.id}\n{item.text}")))
            snapshot = BuildSnapshot(invocation_id=invocation, phase=contract.prompt_id, state_revision=0,
                scope="run observer", candidates=tuple(rows))
            built = runtime.build(plan, snapshot)
            receipt.build_id = built.build_id
            runtime.record_input(built, request)
            if is_goal:
                goal = runtime.complete(built, GoalCheck, request, include_failed_output=True,
                    max_attempts_before_disable_thinking=runtime.session.model.connection.io.max_attempts_before_disable_thinking)
                receipt.finding = goal.finding(request.evidence[-1].id)
            else:
                diagnostic = runtime.complete(built, RuntimeCheck, request, include_failed_output=True,
                    max_attempts_before_disable_thinking=runtime.session.model.connection.io.max_attempts_before_disable_thinking)
                receipt.finding = diagnostic.finding(request)
        except CancelledError:
            receipt.error = "Observer exceeded its 75-second deadline."
        except (AnswerAttemptsExhausted, ModelRequestRejected) as failure:
            receipt.error = format_error(failure)
        finally:
            timer.cancel()
            timer.join()
        atomic_json(path, receipt.model_dump(mode="json"))  # pm-lint: allow PM007 -- frozen observation and outcome
        print(f"Observer | {receipt.finding.classification if receipt.finding else receipt.error} | {path}", flush=True)
        return receipt.finding


def runtime_evidence(home: Path, process_log: Path | None) -> list[ObservationEvidence]:
    files = sorted((home / "logs").glob("runtime_*.log"))
    paths = files[-1:]
    if process_log is not None and process_log.is_file():
        paths.append(process_log)
    evidence: list[ObservationEvidence] = []
    for path in paths:
        with path.open("rb") as stream:
            stream.seek(max(0, path.stat().st_size - 32768))
            lines = stream.read(32768).decode("utf-8", errors="replace").splitlines()
        selected = [line for line in lines if (
            "Model completion retry" in line or "Managed run transition" in line
            or "Workflow end namespace=" in line or "PM shutdown:" in line
            or "PM shutdown complete:" in line or "Published episode-" in line
        )]
        for index, line in enumerate(selected[-8:]):
            evidence.append(ObservationEvidence(id=f"{path.name}:{index + 1}", text=line[:600]))
    return evidence
