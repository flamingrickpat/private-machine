"""Reconcile one stopped worker's assessment with the run's actual outbox.

The public report retains the agent's judgment and host-inspected file evidence
as separate records. Only malformed judgments need the no-tools compiler call.
"""
from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from pm.context_render.compiler import BuildSnapshot, Candidate, ResolvedSpec, TaskContract
from pm.context_render.turns import Role, Turn
from pm.llm.generation import GenerationSettings, ResponseFormat
from pm.llm.prompt_compiler import CompilerRuntime
from workflows.tool_call.schemas import AgentOutcome, ArtifactClaim, ArtifactEvidence, Outcome, REPORT_PATH, ToolCallSeen


TERMINAL_RECIPE = Path(__file__).with_suffix(".yaml")
TERMINAL_TASK = TaskContract(prompt_id="tool_terminal_report", contract_version="1",
                             required_sources=("completion", "goal"), optional_sources=("returns",), citation_fields=())


class RemoteArtifact(BaseModel):
    model_config = ConfigDict(extra="forbid")
    uri: str = Field(min_length=1)
    description: str = ""
    media_type: str = "application/octet-stream"
    server: str = ""


class TerminalAssessment(BaseModel):
    model_config = ConfigDict(extra="forbid")
    outcome: Literal["succeeded", "failed", "blocked", "uncertain"]
    summary: str = Field(min_length=1)
    observations: list[str] = Field(default_factory=list[str])
    uncertainty: list[str] = Field(default_factory=list[str])
    quality_assessment: str = ""
    external_references: tuple[RemoteArtifact, ...] = ()

    def outcome_record(self) -> AgentOutcome:
        references = [ArtifactClaim(uri=item.uri, description=item.description, media_type=item.media_type,
                                    server=item.server) for item in self.external_references]
        return AgentOutcome(outcome=self.outcome, summary=self.summary, observations=self.observations,
                            uncertainty=self.uncertainty, quality_assessment=self.quality_assessment, artifacts=references)


class TerminalReportCase(BaseModel):
    run_id: str
    companion: str
    revision: int
    instruction: str
    tool_goal: str
    worker_return: str
    calls: tuple[ToolCallSeen, ...]
    outbox: tuple[ArtifactEvidence, ...]

    def snapshot(self) -> BuildSnapshot:
        files: list[str] = []
        for item in self.outbox:
            status = item.reason
            if item.file_verified and item.sha256 and item.size_bytes is not None:
                status = f"{item.size_bytes} bytes, SHA-256 {item.sha256}"
            files.append(f"{item.claim.path} — {status}")
        inventory = "\n".join(files) or "(no local artifact files)"
        completion = ("Worker's final account:\n" + self.worker_return + "\n\nHost outbox inspection:\n" + inventory)
        contract = ('Return one JSON object with outcome (succeeded, failed, blocked or uncertain) and summary. '
                    'Use observations and uncertainty for evidence and limits. Optional external_references '
                    'contain a uri. Python attaches local files. A file digest establishes only its bytes.')
        goal = f"Assigned instruction:\n{self.instruction}\nRequested tool result:\n{self.tool_goal}\n\n{contract}"
        candidates = [Candidate(key="completion", source="completion", required=True, turn=Turn(Role.User, completion))]
        for index, call in enumerate(self.calls, 1):
            fact = call.returned_facts or "(call recorded without a summarized return)"
            candidates.append(Candidate(key=f"call-{index}", source="returns",
                turn=Turn(Role.User, f"Tool call {index} — {call.server}/{call.tool}\n{fact}")))
        candidates.append(Candidate(key="goal", source="goal", required=True, turn=Turn(Role.User, goal)))
        return BuildSnapshot(invocation_id=self.run_id, phase="terminal_report", state_revision=self.revision,
                             scope="completed tool session", candidates=tuple(candidates), query=self.tool_goal or self.instruction)


class TerminalReportResult(BaseModel):
    assessment: AgentOutcome
    artifacts: list[ArtifactEvidence]
    build_id: str | None = None

    def missing_claimed_files(self) -> list[str]:
        claimed = {Path(claim.path) for claim in self.assessment.artifacts if claim.path is not None}
        claimed.discard(Path(REPORT_PATH))
        return [item.claim.path for item in self.artifacts if item.claim.path is not None
                and Path(item.claim.path) in claimed and not item.file_verified]

    def inspected_outcome(self) -> Outcome:
        if self.assessment.outcome == "succeeded" and self.missing_claimed_files():
            return "uncertain"
        return self.assessment.outcome


def assess_terminal_report(case: TerminalReportCase, runtime: CompilerRuntime,
                           recipe: ResolvedSpec | None = None, *, seed: int | None = None) -> TerminalReportResult:
    runtime.session.check_cancelled()
    build_id: str | None = None
    try:
        assessment = AgentOutcome.model_validate_json(case.worker_return)
    except ValidationError:
        generation = GenerationSettings(response_format=ResponseFormat(type="json_object"))
        binding = runtime.bind(TERMINAL_TASK.prompt_id, TerminalAssessment, generation, seed=seed)
        if recipe is None:
            plan = runtime.pin(TERMINAL_TASK, ResolvedSpec.load(TERMINAL_RECIPE), binding, case.companion)
        else:
            plan = runtime.candidate_plan(TERMINAL_TASK, recipe, binding)
        prompt = runtime.build(plan, case.snapshot())
        runtime.record_input(prompt, case)
        result = runtime.complete(prompt, TerminalAssessment, case, include_failed_output=True,
            max_attempts_before_disable_thinking=runtime.session.model.connection.io.max_attempts_before_disable_thinking)
        build_id = prompt.build_id
        assessment = result.outcome_record()

    return reconcile_report(case, assessment, build_id)


def reconcile_report(case: TerminalReportCase, assessment: AgentOutcome, build_id: str | None) -> TerminalReportResult:
    """Resolve local claims against the stopped worker's actual inventory without repeating any tools."""
    files: dict[Path, ArtifactEvidence] = {}  # pm-lint: allow PM004 -- inventory keyed by outbox path
    for item in case.outbox:
        if item.claim.path is None:
            raise ValueError("An inspected outbox entry must have a local path.")
        files[Path(item.claim.path)] = item
    artifacts: list[ArtifactEvidence] = []
    named_paths: set[Path] = set()
    for claim in assessment.artifacts:
        if claim.path is None:
            artifacts.append(ArtifactEvidence(claim=claim, reason="External reference. The host did not inspect its bytes."))
            continue
        path = Path(claim.path)
        named_paths.add(path)
        if path in files:
            evidence = files[path].model_copy()
            evidence.claim = claim
            artifacts.append(evidence)
        elif path == Path(REPORT_PATH):
            artifacts.append(ArtifactEvidence(claim=claim, reason="The host owns the terminal report."))
        else:
            artifacts.append(ArtifactEvidence(claim=claim, reason="Absent from the inspected run outbox."))
    artifacts.extend(item for name, item in files.items() if name not in named_paths)
    return TerminalReportResult(assessment=assessment, artifacts=artifacts, build_id=build_id)
