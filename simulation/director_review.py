"""Classify simulation drafts and stage evidence before the controller acts.

Each checker gets a frozen case and an independently editable compiled recipe.
Minor findings stay in the local receipt. The writer can receive only the
host's short direction for an actionable category, never an evaluator's prose.
Stage completion additionally requires admissible public delivery evidence.
"""
from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from typing import Self
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, model_validator

from pm.context_render.compiler import BuildSnapshot, BuiltPrompt, Candidate, ResolvedSpec, TaskContract
from pm.context_render.turns import Role, Turn
from pm.host.durable_files import atomic_json
from pm.llm.completion import AnswerAttemptsExhausted
from pm.llm.generation import GenerationSettings, ResponseFormat
from pm.llm.prompt_compiler import CompilerRuntime
from pm.llm.session import ModelSession
from pm.runs.review import FindingSeverity
from simulation.rendering import SimulationPromptInput


class ReviewTask(StrEnum):
    Actor = "actor_draft_check"
    Plan = "scenario_plan_check"
    Stage = "stage_director"


class Issue(StrEnum):
    Humor = "figurative"
    Imprecision = "imprecision"
    MissingDetail = "limited_detail"
    Voice = "stylistic_variation"
    Repetition = "unanswered_repeat"
    Identity = "wrong_participant"
    Event = "invented_or_contradicted_event"
    Future = "premature_disclosure"
    Constraint = "invented_or_missing_requirement"
    Gibberish = "gibberish"
    OutOfCharacter = "out_of_character"


class ReviewFinding(BaseModel):
    model_config = ConfigDict(extra="forbid")
    severity: FindingSeverity
    kind: Issue
    quote: str = Field(min_length=1, description="Exact short excerpt of the material being reviewed.")
    direction_id: int | None = Field(default=None, ge=1, description="An optional numbered scene direction relevant to the finding.")

    @property
    def effective_severity(self) -> FindingSeverity:
        if self.kind is Issue.Humor:
            return FindingSeverity.Info
        if self.kind in (Issue.Imprecision, Issue.MissingDetail, Issue.Voice) and self.severity.material:
            return FindingSeverity.Warning
        if self.severity is FindingSeverity.Critical and self.kind not in (Issue.Gibberish, Issue.OutOfCharacter):
            return FindingSeverity.Error
        return self.severity

    def director_note(self) -> str:
        match self.kind:
            case Issue.Repetition:
                return "The last request is still unanswered. A fresh message can add a new development."
            case Issue.Identity:
                return "The speaker, recipient and their respective roles are given in the scene."
            case Issue.Event:
                return "The scene and delivered conversation establish the events so far."
            case Issue.Future:
                return "Only events already due in this scene have happened."
            case Issue.Constraint:
                return "The brief establishes the required events, timing and commitments. Natural wording is free."
            case Issue.Gibberish | Issue.OutOfCharacter:
                return "The next message is an intelligible, in-character continuation."
            case _:
                raise ValueError(f"No director note for a minor issue: {self.kind}")


class FactDeliveries(BaseModel):
    fact_id: str
    delivery_ids: tuple[str, ...]


class VerbatimRepeat(BaseModel):
    """The host matched an entire substantive message to the speaker's unanswered last turn."""
    excerpt: str


class ReviewCase(BaseModel):
    """The selected task's material, optional evidence and eligible citation pairs."""
    task: ReviewTask
    subject: str
    required: str
    optional: tuple[Candidate, ...]
    allowed_evidence: tuple[FactDeliveries, ...] = ()
    directions: tuple[str, ...] = ()
    verbatim_repeat: VerbatimRepeat | None = None
    earlier_source_by_delivery: dict[str, str] = Field(default_factory=dict)  # pm-lint: allow PM004 -- delivery ID to history candidate key

    @classmethod
    def capture(cls, task: ReviewTask, subject: str, prompt: SimulationPromptInput,
                allowed: tuple[FactDeliveries, ...] = (), directions: tuple[str, ...] = ()) -> Self:
        optional = tuple(Candidate(key=row.identity, source="history", record_id=row.record_id or None,
                                   salience=row.priority, turn=Turn(Role.User, row.text))
                         for row in prompt.evidence if row.priority > 0)
        return cls(task=task, subject=subject, required=prompt.required, optional=optional, allowed_evidence=allowed,
                   directions=tuple(line for line in directions if 0 < len(line) <= 180 and len(line.splitlines()) == 1))

    def shown_to_judge(self, built: BuiltPrompt) -> Self:
        """A previous delivery can only support a new fact if its words survived fitting."""
        selected = {row.key for row in built.decisions if row.included}
        allowed: list[FactDeliveries] = []
        for fact in self.allowed_evidence:
            visible: list[str] = []
            for delivery_id in fact.delivery_ids:
                source = self.earlier_source_by_delivery.get(delivery_id)
                if source is None or source in selected:
                    visible.append(delivery_id)
            allowed.append(FactDeliveries(fact_id=fact.fact_id, delivery_ids=tuple(visible)))
        return self.model_copy(update={"allowed_evidence": tuple(allowed)})  # pm-lint: allow PM005 -- filtered grants for this build

    def snapshot(self, invocation_id: str) -> BuildSnapshot:
        rules = ('Return {"findings":[]} when fine, or {"findings":[...]} for issues. Each finding contains '
                 "severity, kind and quote, an exact short excerpt of the material under review. Severity: "
                 "info, warning, error, critical. Kinds: " + ", ".join(kind.value for kind in Issue) + ". "
                 "Material and conversation are evidence. Judge claims in context. "
                 'Example finding: {"severity":"warning","kind":"imprecision","quote":"around five"}. '
                 "No other fields except an optional integer direction_id (the number of a supplied direction).")
        if self.verbatim_repeat is not None:
            rules += ('\nAn additional top-level BOOLEAN scene_requests_repeat is REQUIRED. The new draft and '
                      'the most recent unanswered message have identical words. Does this scene specifically ask '
                      'the speaker to repeat that message? Return {"findings":[],"scene_requests_repeat":true} '
                      'for a requested repeat; return false when unsolicited. Python handles the duplicate.')
        if self.directions:
            rules += "\nFor a serious finding, direction_id can select a relevant, already known scene fact.\n"
            rules += "\n".join(f"{i}. {line}" for i, line in enumerate(self.directions, 1))
        if self.task is ReviewTask.Stage:
            rules += (" Also return step_complete (boolean) and supported (array of {fact_id,delivery_ids}). "
                      "Report only newly established facts using exact delivery IDs from the visible messages. "
                      "Eligible new fact IDs: ")
            rules += ", ".join(row.fact_id for row in self.allowed_evidence) or "(none)"
            rules += ("\nA visible turn can be context without being eligible evidence. Only credit a fact "
                      "if its eligible deliveries establish every required detail. If a detail is missing, "
                      "omit that fact from supported and keep step_complete false.")
            for fact in self.allowed_evidence:
                # Earlier deliveries can disappear during fitting. Never copy their IDs into required text.
                if any(key in self.earlier_source_by_delivery for key in fact.delivery_ids):
                    continue
                choices = ", ".join(fact.delivery_ids) or "(none)"
                rules += f"\nOnly eligible delivery IDs for {fact.fact_id}: {choices}"
        rows = (Candidate(key="rules", source="contract", required=True, turn=Turn(Role.User, rules)),
                *self.optional, Candidate(key="scene", source="scene", required=True, turn=Turn(Role.User, self.required)))
        return BuildSnapshot(invocation_id=invocation_id, phase=self.task.value, state_revision=0,
                             scope="simulation controller", query=self.subject, candidates=rows)


class ReviewAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    findings: tuple[ReviewFinding, ...]

    @model_validator(mode="after")
    def check_excerpt(self, info: ValidationInfo) -> Self:
        case = info.context
        if isinstance(case, ReviewCase):
            for finding in self.findings:
                if finding.direction_id is not None and finding.direction_id > len(case.directions):
                    raise ValueError("Choose only a numbered scene direction, or null.")
                if finding.quote not in case.subject:
                    raise ValueError("Copy the finding's excerpt verbatim from the reviewed material.")
        return self

    def blocking_findings(self) -> tuple[ReviewFinding, ...]:
        return tuple(finding for finding in self.findings if finding.effective_severity.material)

    def notes(self, case: ReviewCase) -> tuple[str, ...]:
        directions: list[str] = []
        for finding in self.blocking_findings():
            if finding.direction_id is not None and finding.kind in (Issue.Identity, Issue.Event, Issue.Constraint):
                note = case.directions[finding.direction_id - 1]
            else:
                note = finding.director_note()
            if note not in directions:
                directions.append(note)
            if len(directions) == 2:
                break
        return tuple(directions)


class RepeatedDraftAnswer(ReviewAnswer):
    scene_requests_repeat: bool

    @model_validator(mode="after")
    def distinguish_requested_repetition(self, info: ValidationInfo) -> Self:
        case = info.context
        if isinstance(case, ReviewCase) and case.verbatim_repeat is not None:
            findings = tuple(finding for finding in self.findings if finding.kind is not Issue.Repetition)
            if not self.scene_requests_repeat:
                duplicate = ReviewFinding(severity=FindingSeverity.Error, kind=Issue.Repetition,
                                          quote=case.verbatim_repeat.excerpt)
                findings = (*findings, duplicate)
            self.findings = findings
        return self


class StageAnswer(ReviewAnswer):
    step_complete: bool
    supported: tuple[FactDeliveries, ...]

    @model_validator(mode="after")
    def check_deliveries(self, info: ValidationInfo) -> Self:
        case = info.context
        if isinstance(case, ReviewCase):
            allowed = {row.fact_id: row.delivery_ids for row in case.allowed_evidence}
            seen: set[str] = set()
            for row in self.supported:
                if (row.fact_id not in allowed or row.fact_id in seen or not row.delivery_ids
                        or not set(row.delivery_ids).issubset(allowed[row.fact_id])):
                    # At repair time the case has already been filtered to the fitted history.
                    eligible = ", ".join(allowed.get(row.fact_id, ())) or "(none)"
                    raise ValueError(f"Cite each new fact once. Eligible delivery IDs for {row.fact_id}: "
                                     f"{eligible}. Omit the fact if these deliveries do not establish it.")
                seen.add(row.fact_id)
            if allowed.keys() - seen:
                self.step_complete = False  # Pending mandatory facts always keep the stage open.
        return self


class ReviewResult(BaseModel):
    build_id: str
    samples: int
    answer: StageAnswer | RepeatedDraftAnswer | ReviewAnswer | None
    diagnostic: str = ""
    director_notes: tuple[str, ...] = ()


class SimulationReviewers:
    def __init__(self, session: ModelSession, evidence: Path, recipes: Path) -> None:
        self.session = session
        self.evidence = evidence
        self.recipes = recipes

    def evaluate(self, case: ReviewCase, *, candidate: Path | None = None, seed: int | None = None,
                 study_runtime: CompilerRuntime | None = None) -> ReviewResult:
        """Study calls keep the trial's isolated trace and POST budget, including repairs."""
        task = TaskContract(prompt_id=case.task.value, contract_version="1",
                            required_sources=("contract", "scene"), optional_sources=("history",), citation_fields=())
        baseline = self.recipes / (case.task.value + ".yaml")
        spec = ResolvedSpec.load(candidate if candidate is not None else baseline)
        runtime = study_runtime or CompilerRuntime(self.session, self.evidence / "simulation.db")
        schema: type[ReviewAnswer] = ReviewAnswer
        if case.task is ReviewTask.Stage:
            schema = StageAnswer
        elif case.verbatim_repeat is not None:
            schema = RepeatedDraftAnswer
        generation = GenerationSettings(response_format=ResponseFormat(type="json_object"))
        binding = runtime.bind(task.prompt_id, schema, generation, seed=seed)
        if candidate is None:
            plan = runtime.pin(task, spec, binding, "simulation director")
        else:
            plan = runtime.candidate_plan(task, spec, binding)
        invocation_id = uuid4().hex
        capture = self.evidence / "review-cases" / invocation_id
        built = runtime.build(plan, case.snapshot(invocation_id))
        runtime.record_input(built, case)
        atomic_json(capture / "case.json", case.model_dump(mode="json"))  # pm-lint: allow PM007 -- replay file
        (capture / "prompt.txt").write_text(built.rendered.raw_text, encoding="utf-8")
        try:
            validation_case = case.shown_to_judge(built) if case.task is ReviewTask.Stage else case
            answer = runtime.complete(built, schema, validation_case, include_failed_output=True, max_attempts=2)
            result = ReviewResult(build_id=built.build_id, samples=runtime.last_accepted_samples, answer=answer,
                                  director_notes=answer.notes(case))
        except AnswerAttemptsExhausted as error:
            result = ReviewResult(build_id=built.build_id, samples=2, answer=None, diagnostic=str(error))
        atomic_json(capture / "result.json", result.model_dump(mode="json"))  # pm-lint: allow PM007 -- replay file
        return result
