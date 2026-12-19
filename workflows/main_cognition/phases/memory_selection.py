"""Choose memories for the CSM using labels granted by the fitted prompt.

A valid empty choice and an exhausted validation budget have different
outcomes. On exhaustion, retain validated choices from a rejected sample when
possible; otherwise propagate the rejection. Never turn a bad label into quiet.
"""
from __future__ import annotations

from enum import StrEnum
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError, ValidationInfo, model_validator

from pm.context_render.compiler import ResolvedSpec
from pm.llm.completion import AnswerAttemptsExhausted
from pm.llm.structured import JsonOutputError, extract_json
from pm.llm.generation import GenerationSettings, ResponseFormat
from pm.llm.prompt_compiler import CompilerRuntime
from workflows.entity_context.schemas import EntityClaimLayer
from workflows.main_cognition.phases.correction_review import review_corrections
from workflows.main_cognition.phases.selection_input import CycleDecisionInput, CycleEvent, MEMORY_SELECTION, RECIPES, RecallClaim
from workflows.main_cognition.schemas import BeliefUpdate, ContextResult, CorrectionCheck, MemoryCandidate

SPEC = RECIPES / "memory_selection.yaml"
RULES = (
    "Return JSON with memory_labels (distinct displayed M labels), goal_labels (displayed G labels) "
    "and belief_updates. Use [] for every empty field. E and H labels and numbers inside records are "
    "never memory choices. Only a new partner report (E) can support a belief update. Each update gives "
    "event (E label), quote (exact words), belief_key (stable topic), correction (true only for an explicit "
    "replacement), subject_entity_id (known subject ID or null), entity_layer (background, relationship, "
    "pattern, situation, perspective or open_question), correction_targets (displayed C labels for the "
    "same subject). A one-time request is not a lasting preference. At most four updates."
)


class RecallGrant(BaseModel):
    memories: dict[str, MemoryCandidate]  # pm-lint: allow PM004 -- displayed M labels only
    goals: dict[str, str]  # pm-lint: allow PM004 -- displayed G labels only
    reports: dict[str, CycleEvent]  # pm-lint: allow PM004 -- displayed attributed E labels only
    subjects: frozenset[int]
    claims: dict[str, RecallClaim]  # pm-lint: allow PM004 -- displayed C labels only

    @classmethod
    def from_display(cls, request: CycleDecisionInput, displayed: set[str]) -> Self:
        memories = {f"M{i}": row for i, row in enumerate(request.memories, 1) if f"M{i}" in displayed}
        goals = {f"G{i}": goal for i, goal in enumerate(request.goals, 1)}
        reports = {f"E{i}": ev for i, ev in enumerate(request.events, 1) if ev.reported and f"E{i}" in displayed}
        claims = {f"C{i}": row for i, row in enumerate(request.claims, 1) if f"C{i}" in displayed}
        return cls(memories=memories, goals=goals, reports=reports, subjects=frozenset(request.entities), claims=claims)  # pm-lint: allow PM005 -- label maps for the fitted grant


class ReportedBelief(BaseModel):
    model_config = ConfigDict(extra="forbid")
    event: str
    quote: str = Field(min_length=1)
    belief_key: str = Field(min_length=1)
    correction: bool = False
    subject_entity_id: int | None = None
    entity_layer: EntityClaimLayer = "background"
    correction_targets: list[str] = Field(default_factory=list[str])


class RecallAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    memory_labels: list[str]
    goal_labels: list[str]
    belief_updates: list[ReportedBelief] = Field(max_length=4)

    @model_validator(mode="after")
    def check_labels(self, info: ValidationInfo) -> Self:
        grant = info.context
        if not isinstance(grant, RecallGrant):
            raise TypeError("Recall requires the fitted source grant.")
        for labels, options in ((self.memory_labels, grant.memories.keys()), (self.goal_labels, grant.goals.keys())):
            if len(set(labels)) != len(labels) or not set(labels) <= options:
                raise ValueError(f"Choose each displayed label at most once from {list(options)}, or choose [].")
        used_targets: set[str] = set()
        for index, update in enumerate(self.belief_updates):
            if update.event not in grant.reports:
                raise ValueError(f"Take reports only from partner events {list(grant.reports)}.")
            event = grant.reports[update.event]
            if not update.quote.strip() or update.quote not in event.displayed or update.quote not in event.original:
                raise ValueError(f"Copy a nonempty exact passage from {update.event}.")
            if update.subject_entity_id is not None and update.subject_entity_id not in grant.subjects:
                raise ValueError(f"Choose a displayed subject {sorted(grant.subjects)} or null.")
            if not update.correction and update.correction_targets:
                raise ValueError(f"belief_updates[{index}] has correction=false. Set correction_targets to [] "
                                 "for this and every other non-correction. Related claims are not targets.")
            if not update.belief_key.strip():
                raise ValueError("Choose a nonempty proposition key.")
            if (len(set(update.correction_targets)) != len(update.correction_targets)
                    or used_targets.intersection(update.correction_targets)):
                raise ValueError(f"belief_updates[{index}] repeats a correction target. Cite each claim once.")
            used_targets.update(update.correction_targets)
            if update.correction and not update.correction_targets:
                raise ValueError(f"belief_updates[{index}] needs the displayed same-subject claim explicitly replaced. "
                                 "If no such claim is displayed, omit the correction. A new report may stand alone.")
            subject = update.subject_entity_id if update.subject_entity_id is not None else event.speaker_entity_id
            for label in update.correction_targets:
                target = grant.claims.get(label)
                if (target is None or target.subject_id != subject or subject not in grant.subjects
                        or target.scope != event.scope):
                    raise ValueError(f"belief_updates[{index}].correction_targets contains {label!r}. "
                                     f"Use displayed C labels for subject {subject} in the same scope "
                                     "that this report explicitly replaces.")
        return self

    def resolve(self, grant: RecallGrant) -> ContextResult:
        memories = [grant.memories[label] for label in self.memory_labels]
        updates = [BeliefUpdate(source_id=grant.reports[update.event].record_id, quote=update.quote,
            belief_key=update.belief_key, correction=update.correction, subject_entity_id=update.subject_entity_id,
            entity_layer=update.entity_layer, correction_target_ids=[grant.claims[key].claim_id for key in update.correction_targets])
            for update in self.belief_updates]
        checks: list[CorrectionCheck] = []
        for update in self.belief_updates:
            report = grant.reports[update.event]
            for label in update.correction_targets:
                claim = grant.claims[label]
                checks.append(CorrectionCheck(source_id=report.record_id, speaker_entity_id=report.speaker_entity_id,
                    subject_entity_id=claim.subject_id, target_id=claim.claim_id, quote=update.quote,
                    belief_key=update.belief_key, verdict="uncertain"))
        return ContextResult(memories=[row.text for row in memories], candidate_ids=[row.knoxel_id for row in memories],
            active_goals=[grant.goals[key] for key in self.goal_labels], belief_updates=updates, correction_checks=checks)


class RecallDisposition(StrEnum):
    Selected = "selected"
    ChoseNone = "chose_none"
    Retained = "retained_after_exhaustion"
    NoOptions = "no_memory_options"


class RecallSelection(BaseModel):
    build_id: str
    disposition: RecallDisposition
    displayed_ids: tuple[int, ...]
    rejection: str | None = None
    result: ContextResult


def recover_selection(sample: str, grant: RecallGrant) -> RecallAnswer | None:
    """Keep only independently valid choices from a rejected response."""
    try:
        fields = extract_json(sample)
    except JsonOutputError:
        return None
    labels = fields.get("memory_labels")
    if not isinstance(labels, list):
        return None
    memories = list(dict.fromkeys(label for label in labels if isinstance(label, str) and label in grant.memories))
    if labels and not memories:
        return None
    raw_goals = fields.get("goal_labels")
    goals = list(dict.fromkeys(label for label in raw_goals if isinstance(label, str) and label in grant.goals
                               )) if isinstance(raw_goals, list) else []
    updates: list[ReportedBelief] = []
    raw_updates = fields.get("belief_updates")
    if isinstance(raw_updates, list):
        for raw in raw_updates[:4]:
            try:
                report = ReportedBelief.model_validate(raw)
            except ValidationError:
                continue
            if report.correction:
                supported: list[str] = []
                for target in dict.fromkeys(report.correction_targets):
                    single = report.model_copy(update={"correction_targets": [target]})  # pm-lint: allow PM005 -- validate this target alone
                    trial = {"memory_labels": memories, "goal_labels": goals, "belief_updates": [*updates, single]}
                    try:
                        RecallAnswer.model_validate(trial, context=grant)  # pm-lint: allow PM005 -- reapply the fitted label contract
                    except ValidationError:
                        continue
                    supported.append(target)
                report.correction_targets = supported
            trial = {"memory_labels": memories, "goal_labels": goals, "belief_updates": [*updates, report]}
            try:
                RecallAnswer.model_validate(trial, context=grant)  # pm-lint: allow PM005 -- reject a malformed report in isolation
            except ValidationError:
                continue
            updates.append(report)
    if not memories and not updates:
        return None
    accepted = {"memory_labels": memories, "goal_labels": goals, "belief_updates": updates}
    return RecallAnswer.model_validate(accepted, context=grant)  # pm-lint: allow PM005 -- retained response fields


def select_memories(runtime: CompilerRuntime, request: CycleDecisionInput,
                    recipe: ResolvedSpec | None = None, *, seed: int | None = None) -> RecallSelection:
    settings = GenerationSettings(response_format=ResponseFormat(type="json_object"))
    binding = runtime.bind(MEMORY_SELECTION.prompt_id, RecallAnswer, settings, seed=seed)
    if recipe is None:
        plan = runtime.pin(MEMORY_SELECTION, ResolvedSpec.load(SPEC), binding, request.ghost)
    else:
        plan = runtime.candidate_plan(MEMORY_SELECTION, recipe, binding)
    built = runtime.build(plan, request.snapshot(MEMORY_SELECTION, RULES))
    runtime.record_input(built, request)
    grant = RecallGrant.from_display(request, set(built.presentation.displayed_keys))
    result = ContextResult()
    if grant.memories or grant.goals or grant.reports:
        try:
            answer = runtime.complete(built, RecallAnswer, grant, include_failed_output=True,
                max_attempts_before_disable_thinking=runtime.session.model.connection.io.max_attempts_before_disable_thinking)
        except AnswerAttemptsExhausted as error:
            # One malformed belief or nested ID must not erase the valid memory choices in that sample.
            # With no usable selection, preserve the original exception, failed samples and traceback.
            for sample in reversed(error.samples):
                partial = recover_selection(sample, grant)
                if partial is None:
                    continue
                return RecallSelection(build_id=built.build_id, disposition=RecallDisposition.Retained,
                    rejection=str(error), displayed_ids=tuple(row.knoxel_id for row in grant.memories.values()),
                    result=review_corrections(runtime, request, partial.resolve(grant),
                                              isolated=recipe is not None, seed=seed))
            raise
        result = review_corrections(runtime, request, answer.resolve(grant), isolated=recipe is not None, seed=seed)
    disposition = RecallDisposition.NoOptions
    if grant.memories:
        disposition = RecallDisposition.Selected if result.candidate_ids else RecallDisposition.ChoseNone
    return RecallSelection(build_id=built.build_id, disposition=disposition,
        displayed_ids=tuple(row.knoxel_id for row in grant.memories.values()), result=result)
