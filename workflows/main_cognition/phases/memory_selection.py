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
from workflows.main_cognition.phases.selection_input import CycleDecisionInput, CycleEvent, MEMORY_SELECTION, RECIPES, RecallClaim
from workflows.main_cognition.schemas import BeliefUpdate, ContextResult, MemoryCandidate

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
            for label in update.correction_targets:
                if label not in grant.claims or grant.claims[label].subject_id != update.subject_entity_id:
                    raise ValueError(f"belief_updates[{index}].correction_targets contains {label!r}. "
                                     f"Use only displayed C labels for subject {update.subject_entity_id} "
                                     "that this report explicitly replaces, or use [].")
        return self

    def resolve(self, grant: RecallGrant) -> ContextResult:
        memories = [grant.memories[label] for label in self.memory_labels]
        updates = [BeliefUpdate(source_id=grant.reports[update.event].record_id, quote=update.quote,
            belief_key=update.belief_key, correction=update.correction, subject_entity_id=update.subject_entity_id,
            entity_layer=update.entity_layer, correction_target_ids=[grant.claims[key].claim_id for key in update.correction_targets])
            for update in self.belief_updates]
        return ContextResult(memories=[row.text for row in memories], candidate_ids=[row.knoxel_id for row in memories],
            active_goals=[grant.goals[key] for key in self.goal_labels], belief_updates=updates)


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
                try:
                    fields = extract_json(sample)
                except JsonOutputError:
                    continue
                labels = fields.get("memory_labels")
                if not isinstance(labels, list):
                    continue
                retained = list(dict.fromkeys(label for label in labels if isinstance(label, str) and label in grant.memories))
                if not retained:
                    continue
                clean = {"memory_labels": retained, "goal_labels": [], "belief_updates": []}
                # Revalidate ancillary fields independently. Host quote and subject rules still apply.
                for field in ("goal_labels", "belief_updates"):
                    if field in fields:
                        trial = {**clean, field: fields[field]}
                        try:
                            RecallAnswer.model_validate(trial, context=grant)  # pm-lint: allow PM005 -- validate untrusted model fields
                        except ValidationError:
                            continue
                        clean = trial
                partial = RecallAnswer.model_validate(clean, context=grant)  # pm-lint: allow PM005 -- deserialize the retained model fields
                return RecallSelection(build_id=built.build_id, disposition=RecallDisposition.Retained,
                    rejection=str(error), displayed_ids=tuple(row.knoxel_id for row in grant.memories.values()),
                    result=partial.resolve(grant))
            raise
        result = answer.resolve(grant)
    disposition = RecallDisposition.NoOptions
    if grant.memories:
        disposition = RecallDisposition.Selected if result.candidate_ids else RecallDisposition.ChoseNone
    return RecallSelection(build_id=built.build_id, disposition=disposition,
        displayed_ids=tuple(row.knoxel_id for row in grant.memories.values()), result=result)
