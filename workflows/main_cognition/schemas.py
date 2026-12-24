"""Typed contracts for the main cognitive cycle.

Model output and phase results cross here. Each model answer is validated
into one of these schemas once. The commit, not the model, builds records.
No phase stores free-form unvalidated model text as canonical memory.

The request and the shared phase state are in
:mod:`workflows.main_cognition.cycle_work`.
"""
from __future__ import annotations

from pm.memory.evidence import EvidenceItem as MemoryCandidate
from pm.context_render.window import ShardContextWindow, WindowReceipt
from pm.memory.reconsolidation.coordination import ReconsolidationMode

from enum import StrEnum
from operator import not_
from typing import Annotated, Literal, Self
from workflows.public_speech.task_receipts import TaskReceipt, read_optional_task_receipt

from pydantic import (
    AliasChoices, AliasPath, BaseModel, ConfigDict, Field, JsonValue, SerializerFunctionWrapHandler, StringConstraints, ValidationInfo, model_serializer, model_validator, field_validator,
)

from pm.constants import CODELET_BUDGET_DEFAULT, CODELET_BUDGET_MAX, DECISION_VARIANTS, EXPECTATION_COUNT
from pm.llm.structured import JsonInputCheck, JsonOutputError
from pm.records.mental_state import AppraisalGeneral, AppraisalSocial, FullMentalState, StateEmotions, StateNeeds
from pm.records.codelet_records import StructureRelation
from pm.records.cycle_records import ActionDecision, ActionPlan, StimulusGroup
from pm.records.global_workspace import ShardChange
from pm.context_render.story import RecordView
from pm.records.workspace import ShardKey, WorkspaceShard
from pm.records.base import RecordScope
from workflows.cognitive_control.schemas import FocusProposal, FocusState, WaitRequest
from workflows.public_speech.public_context import ActionOrigin, Presentation
from workflows.public_speech.dependencies import ConversationFrontier, WorkDependencies
from workflows.public_speech.situational_guidance import GuidanceDisposition
from workflows.entity_context.schemas import EntityContextView, EntityClaimLayer


class Stimulus(BaseModel):
    """One incoming item for one cycle, resolved from a bus envelope.

    ``entity_id`` is the entity that spoke a dialogue stimulus, or None. The
    host sets it from the dialogue record when the speaker is a known entity
    other than the companion. The intake phase puts such a stimulus into the
    group of that entity.
    """

    knoxel_id: int = 0
    source: str = ""
    text: str = ""
    correlation_id: str = ""
    kind: str = "user.input"
    entity_id: int | None = None
    scope: RecordScope | None = None


class PhaseReceipt(BaseModel):
    """Evidence that one phase of the cycle ran, with its short summary."""

    name: str = ""
    summary: str = ""


def change_request_id(run_id: str, source_id: int) -> str:
    """One ordinary management update per source, even across a repeated dispatch."""
    return f"change:{run_id}:{source_id}"


class ActionArguments(BaseModel):
    """Workflow arguments of one action.

    The target workflow owns the meaning of its arguments, so unknown keys
    stay (``extra="allow"``). The cycle reads only the named fields.
    Serialization writes only the supplied fields. So ``payload()`` returns
    the arguments as the model supplied them, also after a JSON round trip
    between phases. ``timeout_seconds`` is strict: a bool is not a duration.
    """

    model_config = ConfigDict(extra="allow")

    operation: str = ""
    run_id: str = ""
    related_run_id: str = ""
    expected_epoch: int | None = None
    yield_body: bool = False
    change_source_id: int | None = None
    change_reason: str = ""
    workflow_name: str = ""
    instructions: str = ""
    instruction: str = ""
    constraints: list[str] = Field(default_factory=list[str])
    minecraft_read: Literal["", "inventory", "state"] = ""
    reconsolidation_mode: ReconsolidationMode = ReconsolidationMode.Background
    timeout_seconds: float | None = Field(default=None, strict=True)

    @field_validator("expected_epoch", "change_source_id", mode="before")
    @classmethod
    def reject_boolean_identifiers(cls, value: JsonValue) -> JsonValue:
        """Preserve quoted IDs while preventing JSON booleans from becoming 0 or 1."""
        if isinstance(value, bool):
            raise ValueError("Supply an integer or null instead of a boolean.")
        return value

    @model_serializer(mode="wrap")
    def _supplied_only(self, handler: SerializerFunctionWrapHandler) -> dict[str, object]:
        data = handler(self)
        return {key: value for key, value in data.items()
                if key in self.model_fields_set or key not in type(self).model_fields}

    def payload(self) -> dict[str, JsonValue]:
        """Return the supplied arguments for the target workflow."""
        return self.model_dump(mode="json")


class ExpectationDraft(BaseModel):
    """One expected reaction to a routed action, before the commit stores it.

    Port of the expectation schema of ``_generate_expectations_for_action``.
    ``expected_valence`` is the feeling, -1..1, that the companion gets if
    the expectation comes true. ``urgency`` is how soon it is due.
    ``about_entity_ids`` are the entities whose reaction is expected.
    ``supersedes_ids`` are open expectations that this one replaces, because
    their embeddings are nearly equal (``EXPECTATION_SAME_SIMILARITY``).
    """

    content: str = ""
    expected_valence: float = Field(default=0.0, ge=-1.0, le=1.0)
    urgency: float = Field(default=0.3, ge=0.0, le=1.0)
    about_entity_ids: list[int] = Field(default_factory=list[int])
    supersedes_ids: list[int] = Field(default_factory=list[int])


class LimitReview(BaseModel):
    """Private approval frontier for one action. No partner wording crosses the handoff."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    partner_entity_id: int = Field(gt=0)
    scopes: tuple[RecordScope, ...] = Field(min_length=1)
    source_ids: tuple[int, ...] = Field(default=(), description="Limit sources in the checked conversation.")


class ActionDispatch(BaseModel):
    """Typed application dispatch record (plan: workflows.md, action dispatch).

    ``content`` is the in-character decision text of the stimulus group,
    exactly as the decide phase wrote it. The route phase never rewrites it.
    The target workflow reads it as the intent of the action: the public
    workflows read it from the stored action record. A tool workflow reads
    its task from ``arguments.instructions`` when the route supplies it. A
    workflow in ``route.DECISION_GOAL_WORKFLOWS`` (``tool_call``) never gets
    routed instructions: its goal is this decision text, unchanged.

    ``group``, ``stimulus_ids``, and ``correlation_id`` come from the
    stimulus group of the decision. The host publishes the action with that
    correlation, so each group has its own exchange. ``expectations`` are
    the expected reactions that the commit stores with the action.

    ``depends_on`` names action IDs that must be released earlier in the
    same cycle; it only orders dispatch. ``requires_completed`` names
    action IDs whose successful completion receipt is required before this
    action can start. A queued prerequisite never releases dependent work.
    """

    action_id: str = ""
    workflow_name: str = ""
    action_type: str = "Reply"
    independent_activity: bool = False
    limit_review: LimitReview | None = None
    content: str = ""
    plan: ActionPlan | None = None
    arguments: ActionArguments = Field(default_factory=ActionArguments)
    depends_on: list[str] = Field(default_factory=list[str])
    requires_completed: list[str] = Field(default_factory=list[str])
    gwt_tick_id: int | None = None
    answer_ids: list[int] | None = None
    status: str = "proposed"  # proposed | dispatched | queued | rejected
    rejection_reason: str = ""
    presentation: Presentation = Field(default_factory=Presentation)
    group: ShardKey = Field(default_factory=ShardKey)
    stimulus_ids: list[int] = Field(default_factory=list[int])
    correlation_id: str = ""
    expectations: list[ExpectationDraft] = Field(default_factory=list[ExpectationDraft])

    def starts_memory_sleep(self) -> bool:
        """Identify the private start that parks ordinary cognition for this worker."""
        return (self.workflow_name == "memory_reconsolidation" and self.action_type == "ToolCall"
                and self.arguments.reconsolidation_mode is ReconsolidationMode.Sleep
                and not self.arguments.run_id and self.arguments.operation in {"", "start"})


class RequestShard(BaseModel):
    """One workspace shard that an action request carries, with its story name.

    ``name`` is the label that the story prefix of the cycle used: ``self``,
    the entity name, or the workflow name. The shard holds record ids only.
    The target workflow reads the records from the memory store.
    """

    name: str = ""
    shard: WorkspaceShard = Field(default_factory=WorkspaceShard)


class ActionRequest(BaseModel):
    """The typed payload of one ``action.request`` envelope.

    Main cognition publishes one request for each released dispatch. The
    host stores the same request in the action record
    (``ActionMetadata.dispatch_payload``), so recovery can publish it again
    without a change.

    - ``knoxel_id`` is the id of the stored ``ActionSchemaRecord``.
    - ``content`` is the in-character decision text, unchanged.
    - ``group`` is the stimulus group of the decision. ``stimuli`` are the
      stimuli of that group.
    - ``partner_entity_id`` and ``partner_name`` name the entity that a reply
      addresses: the entity of an entity group, else the user. A second
      companion is an entity like the user.
    - ``shards`` are the self shard, the partner's entity shard, and the
      group's own shard when it is a workflow shard, each with its tail.
      The public workflows refresh speech and private activity when drafting.
      The receipt contains IDs and settings. A pinned tool may also carry
      the exact text that the deciding cycle read.
    - ``workspace`` is the subjective experience of the cycle. ``affect`` and
      ``regulation`` are the feeling in words and the regulation mode.

    Recovery and task replies build requests without a cycle. They set
    ``task_receipt`` (the managed-run receipt that the reply reports) and
    ``recovery_outcome``. The receipt is an opaque record of the run
    supervisor, so it stays a mapping.
    """

    model_config = ConfigDict(extra="forbid")

    knoxel_id: int | None = None
    gwt_tick: int | None = None
    action_id: str = ""
    workflow_name: str = ""
    content: str = ""
    plan: ActionPlan | None = None
    arguments: ActionArguments = Field(default_factory=ActionArguments)
    group: ShardKey = Field(default_factory=ShardKey)
    partner_entity_id: int | None = None
    partner_name: str = ""
    stimuli: list[Stimulus] = Field(default_factory=list[Stimulus])
    shards: list[RequestShard] = Field(default_factory=list[RequestShard])
    shard_window: ShardContextWindow | None = None
    workspace_receipt: WindowReceipt | None = Field(default=None,
        description="Sources read at dispatch. The main tick here describes context, not decision authority.")
    presentation: Presentation = Field(default_factory=Presentation)
    workspace: str = ""
    affect: str = ""
    regulation: str = ""
    task_receipt: TaskReceipt | None = None
    recovery_outcome: str = ""
    action_origin: ActionOrigin = "main"
    limit_review: LimitReview | None = None
    workflow_deferred: bool = False
    deferred_action: str = Field(default="", exclude_if=not_,
        description="Proposed work left to main cognition. Only the conversational reply was dispatched.")
    interaction_selection_id: str = ""
    interaction_dependencies: WorkDependencies | None = None
    conversation_frontier: ConversationFrontier | None = None
    answer_ids: list[int] | None = Field(default=None,
        description="Explicit speech targets. An empty list leaves every conversational matter open.")
    entity_contexts: list[EntityContextView] = Field(default_factory=list[EntityContextView])

    @field_validator("task_receipt", mode="before")
    @classmethod
    def read_task_receipt(cls, value: object) -> TaskReceipt | None:
        return read_optional_task_receipt(value)

    def payload(self) -> dict[str, JsonValue]:
        """Return the JSON payload of the envelope."""
        return self.model_dump(mode="json")


class ActionMetadata(BaseModel):
    """The metadata fields of an ``ActionSchemaRecord`` that the runtime reads.

    Record metadata is an open mapping. Several modules add their own keys,
    for example the public reply id. This view reads the keys that main
    cognition, dispatch recovery, and public speech use and ignores the
    others. ``dispatch_status`` is ``pending`` until a workflow admits the
    action. The stored request itself is read by :class:`PendingDispatch`,
    only for a pending action, because actions of older checkpoints stored
    another payload format.
    """

    model_config = ConfigDict(extra="ignore")

    action_id: str = ""
    workflow_name: str = ""
    dispatch_status: str = ""
    dispatch_target: str = ""
    dispatch_correlation: str = ""
    presentation: Presentation = Field(default_factory=Presentation)
    affect_summary: str = ""
    regulation: str = ""
    recovery_outcome: str = ""
    public_reply_id: int | None = None


class PendingDispatch(ActionMetadata):
    """The metadata of a pending action, with its stored :class:`ActionRequest`."""

    dispatch_payload: ActionRequest = Field(default_factory=ActionRequest)


class RecordMetadataView(BaseModel):
    """The general metadata keys of a memory record that main cognition reads.

    Record metadata is an open mapping, so the other keys are ignored. An
    empty ``memory_kind`` means that the record names no kind.
    ``exchange_status`` is ``pending`` or ``resolved`` on a user message that
    waits for or got a public reply, and empty on other records.
    """

    model_config = ConfigDict(extra="ignore")

    memory_kind: str = ""
    exchange_status: str = ""
    recovery_outcome: str = ""


class WorkflowTaskRequest(BaseModel):
    """Explicit work requested by the speaker of this triaged input."""

    model_config = ConfigDict(extra="forbid")
    workflow_name: str
    constraints: list[str] = Field(default_factory=list[str], max_length=12,
        description="Verbatim clauses naming quantities, items, locations, return targets, or other requirements.")


class TriageItem(BaseModel):
    knoxel_id: int = 0
    category: str = ""
    input_kind: str = "message"
    urgency: float = 0.0
    relevance: float = 0.0
    reasoning: str = ""
    evidence_ids: list[int] = Field(default_factory=list[int])
    body_operation: Literal['stop', 'status', 'update', 'resume', 'yield', 'reminder'] | None = None
    workflow_task: WorkflowTaskRequest | None = None


#: Triage categories from the least to the most important.
TRIAGE_CATEGORIES = ("Insignificant", "Moderate", "Significant", "Critical")


class TriageCheck(BaseModel):
    stimulus_ids: tuple[int, ...]
    shown_evidence_ids: frozenset[int]
    workflow_task_names: frozenset[str] = frozenset()
    classify_body_operation: bool = False
    shown_inputs: dict[int, str] = Field(default_factory=dict[int, str])  # pm-lint: allow PM004 -- rendered utterances by source ID
    original_inputs: dict[int, str] = Field(default_factory=dict[int, str])  # pm-lint: allow PM004 -- original utterances indexed by source knoxel ID


def check_new_workflow(category: str, workflow_name: str | None) -> None:
    """A critical input interrupts existing work before any new workflow can start."""
    if category == "Critical" and workflow_name is not None:
        raise ValueError("Critical inputs cannot start a new workflow. Choose null.")


class TriageResult(BaseModel):
    """The triage answer. ``codelet_budget`` is the number of codelet runs of this cycle.

    A category outside :data:`TRIAGE_CATEGORIES` is invalid model output and
    gets a repair turn. Category sets the group's option count. Even the
    smallest budget preserves a main-cycle decision.
    """

    items: list[TriageItem] = Field(default_factory=list[TriageItem])
    codelet_budget: int = Field(default=CODELET_BUDGET_DEFAULT, ge=1, le=CODELET_BUDGET_MAX)

    @model_validator(mode="after")
    def _known_categories(self, info: ValidationInfo) -> Self:
        unknown = sorted({item.category for item in self.items} - set(TRIAGE_CATEGORIES))
        if unknown:
            raise ValueError(f"Unknown categories {', '.join(map(repr, unknown))}. "
                             f"Use one of {', '.join(TRIAGE_CATEGORIES)}.")
        if info.context is not None:
            if not isinstance(info.context, TriageCheck):
                raise TypeError("Triage requires a typed TriageCheck validation context.")
            expected_ids = info.context.stimulus_ids
            actual_ids = [item.knoxel_id for item in self.items]
            if len(actual_ids) != len(set(actual_ids)) or set(actual_ids) != set(expected_ids):
                raise ValueError(f"Classify exactly these event IDs once each: {expected_ids}.")
            for item in self.items:
                if info.context.classify_body_operation and "body_operation" not in item.model_fields_set:
                    raise ValueError(f"Add body_operation inside items for knoxel_id {item.knoxel_id}: status, update, stop, resume, yield, or null.")
                if item.body_operation and item.workflow_task:
                    raise ValueError("An existing body operation and a new workflow task cannot share a triage item.")
                unknown_sources = sorted(set(item.evidence_ids) - info.context.shown_evidence_ids)
                if unknown_sources:
                    raise ValueError(f"Evidence IDs {unknown_sources} were not shown. Cite actual source IDs or use an empty evidence_ids list.")
                task = item.workflow_task
                if task is None:
                    continue
                check_new_workflow(item.category, task.workflow_name)
                if task.workflow_name not in info.context.workflow_task_names:
                    raise ValueError("Set workflow_task to null for Critical inputs or unavailable workflows.")
                original = info.context.original_inputs[item.knoxel_id]
                shown = info.context.shown_inputs.get(item.knoxel_id, original)
                for clause in task.constraints:
                    if not clause.strip() or clause not in original or clause not in shown:
                        raise ValueError(f"Workflow task constraint {clause!r} must quote the current input exactly.")
        return self


class AppraisalDraft(BaseModel):
    """Typed first judgment. Axis names and levels still need the mental-state checks."""

    feeling: str = ""
    emotion_delta: dict[str, float] = Field(default_factory=dict[str, float])
    appraisal: dict[str, float] = Field(
        default_factory=dict[str, float],
        description="Optional appraisal axes. Keys match AppraisalGeneral or AppraisalSocial fields.",
    )
    expectation_error: float = Field(
        default=0.0, ge=-1.0, le=1.0,
        description="Observed minus anticipated outcome. Positive is better than expected.",
    )
    reasoning: str = ""
    evidence_ids: list[int] = Field(default_factory=list[int])


class AppraisalResult(AppraisalDraft):
    """Validated judgment accepted by the affect calculation and memory commit."""

    original_text: str = ""
    need_delta: dict[str, float] = Field(default_factory=dict[str, float],
        description="Signed amounts supplied by the separate needs specialist before the shared gain.")

    @model_validator(mode="after")
    def _known_names(self) -> Self:
        # The repair turn shows this message to the model. Name the allowed
        # keys, so the model can replace an invented name with a real one.
        groups = (
            ("appraisal", self.appraisal, [*AppraisalGeneral.model_fields, *AppraisalSocial.model_fields]),
            ("emotion_delta", self.emotion_delta, list(StateEmotions.model_fields)),
            ("need_delta", self.need_delta, list(StateNeeds.model_fields)),
        )
        problems = [f"{field} has unknown keys {', '.join(sorted(set(values) - set(allowed)))}; "
                    f"allowed keys are {', '.join(allowed)}"
                    for field, values, allowed in groups if set(values) - set(allowed)]
        if problems:
            raise ValueError("Unknown names. " + ". ".join(problems) + ".")
        # Raises on a value outside the declared axis bounds.
        self.general()
        self.social()
        return self

    def general(self) -> AppraisalGeneral:
        """Return the general appraisal axes. An omitted axis has its default."""
        return AppraisalGeneral.model_validate(self.appraisal)

    def social(self) -> AppraisalSocial:
        """Validate social values, retaining supplied field names for relationship updates."""
        return AppraisalSocial.model_validate(self.appraisal)


class AppraisalAffect(BaseModel):
    """The affect that the appraise phase derived from the appraisal.

    ``appraisal_state`` is the state that ``compute_state_delta`` derived
    from the appraisal axes and the explicit deltas. ``delta_vec`` is that
    state minus the start state. It is a plain vector, because a delta can
    break the value bounds of ``FullMentalState``. Both go onto the appraisal
    ``Feature``. ``entity_id`` is the relationship partner of the appraisal,
    or None for a self or workflow group. ``regulation`` is ``reactive``,
    ``reflective``, or ``blended``. ``felt`` is the accepted cycle state in
    words, for prompts.
    """

    appraisal_state: FullMentalState = Field(default_factory=FullMentalState)
    delta_vec: list[float] = Field(default_factory=list[float])
    entity_id: int | None = None
    regulation: str = ""
    felt: str = ""


class AppraisalView(AppraisalResult):
    """The appraisal with the accepted feeling in words, as later prompts render it."""

    felt_state: str = ""


class BeliefUpdate(BaseModel):
    """One reported user claim, copied from original evidence.

    A correction replaces beliefs with the same scoped key. The runtime keeps
    the prior beliefs and rejects quotes from generated or imagined sources.
    """

    source_id: int = 0
    quote: str = Field(min_length=1)
    belief_key: str = Field(min_length=1)
    correction: bool = False
    subject_entity_id: int | None = Field(default=None, gt=0)
    entity_layer: EntityClaimLayer = "background"
    correction_target_ids: list[str] = Field(default_factory=list[str])


class CorrectionCheck(BaseModel):
    """A verdict binds one displayed target to one exact, attributed report."""

    source_id: int
    speaker_entity_id: int | None
    subject_entity_id: int
    target_id: str
    quote: str
    belief_key: str
    verdict: Literal["replace", "unrelated", "uncertain"]
    review_build_id: str | None = None


class ContextResult(BaseModel):
    """Resolved recall result preserved in a checkpoint and read by the CSM and host."""

    memories: list[str] = Field(default_factory=list[str])
    active_goals: list[str] = Field(default_factory=list[str])
    capabilities: list[str] = Field(default_factory=list[str])
    candidate_ids: list[int] = Field(default_factory=list[int])
    belief_updates: list[BeliefUpdate] = Field(default_factory=list[BeliefUpdate], max_length=4)
    correction_checks: list[CorrectionCheck] = Field(default_factory=list[CorrectionCheck])
    fitted_ids: tuple[int, ...] = ()
    retained_ids: tuple[int, ...] = ()
    pruned_ids: tuple[int, ...] = ()


class VariantPercept(BaseModel):
    """One typed percept of a codelet variant, with its mini-appraisal.

    The conversion call fills the type, the story fields, and the header
    (salience, valence, appraisal axes). The codelets phase then copies the
    current mental state, sets the appraisal axes, and calls
    ``compute_state_delta``. ``appraisal_vec`` is the resulting state and
    ``delta_vec`` is the change from the copied state. A percept is not
    causal: neither vector changes the mental state until attention puts the
    percept into a workspace shard. Then the commit stages it as causal.

    ``record_id`` is a pending id below -1 until the commit stages the
    ``CodeletPercept`` record. ``activation`` is its activation when it
    entered the CSM.
    """

    record_id: int = 0
    percept_type: str = ""
    original_text: str = ""
    text: str = ""
    details: dict[str, str | list[str]] = Field(default_factory=dict[str, str | list[str]])
    salience: float = 0.0
    valence: float = 0.0
    appraisal_general: AppraisalGeneral = Field(default=AppraisalGeneral(goal_congruence=0.0, certainty=0.5, control_self=0.5, agency_other=0.0, novelty=0.0, norm_violation=0.0, bodily_threat=0.0, pattern_fit=0.0, body_signal=0.0, aversive_pressure=0.0, attractor_distance=0.0, repulsor_distance=0.0, salience=0.0))
    appraisal_social: AppraisalSocial = Field(default=AppraisalSocial(perceived_warmth=0.0, fairness=0.0, inclusion_exclusion=0.0, reciprocity=0.0, power_imbalance=0.0, perceived_intimacy=0.0, trust_cues=0.0, embarrassment=0.0, admiration=0.0, contempt=0.0))
    appraisal_vec: list[float] = Field(default_factory=list[float])
    delta_vec: list[float] = Field(default_factory=list[float])
    activation: float = 0.0


class CodeletVariant(BaseModel):
    """One output variant of one codelet run.

    ``recommendation`` is what the companion should feel, think, or do in the
    story, from the narrow concern of the codelet. ``recommendation_id`` is
    the pending id of the record that holds it in the CSM. Its vectors are
    the mean appraisal state and the summed delta of the percepts, as in the
    old ``CodeletOutput`` feature. ``about_ids`` are the CSM records that the
    variant is about. Each of them gets an endorsement from the codelet.
    """

    recommendation: str = ""
    original_text: str = ""
    recommendation_id: int = 0
    recommendation_vec: list[float] = Field(default_factory=list[float])
    recommendation_delta_vec: list[float] = Field(default_factory=list[float])
    salience: float = 0.0
    valence: float = 0.0
    percepts: list[VariantPercept] = Field(default_factory=list[VariantPercept])
    target_shard: ShardKey = Field(default_factory=ShardKey)
    #: The target word the model wrote, when it named a shard that this cycle
    #: does not have. Empty when the target needed no correction.
    target_note: str = ""
    about_ids: list[int] = Field(default_factory=list[int])


class CodeletOutput(BaseModel):
    """The output of one codelet run: ``CODELET_OUTPUT_VARIANTS`` variants."""

    codelet: str = ""
    mode: str = ""
    wave: int = 0
    variants: list[CodeletVariant] = Field(default_factory=list[CodeletVariant])


class ActivationScore(BaseModel):
    """The activation score of one codelet and its parts, for the trace.

    ``score`` is the unrounded rank value after subtracting ``fatigue``
    and adding the signed ``noise``. See ``CodeletCompetition.rank``.
    """

    codelet: str = ""
    score: float = 0.0
    stored: float = 0.0
    stimulus: float = 0.0
    state: float = 0.0
    vector: float = 0.0
    base: float = 0.0
    recent_use: float = 0.0
    fatigue: float = 0.0
    noise: float = 0.0


class PathwayBoost(BaseModel):
    """One pathway boost: ``source`` ran, and ``target`` got ``strength``.

    ``skipped`` names the unregistered codelets between them. Each skipped
    codelet multiplied the strength by ``PATHWAY_SKIP_DECAY``.
    ``precursor_ids`` are the percepts of ``source`` that the CSM view of
    ``target`` favors.
    """

    pathway: str = ""
    source: str = ""
    target: str = ""
    strength: float = 0.0
    skipped: list[str] = Field(default_factory=list[str])
    precursor_ids: list[int] = Field(default_factory=list[int])


class CodeletRun(BaseModel):
    """Evidence for one codelet run in one cycle.

    ``score`` is the activation score that chose it in its wave. ``view_ids``
    are the CSM records of its view, in story order. ``calls`` counts model
    calls; an agent session counts as one call.
    """

    codelet: str = ""
    mode: str = ""
    wave: int = 0
    status: str = "ran"
    reason: str = ""
    score: float = 0.0
    view_ids: list[int] = Field(default_factory=list[int])
    precursor_ids: list[int] = Field(default_factory=list[int])
    calls: int = 0
    seconds: float = 0.0


class CodeletCost(BaseModel):
    """Estimated model cost of the codelets of one cycle."""

    llm_calls: int = 0
    input_tokens_estimate: int = 0
    output_tokens_estimate: int = 0
    seconds: float = 0.0
    measurement: str = "estimated.tiktoken"


class CodeletsResult(BaseModel):
    """Result of the codelets phase: outputs and the full trace.

    ``budget`` is the number of codelet runs that triage granted.
    ``scores`` are the activation scores before the selector. ``ratings``
    are the selector ratings, by codelet name, and ``patterns`` is the
    selector's note on the patterns of the recent story. ``echo_ids`` are
    the earlier lines that echo a current stimulus (see
    ``phases.codelets.echoes``). ``outputs`` hold the variants in run order.
    """

    definitions_version: str = ""
    definitions_digest: str = ""
    budget: int = 0
    scores: list[ActivationScore] = Field(default_factory=list[ActivationScore])
    ranking_seed: str = ""
    ratings: dict[str, float] = Field(default_factory=dict[str, float])
    patterns: str = ""
    echo_ids: list[int] = Field(default_factory=list[int])
    runs: list[CodeletRun] = Field(default_factory=list[CodeletRun])
    outputs: list[CodeletOutput] = Field(default_factory=list[CodeletOutput])
    pathway_boosts: list[PathwayBoost] = Field(default_factory=list[PathwayBoost])
    cost: CodeletCost = Field(default_factory=CodeletCost)


class CodeletRatings(BaseModel):
    """The answer of the codelet selector: a rating from 0 to 1 for each candidate.

    ``patterns`` comes first in the answer. The selector names the patterns
    of the recent story there (repeated moves with their count, dodges,
    slights, sudden turns) before it rates. A trigger that spans several
    turns, for example a request that comes back a fourth time, is easy to
    miss when the model rates the newest line alone.
    """

    patterns: str = ""
    ratings: dict[str, float] = Field(default_factory=dict[str, float])

    @model_validator(mode="after")
    def _bounded(self) -> Self:
        outside = sorted(name for name, value in self.ratings.items() if not 0.0 <= value <= 1.0)
        if outside:
            raise ValueError(f"Ratings must be between 0 and 1. Fix: {', '.join(outside)}.")
        return self


class AgentCodeletJob(BaseModel):
    """The task of one agent codelet session.

    ``story`` is the shared story prefix as text. ``instruction`` is the
    codelet instruction, and ``retrieval_plan`` is its ``data_aquisation``
    list. ``view`` is the codelet's CSM view as story lines with record ids,
    and ``view_ids`` are those ids. ``known_ids`` are the other records that
    the cycle already holds, for example the stimuli and the memory
    candidates. A session may cite them without reading them again.
    """

    codelet: str = ""
    story: str = ""
    instruction: str = ""
    retrieval_plan: list[str] = Field(default_factory=list[str])
    view: str = ""
    view_ids: list[int] = Field(default_factory=list[int])
    known_ids: list[int] = Field(default_factory=list[int])


class AgentCodeletAnswer(BaseModel):
    """The validated result of one agent codelet session.

    ``evidence_ids`` are records that the session cited. Each one is in the
    CSM view, is a known record of the cycle, or was read through the memory
    tools. ``records`` holds a view of
    each cited memory record, so the CSM can hold it.
    """

    recommendation: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
    evidence_ids: list[int] = Field(default_factory=list[int])
    records: list[RecordView] = Field(default_factory=list[RecordView])
    session_ref: str = ""


class ShardStream(BaseModel):
    """The newest stream records that the host offers for one shard tail.

    ``record_ids`` are oldest first. The intake phase keeps the newest of
    them within ``WORKSPACE_TAIL_TOKENS``. The host supplies a view of each
    record in ``CycleRequest.records``.
    """

    key: ShardKey = Field(default_factory=ShardKey)
    record_ids: list[int] = Field(default_factory=list[int])


class StructureDraft(BaseModel):
    """One structure of this cycle before the commit stages its record.

    ``record_id`` is a pending id below -1 until the commit stages the
    ``Structure`` record. ``builder`` is ``topical_coalition`` or
    ``structure_binder``. ``kind`` is ``balanced`` or ``hard`` for a
    coalition and ``binding`` for a binder structure. ``record_ids`` are CSM
    record ids in world-time order. ``reason`` says why the records belong
    together. ``relations`` are the stated links of a binding.
    ``target_shard`` is the shard that the builder chose. Attention can
    place the records in another shard.
    """

    record_id: int = 0
    builder: str = ""
    kind: str = ""
    theme: str = ""
    reason: str = ""
    record_ids: list[int] = Field(default_factory=list[int])
    relations: list[StructureRelation] = Field(default_factory=list[StructureRelation])
    target_shard: ShardKey = Field(default_factory=ShardKey)
    valence: float = 0.0
    salience: float = 0.0


class BinderDisposition(StrEnum):
    InsufficientMembers = "insufficient_members"
    NoGroup = "no_group"
    Bound = "bound"
    Exhausted = "exhausted"


class BinderReceipt(BaseModel):
    """The fitted member list and the model disposition for this cycle."""

    disposition: BinderDisposition
    displayed_ids: tuple[int, ...]
    build_id: str | None = None
    attempt_id: str | None = None


class StructuresResult(BaseModel):
    """Result of the structures phase.

    ``structures`` holds the coalitions first, then the binder structures.
    ``view_ids`` is the CSM view that the binder read. ``clusters`` is the
    number of topical clusters.
    """

    structures: list[StructureDraft] = Field(default_factory=list[StructureDraft])
    view_ids: list[int] = Field(default_factory=list[int])
    clusters: int = 0
    calls: int = 0
    binder: BinderReceipt | None = None  # Older reports predate binder receipts.


class StructureRating(BaseModel):
    """The rating of one structure for one shard in the attention answer."""

    model_config = ConfigDict(extra="forbid")

    structure: str = ""
    reasoning: str = ""
    rating: float = Field(default=0.0, ge=0.0, le=1.0)


class StructureRatings(BaseModel):
    """The answer of one attention call: one rating for each offered structure."""

    model_config = ConfigDict(extra="forbid")

    ratings: list[StructureRating] = Field(default_factory=list[StructureRating])


class RatedStructure(BaseModel):
    """The attention score of one structure for one shard.

    ``score`` is ``rating + aux / max_aux * COALITION_AUX_RATING_FACTOR``.
    The auxiliary part only breaks ties, as in the old code. ``won`` is True
    for the structures with the best scores of the shard, up to the winner
    count of the mental aperture. Only the records of a winner can enter the
    shard as newcomers.
    """

    structure_id: int = 0
    label: str = ""
    rating: float = 0.0
    aux: float = 0.0
    score: float = 0.0
    reasoning: str = ""
    won: bool = False


class ShardRatings(BaseModel):
    """The attention scores of all structures for one shard."""

    key: ShardKey = Field(default_factory=ShardKey)
    ratings: list[RatedStructure] = Field(default_factory=list[RatedStructure])


class AttentionResult(BaseModel):
    """Result of the attention phase.

    ``ratings`` holds one entry for each updated shard. ``changes`` holds the
    entered, left, and kept items and the tail of each updated shard. The
    commit copies them into the turn record. ``focus`` is the effective
    deliberate focus advice, or None. ``focus_ids`` are the records that got
    a ``deliberate_focus`` endorsement. ``calls`` counts the rating calls.
    """

    ratings: list[ShardRatings] = Field(default_factory=list[ShardRatings])
    changes: list[ShardChange] = Field(default_factory=list[ShardChange])
    focus: FocusState | None = None
    focus_ids: list[int] = Field(default_factory=list[int])
    calls: int = 0


class GoalChange(BaseModel):
    change: str = ""  # retain | add | complete | reprioritize | defer | refuse
    goal: str = ""
    goal_key: str = ""  # stable identity; falls back to normalized goal text
    reason: str = ""
    priority: float = 0.5


class GoalsResult(BaseModel):
    changes: list[GoalChange] = Field(default_factory=list[GoalChange])


class GroupExperience(BaseModel):
    """The subjective experience of one stimulus group in a cycle with several groups.

    The call reads only the self shard and the shard of ``key``. So the
    decision and the reply for this group do not read the content of the
    other groups. ``record_id`` is a pending id until the commit.
    """

    key: ShardKey = Field(default_factory=ShardKey)
    text: str = ""
    original_text: str = ""
    seed: str = ""
    record_id: int = 0


class ExperienceResult(BaseModel):
    """Result of the experience phase: the subjective experience of this moment.

    ``text`` holds the compact second pass. The original inner voice stays
    in the compiler trace and the knoxel metadata. ``seed`` holds the initial feeling phrases.
    ``record_id`` is the pending id of the ``SubjectiveExperience``
    feature until the commit stores it. The record is in the tail of the
    self shard, so the goals, decide, and route calls read it.

    ``text`` covers the whole moment. When more than one group is
    significant, ``groups`` also holds one experience for each of them.
    The decide and route calls and the reply of a group read the experience
    of their own group (:meth:`text_for`) and do not see the others
    (:meth:`hidden_for`).
    """

    text: str = ""
    original_text: str = ""
    seed: str = ""
    record_id: int = 0
    groups: list[GroupExperience] = Field(default_factory=list[GroupExperience])

    def text_for(self, key: ShardKey) -> str:
        """Return the experience that the calls of group ``key`` read."""
        own = [item.text for item in self.groups if item.key == key]
        return own[0] if own else self.text

    def hidden_for(self, key: ShardKey | None) -> list[int]:
        """Return the experience record ids of this cycle that a view of group ``key`` leaves out.

        A view of one group shows its own group experience only. Without
        group experiences, or for the whole-mind view (``key`` None),
        nothing is hidden.
        """
        if key is None or not self.groups:
            return []
        return [self.record_id, *(item.record_id for item in self.groups if item.key != key)]

    def rekey(self, mapping: dict[int, int]) -> None:
        """Replace the pending record ids by the stored record ids."""
        self.record_id = mapping.get(self.record_id, self.record_id)
        for item in self.groups:
            item.record_id = mapping.get(item.record_id, item.record_id)


#: The action types that routing can choose.
ACTION_TYPES = ("Reply", "ToolCall", "ToolCallAndReply", "Ignore", "Idle", "Sleep")

#: Action types that make no dispatch. They stay in the decision record only.
QUIET_ACTIONS = frozenset({"Ignore", "Idle", "Sleep"})

DIALOGUE_WORKFLOWS = frozenset({"dialogue_story", "dialogue_assistant"})

#: Openings of planner or ticket text. A decision is a choice in the story, not a task for an assistant.
TICKET_OPENINGS = ("generate", "validate", "acknowledge", "provide", "ensure", "respond to", "offer",
                   "continue the conversation", "engage", "address")

#: System words that a decision must not hold. A workflow name is checked separately.
SYSTEM_WORDS = ("ToolCall", "workflow", "action_type")


class InhibitionVerdict(StrEnum):
    """The gate's three-way judgment on one proposed move."""

    ALLOW = "allow"
    REVISE = "revise"
    SILENCE = "silence"


class DecisionInhibition(BaseModel):
    """A retained judgment on whether a proposed move is justified now.

    A revision regenerates the proposed move from its original evidence and a short private note.
    """

    model_config = ConfigDict(extra="forbid")

    verdict: InhibitionVerdict = Field(
        description="Allow the move, revise it with private direction, or withhold it for this cycle.")
    reason: str = Field(min_length=1, description="Reason grounded in actual events and delivery history.")
    director_note: str = ""


class ReminderEvidence(BaseModel):
    """Public words underlying an attempted reminder about an unanswered question."""

    question_record_id: int | None
    question_quote: str
    partner_or_event_record_id: int | None
    reason_to_interrupt_quote: str


class InhibitionAssessment(DecisionInhibition):
    """A reminder needs inspectable evidence even when the model approves it."""

    reminds_partner_about_unanswered_question: bool
    reminder_evidence: ReminderEvidence | None


class DecisionCheck(JsonInputCheck):
    """The validation context of one decide answer.

    ``workflow_names`` are the configured workflow names. A decision that
    names one is routing text, not a choice of the character.
    """

    workflow_names: list[str] = Field(default_factory=list[str])
    eligible_answer_ids: frozenset[int] = frozenset()
    evidence_ids: frozenset[int] = frozenset()
    recipient: str = ""
    known_fact_ids: frozenset[int] = frozenset()
    report_ids: frozenset[int] = frozenset()
    option_count: int | None = Field(default=None, ge=1, le=DECISION_VARIANTS)
    allow_parallel_activity: bool = False
    allow_imperfect: bool = False

    def prepare_fields(self, fields: dict[str, JsonValue], schema: type[BaseModel]) -> None:  # pm-lint: allow PM004 -- raw model JSON before validation
        """Keep a single plan's explicit choices before JSON repair can discard them.

        A misplaced refusal of task authority can only keep authority off.
        A positive request must always be made at the decision level.
        """
        plans = fields.get("plans")
        decision_keys = {"answer_ids", "guidance_disposition", "guidance_reason", "explicit_workflow_request"}
        if not isinstance(plans, list) or not any(isinstance(p, dict) and decision_keys.intersection(p) for p in plans):
            return
        if len(plans) != 1 or not isinstance(plans[0], dict):
            raise JsonOutputError("Keep decision fields alongside plans, outside the individual plans.")
        plan = plans[0]
        misplaced = plan.keys() - ActionPlan.model_fields.keys()
        if not misplaced.issubset(decision_keys) or not misplaced.issubset(schema.model_fields):
            raise JsonOutputError("Only put action plan fields inside plans. Keep decision fields alongside plans.")
        if "explicit_workflow_request" in plan:
            if plan["explicit_workflow_request"] is not False or fields.get("explicit_workflow_request", False) is not False:
                raise JsonOutputError("Give explicit_workflow_request only at the decision level.")
            fields["explicit_workflow_request"] = plan.pop("explicit_workflow_request")
        if "guidance_disposition" in plan or "guidance_reason" in plan:
            for key in ("guidance_disposition", "guidance_reason"):
                if key in plan:
                    if not isinstance(plan[key], str) or (key in fields and fields[key] != plan[key]):
                        raise JsonOutputError(f"Give one consistent {key} alongside plans.")
                    fields[key] = plan.pop(key)
            disposition = fields.get("guidance_disposition")
            reason = fields.get("guidance_reason", "")
            if not isinstance(disposition, str) or disposition not in GuidanceDisposition:
                raise JsonOutputError("Give guidance_disposition as follow, decline or suspend alongside plans.")
            if not isinstance(reason, str) or (disposition != GuidanceDisposition.Follow and not reason.strip()):
                raise JsonOutputError("Give a guidance_reason when declining or suspending guidance.")
        if "answer_ids" not in plan:
            return
        nested = plan["answer_ids"]
        if not isinstance(nested, list) or any(type(key) is not int or key not in self.eligible_answer_ids for key in nested):
            raise JsonOutputError("Use only listed integer question IDs in answer_ids, or [] for none.")
        if "answer_ids" in fields:
            outer = fields["answer_ids"]
            if not isinstance(outer, list) or any(type(key) is not int for key in outer) or outer != nested:
                raise JsonOutputError("Conflicting answer_ids. Give one list at the same level as plans.")
        fields["answer_ids"] = plan.pop("answer_ids")


class DecisionAnswer(BaseModel):
    """One complete plan per alternative. Old captures only contain ``variants``.

    An empty list means that the character does nothing about this group.
    A choice to stay silent or to wait is a decision too, and the route
    phase maps it to a quiet action. Validation rejects a text that names a
    workflow or a system word, or that opens like a planner ticket. The
    repair turn then asks for the choice in the words of the story.
    """

    model_config = ConfigDict(extra="forbid")

    plans: tuple[ActionPlan, ...] = ()
    variants: list[str] = Field(default_factory=list[str])
    selected: int = Field(default=1, ge=1, strict=True, description="Winning option, numbered from one.")
    selection_reason: str = ""
    answer_ids: list[int] | None = None

    @property
    def selected_action(self) -> str:
        """One reviewed action in the original proposal order."""
        return self.variants[self.selected - 1]

    @property
    def selected_plan(self) -> ActionPlan | None:
        """Older proposals can carry the action alone."""
        return self.plans[self.selected - 1] if self.plans else None

    def action_decision(self, group: StimulusGroup) -> ActionDecision:
        """Keep all proposals for inspection, and act on the explicit winner."""
        action = self.selected_action  # pm-lint: allow PM003 -- selected_action is a string property
        return ActionDecision(group=group.key, text=action, variants=self.variants,
                              selected=self.selected, selection_reason=self.selection_reason,
                              plans=self.plans, stimulus_ids=group.stimulus_ids, answer_ids=self.answer_ids)

    @model_validator(mode="after")
    def _story_words(self, info: ValidationInfo) -> Self:
        if self.plans:
            choices = [plan.action for plan in self.plans]
            if self.variants and self.variants != choices:
                raise ValueError("Keep each action in its own plan. Omit variants.")
            self.variants = choices
        if self.selected > max(1, len(self.variants)):
            raise ValueError("Choose the winning plan by its number starting at 1.")
        if info.context is None:
            # A stored decision may have been retained after generation exhausted its wording checks.
            return self
        check = info.context
        if not isinstance(check, DecisionCheck):
            raise TypeError("Decision validation requires DecisionCheck.")
        if self.answer_ids:
            if not self.variants or not set(self.answer_ids).issubset(check.eligible_answer_ids):
                raise ValueError("Only select listed answer_ids for a spoken move. For silence return an empty list.")
            self.answer_ids = list(dict.fromkeys(self.answer_ids))
        if "plans" not in self.model_fields_set or (self.variants and not self.plans):
            raise ValueError("Return plans with situation, action, intended_effect and evidence_ids.")
        if len(self.plans) > 1:
            if "selected" not in self.model_fields_set or not self.selection_reason.strip():
                raise ValueError("Include selected (1-based winning number) and selection_reason next to plans.")
            distinct_actions = {" ".join(plan.action.casefold().split()) for plan in self.plans}
            distinct_effects = {" ".join(plan.intended_effect.casefold().split()) for plan in self.plans}
            if min(len(distinct_actions), len(distinct_effects)) != len(self.plans):
                raise ValueError("Choose different actions with different intended effects, not multiple phrasings.")
        if self.plans and len(self.plans) != (check.option_count or 1):
            raise ValueError(f"Write exactly {check.option_count or 1} plans or return an empty list.")
        for number, plan in enumerate(self.plans, start=1):
            if not check.evidence_ids.issuperset(plan.evidence_ids) or (check.evidence_ids and not plan.evidence_ids):
                raise ValueError("Cite one or more listed sources in evidence_ids, or [] when none are listed.")
            if check.option_count and (not plan.why_now or not plan.objection):
                raise ValueError("Give each option a specific why_now and its strongest objection.")
            if not plan.speech_purpose and (plan.self_expression or plan.shareable_facts or plan.parallel_activity):
                raise ValueError(f"Option {number} has no speech_purpose. For silent work use action only, "
                                 "omit parallel_activity and use [] for self_expression and shareable_facts. "
                                 "For an immediate reply give the speech_purpose.")
            if plan.shareable_facts and not check.report_ids.intersection(plan.evidence_ids):
                raise ValueError("Cite a spoken record, observation or outcome for shareable_facts. Omit private material.")
            if plan.parallel_activity and not check.allow_parallel_activity:
                raise ValueError("Omit parallel_activity. No independent physical work is offered for this group.")
            if plan.deception is not None and not plan.permits_deception(check.recipient, check.known_fact_ids):
                raise ValueError("Deliberate deception must name the current recipient and cite original sources "
                                 "among this plan's evidence_ids. Otherwise omit deception.")
        if check.eligible_answer_ids and self.variants and self.answer_ids is None:
            if not check.allow_imperfect:
                raise ValueError("Include answer_ids next to plans, outside the plan object. Use [] for none.")
            self.answer_ids = []
        if check.allow_imperfect:
            return self
        for text in self.variants:
            words = text.strip()
            if not words:
                raise ValueError("A decision variant is empty.")
            named = [name for name in (*check.workflow_names, *SYSTEM_WORDS) if name in words]
            if named:
                raise ValueError(f"The decision names system terms ({', '.join(named)}). Write what the "
                                 "character does in the story, in the words of the story.")
            if words.lower().startswith(TICKET_OPENINGS):
                raise ValueError("The decision reads like a task ticket. Write it as a recommendation to the "
                                 "character, in the character's own voice and attitude.")
        return self


class RouteCheck(BaseModel):
    """The validation context of one route answer: the available workflow names."""

    workflow_names: list[str] = Field(default_factory=list[str])
    visible_run_ids: frozenset[str] = frozenset()
    allow_imperfect: bool = False
    updatable_run_ids: frozenset[str] = frozenset()
    pending_revision_run_ids: frozenset[str] = frozenset()
    player_body_requests: dict[str, int] = Field(default_factory=dict[str, int])
    partner_sources: frozenset[int] = frozenset()
    change_sources: frozenset[int] = frozenset()
    plan: ActionPlan | None = None
    recipient: str = ""
    known_fact_ids: frozenset[int] = frozenset()


class RouteChoice(BaseModel):
    """The action that carries out one decision.

    ``action_type`` is one of :data:`ACTION_TYPES`. A quiet type
    (:data:`QUIET_ACTIONS`) makes no dispatch and may leave
    ``workflow_name`` empty. Every other type names an available workflow.
    ``arguments`` are the workflow arguments. ``presentation`` is the public
    presentation choice. The route never writes the decision text: the
    phase passes it to the workflow unchanged.
    """

    action_type: str = "Idle"
    workflow_name: str = ""
    arguments: ActionArguments = Field(default_factory=ActionArguments)
    presentation: Presentation = Field(default_factory=Presentation)
    reasoning: str = ""


class RouteAnswer(RouteChoice):
    """The answer of one route call, validated against the available workflows.

    The validation context is a :class:`RouteCheck`. An unknown action type,
    an unavailable workflow, or an invalid Sleep duration is invalid model
    output and gets a repair turn. The cycle stores the validated answer as
    a :class:`RouteChoice`, because a stored copy has no validation context.
    """

    model_config = ConfigDict(extra="forbid")

    # Stored RouteChoice defaults to Idle. A live router must explicitly choose it.
    action_type: str = Field()
    parallel_inquiry: str = Field(default="", description="Independent private assistant inquiry to perform alongside this managed task.")
    activity_review: Literal["", "start", "decline"] = ""

    @model_validator(mode="after")
    def _known(self, info: ValidationInfo) -> Self:
        if self.action_type not in ACTION_TYPES:
            raise ValueError(f"Unsupported action_type {self.action_type!r}. Allowed: {', '.join(ACTION_TYPES)}.")
        check = info.context if info.context is not None else RouteCheck()
        if not isinstance(check, RouteCheck):
            raise TypeError("Route validation requires RouteCheck.")
        if self.activity_review == "start" and (
                self.action_type != "Reply" or "minecraft" not in check.workflow_names
                or check.plan is None or not check.plan.parallel_activity):
            raise ValueError("Only a Reply with a selected independent activity and available body can start that activity.")
        if (self.action_type == "Reply" and check.plan is not None and check.plan.parallel_activity
                and not self.activity_review and not check.allow_imperfect):
            raise ValueError("Review the independent activity. Give activity_review as start or decline.")
        if self.presentation.mode == "deceive" and info.context is not None:
            plan = check.plan
            if (self.action_type != "Reply" or plan is None or plan.deception is None
                    or not plan.permits_deception(check.recipient, check.known_fact_ids)):
                raise ValueError("Deception requires an explicit decision to mislead this recipient and cited "
                                 "original facts for this reply. Otherwise use candid or withhold.")
            intent = plan.deception
            self.presentation = Presentation(mode="deceive", known_fact_ids=list(intent.known_fact_ids),
                purpose=f"{plan.intended_effect} Intended impression for {intent.recipient}: {intent.false_impression}")
        elif info.context is not None:
            # The router cannot inject unrelated memory IDs or decorate a candid reply with a new purpose.
            if self.presentation.mode == "withhold":
                self.presentation.known_fact_ids = []
            else:
                self.presentation = Presentation()
        args = self.arguments
        if (self.action_type == "Reply" and not self.workflow_name and not args.model_fields_set
                and "dialogue_story" in check.workflow_names):
            self.workflow_name = "dialogue_story"
        if self.action_type == "Reply" and self.workflow_name not in DIALOGUE_WORKFLOWS:
            raise ValueError("A spoken reply requires a dialogue workflow.")
        if self.action_type in {"ToolCall", "ToolCallAndReply"}:
            # The worker projections derive from ActionArguments in this module.
            from workflows.main_cognition.route_validation import validate_worker_arguments

            target = self.workflow_name
            if target == "self_management" and args.operation == "start":
                target = args.workflow_name
            if target in DIALOGUE_WORKFLOWS:
                raise ValueError("A tool action requires a worker. For a private hold choose Idle. "
                                 "Use Reply only if this decision calls for speech now.")
            validate_worker_arguments(self, check)
        if check.allow_imperfect:
            self.parallel_inquiry = ""
            self.activity_review = ""
            if self.action_type == "Reply" and self.workflow_name == "dialogue_story":
                self.arguments = args = ActionArguments()
        if "reconsolidation_mode" in args.model_fields_set:
            if self.workflow_name != "memory_reconsolidation" or args.operation not in {"", "start"} or args.run_id:
                if args.reconsolidation_mode is not ReconsolidationMode.Background:
                    raise ValueError("Choose the memory_reconsolidation workflow to start memory work in either mode.")
                # Target payloads contain only explicitly supplied fields. Omit the neutral default.
                self.arguments = ActionArguments.model_validate(args.model_dump(exclude={"reconsolidation_mode"}))
            if args.reconsolidation_mode is ReconsolidationMode.Sleep and self.action_type != "ToolCall":
                raise ValueError("Sorting memories while asleep requires a private ToolCall.")
        if args.related_run_id and (self.workflow_name not in {"assistant", "tool_call"}
                                    or args.related_run_id not in check.visible_run_ids):
            raise ValueError("A related tool inquiry needs a run ID from the supplied receipts.")
        if self.workflow_name == "self_management" and args.operation not in {
                "start", "update", "status", "list", "terminate", "answer", "resume"}:
            raise ValueError("Choose a named self-management operation.")
        if self.action_type not in QUIET_ACTIONS and (args.operation == "update" or
                (args.run_id and not args.operation and self.workflow_name != "self_management")):
            original_player_input = check.player_body_requests.get(args.run_id)
            if original_player_input is not None:
                player_changes = check.partner_sources.intersection(check.change_sources)
                if not any(source > original_player_input for source in player_changes):
                    # Resampling this decision cannot produce a new player instruction.
                    # Keep the reason in the cycle and dispatch no update or parallel work.
                    self.reasoning = f"Skipped the proposed update to {args.run_id}. This decision has no new player instruction."
                    self.action_type = "Ignore"
                    self.workflow_name = ""
                    self.arguments = ActionArguments()
                    self.parallel_inquiry = ""
                    return self
            if args.run_id not in check.updatable_run_ids:
                raise ValueError("The target run must be open for instruction changes.")
            if args.change_source_id is None or args.change_source_id not in check.change_sources or (not check.allow_imperfect and not args.change_reason.strip()):
                raise ValueError("An update needs a current change_source_id and a concrete change_reason. "
                                 "If the goal is unchanged, let the worker continue.")
            if original_player_input is not None and (args.change_source_id not in check.partner_sources
                    or args.change_source_id <= original_player_input):
                raise ValueError("The body worker owns this player goal. Only a new player instruction changes it. "
                                 "Use a milestone to report progress or let gameplay continue.")
            if args.run_id in check.pending_revision_run_ids and args.change_source_id not in check.partner_sources:
                raise ValueError("The worker has not consumed its last revision. Let it reach its boundary "
                                 "unless a new partner instruction supersedes that revision.")
            if not (args.instructions.strip() or args.instruction.strip()):
                raise ValueError("Supply the revised task, retaining the original site and unaffected requirements.")
        if self.workflow_name == "assistant" and self.action_type != "ToolCall":
            raise ValueError("The assistant action is private and requires ToolCall.")
        if self.parallel_inquiry and ("assistant" not in check.workflow_names or self.workflow_name == "assistant"
                                     or self.action_type not in {"ToolCall", "ToolCallAndReply"}):
            raise ValueError("A parallel inquiry requires an available assistant and an independent task.")
        if self.parallel_inquiry and args.run_id and args.run_id not in check.visible_run_ids:
            raise ValueError("A parallel inquiry can refer only to a worker in the supplied receipts.")
        allowed = check.workflow_names
        if self.action_type not in QUIET_ACTIONS and self.workflow_name not in allowed:
            raise ValueError(f"workflow_name {self.workflow_name!r} is not available. "
                             f"Available: {', '.join(allowed)}.")
        if self.action_type == "Sleep" and "timeout_seconds" in self.arguments.model_fields_set:
            if self.arguments.timeout_seconds is None:
                raise ValueError("Sleep requires a numeric timeout_seconds.")
            WaitRequest(seconds=self.arguments.timeout_seconds)
        return self


class RoutedDecision(BaseModel):
    """One decision of the cycle with its route.

    ``decision`` is the compact intent for speech and the reviewed text for other routes. ``group``,
    ``stimulus_ids``, and ``correlation_id`` come from the stimulus group.
    ``route`` is the routing answer. A quiet route makes no dispatch. A
    Sleep route sets the wait of the cycle.
    """

    group: ShardKey = Field(default_factory=ShardKey)
    stimulus_ids: list[int] = Field(default_factory=list[int])
    correlation_id: str = ""
    decision: str = ""
    independent_activity: bool = False
    plan: ActionPlan | None = None
    answer_ids: list[int] | None = None
    route: RouteChoice = Field(default_factory=RouteChoice)


class ExpectationAnswerItem(BaseModel):
    """One expectation in the answer of the anticipation call."""

    model_config = ConfigDict(extra="forbid")

    content: str = Field(default="", min_length=1)
    affective_valence: float = Field(default=0.0, ge=-1.0, le=1.0)
    urgency: float = Field(default=0.3, ge=0.0, le=1.0)


class ExpectationAnswer(BaseModel):
    """The answer of the anticipation call: 1 to ``EXPECTATION_COUNT`` expectations."""

    model_config = ConfigDict(extra="forbid")

    expectations: list[ExpectationAnswerItem] = Field(default_factory=list[ExpectationAnswerItem])

    @model_validator(mode="after")
    def _count(self) -> Self:
        if not 1 <= len(self.expectations) <= EXPECTATION_COUNT:
            raise ValueError(f"Write between 1 and {EXPECTATION_COUNT} expectations.")
        return self


class OpenExpectation(BaseModel):
    """One pending expectation that the host offers to the cycle.

    The fields copy the ``ExpectationRecord``. ``revision`` is the revision
    that the cycle read, so the commit can reject a concurrent change.
    ``tick_id`` is the tick that recorded it. ``origin`` and
    ``counted_observation_ids`` have no default: the host always knows them.
    """

    record_id: int = 0
    content: str = ""
    expected_valence: float = 0.0
    urgency: float = 0.3
    fulfillment: float = 0.0
    tick_id: int = 0
    revision: int = 1
    about_entity_ids: list[int] = Field(default_factory=list[int])
    origin: Literal["main_cognition", "private_loop"] = Field(
        description="Which loop recorded the expectation. Main cognition checks both kinds.")
    counted_observation_ids: list[int] = Field(
        description="Observed records already rated against this expectation; the check skips them.")
    eligible_observation_ids: tuple[int, ...] | None = Field(default=None,
        description="Observed stimuli attributable to this action and speaker. Empty means no eligible events.")


class ExpectationFulfillment(BaseModel):
    """The result for one expectation in the answer of the expectation check.

    ``fulfillment_score`` is 0 when the stimulus contradicts the
    expectation, 0.5 when it is unrelated, and 1 when it confirms it.
    ``directness_score`` is how directly the stimulus addresses it.
    """

    model_config = ConfigDict(extra="forbid")

    expectation_id: int = 0
    fulfillment_score: float = Field(default=0.5, ge=0.0, le=1.0)
    directness_score: float = Field(default=0.0, ge=0.0, le=1.0)


class ExpectationCheckAnswer(BaseModel):
    """The answer of the expectation check call: one result for each offered expectation."""

    model_config = ConfigDict(extra="forbid")

    fulfillments: list[ExpectationFulfillment] = Field(default_factory=list[ExpectationFulfillment])


class ExpectationOutcome(BaseModel):
    """The outcome of one checked expectation in this cycle.

    ``previous`` and ``fulfillment`` are the fulfillment before and after
    the check: ``fulfillment = previous + (score - previous) * directness``.
    ``valence_impact`` and ``fear_impact`` are the old valence and anxiety
    impacts. ``status`` is ``pending``, ``supported``, or ``contradicted``.
    ``observation_ids`` are the stimuli of the check.
    """

    record_id: int = 0
    revision: int = 1
    content: str = ""
    previous: float = 0.0
    fulfillment: float = 0.0
    change: float = 0.0
    fulfillment_score: float = 0.5
    directness_score: float = 0.0
    valence_impact: float = 0.0
    fear_impact: float = 0.0
    status: str = "pending"
    observation_ids: list[int] = Field(default_factory=list[int])


class WorkflowOption(BaseModel):
    name: str = ""
    description: str = ""
    routine_start: bool = False
    exclusive_resource: str = ""


class ManagedRunView(BaseModel):
    """One recent managed run, as the cycle prompts show it."""

    run_id: str | None = None
    workflow_name: str | None = None
    state: str | None = None
    instructions: str | None = None
    parent_correlation: str | None = None
    singleton_key: str = ""
    original_player_input_id: int | None = Field(default=None, validation_alias=AliasChoices(
        "original_player_input_id", AliasPath("arguments", "_public_original_request_id")))
    original_instructions: str = Field(default="", validation_alias=AliasChoices("original_instructions",
        AliasPath("events", 0, "message", "receipt", "instructions"), AliasPath("arguments", "instructions")))
    revision: int = 0
    applied_revision: int = 0
    updates_open: bool = True
    outcome: str = ""
    outcome_id: int | None = None
    audience_id: int | None = None
    authority_scope: RecordScope | None = None


class GoalRecordView(BaseModel):
    """One active goal record with the revision that the cycle read."""

    knoxel_id: int = 0
    text: str = ""
    revision: int = 1


class MentalProposal(BaseModel):
    """A private plan from deliberate mental work that a stimulus carries.

    ``record_id`` is the stimulus record that holds the plan. The goals phase
    may accept, change, or decline the proposed goal changes.
    """

    record_id: int = 0
    instruction: str = ""
    summary: str = ""
    disposition: str = "propose"
    evidence_ids: list[int] = Field(default_factory=list[int])
    goal_changes: list[GoalChange] = Field(default_factory=list[GoalChange])


class FocusProposalRef(BaseModel):
    """A deliberate focus proposal and the stimulus record that carries it."""

    record_id: int = 0
    focus: FocusProposal = Field(default_factory=lambda: FocusProposal(instruction=""))


class ReflectionGuidance(BaseModel):
    """One scoped private experiment that is in effect for this cycle."""

    experiment_id: int = 0
    owner: str = ""
    effective_record_id: int = 0
    scope: str = ""
    instruction: str = ""
    status: str = ""


__all__ = [
    "ActionArguments",
    "ActionDispatch",
    "ActionMetadata",
    "ActionRequest",
    "PendingDispatch",
    "RecordMetadataView",
    "RequestShard",
    "ActivationScore",
    "AgentCodeletAnswer",
    "AgentCodeletJob",
    "AppraisalAffect",
    "AppraisalResult",
    "AppraisalView",
    "AttentionResult",
    "BeliefUpdate",
    "CodeletCost",
    "CodeletOutput",
    "CodeletRatings",
    "CodeletRun",
    "CodeletVariant",
    "CodeletsResult",
    "ContextResult",
    "FocusProposalRef",
    "GoalChange",
    "GoalRecordView",
    "GoalsResult",
    "ManagedRunView",
    "MemoryCandidate",
    "MentalProposal",
    "PathwayBoost",
    "PhaseReceipt",
    "RecordView",
    "ReflectionGuidance",
    "Stimulus",
    "TriageItem",
    "TriageResult",
    "VariantPercept",
    "WorkflowOption",
    "BinderDisposition",
    "BinderReceipt",
    "RatedStructure",
    "ShardRatings",
    "ShardStream",
    "StructureDraft",
    "StructureRating",
    "StructureRatings",
    "StructuresResult",
    "ACTION_TYPES",
    "TRIAGE_CATEGORIES",
    "DecisionAnswer",
    "DecisionCheck",
    "ExpectationAnswer",
    "ExpectationAnswerItem",
    "ExpectationCheckAnswer",
    "ExpectationDraft",
    "ExpectationFulfillment",
    "ExpectationOutcome",
    "ExperienceResult",
    "GroupExperience",
    "OpenExpectation",
    "QUIET_ACTIONS",
    "RouteAnswer",
    "RouteCheck",
    "RouteChoice",
    "RoutedDecision",
    "SYSTEM_WORDS",
    "TICKET_OPENINGS",
]
