"""Typed contracts for the private thought loop.

Every stage of the loop validates its model output into one of the models in
this file. The models are pure data holders: they never read the MemoryStore
and never call a model. The host derives the request, the stages produce the
reports, and the parent report tells the host what to commit.

See :mod:`workflows.inner_thought.host` for the subsystem overview. The
InquiryContract models describe graph staging and the host's connected
inquiry path. Named linear episode views retain explicit legacy provenance
until those episodes finish. They never invent absent graph judgments.
"""
from __future__ import annotations

from datetime import datetime
from typing import Literal, Self, TypedDict

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from pm.context_render.recent_experience import RecentExperience
from pm.memory.dependencies import SourceDependency
from pm.records.base import RecordScope
from pm.records.mental_state import FullMentalState
from pm.records.qualia_records import QualeChannelState
from workflows.cognitive_control.schemas import FocusProposal, FocusState
from workflows.entity_context.schemas import EntityExtractionDraft
from workflows.inner_thought.request_views import (
    ExpectationView, GoalView, MainFrameView, OperationSuggestion, PrivateInspection, RecentThoughtView,
)
from workflows.main_cognition.schemas import GoalChange
from workflows.public_speech.public_context import EvidenceItem
from workflows.reflection.schemas import ReflectionDecision, ReflectionContext

#: Reality labels a private thought may carry. They mirror the main loop's
#: labels so one vocabulary spans both loops.
REALITY_LABELS = ("observed", "remembered", "internal", "inferred", "imagined")


def _absent(value: object) -> bool:
    """Return True for a serialized optional field that must stay absent when unset.

    Stored and replayed records fingerprint their metadata. A field that
    serializes as null would change every old recording, so new optional
    fields leave the JSON untouched while they are unset (rule A7 in the B06
    plan). Graph execution uses the same helper for its optional prompt fields.
    """
    return value is None


class ThoughtCandidate(BaseModel):
    """One private attention candidate the trigger policy selected.

    The host derives these deterministically from committed state. The model
    can only narrow the selection, never widen it: a thought may cite a
    candidate by id, and the host rejects ids outside this list.
    """

    knoxel_id: int
    kind: str = "record"
    text: str = ""
    revision: int = 1
    tick_id: int = 0
    urgency: float = 0.0
    reason: str = ""


class TriggerCandidate(BaseModel):
    """One deterministic trigger with its suggested operations."""

    name: str
    cause: str
    urgency: float = 0.0
    operations: list[str] = Field(default_factory=list[str])
    reason: str = ""


class TriggerChoice(BaseModel):
    """The model's chosen trigger and operation for this private cycle."""

    trigger: str = ""
    operation: str = "none"
    temporal_focus: str = "present"
    candidate_ids: list[int] = Field(default_factory=list[int])
    urgency: float = 0.0
    reason: str = ""
    retrieval_query: str = ""


class ThoughtAlternative(BaseModel):
    """One alternative a thought weighed, with its explicit disposition."""

    text: str
    disposition: str = "parked"
    reason: str = ""


class ThoughtResult(BaseModel):
    """The performed thought operation and its separation of fact and reading."""

    thought: str = ""
    evidence_ids: list[int] = Field(default_factory=list[int])
    evidence_summary: str = ""
    interpretation: str = ""
    uncertainty: float = 0.5
    reality: str = "internal"
    alternatives: list[ThoughtAlternative] = Field(default_factory=list[ThoughtAlternative])
    continuation: str = "summarize"
    continuation_reason: str = ""
    next_operation: str = ""
    topic_hints: list[str] = Field(default_factory=list[str])


class ExpectationUpdate(BaseModel):
    """One expectation lifecycle step proposed by the integrate stage.

    ``action`` is ``open`` (record a new anticipation), ``resolve`` (compare a
    pending expectation with an observed outcome), or ``none``. An unobserved
    outcome never resolves to rejection; the model must cite observation ids.
    """

    action: str = "none"
    expectation_id: int | None = None
    anticipation: str = ""
    expected_outcome: str = ""
    expected_valence: float = 0.0
    uncertainty: float = 0.5
    goal_ids: list[int] = Field(default_factory=list[int])
    status: str = "pending"
    observation_ids: list[int] = Field(default_factory=list[int])
    reason: str = ""


class DisclosureChoice(BaseModel):
    """What the companion chooses to share from this private work.

    The disclosure intention is recorded before any dialogue generation.
    ``mode`` is ``candid`` or ``withhold``. A deliberate misrepresentation is
    the main loop's presentation choice under A09R and stays out of this
    contract: the private loop only selects what may enter public context.
    """

    mode: str = "withhold"
    shareable_summary: str = ""
    reason: str = ""


class FocusAdviceRequest(BaseModel):
    """Ask the integrate stage for optional focus advice at the end of deliberate work.

    Only an inquiry that main cognition selected as a mental action carries
    this request. A spontaneous inquiry never does, so its integration prompt
    stays unchanged.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)
    instruction: str = Field(min_length=1, description="The accepted mental work that this thought concludes, in its own words.")
    citable_ids: tuple[int, ...] = Field(description="Every record ID the advice may promote or reduce: the IDs this integration can cite.")


class ReactionEvidence(BaseModel):
    """Observations eligible for one particular action or speaker."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    expectation_id: int
    observation_ids: tuple[int, ...]


class GraphOutcomeRules(BaseModel):
    """Facts that the store owner of a graph outcome checks, supplied beside the integration request.

    The host builds this from its view for the integration at the end of one
    inquiry graph step (:func:`workflows.inner_thought.graph_outcomes.graph_outcome_rules`).
    The integrate stage checks a proposal against it inside its correction
    loop, so a model mistake that ``capture_graph_outcome`` or
    ``stage_graph_outcome`` would refuse is asked again instead of reaching the
    store owner. The prompt lists only the IDs of displayed records. A linear-pipeline
    integration carries no rules; its store owner is a different function.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)
    observed_source_ids: tuple[int, ...] = Field(
        description="Citable IDs in the operation's reality and frame whose evidence role is observed "
                    "(pm.memory.evidence.OBSERVED_EVIDENCE_ROLES). Only these can resolve an expectation.")
    intention_ids: tuple[int, ...] = Field(
        description="IDs of the supplied active goals. An expectation may attach only these goals.")
    reactions: tuple[ReactionEvidence, ...] = Field(default=(),
        description="Per-forecast restrictions for reactions to specific actions or by specific people.")


class IntegrationResult(BaseModel):
    """The consequences the integrate stage proposes for accepted state."""

    goal_changes: list[GoalChange] = Field(default_factory=list[GoalChange])
    focus: FocusProposal | None = Field(default=None, description="Temporary focus advice for main attention. Only requested at the end of deliberate mental work; null otherwise.")
    perspective_revision: EntityExtractionDraft | None = Field(default=None, exclude_if=_absent,
        description="Proposed entries for the subject's entity model. Only requested at the outcome of a "
                    "perspective inquiry; null otherwise.")
    expectation: ExpectationUpdate = Field(default_factory=ExpectationUpdate)
    noticing: str = ""
    disclosure: DisclosureChoice = Field(default_factory=DisclosureChoice)
    summary: str = ""
    progress: str = "none"
    progress_reason: str = ""


class ThoughtReport(BaseModel):
    """Send only the compact thought to integration. Retain the draft until commit."""

    thought: ThoughtResult
    original_text: str


class InnerReport(BaseModel):
    """The parent report the private loop's host commits."""

    run_id: str = ""
    operation: str = "none"
    trigger: str = ""
    trigger_reason: str = ""
    temporal_focus: str = "present"
    candidate_ids: list[int] = Field(default_factory=list[int])
    original_text: str | None = None
    thought: str = ""
    evidence_ids: list[int] = Field(default_factory=list[int])
    evidence_summary: str = ""
    interpretation: str = ""
    uncertainty: float = 0.5
    reality: str = "internal"
    alternatives: list[ThoughtAlternative] = Field(default_factory=list[ThoughtAlternative])
    continuation: str = "summarize"
    continuation_reason: str = ""
    goal_changes: list[GoalChange] = Field(default_factory=list[GoalChange])
    expectation: ExpectationUpdate = Field(default_factory=ExpectationUpdate)
    noticing: str = ""
    disclosure: DisclosureChoice = Field(default_factory=DisclosureChoice)
    channels: dict[str, QualeChannelState] = Field(default_factory=dict[str, QualeChannelState])
    summary: str = ""
    next_operation: str = ""
    topic_hints: list[str] = Field(default_factory=list[str])
    progress: str = "none"
    progress_reason: str = ""
    retrieved_memories: list[EvidenceItem] = Field(default_factory=list[EvidenceItem])
    reflection: ReflectionDecision = Field(default_factory=ReflectionDecision)


class InquiryContract(BaseModel):
    """Validate the persisted inquiry boundary without changing legacy requests."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class ThoughtJudgments(InquiryContract):
    """Separate exploration value, evidence support, and proposed action value."""

    interestingness: float = Field(ge=0, le=1, description="Value of exploring this possibility, independent of truth.")
    character_relevance: float = Field(ge=0, le=1, description="Importance to this character's present concerns.")
    plausibility: float = Field(ge=0, le=1, description="Revisable support from supplied evidence, never an evidence count.")
    consequence: float = Field(ge=0, le=1, description="Potential effect on understanding or choices if true.")
    desirability: float = Field(ge=0, le=1, description="How welcome the possible outcome is to this character.")
    action_suitability: float = Field(ge=0, le=1, description="Suitability of proposed action under current constraints, without action authority.")
    reason: str = Field(min_length=1, description="Evidence and character reasons for these separate judgments.")


class ThoughtNomination(InquiryContract):
    """A proposed thought, separate from selection and executed elaboration."""

    text: str = Field(min_length=1, description="The incomplete idea or association proposed for private attention.")
    question: str = Field(min_length=1, description="The unresolved question that an inquiry can examine.")
    evidence_ids: tuple[int, ...] = Field(description="Exact supplied source identities; self-generated content remains internal evidence.")
    reality: Literal["remembered", "internal", "inferred", "imagined"]
    judgments: ThoughtJudgments
    suggested_operation: str = Field(min_length=1, description="Delivered operation name suggested to the separate attention owner.")


class InquiryGrant(InquiryContract):
    """Captured observer, reality, source meaning, and Critical epoch."""

    observer_entity_id: int = Field(gt=0, description="Existing companion identity holding this private inquiry.")
    scope: RecordScope
    sources: tuple[SourceDependency, ...] = Field(description="Fingerprints captured before generation, including original source roots.")
    critical_epoch: int = Field(ge=0, description="Accepted Critical epoch at capture; ordinary input generation is separate.")

    @model_validator(mode="after")
    def unique_sources(self) -> Self:
        """Reject contradictory grants rather than silently overwrite dependencies."""
        ids = [source.record_id for source in self.sources]
        if len(ids) != len(set(ids)):
            raise ValueError("An inquiry grant requires unique source identities.")
        return self


class NominationReceipt(InquiryContract):
    """A retained proposal with its original read grant and source roots."""

    nomination: ThoughtNomination
    grant: InquiryGrant
    root_source_ids: tuple[int, ...] = Field(description="Deduplicated original roots; repeated thought never adds corroboration.")


class NominationBatch(InquiryContract):
    """One bounded semantic proposal, including an explained empty result."""

    nominations: tuple[ThoughtNomination, ...] = Field(max_length=3)
    reason: str = Field(min_length=1)


class NominationReport(InquiryContract):
    """Original proposals in exactly the same order as the compact batch."""

    batch: NominationBatch
    original_texts: tuple[str, ...]


class NominationBatchReceipt(InquiryContract):
    """The retained nomination-stage outcome, even when it generated no ideas."""

    batch_id: str = Field(min_length=1)
    grant: InquiryGrant
    nomination_ids: tuple[int, ...] = Field(max_length=3)
    reason: str = Field(min_length=1)


class AttentionCandidate(InquiryContract):
    """An actual retained nomination offered to shared private attention."""

    nomination_id: int = Field(gt=0)
    nomination: ThoughtNomination
    root_source_ids: tuple[int, ...]


class ParkedInquiryOffer(InquiryContract):
    """Retained paused work re-offered to the same shared private attention.

    Parking time permits reconsideration; it never establishes new evidence or
    demands automatic resumption. An offer therefore names the concrete basis
    that makes reconsideration meaningful now.
    """

    receipt_id: int = Field(gt=0, description="Exact current receipt identity of the paused inquiry.")
    episode_id: str = Field(min_length=1)
    question: str = Field(min_length=1, description="The retained question read from the inquiry's own origin.")
    stop_reason: str = Field(description="Why the inquiry was parked, such as an information gap or a stall bound.")
    resume_after_utc: datetime | None = Field(description="Recorded parked deadline in naive UTC; null records none.")
    deadline_elapsed: bool = Field(description="Whether that recorded parked deadline has passed.")
    available_evidence_ids: tuple[int, ...] = Field(description="Newly supplied original outside evidence in the captured grant.")

    @field_validator("resume_after_utc")
    @classmethod
    def naive_utc(cls, value: datetime | None) -> datetime | None:
        """Keep the internal record convention for a retained deadline."""
        if value is not None and value.tzinfo is not None:
            raise ValueError("Internal inquiry timestamps require naive UTC.")
        return value

    @model_validator(mode="after")
    def reconsideration_basis(self) -> Self:
        """Refuse an offer that elapsed time or fresh evidence does not justify."""
        if not self.deadline_elapsed and not self.available_evidence_ids:
            raise ValueError("A parked inquiry offer needs its elapsed deadline or newly supplied outside evidence.")
        return self


class DisplacedInquiryOffer(InquiryContract):
    """A question whose inquiry lost its authority to accepted Critical reconsideration.

    The earlier episode is closed and never resumes. Admitting this offer opens
    a new episode under the current grant. The earlier graph stays readable as
    private history; none of its grant, nodes, or budgets carry over. The
    question stays offered until shared attention admits it, because no
    decision can dismiss displaced work yet.
    """

    receipt_id: int = Field(gt=0, description="Terminal displaced receipt of the earlier episode.")
    episode_id: str = Field(min_length=1, description="Identity of the closed earlier episode.")
    question: str = Field(min_length=1, description="The retained question read from the earlier inquiry's own origin.")
    displaced_reason: str = Field(min_length=1, description="Why the earlier episode gave up its authority.")
    earlier_operation_count: int = Field(ge=0, description="Executed operations the closed episode retains as private history.")


class PrivateAttentionContext(InquiryContract):
    """The separate selection owner's current nominations and competing work."""

    candidates: tuple[AttentionCandidate, ...] = Field(max_length=3)
    parked: tuple[ParkedInquiryOffer, ...] = Field(default=(), max_length=1,
        description="Retained paused work competing for the same private slot; the slot admits at most one episode.")
    displaced: tuple[DisplacedInquiryOffer, ...] = Field(default=(), max_length=1,
        description="A question displaced by Critical reconsideration, competing for the same private slot as a new episode.")
    pending_input_ids: tuple[int, ...]
    accepted_focus: FocusState | None
    active_intention_ids: tuple[int, ...]
    attention_summary: str
    blocked_reason: str = ""


class ThoughtAttentionDecision(InquiryContract):
    """The attention owner's disposition, without a conscious thought event.

    One selection admits exactly one identity: a new committed nomination,
    one offered parked inquiry re-entering the same private slot, or one
    offered displaced question entering it as a new episode. A parked or
    displaced admission also names the delivered operation to execute next:
    parking ended the previous admitted operation, and a displaced question
    starts a new graph that inherits none.
    """

    nomination_id: int | None = Field(default=None, description="Exact supplied nomination ID, or null when nothing is admitted or retained work is admitted.")
    parked_receipt_id: int | None = Field(default=None, description="Exact offered parked-inquiry receipt re-entering the private slot.")
    displaced_receipt_id: int | None = Field(default=None, description="Exact offered displaced-inquiry receipt whose question enters the private slot as a new episode.")
    admitted_operation: str = Field(default="", description="Delivered operation admitted for the parked inquiry or the displaced question.")
    disposition: Literal["select", "defer", "dismiss"]
    reason: str = Field(min_length=1)

    @model_validator(mode="after")
    def selected_identity(self) -> Self:
        """Require exactly one admitted identity before allocating the private slot."""
        if self.disposition != "select":
            # A deferral or dismissal may still name the nomination it refused,
            # because that naming is what keeps the rejected question from being
            # offered again. Parked and displaced work have no such refusal
            # record, so neither can be dismissed by naming it.
            if self.parked_receipt_id is not None:
                raise ValueError("Only a selection can re-admit a parked inquiry.")
            if self.displaced_receipt_id is not None:
                raise ValueError("Only a selection can admit a displaced question; it cannot be dismissed.")
            if self.admitted_operation:
                raise ValueError("Only admitted parked or displaced work can name an operation.")
            return self
        admitted_identities = [identity for identity in
                               (self.nomination_id, self.parked_receipt_id, self.displaced_receipt_id)
                               if identity is not None]
        if len(admitted_identities) != 1:
            raise ValueError("Selecting work admits exactly one nomination, one parked inquiry, or one displaced question.")
        if self.nomination_id is not None:
            if self.admitted_operation:
                raise ValueError("A new nomination carries its own suggested operation.")
            return self
        if not self.admitted_operation.strip():
            raise ValueError("Admitting parked or displaced work names the delivered operation to execute next.")
        return self


class RetainedQuestionRating(InquiryContract):
    """How strongly the current private context cues one retained question.

    Two separate signals feed the rating. Source overlap says the context holds
    an original record the question came from. Similarity says something in the
    context means nearly the same, whichever record it is.
    """

    receipt_id: int = Field(gt=0, description="Receipt of the retained question that was rated.")
    shared_source_ids: tuple[int, ...] = Field(
        description="Original sources of the question that the current context also holds.")
    source_overlap: float = Field(ge=0, le=1,
        description="Share of the question's original sources that the current context holds; 0 for a question without sources.")
    similarity: float = Field(ge=0, le=1,
        description="Highest embedding cosine similarity between the question and one current cue, clamped to [0, 1].")
    most_similar_cue_id: int | None = Field(
        description="Record of the most similar cue. Null when that cue has no record, or when no cue had text.")
    relevance: float = Field(ge=0, le=1, description="Weighted sum of source overlap and similarity, before noise.")
    noise: float = Field(description="Seeded jitter added to relevance; smaller when attention is more focused.")
    rating: float = Field(ge=0, le=1, description="Relevance plus noise, clamped to [0, 1]. The selection uses this value.")


class RetainedOfferSelection(InquiryContract):
    """Why one retained question, and not another, was offered to shared attention.

    The selection only decides which question the attention stage sees. It
    grants nothing: the attention decision still admits, defers, or dismisses.
    """

    offered_receipt_id: int = Field(gt=0, description="Receipt of the question that was offered.")
    mode: Literal["only_candidate", "highest_rating", "weighted_random"] = Field(
        description="'only_candidate' measured nothing because one question waited. 'highest_rating' took the top "
                    "rating under focused attention. 'weighted_random' sampled by rating under wider attention.")
    seed: str = Field(description="Seed of the random generator; empty for 'only_candidate'.")
    salience_bias: float = Field(ge=0, le=1,
        description="How strictly attention follows the top rating, from the accepted mental state: 0 is random, 1 is top-locked.")
    ratings: tuple[RetainedQuestionRating, ...] = Field(
        description="One rating per waiting question; empty for 'only_candidate'.")


class ThoughtAttentionReceipt(InquiryContract):
    """Retain the exact offered batch beside the separate attention decision."""

    nomination_ids: tuple[int, ...]
    decision: ThoughtAttentionDecision
    grant: InquiryGrant
    displaced_selection: RetainedOfferSelection | None = Field(default=None,
        description="Why the offered displaced question was the one offered; null when no displaced question waited.")


class ThoughtRelation(InquiryContract):
    """One causal relation to an already accepted node in this episode."""

    target_record_id: int = Field(gt=0)
    kind: Literal["extends", "supports", "challenges", "reformulates", "merges", "dismisses", "notices"]
    reason: str = Field(min_length=1, description="Why this executed step relates to the earlier node.")


class InquiryAlternative(InquiryContract):
    """A branch with its own support, assumptions, and epistemic status."""

    text: str = Field(min_length=1)
    evidence_ids: tuple[int, ...]
    assumptions: tuple[str, ...]
    reality: Literal["remembered", "internal", "inferred", "imagined"]
    judgments: ThoughtJudgments
    disposition: Literal["open", "dismissed", "unresolved"]
    reason: str = Field(min_length=1)


class InquiryProgress(InquiryContract):
    """Explicit evidence acquisition or discrimination, never text inequality."""

    kind: Literal["new_evidence", "discrimination", "none"]
    inspected_source_ids: tuple[int, ...] = Field(description="Original newly inspected sources for an evidence acquisition claim.")
    compared_node_ids: tuple[int, ...] = Field(description="Accepted graph nodes compared by a discriminatory operation.")
    meaningful_difference: bool = Field(description="Whether comparison found a changed assumption, prediction, consequence, or acquisition choice.")
    reason: str = Field(min_length=1, description="The concrete distinction, or why this step repeats earlier work.")


class InquiryStep(InquiryContract):
    """One generated operation awaiting guarded staging by the private host."""

    operation: str = Field(min_length=1)
    thought: str = Field(min_length=1)
    evidence_ids: tuple[int, ...]
    assumptions: tuple[str, ...]
    reality: Literal["remembered", "internal", "inferred", "imagined"]
    judgments: ThoughtJudgments
    relations: tuple[ThoughtRelation, ...]
    alternatives: tuple[InquiryAlternative, ...] = Field(max_length=3)
    progress: InquiryProgress
    outcome: Literal["continue", "finding", "information_gap", "wait", "pause", "completed", "abandoned"]
    reason: str = Field(min_length=1, description="Why inquiry continues or stops, including sufficiency and remaining uncertainty.")
    information_gap: str = Field(description="Specific missing evidence; an empty string means no stated information gap.")
    next_operation: str = Field(description="Delivered next operation for continuation; empty at a terminal boundary.")

    @model_validator(mode="after")
    def continuation_contract(self) -> Self:
        """Keep unfinished questions explicit and reject contradictory outcomes."""
        if self.outcome == "continue" and not self.next_operation.strip():
            raise ValueError("For outcome='continue', set next_operation to an exact catalogue name.")
        if self.outcome != "continue" and self.next_operation.strip():
            raise ValueError(f'For outcome={self.outcome!r}, set next_operation to the empty string "".')
        if self.outcome == "information_gap" and not self.information_gap.strip():
            raise ValueError("An information-gap outcome requires its missing evidence.")
        return self


class InquiryReport(InquiryContract):
    """Keep the original wordings out of the accepted graph and its descendants."""

    step: InquiryStep
    original_text: str
    original_alternatives: tuple[str, ...]


class InquiryState(InquiryContract):
    """Durable graph state after selection or an accepted operation."""

    episode_id: str = Field(min_length=1)
    origin_record_id: int = Field(gt=0, description="Selected nomination, accepted deliberate action, or displaced receipt of the earlier episode this question came from.")
    grant: InquiryGrant
    node_ids: tuple[int, ...] = Field(description="Executed operation and branch IDs in causal creation order.")
    frontier_ids: tuple[int, ...] = Field(description="Retained unresolved branches and the latest executed node.")
    pending_generation_ids: tuple[int, ...] = Field(description="Generated nodes that still need discrimination before a finding.")
    root_source_ids: tuple[int, ...]
    inspected_root_ids: tuple[int, ...] = Field(description="Original sources already inspected during this inquiry.")
    sequence: int = Field(ge=0, description="Count of accepted executed operations; selection starts at zero.")
    status: Literal["active", "paused", "completed", "abandoned", "displaced"] = Field(
        description="'active' holds the private slot. 'paused' is parked and can resume the same graph. "
                    "'displaced' is closed by Critical reconsideration; its question can open a new episode.")
    stop_reason: str
    started_at_utc: datetime
    active_elapsed_seconds: float = Field(ge=0, allow_inf_nan=False, description="Accumulated monotonic computation duration at accepted boundaries; offline time is excluded.")
    stalled_steps: int = Field(ge=0, description="Consecutive steps without acquired evidence or meaningful discrimination.")
    next_operation: str
    resume_after_utc: datetime | None
    resume_source_ids: tuple[int, ...]
    reflection_source_id: int | None = Field(default=None, gt=0)

    @field_validator("started_at_utc", "resume_after_utc")
    @classmethod
    def naive_utc(cls, value: datetime | None) -> datetime | None:
        """Keep the internal record convention; external adapters normalize offsets."""
        if value is not None and value.tzinfo is not None:
            raise ValueError("Internal inquiry timestamps require naive UTC.")
        return value


class DeliberateAdmission(InquiryContract):
    """Main cognition's accepted mental action entering the shared private slot.

    The action was already chosen by the slower deliberate path, so this
    admission carries no nomination judgments. Inventing them would fabricate
    evidence that the private proposal stage never produced.
    """

    action_record_id: int = Field(gt=0, description="Accepted selected-action record that owns this inquiry.")
    instruction: str = Field(min_length=1, description="The accepted mental work to perform, in its own words.")
    evidence_ids: tuple[int, ...] = Field(description="Original sources the deliberate path named with this instruction.")
    operation: str = Field(min_length=1, description="Delivered operation admitted for the first executed step.")
    reason: str = Field(min_length=1, description="Why the deliberate path assigned this work to the private slot.")
    subject_entity_id: int | None = Field(default=None, gt=0, exclude_if=_absent,
        description="Identity anchor of the other entity this inquiry models. Null for deliberate work "
                    "that is not a perspective inquiry, and for every admission stored before B06.")


class InquiryOrigin(InquiryContract):
    """The question a private inquiry works on, from any of its admission routes."""

    record_id: int = Field(gt=0, description="Nomination record, accepted deliberate action record, or displaced receipt of the earlier episode.")
    kind: Literal["nomination", "deliberate_action", "displaced_inquiry"]
    text: str = Field(min_length=1, description="Proposed idea or accepted instruction as its owner stated it.")
    question: str = Field(min_length=1, description="The unresolved question this inquiry examines.")
    evidence_ids: tuple[int, ...] = Field(description="Original sources named by the origin itself.")
    judgments: ThoughtJudgments | None = Field(description="Private proposal judgments; a deliberate action and a displaced question carry none.")
    suggested_operation: str = Field(description="Operation its owner suggested; empty for a deliberate action and a displaced question.")


def _critical_cause(value: object) -> bool:
    """Return True for the displacement cause that receipts before B07 left implicit."""
    return value == "critical_epoch"


def _no_sources(value: object) -> bool:
    """Return True for an empty source list, which receipts before B07 never serialized."""
    return value == ()


class InquiryDisplacement(InquiryContract):
    """Why an inquiry closed without an executed thought: its authority was superseded.

    Two causes close an episode this way. Accepted Critical reconsideration
    replaces the epoch it was admitted under (``critical_epoch``). Or a record
    its grant depends on changed after admission (``governing_source_changed``),
    typically a goal or an expectation that main cognition replaced; every
    later step would then be refused at commit, so the episode closes before
    another model call. Either way the question returns through shared
    attention as a new episode under a fresh grant.
    """

    cause: Literal["critical_epoch", "governing_source_changed"] = Field(default="critical_epoch",
        exclude_if=_critical_cause,
        description="What superseded the inquiry's authority. Receipts written before B07 carry no cause; "
                    "they were all Critical displacements, so the default is that cause, not a guess.")
    superseding_critical_epoch: int = Field(ge=0, description="For a Critical displacement, the accepted Critical "
        "epoch that replaced the inquiry's epoch. For a changed source, the inquiry's own epoch, unchanged.")
    changed_source_ids: tuple[int, ...] = Field(default=(), exclude_if=_no_sources,
        description="Sources of the inquiry's retained grant that acquired an accepted successor or changed "
                    "meaning. Empty for a Critical displacement.")


class InquiryPreemption(InquiryContract):
    """Why an active inquiry was parked without an executed thought: deliberate work took the slot."""

    action_record_id: int = Field(gt=0, description="Accepted deliberate action whose inquiry took the private slot from this episode.")


class InquiryResumeDecision(InquiryContract):
    """Explicit attention admission for retained paused work, without progress."""

    operation: str = Field(min_length=1, description="Delivered operation admitted for the next executed step.")
    reason: str = Field(min_length=1, description="Why this retained question receives the private slot again.")
    trigger_source_ids: tuple[int, ...] = Field(description="Newly supplied original outside evidence that permits admission before the parked deadline; empty after that deadline.")


class InquiryReceipt(InquiryContract):
    """An append-only state transition with its exact current-parent identity."""

    parent_receipt_id: int | None
    state: InquiryState
    attention: ThoughtAttentionDecision | None
    step: InquiryStep | None
    operation_record_id: int | None
    alternative_record_ids: tuple[int, ...]
    resume: InquiryResumeDecision | None = Field(default=None, description="Explicit parked admission; it creates no executed node or progress.")
    deliberate: DeliberateAdmission | None = Field(default=None, description="Accepted deliberate action that opened this episode; null for a nomination origin.")
    displacement: InquiryDisplacement | None = Field(default=None, description="What closed this episode: Critical reconsideration or a changed source of its grant; it creates no executed node or progress.")
    preemption: InquiryPreemption | None = Field(default=None, description="Deliberate action that parked this episode; it creates no executed node or progress, and the episode can resume through shared attention.")


class LegacyEpisodeState(InquiryContract):
    """Read the retained linear episode without inventing graph judgments.

    ``elapsed_seconds`` is historical world-clock duration. It is not active
    computation time and cannot initialize the new monotonic duration.
    """

    episode_id: str = Field(min_length=1)
    sequence: int = Field(ge=0)
    started_at: datetime
    elapsed_seconds: float = Field(ge=0, allow_inf_nan=False)
    closed: bool
    closed_reason: str | None
    operations: tuple[str, ...]
    evidence_ids: tuple[int, ...]
    alternatives: tuple[str, ...]
    thoughts: tuple[str, ...]
    progress: tuple[str, ...]
    stalled: int = Field(ge=0)
    continuation: str
    next_operation: str
    parked_until: datetime | None
    parked_sources: tuple[int, ...]
    parent_thought_id: int | None


class LegacyEpisodeContext(InquiryContract):
    """A retained linear episode and the host's current admission readout.

    An absent state means no retained linear episode. Its elapsed duration
    remains world-clock history; this view never converts it into graph work.
    """

    provenance: Literal["none", "legacy_linear"] = "none"
    state: LegacyEpisodeState | None = None
    suppressed_source_ids: tuple[int, ...] = ()
    awaiting_acknowledgment: bool = False
    steps_remaining: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def explicit_provenance(self) -> Self:
        """Prevent a retained episode from appearing as newly measured graph state."""
        if (self.state is None) != (self.provenance == "none"):
            raise ValueError("A retained linear episode requires explicit legacy provenance.")
        return self


class LegacyThoughtMetadata(BaseModel):
    """Read existing thought metadata once at its heterogeneous storage boundary."""

    model_config = ConfigDict(extra="ignore")
    episode: LegacyEpisodeState | None = None
    operation: str = ""
    trigger: str = ""
    continuation: str = ""
    evidence_ids: tuple[int, ...] = ()
    control_generation: int | None = None


class PrivateRoleResult(TypedDict):
    status: Literal["done"]
    summary: str


class InnerRequest(BaseModel):
    """The frozen input of one private cycle.

    The host derives every field from committed state and records the
    revisions it read. The loop's own attention is the candidate list: the
    model sees only these records as citable evidence.
    """

    run_id: str = ""
    companion_name: str = ""
    character: str = Field(default="", description="The configured companion's character context for private interpretation and attention.")
    context_limits: tuple[str, ...] = Field(default=(), description="Explicit limits on ancillary context supplied to this private operation.")
    user_name: str = ""
    state_summary: str = ""
    #: The last visible main appraisal or imported state, absent before either exists.
    mental_state: FullMentalState | None = None
    #: World seconds since that appraisal or seed, independent of private sampling.
    mental_state_age_seconds: float = 0.0
    seconds_since_user_input: float | None = None
    tick_id: int = 0
    #: The newest main turn: tick, summary, surprise, and ``frame_id``. Since
    #: A19F step 10, ``frame_id`` is the subjective experience of that turn.
    #: A19G gives the inner loop typed fields for this.
    main_frame: MainFrameView = Field(default_factory=MainFrameView)
    main_frame_age_ticks: int = 0
    active_goal_records: list[GoalView] = Field(default_factory=list[GoalView])
    pending_expectations: list[ExpectationView] = Field(default_factory=list[ExpectationView])
    recent_experience: RecentExperience | None = Field(default=None,
        description="Passive dialogue and body context for this operation. It grants no new triggers or citations.")
    recent_thoughts: list[RecentThoughtView] = Field(default_factory=list[RecentThoughtView])
    candidates: list[ThoughtCandidate] = Field(default_factory=list[ThoughtCandidate])
    trigger_candidates: list[TriggerCandidate] = Field(default_factory=list[TriggerCandidate])
    channels: dict[str, QualeChannelState] = Field(default_factory=dict[str, QualeChannelState])
    operations: list[OperationSuggestion] = Field(default_factory=list[OperationSuggestion])
    #: Selected implementation evidence for a capability or episode inspection.
    #: The host builds it from the real source grant and the real records, so
    #: the model reads a bounded view instead of scanning the repository.
    inspection: PrivateInspection | None = None
    episode: LegacyEpisodeContext = Field(default_factory=LegacyEpisodeContext)
    reflection: ReflectionContext = Field(default_factory=ReflectionContext)


__all__ = [
    "REALITY_LABELS",
    "DisclosureChoice",
    "ExpectationUpdate",
    "GraphOutcomeRules",
    "InnerReport",
    "InnerRequest",
    "IntegrationResult",
    "ThoughtAlternative",
    "ThoughtCandidate",
    "ThoughtResult",
    "TriggerCandidate",
    "TriggerChoice",
    "AttentionCandidate", "DeliberateAdmission", "DisplacedInquiryOffer", "FocusAdviceRequest", "InquiryAlternative",
    "InquiryDisplacement", "InquiryGrant", "InquiryOrigin", "InquiryPreemption",
    "InquiryProgress", "InquiryReceipt", "InquiryResumeDecision", "InquiryState", "InquiryStep",
    "NominationReceipt", "ParkedInquiryOffer", "PrivateAttentionContext", "RetainedOfferSelection",
    "RetainedQuestionRating", "ThoughtAttentionDecision",
    "ThoughtJudgments", "ThoughtNomination", "ThoughtRelation", "ThoughtAttentionReceipt",
    "LegacyEpisodeState",
]
