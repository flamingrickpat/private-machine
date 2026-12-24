"""One evidence and identity contract for both public dialogue paths.

The host freezes accepted state before generation. Private state guides speech
but does not grant disclosure or establish an external event.
"""
from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from operator import not_
from typing import TYPE_CHECKING, Literal, TypedDict

from pydantic import AliasPath, BaseModel, ConfigDict, Field, field_validator

from pm import vclock
from pm.context_render import ContextKind
from pm.context_render.budget import TokenEstimator
from pm.context_render.turns import Content
from pm.context_render.window import ShardContextRequest, ShardContextWindow, private_thought_text
from pm.memory.conversation import conversation_context
from pm.memory.dependencies import SourceDependency, source_fingerprint
from pm.memory.evidence import EvidenceItem as EvidenceItem
from pm.memory.evidence import EvidenceScoreComponents as EvidenceScoreComponents
from pm.memory.observations import (
    CameraContinuity, merge_observations, recall_observations, reserved_screenshots, task_observation,
)
from pm.memory.snapshot import Snapshot
from pm.memory.temporal_context import TemporalHistoryInput
from pm.records.base import RecordBase, RecordScope
from pm.records.conversation import ActionLimit
from pm.records.cognitive_records import ExpectationRecord, OntologyBindingRecord, OntologyTermRecord
from pm.records.cycle_records import ActionPlan
from pm.records.enums import FeatureType, InterlocusType, SourceKind
from pm.records.memory_records import Feature
from pm.records.qualia_records import QualeRecord
from workflows.entity_context.projection import (
    EntityContextChanged,
    validate_entity_context,
)
from workflows.entity_context.schemas import EntityContextView
from workflows.main_cognition.cycle_commits import active_goal_texts
from workflows.minecraft_body.capabilities import (
    CapabilityEvidenceLimit,
    CapabilitySnapshot,
)
from workflows.public_speech.context_trace import ContextPlanningTrace
from workflows.public_speech.visual_guidance import PictureSource
from workflows.public_speech.dependencies import (
    ConversationFrontier,
    InteractionContextChanged,
    WorkDependencies,
    capture_dependencies,
    validate_dependencies,
)
from workflows.public_speech.minecraft_history import (
    MinecraftHistorySelection,
    select_minecraft_history,
)
from workflows.public_speech.ontology_context import (
    PublicOntologyBinding,
    PublicOntologyEntry,
    PublicOntologyTerm,
)
from workflows.public_speech.situational_guidance import (
    SituationalGuidance,
    build_situational_guidance,
    render_situational_guidance,
)
from workflows.public_speech.task_receipts import (
    TaskReceipt,
    read_optional_task_receipt,
    render_task_receipt,
)

if TYPE_CHECKING:
    # main_cognition.schemas imports Presentation from this module.
    from pm.memory.store import MemoryStore
    from pm.records.mental_state import FullMentalState
    from workflows.main_cognition.schemas import ActionRequest
    from workflows.public_speech.context_planning import PlannedContext


ActionOrigin = Literal["main", "interaction", "input_triage", "task_reply"]


class DialogueTurn(BaseModel):
    """One spoken line of public dialogue history."""

    model_config = ConfigDict(extra="forbid")

    speaker: str = Field(min_length=1)
    text: str = Field(min_length=1)
    # Optional source identity and time. Story uses them to avoid repeating a
    # verbatim line as a memory and to mark day changes in the transcript.
    knoxel_id: int | None = None
    timestamp: str | None = None
    # "speech" is public dialogue; "thought" is the companion's own earlier
    # private thought. Only the Story transcript renders thoughts.
    kind: Literal["speech", "thought"] = "speech"
    recalled_excerpt: bool = Field(default=False, exclude_if=not_,
        description="A verbatim passage of earlier public speech also shown in a fitted memory. Review only.")


class StoredChoice(BaseModel):
    """Read the original grants without requiring older dispatches to parse as fresh requests."""

    plan: ActionPlan | None = Field(default=None, validation_alias=AliasPath("dispatch_payload", "plan"))
    workflow_deferred: bool = Field(default=False, validation_alias=AliasPath("dispatch_payload", "workflow_deferred"))
    deferred_action: str = Field(default="", validation_alias=AliasPath("dispatch_payload", "deferred_action"))
    dependencies: WorkDependencies | None = Field(
        default=None, validation_alias=AliasPath("dispatch_payload", "interaction_dependencies"))
    partner_id: int | None = Field(default=None, validation_alias=AliasPath("dispatch_payload", "partner_entity_id"))
    partner_name: str = Field(default="", validation_alias=AliasPath("dispatch_payload", "partner_name"))


class Presentation(BaseModel):
    """A prior public choice. Deception retains its purpose and known evidence."""

    model_config = ConfigDict(extra="forbid")
    mode: Literal["candid", "withhold", "deceive"] = "candid"
    purpose: str = ""
    known_fact_ids: list[int] = Field(default_factory=list[int])
    shareable_summary: str = ""


@dataclass(order=True, frozen=True, slots=True)
class RankedPublicEvidence:
    negative_score: float
    tie_break: int
    evidence: EvidenceItem = field(compare=False)


def rank_public_evidence(evidence: Sequence[EvidenceItem], *, prefer_recent: bool = False) -> tuple[EvidenceItem, ...]:
    ranked = [RankedPublicEvidence(-item.score, -item.knoxel_id if prefer_recent else item.knoxel_id, item)
              for item in evidence]
    ranked.sort()
    return tuple(item.evidence for item in ranked)


@dataclass(order=True, frozen=True, slots=True)
class RankedMemoryText:
    negative_matches: int
    position: int
    text: str = field(compare=False)


def rank_memory_texts(memories: Sequence[str], focus: str) -> tuple[RankedMemoryText, ...]:
    from pm.memory.retrieval import distinctive_terms
    terms = set(distinctive_terms(focus))
    ranked: list[RankedMemoryText] = []
    seen: set[str] = set()
    for index, text in enumerate(memories):
        normalized = " ".join(text.casefold().split())
        matches = len(terms.intersection(distinctive_terms(text)))
        if matches and normalized not in seen:
            ranked.append(RankedMemoryText(-matches, index, text))
            seen.add(normalized)
    ranked.sort()
    return tuple(ranked)


@dataclass(order=True, frozen=True, slots=True)
class ChronologicalDialogue:
    timestamp: str
    record_id: int
    position: int
    dialogue: DialogueTurn = field(compare=False)


def order_dialogue(dialogue: Sequence[DialogueTurn]) -> list[DialogueTurn]:
    ordered = [ChronologicalDialogue(item.timestamp or "", item.knoxel_id or 0, index, item)
               for index, item in enumerate(dialogue)]
    ordered.sort()
    return [item.dialogue for item in ordered]


class PublicDisclosure(BaseModel):
    model_config = ConfigDict(extra="ignore")
    mode: str
    shareable_summary: str = ""


class PublicFeatureMetadata(BaseModel):
    model_config = ConfigDict(extra="ignore")
    origin: str = ""
    event: str = ""
    loop: str = ""
    disclosure: PublicDisclosure | None = None
    memory_kind: str = ""
    regulation: str | None = None


@dataclass(order=True, frozen=True, slots=True)
class PublicRecordRank:
    negative_tick: int
    negative_id: int
    record: RecordBase = field(compare=False)


@dataclass(frozen=True, slots=True, order=True)
class ShardStoryLine:
    """One indivisible, dated workspace line. Its own attribution and disclosure stay attached."""

    timestamp: datetime
    record_id: int
    text: str = field(compare=False)
    activation: float = field(compare=False)
    required: bool = field(compare=False)
    feature_type: str = field(compare=False)


@dataclass(frozen=True, slots=True, order=True)
class RankedShardLine:
    recent_anchor: bool
    required: bool
    activation: float
    line: ShardStoryLine


def fit_workspace_lines(lines: tuple[ShardStoryLine, ...], available_tokens: int,
                        estimator: TokenEstimator) -> tuple[ShardStoryLine, ...]:
    """Retain current observations and the latest experience before lower-salience background.

    The caller measures the assembled input including its own section titles
    and images. Complete lines only, so a private label cannot be cut away.
    """
    if available_tokens <= 0:
        return ()
    ranked: list[RankedShardLine] = []
    observed = 0
    experience = False
    for line in sorted(lines, reverse=True):
        anchor = False
        if line.feature_type == FeatureType.WorldEvent.value and observed < 2:
            observed += 1
            anchor = True
        elif line.feature_type == FeatureType.SubjectiveExperience.value and not experience:
            experience = True
            anchor = True
        ranked.append(RankedShardLine(anchor, line.required, line.activation, line))
    selected: list[ShardStoryLine] = []
    remaining = int(available_tokens / estimator.estimate_factor)
    for row in sorted(ranked, reverse=True):
        cost = estimator.text_tokens(row.line.text + "\n")
        if cost <= remaining:
            selected.append(row.line)
            remaining -= cost
    return tuple(sorted(selected))


class PublicContext(BaseModel):
    """Accepted context, source guards, and domain limits for one utterance.

    ``partner_name`` is the entity that the utterance addresses: the user, or
    another entity such as a second companion. ``user_name`` is the user of
    the runtime. ``shard_story`` holds the workspace shards of the cycle that
    chose the utterance, rendered as story without the verbatim dialogue.
    """

    model_config = ConfigDict(extra="forbid")
    schema_version: Literal["pm.public-context.v1"] = "pm.public-context.v1"
    companion_name: str
    user_name: str
    partner_name: str = ""
    character: str = ""
    affect: str = ""
    # The same accepted state in words, without numbers, for public prompts.
    feelings: str = ""
    relationship: str = Field(default="", description="Accepted relationship with this addressee only.")
    regulation: str = ""
    goals: list[str] = Field(default_factory=list)
    memories: list[str] = Field(default_factory=list)
    evidence: list[EvidenceItem] = Field(default_factory=list[EvidenceItem])
    observations: tuple[EvidenceItem, ...] = ()
    camera_checked_at: datetime | None = Field(default=None, exclude_if=not_,
        description="World time of the fast writer's camera read. All other evidence retains its original cutoff.")
    picture_sources: dict[str, PictureSource] = Field(default_factory=dict[str, PictureSource],  # pm-lint: allow PM004 -- evidence by image ID
        description="Occurrence selected for each image ID, including attachments found through earlier prose.")
    picture_clusters: tuple[tuple[str, ...], ...] = Field(default=(), exclude_if=not_,
        description="Similar tool pictures including additional tags carried by the transcript or shard.")
    recent_outcomes: tuple[EvidenceItem, ...] = ()
    action_plan: ActionPlan | None = None
    speech_limits: tuple[ActionLimit, ...] = Field(default=(), exclude_if=not_,
        description="Only for private draft review. Never supply restricted topics as writing cues.")
    deferred_action: str = Field(default="", exclude_if=not_,
        description="Private proposal for this exchange, separate from the selected speech and all worker reports.")
    shard_story: str = ""
    shard_story_ids: tuple[int, ...] = ()
    shard_lines: tuple[ShardStoryLine, ...] = ()
    # Absent only for standalone contexts and captures predating live windows.
    shard_window: ShardContextWindow | None = None
    workspace: str = ""
    selected_action: str = ""
    temporal_context: str = ""
    temporal_history: TemporalHistoryInput | None = None
    capabilities: CapabilitySnapshot = Field(default_factory=CapabilitySnapshot)
    ontology: list[PublicOntologyEntry] = Field(default_factory=list[PublicOntologyEntry])
    presentation: Presentation = Field(default_factory=Presentation)
    action_schema_id: int | None = None
    revisions: dict[int, int] = Field(default_factory=dict[int, int])
    input_record_ids: list[int] = Field(default_factory=list[int])
    input_commit_ids: list[str] = Field(default_factory=list)
    head_ids: list[int] = Field(default_factory=list[int])
    source_fingerprints: dict[int, str] = Field(default_factory=dict[int, str])
    historical_sources: list[SourceDependency] = Field(default_factory=list[SourceDependency],
        description="Meaning guards for historical guidance, without requiring it to remain current authority.")
    user_frontier: int | None = None
    stimulus_user_ids: list[int] = Field(default_factory=list[int])
    conversation_frontier: ConversationFrontier | None = None
    answer_ids: list[int] | None = None
    answered_matter_ids: list[int] = Field(default_factory=list[int])
    task_receipt: TaskReceipt | None = None
    minecraft_history: MinecraftHistorySelection | None = None

    @field_validator("task_receipt", mode="before")
    @classmethod
    def read_task_receipt(cls, value: object) -> TaskReceipt | None:
        return read_optional_task_receipt(value)

    state_tick: int | None = None
    situational_guidance: SituationalGuidance | None = None
    reconsideration_epoch: int | None = None
    action_origin: ActionOrigin = "main"
    interaction_selection_id: str = ""
    interaction_dependencies: WorkDependencies | None = None
    entity_contexts: list[EntityContextView] = Field(default_factory=list[EntityContextView],
        description="Selected-action and rendered-situation views retained through atomic publication.")
    # The context plan trace (lanes, budgets, semantic status) when planned.
    plan: ContextPlanningTrace | None = None

    def writer_time(self) -> datetime:
        if self.camera_checked_at is not None:
            return self.camera_checked_at
        return self.shard_window.request.as_of_utc if self.shard_window else vclock.utcnow()


def thought_direction(context: PublicContext) -> str:
    """Keep the live thought's sharing choice distinct from older reply guidance."""
    window = context.shard_window
    if window is None or not window.thoughts:
        return ""
    timing = ("This can be newer than the scene or the decision to reply. "
              "Use the dated thought when asked what was on your mind. "
              "A break in conversation says nothing about how long an idea has occupied you.")
    if context.presentation.mode == "deceive":
        return timing + " Keep any deliberate bluff within the chosen subject."
    if window.thoughts[-1].mode == "withhold":
        return timing + (" You wanted to keep this to yourself. If asked, you can say so in your own way, "
                         "tease or deflect. Don't reveal the subject or invent a different thought. "
                         "You can say how the question makes you feel now.")
    return timing + " Respect the sharing choice. You can always keep it private."


@dataclass(frozen=True, slots=True)
class PublicContextRenderSettings:
    kinds: ContextKind = ContextKind.All


def render_public_context(context: PublicContext,
                          settings: PublicContextRenderSettings = PublicContextRenderSettings()) -> Content:
    kinds = settings.kinds
    lines = [f"Companion: {context.companion_name}; user: {context.user_name}."]
    if context.partner_name and context.partner_name != context.user_name:
        lines.append(f"Current partner: {context.partner_name}.")
    if kinds & ContextKind.Dialogue:
        lines.extend((context.character, context.workspace, context.selected_action))
        presentation = context.presentation
        lines.append(f"Presentation: {presentation.mode}; purpose: {presentation.purpose}; "
                     f"shareable: {presentation.shareable_summary}")
    if kinds & ContextKind.Emotion:
        lines.append(f"Accepted feelings: {context.affect or context.feelings}; regulation: {context.regulation}")
    if kinds & ContextKind.Facts:
        lines.extend(ability_lines(context))
        lines.extend(f"Goal: {goal}" for goal in context.goals)
        lines.append(context.temporal_context)
        lines.extend(task_lines(context))
        if context.situational_guidance is not None:
            lines.append(render_situational_guidance(context.situational_guidance))
    if kinds & ContextKind.Memories:
        lines.extend(memory_lines(context))
    if kinds & ContextKind.Ontology:
        from workflows.public_speech.ontology import ontology_lines
        lines.extend(ontology_lines(context))
    return Content("\n".join(line for line in lines if line.strip()))


def build_public_context(ghost: MemoryStore, request: ActionRequest | None = None, *,
                         evidence_view: Snapshot | None = None,
                         permitted_runs: frozenset[str] | None = None,
                         pinned_outcome_ids: tuple[int, ...] | None = None,
                         capabilities: CapabilitySnapshot | None = None,
                         writer_camera: CameraContinuity | None = None,
                         planned: PlannedContext | None = None,
                         late_ids: Sequence[int] = ()) -> PublicContext:
    """Freeze source guards, public evidence, and separate private direction.

    ``request`` is the typed action request of the utterance, or None for a
    context without an action (the private grounding turn of main cognition,
    a body workflow). Only an existing action can grant presentation intent:
    the presentation comes from the stored action record, never from the
    request. Invalid deception intent raises ValueError before generation.
    Source revisions guard the commit.

    ``planned`` is a ``PlannedContext`` from ``context_planning``: the shard
    context of the cycle, or the context plan of a standalone situation. Its
    records are the evidence. Without it, the evidence holds the stimuli,
    the startup events, and the disclosed private state only.

    A conversational choice preserves its original partner frontier. Later
    messages must be considered before the writer may speak. A task may still
    carry confirmed reminders of its original request.
    """
    from workflows.main_cognition.run_outcomes import (
        include_outcomes,
        partner_runs,
        recent_runs,
        report_excerpt,
    )
    from workflows.main_cognition.schemas import ActionMetadata, ActionRequest
    request = request or ActionRequest()
    for entity_context in request.entity_contexts:
        try:
            validate_entity_context(ghost, entity_context, as_of_utc=vclock.utcnow())
        except EntityContextChanged as error:
            raise InteractionContextChanged(str(error)) from error
    live = ghost.snapshot()
    view = evidence_view or live
    if request.conversation_frontier is not None:
        request.conversation_frontier.validate_current(live)
    action = live.get(request.knoxel_id) if request.knoxel_id is not None else None
    metadata = ActionMetadata.model_validate(action.metadata) if action is not None else ActionMetadata()
    stored = StoredChoice.model_validate(action.metadata) if action is not None else StoredChoice()
    action_plan = stored.plan
    if action is not None:
        if (stored.plan != request.plan or stored.dependencies != request.interaction_dependencies
                or stored.workflow_deferred != request.workflow_deferred or stored.deferred_action != request.deferred_action):
            raise InteractionContextChanged("The requested action differs from the original private choice.")
        directed = stored.plan is not None or stored.dependencies is not None or metadata.presentation.mode == "deceive"
        if directed and (stored.partner_id != request.partner_entity_id or stored.partner_name != request.partner_name):
            raise InteractionContextChanged("The chosen action belongs to a different listener.")
    if metadata.dispatch_status == "deferred":
        raise InteractionContextChanged("The selected public action already awaits reconsideration.")
    action_id = action.id if action is not None else None
    records = view.all_knoxels
    feature_metadata = {key: PublicFeatureMetadata.model_validate(record.metadata)
                        for key, record in records.items() if isinstance(record, Feature)}
    presentation = metadata.presentation
    from pm.memory.retrieval import candidate, evidence_role
    if presentation.mode == "deceive" and (
        not presentation.purpose or not presentation.known_fact_ids
        or (action_plan is not None and (
            action_plan.deception is None
            or set(action_plan.deception.known_fact_ids) != set(presentation.known_fact_ids)
            or not action_plan.permits_deception(request.partner_name or ghost.get_user_name(),
                                                 frozenset(presentation.known_fact_ids))))
        or any(key not in view.revisions for key in presentation.known_fact_ids)
        or any(evidence_role(view, view.get(key)) in {"companion_utterance", "intent", "imagined", "interpretation"}
               for key in presentation.known_fact_ids if key in view.revisions)
    ):
        raise ValueError("Deception requires a prior purpose and retained facts.")
    evidence: list[EvidenceItem] = list(planned.evidence) if planned is not None else []
    ranked_evidence = {item.knoxel_id: item for item in evidence}
    lanes = {item.knoxel_id: item.lane for item in evidence if item.lane}
    ids = {item.knoxel_id for item in evidence}
    ancestry = {key for item in evidence for key in item.source_ids}
    ids.update(presentation.known_fact_ids)
    if action_plan is not None:
        ids.update(action_plan.evidence_ids)
    window = planned.shard_window if planned is not None else None
    if window is not None:
        # Retrieval can release the store lock. Never validate the old text
        # against a newer revision or allow a replaced source to keep authority.
        for key, revision in window.source_revisions().items():
            if key not in view.all_knoxels or view.revisions[key] != revision:
                raise InteractionContextChanged(f"Shard window source {key} changed during retrieval.")
            ids.add(key)
    stimulus_ids = [item.knoxel_id for item in request.stimuli] + list(late_ids)
    ids.update(stimulus_ids)
    if planned is not None:
        ids.update(turn.knoxel_id for turn in planned.dialogue if turn.knoxel_id is not None)
    # Original startup events establish restart chronology beside retained facts.
    startup_ids = sorted(key for key, metadata in feature_metadata.items()
                         if metadata.origin == "lifecycle" and metadata.event == "startup")[-3:]
    ids.update(startup_ids)
    if action_id is not None:
        ids.add(action_id)
    originals: list[EvidenceItem] = []
    selected_ids = [item.knoxel_id for item in evidence]
    # The planned context already budgeted its records. The stimuli, the
    # known facts of a deception, and the startup events come first.
    for key in dict.fromkeys([*stimulus_ids, *presentation.known_fact_ids, *startup_ids, *selected_ids]):
        if key in view.revisions and key != action_id:
            record = view.get(key)
            if window is not None and key in window.source_ids:
                # The transcript and private block already own these IDs.
                continue
            original = candidate(view, key, record)
            if isinstance(record, Feature) and record.feature_type == FeatureType.InnerMonologue:
                original.text = private_thought_text(record, ghost.get_companion_name())
            if key in ranked_evidence:
                ranking = ranked_evidence[key]
                original.score = ranking.score
                original.reasons = list(ranking.reasons)
                original.score_components = ranking.score_components.model_copy() if ranking.score_components is not None else None
            if key in startup_ids:
                original.lifecycle_event = "startup"
            if key in lanes:
                original.lane = lanes[key]
            originals.append(original)
    # A live writer already has its private direction. An older candid
    # thought must not resurface as the current one beside a newer withheld
    # thought. Standalone contexts can still use the chosen summary.
    private_state: list[EvidenceItem] = []
    ranked_records = sorted(PublicRecordRank(-record.tick_id, -key, record) for key, record in records.items())
    for ranked in ranked_records:
        if len(private_state) >= 5:
            break
        record = ranked.record
        key = record.id
        if key in selected_ids or (window is not None and record.scope not in window.request.scopes):
            continue
        reportable = isinstance(record, QualeRecord) and record.reportable
        candid = False
        summary = ""
        if window is None and isinstance(record, Feature) and record.feature_type == FeatureType.InnerMonologue:
            private_metadata = feature_metadata[key]
            candid = (private_metadata.loop in {"inner", "inquiry"} and private_metadata.disclosure is not None
                      and private_metadata.disclosure.mode == "candid")
            if candid and private_metadata.disclosure is not None:
                summary = private_metadata.disclosure.shareable_summary
        if not (reportable or candid):
            continue
        item = candidate(view, key, record)
        if candid and isinstance(record, Feature):
            item.text = summary or private_thought_text(record, ghost.get_companion_name())
        item.lane = "private_state"
        private_state.append(item)
        ids.add(key)
    originals.extend(private_state)
    state = ghost.latest_main_state(view)
    if state is None:
        # Seeded feelings can predate the first accepted main turn.
        state = next((cycle for cycle in reversed(ghost.read_cycles()) if cycle.tick_id not in ghost.gwt_turns), None)
    affect = metadata.affect_summary or request.affect
    feelings = ""
    relationship_words = ""
    regulation = metadata.regulation or request.regulation
    if state is not None:
        from workflows.main_cognition.affect import describe_mental_state
        # The accepted cycle state is newer than the affect text of the
        # action request. The relationship names its partner by entity id.
        accepted = state.mental_state
        relationship = accepted.state_relationship
        partner = (ghost.get_entity_name(relationship.entity_id) or ""
                   if relationship is not None and relationship.entity_id else "")
        affect = describe_mental_state(accepted, name=ghost.get_companion_name(), partner_name=partner)
        feelings = feelings_in_words(accepted)
        if relationship is not None and partner and partner == (request.partner_name or ghost.get_user_name()):
            from workflows.main_cognition.verbalization import verbalize_relationship_state
            relationship_words = verbalize_relationship_state(relationship)
        for ranked in ranked_records:
            record = ranked.record
            if not isinstance(record, Feature) or record.tick_id != state.tick_id:
                continue
            state_metadata = feature_metadata[record.id]
            if state_metadata.memory_kind == "internal_state":
                if state_metadata.regulation is not None:
                    regulation = state_metadata.regulation
                break
    ontology: list[PublicOntologyEntry] = []
    for key, item in view.all_knoxels.items():
        if isinstance(item, OntologyTermRecord):
            ontology.append(PublicOntologyTerm(record_id=key, term=item.term, term_kind=item.term_kind,
                definition=item.definition, usage_rule=item.usage_rule))
        elif isinstance(item, OntologyBindingRecord):
            if not item.active:
                continue
            ontology.append(PublicOntologyBinding(record_id=key, term_id=item.term_id,
                fit_score=item.fit_score, explanation=item.explanation))
        else:
            continue
        ids.add(key)
        if len(ontology) == 24:
            break
    users = [key for key, record in records.items() if isinstance(record, Feature)
             and record.feature_type == FeatureType.Dialogue and record.override_source == ghost.get_user_name()]
    config = ghost.ghost_config
    domain_capabilities = capabilities.model_copy(deep=True) if capabilities is not None else CapabilitySnapshot(
        configured=tuple(config.supported_capabilities),
        unavailable=tuple(str(item) for item in config.unsupported_capabilities),
        notes=tuple(str(item) for item in config.capability_notes))
    if state is not None:
        domain_capabilities.emotion_state = state.mental_state.state_emotions.model_copy(deep=True)
    if planned is not None and planned.temporal_history is not None:
        for history_item in planned.temporal_history.items:
            ids.add(history_item.record_id)
            ancestry.update(history_item.source_ids)
    rendered_ids = {item.knoxel_id for item in originals}
    domain_capabilities.evidence_limit = CapabilityEvidenceLimit(records=48, record_characters=1200,
        omitted_ids=tuple(sorted((ids | ancestry) - rendered_ids - {action_id})))
    partner_inputs: list[int] = []
    for key in stimulus_ids:
        record = view.get(key)
        if (isinstance(record, Feature) and record.feature_type == FeatureType.Dialogue
                and record.interlocus == InterlocusType.Public and record.provenance is not None
                and record.provenance.source_kind in {SourceKind.User, SourceKind.Agent}):
            partner_inputs.append(key)
    answered_matter_ids: list[int] = []
    if request.answer_ids is not None:
        matters: set[int] = set()
        reconsidered: list[int] = []
        for item in request.shards:
            conversation = item.shard.conversation
            if conversation is None or conversation.partner_entity_id != request.partner_entity_id:
                continue
            if request.conversation_frontier is None or conversation.scope not in request.conversation_frontier.scopes:
                raise ValueError("A conversational answer must retain its original audience.")
            matters.update(conversation.matters)
            for key in conversation.reconsidered_turn_ids:
                if key in request.answer_ids and key not in partner_inputs:
                    reconsidered.append(key)
        partner_inputs = [*reconsidered, *partner_inputs]
        if not set(request.answer_ids).issubset(matters.union(partner_inputs)):
            raise ValueError("An answer can only address this partner's selected turns or open questions.")
        answered_matter_ids = [key for key in request.answer_ids if key in matters]
        ids.update(request.answer_ids)
    now = window.request.as_of_utc if window is not None else vclock.utcnow()
    scopes = tuple(dict.fromkeys(view.get(key).scope for key in stimulus_ids if key in view.revisions))
    if not scopes:
        scopes = (action.scope if action is not None else RecordScope(),)
    speech_limits: list[ActionLimit] = []
    if request.partner_entity_id is not None:
        audience = ShardContextRequest(companion_name=ghost.get_companion_name(), user_name=ghost.get_user_name(),
            as_of_utc=now, main_tick=request.gwt_tick, partner_entity_id=request.partner_entity_id, scopes=scopes)
        for scope in scopes:
            conversation = conversation_context(view, partner_entity_id=request.partner_entity_id,
                                                scope=scope, audience=audience)
            for limit in conversation.action_limits:
                if limit.effect == "speech":
                    speech_limits.append(limit)
                    ids.add(limit.source_id)
                    ids.update(limit.evidence_ids)
    guidance = build_situational_guidance(view, as_of_utc=now,
        companion_name=ghost.get_companion_name(), user_name=ghost.get_user_name(),
        partner_entity_id=request.partner_entity_id,
        dialogue_before_id=min(partner_inputs, default=None) if request.action_origin == "task_reply" else None,
        supported_capabilities=config.supported_capabilities,
        scopes=scopes)
    ids.update(guidance.source_revisions())
    entity_contexts = list(request.entity_contexts)
    if guidance.partner is not None:
        for entity_context in guidance.partner.entity_contexts:
            if entity_context not in entity_contexts:
                entity_contexts.append(entity_context)
    if permitted_runs is None and request.interaction_dependencies and request.interaction_dependencies.turn:
        permitted_runs = request.interaction_dependencies.turn.permitted_runs
    history = (select_minecraft_history(view, view.latest_committed(partner_inputs), permitted_runs)
               if partner_inputs else None)
    observations: tuple[EvidenceItem, ...] = ()
    if request.task_receipt is not None:
        task = request.task_receipt
        if task.observation_ids:
            if action is None and not partner_inputs:
                raise ValueError("A task observation needs a reply action or its original request.")
            scope = action.scope if action is not None else view.get(view.latest_committed(partner_inputs)).scope
            observations = tuple(task_observation(view, key, scope, task.run_id, task.observation_revision,
                                                  task.execution_epoch, camera=domain_capabilities.camera, as_of=now)
                                 for key in task.observation_ids)
    elif planned is not None and planned.observations is not None:
        observations = planned.observations
        for item in observations:
            if item.knoxel_id not in view.all_knoxels or view.revisions[item.knoxel_id] != item.revision:
                raise InteractionContextChanged(f"Visual source {item.knoxel_id} changed during retrieval.")
    elif partner_inputs:
        observations = recall_observations(view, view.latest_committed(partner_inputs), selected_ids, window.request if window else None)
    # Only the camera may extend the fast choice's frozen grant. The dialogue,
    # recall query, task receipt and all other evidence retain their old cut.
    reserved: tuple[EvidenceItem, ...] = ()
    camera_checked_at: datetime | None = None
    if window is not None:
        audience = window.request
        camera = domain_capabilities.camera
        visual_view = view
        if writer_camera is not None and request.interaction_dependencies and request.interaction_dependencies.turn:
            camera = writer_camera
            visual_view = live
            camera_checked_at = vclock.utcnow()
            audience = audience.model_copy(update={"as_of_utc": camera_checked_at})  # pm-lint: allow PM005 -- frozen camera clock
            domain_capabilities.camera = writer_camera
        reference = next((entry.shard.latest_screenshot for entry in request.shards
                          if entry.shard.latest_screenshot is not None), None)
        reserved = reserved_screenshots(visual_view, audience, camera, reference)
        observations = merge_observations(visual_view, reserved, observations, task=request.task_receipt is not None)
    late_visual_ids = {item.knoxel_id for item in reserved if item.knoxel_id not in view.revisions}
    ids.update(item.knoxel_id for item in observations if item.knoxel_id not in late_visual_ids)
    if history is not None:
        ids.update(record.record_id for record in history.records)
    interaction_dependencies: WorkDependencies | None = None
    outcomes: list[EvidenceItem] = []
    prior = request.interaction_dependencies
    outcome_ids: tuple[int, ...] = ()
    if prior is not None:
        validate_dependencies(ghost, prior, current_partner_input=True)
        # A premise of the choice still matters at publication, even when
        # the writer's budget did not fit it a second time.
        ids.update(prior.source_ids)
        if prior.turn is not None:
            outcome_ids = prior.turn.outcome_ids
            if not set(outcome_ids).issubset(prior.source_ids):
                raise InteractionContextChanged("A task report is outside the choice's grant.")
    elif pinned_outcome_ids is not None:
        outcome_ids = pinned_outcome_ids
    elif action is not None and request.partner_entity_id is not None:
        # A main action starts a new execution step. Check its assumptions against
        # reports already visible when this execution began.
        runs = partner_runs(ghost, request.partner_entity_id, action.scope, view)
        outcome_ids = tuple(run.outcome_id for run in include_outcomes(view, recent_runs(runs), action.scope)
                            if run.outcome_id is not None)
    for key in outcome_ids:
        record = view.get(key)
        if not isinstance(record, Feature) or (prior is not None and record.scope not in prior.scopes):
            raise InteractionContextChanged(f"Task report {key} is outside the choice's scope.")
        if (request.task_receipt is not None and request.task_receipt.run_id
                and request.task_receipt.run_id == record.metadata.get("run_id")):
            # The current receipt already carries its own result.
            continue
        outcome = candidate(view, key, record)
        outcome.text = report_excerpt(record)
        outcome.timestamp = record.timestamp_world_end.isoformat()
        outcomes.append(outcome)
        ids.add(key)
    originals = [item for item in originals if item.knoxel_id not in outcome_ids]
    # A thought can cite the expectation it considered at the time. Resolving
    # it later does not rewrite that thought. Guard the original version's
    # meaning and identity, never substitute a successor outside the grant.
    # Direct evidence, action premises and corrections still require heads.
    historical = frozenset(key for key in ancestry - ids if isinstance(view.get_knoxel_by_id(key), ExpectationRecord))
    ids.update(ancestry)
    # A fast action was committed after selection. Every execution must still
    # compare the sources it rendered with their current meanings and heads.
    if evidence_view is not None:
        for key in ids - {action_id}:
            if (key not in view.revisions or key not in live.revisions
                    or (key not in historical and key in view.all_knoxels and key not in live.all_knoxels)
                    or (view.get(key) is not live.get(key)
                        and source_fingerprint(view.get(key)) != source_fingerprint(live.get(key)))):
                raise InteractionContextChanged(f"Source {key} changed since the choice.")
    ids.update(late_visual_ids)
    if prior is not None:
        interaction_dependencies = capture_dependencies(live, sorted(ids),
            guidance_tick=prior.guidance_tick, critical_epoch=prior.critical_epoch,
            partner_entity_id=request.partner_entity_id, scopes=prior.scopes,
            selected_through_id=prior.selected_through_id, historical_ids=historical, entity_contexts=entity_contexts)
    return PublicContext(
        companion_name=ghost.get_companion_name(), user_name=ghost.get_user_name(),
        partner_name=request.partner_name or ghost.get_user_name(),
        character=ghost.get_simple_character_story_block(), affect=str(affect), feelings=feelings,
        regulation=regulation, relationship=relationship_words,
        goals=active_goal_texts(view)[:12], action_plan=action_plan, speech_limits=tuple(speech_limits),
        deferred_action=stored.deferred_action,
        memories=[item.text for item in originals],
        evidence=originals, observations=observations, recent_outcomes=tuple(outcomes),
        camera_checked_at=camera_checked_at if reserved else None,
        shard_story=planned.story if planned is not None else "",
        shard_story_ids=planned.story_ids if planned is not None else (), shard_window=window,
        shard_lines=planned.shard_lines if planned is not None else (),
        workspace=request.workspace,
        selected_action=str(action.content) if action is not None else request.content,
        temporal_context=ghost.build_body_and_situation_addendum(now),
        temporal_history=planned.temporal_history if planned is not None else None,
        capabilities=domain_capabilities, ontology=ontology, presentation=presentation,
        action_schema_id=action_id,
        revisions={key: live.revisions[key] for key in ids if key in live.revisions},
        input_record_ids=[*view.revisions, *([action.id] if action and action.id not in view.revisions else []),
                          *sorted(late_visual_ids)],
        input_commit_ids=sorted(view.commit_ids),
        head_ids=sorted((ids & set(live.all_knoxels)) - historical),
        source_fingerprints={key: source_fingerprint(live.get(key)) for key in ids if key in live.revisions},
        user_frontier=(request.conversation_frontier.latest_partner_input_id if request.conversation_frontier is not None
                       else view.latest_committed(users) if users else None),
        conversation_frontier=request.conversation_frontier,
        answer_ids=request.answer_ids, answered_matter_ids=answered_matter_ids,
        task_receipt=request.task_receipt.model_copy(deep=True) if request.task_receipt is not None else None,
        stimulus_user_ids=partner_inputs, minecraft_history=history,
        state_tick=state.tick_id if state is not None else None,
        situational_guidance=guidance,
        action_origin=request.action_origin,
        interaction_selection_id=request.interaction_selection_id,
        interaction_dependencies=interaction_dependencies,
        entity_contexts=entity_contexts,
        plan=planned.trace.model_copy(deep=True) if planned is not None else None,
    )


def feelings_in_words(state: FullMentalState) -> str:
    """Describe an accepted mental state in words, for example "strong fear and mild guilt".

    Core affect and emotions only. Need and appraisal axes read like
    technical labels in prose, so public prompts leave them out.
    """
    from workflows.main_cognition.verbalization import (
        verbalize_core_state,
        verbalize_emotional_state,
    )
    parts = [verbalize_emotional_state(state.state_emotions), verbalize_core_state(state.state_core)]
    return "; ".join(part for part in parts if part)


_LABEL = re.compile(r"^\[(?P<label>[^\]]*)\]\s*")
_SOURCE = re.compile(r"source=([^;\]]+)")
# Labels for memory kinds whose reality differs from a plain memory. Other
# kinds render without a label: the section title says what the lane holds.
_KIND_WORDS = {
    "reported_belief": "Something I believe from what {user_name} told me",
    "observation": "Earlier observation",
    "interpretation": "My earlier interpretation",
    "speculation": "An earlier private thought of mine",
}
# Kinds that never render as prose memories. Internal-state records hold
# numeric affect dumps; feelings reach the prompt in words instead.
_HIDDEN_KINDS = {"internal_state"}


def format_moment(value: str | datetime | None) -> str:
    """Render a record timestamp as plain words, for example "30 May 2026, 21:03"."""
    if not value:
        return ""
    from pm.memory.retrieval import utc_time
    moment = utc_time(value)
    return f"{moment.day} {moment.strftime('%B %Y, %H:%M')}"


def describe_elapsed(seconds: float | None) -> str:
    """Render a duration as words a person would use, for example "about 4 months"."""
    if seconds is None:
        return ""
    minutes = seconds / 60
    hours = minutes / 60
    days = hours / 24
    if minutes < 2:
        return "a moment"
    if minutes < 90:
        return f"about {round(minutes)} minutes"
    if hours < 36:
        return f"about {round(hours)} hours"
    if days < 14:
        return f"about {round(days)} days"
    if days < 60:
        return f"about {round(days / 7)} weeks"
    if days < 700:
        return f"about {round(days / 30.4)} months"
    return f"about {round(days / 365)} years"


class TimeTemplates(TypedDict):
    """Required time and conversation-gap templates from a workflow prompt file."""

    time_now: str
    time_since: str
    time_first: str


class MemoryLaneTemplate(TypedDict):
    """One existing prompt section: the retrieval lane and its visible title."""

    lane: str
    title: str


@dataclass(frozen=True, slots=True)
class PromptNames:
    companion_name: str
    partner_name: str


def time_lines(now: str, turns: list[DialogueTurn], templates: TimeTemplates, names: PromptNames) -> list[str]:
    """Describe now and the gap since the last spoken exchange, in words.

    ``templates`` holds ``time_now``, ``time_since``, and ``time_first`` from a
    workflow prompt file. Private thoughts do not count as an exchange.
    """
    from pm.memory.retrieval import utc_time
    lines = [templates["time_now"].format(now=format_moment(now), companion_name=names.companion_name, partner_name=names.partner_name)] if now else []
    stamps = [turn.timestamp for turn in turns if turn.timestamp and turn.kind == "speech"]
    if stamps and now:
        gap = (utc_time(now) - utc_time(max(stamps))).total_seconds()
        lines.append(templates["time_since"].format(elapsed=describe_elapsed(gap), last=format_moment(max(stamps)), companion_name=names.companion_name, partner_name=names.partner_name))
        lines.append("This gap measures contact only. It gives no duration for a place, activity or condition.")
    elif not stamps:
        lines.append(templates["time_first"].format(companion_name=names.companion_name, partner_name=names.partner_name))
    return lines


def memory_lines(context: PublicContext, *, exclude_ids: Iterable[int] = (),
                 exclude_texts: Iterable[str] = (), lanes: set[str] | None = None) -> list[str]:
    """Render evidence records as dated plain-language lines, oldest first.

    The machine label of each record (kind, source, evidence id) becomes a
    short phrase and a date. Ids never appear: a model that sees ids tends to
    quote them in speech. Dialogue by the companion or the user reads
    "<name> said", also when it is imported history. Beliefs, observations,
    interpretations, and speculations keep a label; other records need none.

    ``exclude_ids`` and ``exclude_texts`` remove records that the prompt
    already shows verbatim, such as the current message or transcript lines.
    Internal-state records hold numbers, and bare entity records hold only a
    name, so neither renders. ``lanes`` limits the lines to records of those
    context-plan lanes; a record without a lane counts as ``focus``.
    """
    excluded = {int(key) for key in exclude_ids}
    shown = {" ".join(str(text).split()) for text in exclude_texts}
    people = {context.companion_name, context.user_name, context.partner_name} - {""}
    rows: list[tuple[str, str]] = []
    for item in context.evidence:
        if item.knoxel_id in excluded or item.memory_kind in _HIDDEN_KINDS:
            continue
        if lanes is not None and (item.lane or "focus") not in lanes:
            continue
        match = _LABEL.match(item.text)
        label = match.group("label") if match else ""
        body = " ".join((item.text[match.end():] if match else item.text).split())
        if not body or body in people or body in shown:
            continue
        source = _SOURCE.search(label)
        speaker = source.group(1).strip() if source else ""
        if item.lifecycle_event == "startup":
            phrase = "What I know about my own time away"
        elif speaker in people and item.evidence_role in {"user_report", "companion_utterance"}:
            phrase = f"{speaker} said"
        else:
            # The section title already says what a lane holds. Only kinds that
            # change how real the content is keep a label.
            phrase = _KIND_WORDS.get(item.memory_kind, "").format(user_name=context.user_name)
        when = format_moment(item.timestamp)
        if item.historical:
            phrase = "historical quotation; " + phrase
        label = ", ".join(part for part in (when, phrase) if part)
        rows.append((item.timestamp or "", f"- {label + ': ' if label else ''}{body}"))
    return [line for _, line in sorted(rows, key=lambda row: row[0])]


def memory_sections(context: PublicContext, sections: list[MemoryLaneTemplate], *,
                    exclude_ids: Iterable[int] = (), exclude_texts: Iterable[str] = ()) -> list[str]:
    """Render one titled block per context-plan lane, skipping empty lanes.

    ``sections`` is the ordered list of ``{"lane", "title"}`` mappings from a
    workflow prompt file. Titles may use ``{companion_name}`` and ``{partner_name}``.
    """
    names = PromptNames(context.companion_name, context.partner_name)
    blocks: list[str] = []
    for section in sections:
        lines = memory_lines(context, exclude_ids=exclude_ids, exclude_texts=exclude_texts, lanes={section["lane"]})
        if lines:
            blocks.append(section["title"].format(companion_name=names.companion_name, partner_name=names.partner_name) + "\n" + "\n".join(lines))
    return blocks


def plain_memory_text(text: str) -> str:
    """Remove the machine label from one rendered memory text."""
    match = _LABEL.match(str(text))
    return " ".join((str(text)[match.end():] if match else str(text)).split())


def ability_lines(context: PublicContext) -> list[str]:
    """Render the domain capabilities as short plain sentences."""
    capabilities = context.capabilities
    lines = [f"- {item}" for item in capabilities.configured]
    lines += [f"- Cannot: {item}" for item in capabilities.unavailable]
    lines += [f"- Note: {item}" for item in capabilities.notes]
    if not capabilities.human_body:
        lines.append(f"- {context.companion_name} has no human body.")
    if capabilities.runtime_orientation:
        lines.append(capabilities.runtime_orientation)
    lines.extend(capabilities.body_abilities(context.companion_name))
    if context.recent_outcomes:
        lines.append("Use earlier reports for what was actually observed or done, including checks during a failed task. "
                     "A newer check of the same thing takes priority. A failed look or a repeated guess shows no change.")
        for item in context.recent_outcomes:
            lines.append(f"Earlier task report ({item.timestamp} world time). {item.text}")
    if context.action_plan is not None:
        lines.append("Private reason for this move. Check its assumptions against direct observations. "
                     f"{context.action_plan.situation}\nIntended effect. {context.action_plan.intended_effect}")
    return lines


@dataclass(frozen=True, slots=True)
class ToolEvidence:
    name: str
    executed: bool
    result_text: str
    error: str = ""
    observed_at: str = ""
    source: str = ""


def task_lines(context: PublicContext, receipts: Sequence[ToolEvidence] = (), *, include_history: bool = True,
               shown_request: str = "", include_observations: bool = True) -> list[str]:
    """Render task and tool results without removing their verification facts.

    The review receives the same result as the generator. A clipped result
    cannot establish whether a claimed file or world fact was returned.
    """
    lines: list[str] = []
    if include_history and context.minecraft_history is not None:
        lines.extend(context.minecraft_history.lines())
    task = context.task_receipt
    if task:
        # Only the current receipt can repeat this request. A separate
        # exchange with identical words retains its own source and position.
        instructions = not shown_request or task.instructions != shown_request
        body = context.capabilities.minecraft
        reading = body.play_observation or body.observation_summary
        if (task.admission_only and task.workflow_name in {"minecraft", "minecraft_project"}
                and body.status == "connected" and reading and not task.blocked_by_run_id):
            lines.append(render_task_receipt(task, include_admission_observation=False,
                                             include_instructions=instructions))
            lines.append(reading)
        else:
            lines.append(render_task_receipt(task, include_instructions=instructions))
    if include_history and include_observations and context.observations:
        lines.append("Each observation describes its own time.")
        for item in context.observations:
            label = "Latest view" if item.lane == "current_observation" else "Earlier observation"
            lines.append(f"{label}. {item.text}")
    lines.extend(tool_lines(receipts))
    return lines


def tool_lines(receipts: Sequence[ToolEvidence]) -> list[str]:
    """Render only tool results so a reviewer can preserve the row of a fresh observation."""
    lines: list[str] = []
    for receipt in receipts:
        outcome = "succeeded" if receipt.executed and not receipt.error else "failed"
        lines.append(f"- Tool {receipt.name} {outcome}: {receipt.error or receipt.result_text}")
        if receipt.observed_at or receipt.source:
            lines.append(f"  Observed: {receipt.observed_at}; source: {receipt.source}")
    return lines


__all__ = ["DialogueTurn", "EvidenceItem", "Presentation", "PublicContext", "ability_lines", "build_public_context", "describe_elapsed", "feelings_in_words",
           "format_moment", "memory_lines", "memory_sections", "plain_memory_text", "time_lines", "task_lines", "tool_lines"]
