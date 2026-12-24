"""Host of the main cognition cycle: bus, tools, commit boundary, and telemetry.

This package runs one cognitive cycle, from a bus batch to committed state and
released actions. The cycle is the companion's main wake: it appraises what
arrived, recalls memory, runs codelets, forms a workspace, decides, and routes
actions. This module is the canonical subsystem overview.

**What the cycle owns.**

- The Python phase order inside the single ``main_cognition.workflow.md`` role: triage, appraise,
  retrieve, codelets, structures, attention, experience, goals, decide,
  route, commit (:mod:`workflows.main_cognition.steps`).
- The frozen input of one cycle (:class:`~workflows.main_cognition.cycle_work.CycleRequest`)
  and the phase state they share (:class:`~workflows.main_cognition.cycle_work.CycleWork`).
- The single write batch that turns the finished work into records, the GWT
  turn, and the next :class:`~pm.records.cycle_state.CycleState`
  (:meth:`MainCogLoop.publish_output`).
- The action dispatches and their receipts. Each released
  :class:`~workflows.main_cognition.schemas.ActionDispatch` becomes an
  action record and an ``action.request`` bus message; a rejected, queued, or
  duplicate dispatch gets an ``action.receipt`` message instead.

**Inputs.** One bus batch of stimuli, plus the committed state that the batch
was admitted against. The host materializes workflow questions and workflow
events as ``WorldEvent`` records. A managed receipt keeps its original record
when a cycle is interrupted or the supervisor redelivers it. The host resolves
each stimulus against the frozen invocation view, retrieves memory candidates
by embedding, and records the revisions it read.

**Execution boundary.** The application supplies one completion callable.
:func:`build_main_cognition_tools` binds it as the ``llm_complete`` tool of
each run, together with ``embed_texts`` and ``codelet_agent``. The phases call
the model only through those tools, and never write the store. The host owns
the store, the bus, and cognitive control.

**Commit boundary.** ``publish_output`` stages the appraisal, goal changes,
beliefs, episodic summary, codelet percepts and structures, subjective
experience, action records with expectations, expectation outcomes, the GWT
turn, and the cycle state in one batch. Original source meaning and current
authority remain guarded; bookkeeping revisions alone can preserve meaning.
Entity proposals use the shared staging owner at final acceptance. A stale
entity parent produces an explicit deferred proposal while valid historical
appraisal can commit. A compatible private expectation resolution keeps
its own evidence and replaces only the redundant forecast write. Selected
tool purposes can survive a first run binding. Outcome claims still need
their original evidence. Current actions separately compare the entity meaning
that governed their selection, including changes staged by this cycle.
Conversational replies also compare the partner's conversation against the
frozen input view. New partner input or a committed reply can obsolete a
selected move without invalidating the historical appraisal that produced it.
An obsolete action stays deferred and emits a durable reconsideration cause;
the original partner input is not appraised again. Terminal task reports keep
their actual receipt and cannot repeat completed execution through that cause.
A completed commit is followed by any enabled backup and all bus events.

**Telemetry and recovery.** Rejected model output and revision conflicts are
retried under the policy of :meth:`MainCogLoop._handle_awake_batch` and are
reported as ``cycle.rejected`` / ``cycle.conflict``; each failed model output
keeps a ``model-output-rejection.json`` beside the run. A cycle that commits
twice resolves its action ids by durable identity, so a repeated commit never
publishes an uncommitted action id.

**Reading map.** :mod:`~workflows.main_cognition.cycle_work` holds the typed
state; :mod:`~workflows.main_cognition.schemas` holds the model-visible
contracts; :mod:`~workflows.main_cognition.cycle_commits` and
:mod:`~workflows.main_cognition.experience` stage record changes into the
batch; :mod:`~workflows.main_cognition.expectations` and
:mod:`~workflows.main_cognition.dispatch` own expectation and dependency
lifecycle; the ``phases`` package holds the cognitive work of each phase.
"""
from __future__ import annotations

from pm.utils.llm_validation import format_error
from workflows.cognitive_control.schemas import WaitRequest
from contextlib import AbstractContextManager, nullcontext
from pm.host.cognition_profiler import ProfileEvent, SpanEvidence, SpanKind

from pm.memory.retrieval import MEMORY_TYPES, RecallPolicy, RecallSources, RetrievalTrace, candidate, scoped_records
from pm.memory.conversation import conversation_context
from pm.records.conversation import ConversationContext
from pm.memory.reconsolidation.assessment import MemoryWorkReader

from workflows.minecraft_body.capabilities import CapabilitySnapshotOwner

from pm import vclock

from copy import deepcopy

import asyncio
import json
import threading
import traceback
from collections.abc import Iterable, Sequence, Mapping
from datetime import timedelta
from pathlib import Path
from dataclasses import dataclass
from pm.host.application import Application
from workflows.memory_consolidation.artifact_consolidation import Consolidator
from pm_workflows.working_target import WorkingEnvironment, WorkingTarget
from pm.llm.workflow_sessions import WorkflowModels
from pm.memory.bash_view import MemoryBashEnvironment
from pm.runs.role_runtime import PMWorkflowRuntime
from workflows.main_cognition.runtime import CognitionRuntime
from typing import TYPE_CHECKING, Callable

from pydantic import BaseModel, JsonValue, ValidationError

from pm.bus.envelopes import Envelope, new_envelope, new_id
from pm import shard_constants
from pm.context_render.identity import capture_identity
from pm.context_render.window import (
    PublicLine, ShardContextCandidates, ShardContextRequest, native_private_feature,
)
from pm.constants import (
    CCQ_LENGTH, CSM_RECENT_DIALOGUE_TURNS, CYCLE_RETRY_DELAY_SECONDS, CYCLE_RETRY_MAX_DELAY_SECONDS,
)
from pm.llm.stage_model import LazyStageModel
from pm.host.mcp_listeners import McpServerDescriptor
from workflows.main_cognition.retrieval_query import QueryRewrite, QueryRewriter
from pm.llm.concurrency import InferenceAdmission, InferenceRole, inference_role
from pm.memory.dependencies import SourceDependency, capture_source
from pm.llm.http_client import ModelError
from pm.llm.prompt_encoding import TurnInput
from pm.memory.snapshot import GhostCancelled, Snapshot
from pm.memory.observations import ChoiceView, latest_screenshot
from workflows.main_cognition.run_outcomes import include_outcomes, managed_history, partner_runs, recent_runs
from pm.memory.read_scope import ReadScope
from pm.memory.store import MemoryStore
from pm.memory.write_batch import WriteBatch
from pm.records.base import Provenance, RecordBase, RecordScope
from pm.records.media import RecordImage, image_ids, record_media
from pm.records.codelet_records import AffectMeta, CodeletPercept, Structure
from pm.records.cognitive_records import ExpectationRecord
from pm.records.cycle_records import ActionDispatchRef, BroadcastRef
from pm.records.cycle_state import CycleState
from pm.records.mental_state import PersonalityProfile, features_to_history
from pm.records.workspace import SELF_SHARD, ShardKey
from pm.records.enums import ActionType, FeatureType, InterlocusType, SourceKind
from pm.records.lineage import RecordLineage
from pm.records.global_workspace import CodeletRunRef, CycleTrace, GwtTurnRecord, PathwayBoostRef
from pm.records.memory_records import ActionSchemaRecord, Feature, new_feature
from pm.runs.workflow_module import CognitiveWorkflow
from workflows.cognitive_control.schemas import MentalPlan
from workflows.inference_settings import REASONING
from workflows.main_cognition.action_request import partner_key, request_shards
from workflows.main_cognition.catalogue import WorkflowCatalogue
from workflows.main_cognition.codelet_agent import CodeletAgent
from workflows.input_triage.schemas import InputSourcePayload
from workflows.main_cognition.csm_view import record_view
from workflows.main_cognition.cycle_work import CycleRequest, CycleWork, provisional_tick
from workflows.main_cognition.experience import consolidate_cycle, update_beliefs
from workflows.main_cognition.entity_shards import add_entity_context_records, reserve_entity_context
from workflows.main_cognition.entity_updates import (
    EntityActionMetadata, EntityActionReconsideration, MainEntityUpdates, TerminalReconsideration,
    prepare_entity_beliefs, prepare_perspective_revisions,
)
from workflows.entity_context.owner import EntityContextOwner, active_claims
from workflows.entity_context.projection import EntityContextChanged, project_entity_context, validate_entity_context
from workflows.entity_context.schemas import EntityContextProposal, EntityProjectionQuery, EntityUpdateResult
from workflows.main_cognition.expectations import SOURCE_REF as EXPECTATION_SOURCE
from workflows.inner_thought.expectations import guard_effect, prediction_tick
from workflows.main_cognition.expectations import concurrent_resolution, is_observed, offered_expectations
from workflows.main_cognition.interval_review import build_interval_review
from workflows.public_speech.speech_slip import STIMULUS_KIND as SLIP_STIMULUS, pending_slips
from workflows.main_cognition.needs_history import capture_history, capture_purpose_source, guard_needs_record, review_versions
from pm.llm.structured import ModelFormatError
from pm.llm.completion import AnswerAttemptsExhausted
from workflows.main_cognition.phases.codelets import RECOMMENDATION
from workflows.main_cognition.phases.commit import wait_request
from workflows.main_cognition.phases.intake import group_key
from workflows.main_cognition.schemas import (
    ActionDispatch,
    ActionMetadata,
    ActionRequest,
    FocusProposalRef,
    GoalChange,
    GoalRecordView,
    ManagedRunView,
    MemoryCandidate,
    MentalProposal,
    RecordView,
    ShardStream,
    Stimulus,
    WorkflowOption,
)
from workflows.main_cognition.story_prefix import shard_label
from workflows.main_cognition.cycle_commits import (
    active_goal_texts, active_intentions, apply_appraisal, apply_goal_changes,
)
from workflows.public_speech.minecraft_history import MinecraftHistorySelection, select_minecraft_history
from workflows.public_speech.public_context import build_public_context
from workflows.public_speech.dependencies import (
    PartnerFrontierChanged, capture_conversation_frontier, is_public_player_dialogue,
)
from workflows.public_speech.situational_guidance import SituationalGuidance, build_situational_guidance

if TYPE_CHECKING:
    # The embedding service loads model configuration on first use. Import it
    # only for annotations, so module import stays free of that work.
    from pm.memory.embeddings import EmbeddingService
    from workflows.cognitive_control.host import CognitiveControl


ACTION_BY_NAME = {member.value: member for member in ActionType}




class WorkflowEventPayload(BaseModel):
    """Fields read from workflow telemetry. Only the supervisor supplies a durable event ID."""

    run_id: str = ""
    event_id: str = ""
    question: str = ""
    workflow_name: str = ""
    event: str = ""
    detail: str = ""
    message: str = ""
    artifact_path: str = ""
    executed_at: str | None = None


class KnoxelPayload(BaseModel):
    """The record reference of a data message. Some topics carry none."""

    knoxel_id: int | None = None


def _capabilities(ghost: MemoryStore) -> list[str]:
    return [str(item) for item in ghost.ghost_config.supported_capabilities]


def _state_summary(ghost: MemoryStore) -> str:
    """Return the summary of the newest broadcast, or an empty text before the first one."""
    turns = ghost.read_workspace_turns()
    if not turns:
        return ""
    return turns[max(turns)].summary


def dialogue_partner(feature: Feature, entity_ids: dict[str, int], user_entity_id: int | None,
                     self_entity_id: int | None) -> int | None:
    """Return the entity that the companion talks with in one dialogue line.

    Incoming messages can name the companion as listener. Only outgoing
    messages are grouped by their listener. Archived outgoing messages
    without a listener belong to the original user conversation.
    """
    speaker = feature.entity_id or (entity_ids[feature.source] if feature.source in entity_ids else 0)
    if speaker and speaker == self_entity_id:
        return feature.addressee_entity_id or user_entity_id
    if feature.addressee_entity_id and feature.addressee_entity_id != self_entity_id:
        return None
    return speaker or None


def reconsidered_conversation(view: Snapshot, conversation: ConversationContext,
                              sources: list[RecordBase]) -> ConversationContext:
    """Offer an unsent reply's recent turns without appraising the input twice.

    A quick follow-up can overtake a turn that triage did not turn into a
    durable question. Only the deferred speech's own targets qualify. Leave
    tracked questions to the conversation projection so that withdrawing one
    cannot bring it back through its old action.
    """
    if conversation.quiet_source_id is not None:
        return conversation
    pending: set[int] = set()
    for source in sources:
        if "entity_action_reconsideration" not in source.metadata:
            continue
        prior = EntityActionMetadata.model_validate(source.metadata).entity_action_reconsideration.request
        if (prior.action_origin != "main" or prior.conversation_frontier is None
                or prior.partner_entity_id != conversation.partner_entity_id
                or conversation.scope not in prior.conversation_frontier.scopes):
            continue
        targets = {item.knoxel_id for item in prior.stimuli if item.kind == "user.input"}
        if prior.answer_ids is not None:
            targets = set(prior.answer_ids)
        for shard in prior.shards:
            previous = shard.shard.conversation
            if previous is not None:
                targets.difference_update(previous.matters)
        pending.update(targets)
    if not pending:
        return conversation
    carried = tuple(key for key in conversation.recent_dialogue_ids
                    if key in pending and key not in conversation.matters
                    and view.get(key).metadata.get("exchange_status") == "pending")
    return conversation.model_copy(update={"reconsidered_turn_ids": carried})  # pm-lint: allow PM005 -- immutable exchange


def seconds_since_user_input(ghost: MemoryStore, exclude_ids: Iterable[int]) -> float | None:
    """Return seconds since the newest earlier user message, or None.

    The current batch's own messages are excluded; otherwise every message
    would measure an idle time of zero.
    """
    user = ghost.get_user_name()
    excluded = {int(item) for item in exclude_ids}
    times = [knoxel.timestamp_world_begin for knoxel in ghost.all_features
             if knoxel.feature_type == FeatureType.Dialogue and knoxel.source == user
             and int(knoxel.id) not in excluded]
    if not times:
        return None
    return max(0.0, (vclock.utcnow() - max(times)).total_seconds())


@dataclass(frozen=True, slots=True)
class MainCognitionOptions:
    workflow_catalogue: tuple[WorkflowOption, ...] = ()
    embedding_config_path: str | Path | None = None
    ghost_backups: bool = False
    codelet_definitions: str | Path | None = None
    workflow_models: WorkflowModels | None = None
    codelet_embeddings: EmbeddingService | None = None


@dataclass(frozen=True, slots=True)
class MainRetrieval:
    matches: tuple[MemoryCandidate, ...]
    trace: RetrievalTrace


class MainCogLoop(CognitiveWorkflow):
    """Real cognitive parent: one typed phase sequence, committed GWT, typed dispatches.

    The workflow owns the phase order and the dispatch ids. This module owns
    the bus and the store: it builds one typed request from the batch,
    commits one GWT turn, cycle state, subjective
    experience, and action schema with its expectations per released
    dispatch in one write batch, then publishes ``action.request`` targeted
    at each dispatch's workflow name. Each action carries the correlation of
    its stimulus group, so the groups of one batch keep separate exchanges.
    Rejected dispatches publish an explicit receipt and never an action.

    The application sets ``cognitive_control``, ``release_private_results``,
    ``capability_provider``, and ``retrieval_query_provider`` after
    construction. Each stays None when the application does not use it.
    """

    ghost: MemoryStore
    WORKFLOW_NAME = "main_cognition"
    inference_admission: InferenceAdmission | None = None
    DATA_TOPICS = frozenset({
        "user.input", "thought.created", "task.telemetry", "workflow.question", "workflow.event",
        "system.lifecycle",
        "minecraft.world", "environment.event",
        "cognition.wake", "interaction.reconsider",
        "entity.action_reconsider",
    })

    def __init__(self, module_id: str, application: Application,
                 tick_seconds: float | None, *, ghost: MemoryStore, working_target: WorkingTarget,
                 workflow: Path,
                 runtime_root: Path, stage_model: LazyStageModel,
                 options: MainCognitionOptions, consolidator: Consolidator) -> None:
        super().__init__(module_id, application, tick_seconds, ghost=ghost,
            working_target=working_target, workflow=workflow, tools_factory=None,
            runtime_root=runtime_root, stage_model=stage_model, workflow_models=options.workflow_models)
        self.consolidator = consolidator
        self.memory_work_reader = MemoryWorkReader()
        self.codelet_embeddings = options.codelet_embeddings
        workflow_catalogue = options.workflow_catalogue
        embedding_config_path = options.embedding_config_path
        ghost_backups = options.ghost_backups
        codelet_definitions = options.codelet_definitions
        self.ghost_backups: bool = ghost_backups
        # The codelet definitions are a workflow resource. ``None`` selects
        # codelets_literal.yaml; a gate or persona can name another file.
        self.codelet_definitions = str(codelet_definitions) if codelet_definitions else ""
        # Configuration supplies the action space. The decide phase uses its
        # default action space when this list is empty.
        self.workflow_catalogue = list(workflow_catalogue)
        # An optional provider rebuilds the action space at each cycle, for
        # example with the MCP tools that are reachable now. Only the route
        # prompt renders the descriptions.
        self.workflow_catalogue_owner: WorkflowCatalogue | None = None
        self.embedding_config_path = embedding_config_path
        self._embeddings = None
        self._cancelled_invocation_id: str | None = None
        self.invocation_id: str | None = None
        self.cognitive_control: CognitiveControl | None = None
        self.release_private_results: Callable | None = None
        self.capability_owner: CapabilitySnapshotOwner | None = None
        self.retrieval_query_provider: QueryRewriter | None = None
        # Per-batch state. ``prepare_input`` sets it and ``publish_output``
        # reads it for the same invocation.
        self._event_stimuli: dict[str, tuple[int | None, str, str]] = {}
        self._stimulus_ids: list[int] = []
        self._stimulus_revisions: dict[int, int] = {}
        self._stimulus_dependencies: dict[int, SourceDependency] = {}
        self._focus_family_revisions: dict[int, int] = {}
        self._focus_source_revisions: dict[int, int] = {}
        self._batch_correlation = ""
        self._memory_view: Snapshot | None = None
        self._control_generation = 0
        self._private_only = False
        self._critical_interrupted = threading.Event()
        self._active_batch: list[Envelope] = []
        self._active_batch_committed: bool = False
        self.interaction_enabled: bool = False
        self.entity_context_owner: EntityContextOwner | None = None
        self._published_entity_reconsiderations: set[int] = set()

    def create_runtime(self, environment: WorkingEnvironment, proposal_batch: WriteBatch | None,
                       descriptors: dict[str, McpServerDescriptor] | None) -> PMWorkflowRuntime:
        if not isinstance(environment, MemoryBashEnvironment):
            raise TypeError("Main cognition requires a frozen memory environment.")
        base = super().create_runtime(environment, proposal_batch, descriptors)
        agent = CodeletAgent(self.ghost, environment, self.codelet_embeddings, self.run_stop)
        return CognitionRuntime(environment=base.environment, stop_event=base.stop_event, tools=base.tools,
            propagate_python_errors=base.propagate_python_errors, agent_model=base.agent_model,
            mcp_servers=base.mcp_servers, child_factory=base.child_factory,
            classification_models=base.classification_models, classification_session=base.classification_session,
            model_session=base.model_session, embedding_service=base.embedding_service,
            memory_store=self.ghost, codelet_agent=agent)

    def prioritize_critical(self, source_ids: set[int]) -> None:
        """Interrupt older full cognition and retain its unaccepted causes.

        The independent classifier calls this after its assessment is durable.
        A source already in the active batch does not cancel its own cycle.
        """
        with self.ghost.lock:
            if not self._active_batch or self._active_batch_committed:
                return
            current_sources = {KnoxelPayload.model_validate(item.payload).knoxel_id
                               for item in self._active_batch if item.topic == "user.input"}
            if source_ids.issubset(current_sources):
                return
            self._critical_interrupted.set()
            self.run_stop.set()

    def cancel_run(self) -> None:
        """Cancel this invocation and prevent a format retry for the same request."""
        self._cancelled_invocation_id = self.invocation_id
        super().cancel_run()

    def accepts(self, envelope: Envelope) -> bool:
        if envelope.topic == "workflow.question" and envelope.kind == "telemetry":
            return envelope.target in {None, self.module_id}
        return super().accepts(envelope)

    def deliver(self, envelope: Envelope) -> None:
        """Record external wake causes before queueing the next cognition cycle."""
        if self.cognitive_control is not None:
            self.cognitive_control.observe(envelope)
        super().deliver(envelope)

    def handle_batch(self, batch: list[Envelope]) -> None:
        """Hold foreground priority through the cycle and its reply dispatch."""
        # Requeued causes join newer input. Chronological user stimuli keep
        # group correlation and action attribution on the latest message.
        batch = list(batch)
        user_positions = [index for index, item in enumerate(batch) if item.topic == "user.input"]
        user_envelopes = [batch[index] for index in user_positions]
        if len(user_envelopes) > 1:
            ids = [InputSourcePayload.model_validate(item.payload).knoxel_id for item in user_envelopes]
            order = self.ghost.snapshot(ids, capture=False)
            ranked = sorted((order.commit_order(key), index) for index, key in enumerate(ids))
            user_envelopes = [user_envelopes[index] for _, index in ranked]
        for index, envelope in zip(user_positions, user_envelopes, strict=True):
            batch[index] = envelope
        with self.ghost.lock:
            self._critical_interrupted.clear()
            self._active_batch = batch
            self._active_batch_committed = False
        try:
            self._handle_priority_batch(batch)
        finally:
            with self.ghost.lock:
                replay = self._critical_interrupted.is_set() and not self.stop_event.is_set()
                self._active_batch = []
            if replay:
                for envelope in batch:
                    # Identity keeps one pending-input cause.
                    self.deliver(envelope)
                self.bus.put(new_envelope(self.module_id, "telemetry", "cycle.preempted", "",
                    {"source_ids": [item.payload["knoxel_id"] for item in batch if item.topic == "user.input"],
                     "reason": "Critical input requires a fresh combined cycle."}))

    def _handle_priority_batch(self, batch: list[Envelope]) -> None:
        """Honor a wait and reject obsolete private stimuli before inference."""
        control = self.cognitive_control
        original = batch
        if control is not None:
            user_source_ids = [KnoxelPayload.model_validate(item.payload).knoxel_id
                               for item in batch if item.topic == "user.input"]
            if not control.wait_for_triage(user_source_ids, self.stop_event):
                return
            batch, self._control_generation = control.admit(batch)
            if not batch:
                control.release_wakes(original)
                if self.release_private_results is not None:
                    self.release_private_results(original)
                return
        self._private_only = bool(batch) and all(item.topic == "thought.created" for item in batch)
        try:
            role = InferenceRole.Critical if control is not None and control.reconsideration_required() else InferenceRole.Cognition
            with inference_role(role):
                self._handle_awake_batch(batch)
        except GhostCancelled:
            if not (self._critical_interrupted.is_set() or
                    control is not None and self._private_only
                    and self._control_generation != control.generation):
                raise
        finally:
            if control is not None and not self._critical_interrupted.is_set():
                control.release_wakes(original)
            if self.release_private_results is not None and not self._critical_interrupted.is_set():
                self.release_private_results(original)

    def _handle_awake_batch(self, batch: list[Envelope]) -> None:
        """Retry rejected model formats and revision conflicts without speech.

        A concurrent commit can invalidate the cycle's proposal. Each retry
        opens a new view and keeps the original causes until acceptance or cancellation.
        Exhausted format repairs retain a diagnostic and retry the same batch
        after a delay that doubles from CYCLE_RETRY_DELAY_SECONDS up to
        CYCLE_RETRY_MAX_DELAY_SECONDS. A completion that the provider failed,
        filtered, cut off, or left empty (``ModelError``, for example
        ``ProviderCompletionError``) is outside our control and gets the same
        whole-cycle retry: the A19F step 11 gate lost two cycles to such
        completions. No partial text of it is used.
        Cancellation stops retries. Ordinary Python errors propagate.
        """
        from pm.memory.snapshot import GhostConflict
        self._event_stimuli = {}
        attempt = 0
        format_rejections = 0
        delay = CYCLE_RETRY_DELAY_SECONDS
        while not self.stop_event.is_set():
            try:
                if self._critical_interrupted.is_set():
                    return
                super().handle_batch(batch)
                return
            except (ModelFormatError, ModelError) as error:
                diagnostic = {"invocation_id": self.invocation_id, "error_type": type(error).__name__,
                              "reason": format_error(error), "traceback": traceback.format_exc()}
                path = self.runtime_root / "kernel" / self.invocation_id / "model-output-rejection.json"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(diagnostic, indent=2), encoding="utf-8")
                self.bus.put(new_envelope(self.module_id, "telemetry", "cycle.rejected",
                    batch[0].correlation_id if batch else "",
                    {key: value for key, value in diagnostic.items() if key != "traceback"}))
                if isinstance(error, ModelFormatError):
                    format_rejections += 1
                    assert self.stage_model is not None
                    if format_rejections >= self.stage_model.connection.io.validation_attempts:
                        raise AnswerAttemptsExhausted("", "Main cognition exhausted its format retries.") from error
                # No report reached publication. Retain the original input and
                # its event records while the next invocation reads fresh state.
                # A failed parallel call sets run_stop to join its siblings.
                # Only an explicit run cancellation or module stop ends retry.
                # The same model often repeats the same mistake. A growing
                # delay stops a fast loop of model calls and run directories.
                if (self.stop_event.wait(delay)
                        or self._cancelled_invocation_id == self.invocation_id):
                    return
                delay = min(delay * 2, CYCLE_RETRY_MAX_DELAY_SECONDS)
            except GhostConflict as error:
                if self._active_batch_committed:
                    raise
                attempt += 1
                path = self.runtime_root / "kernel" / self.invocation_id / "commit-conflict.json"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps({"attempt": attempt, "source_ids": list(self._stimulus_ids),
                    "reason": str(error), "traceback": traceback.format_exc()}, indent=2), encoding="utf-8")
                self.bus.put(new_envelope(self.module_id, "telemetry", "cycle.conflict",
                    batch[0].correlation_id if batch else "",
                    {"attempt": attempt, "reason": str(error)}))
                if self.stop_event.is_set() or self.run_stop.is_set():
                    return
                if attempt > 1 and self.stop_event.wait(delay):
                    return

    def available_workflow_options(self) -> list[WorkflowOption]:
        if self.workflow_catalogue_owner is None:
            return list(self.workflow_catalogue)
        return self.workflow_catalogue_owner.options()

    def partner_managed_runs(self, partner_entity_id: int | None, scope: RecordScope,
                             view: Snapshot | None = None) -> list[ManagedRunView]:
        """Project recent runs whose original dispatch names this partner."""
        selected = recent_runs(partner_runs(self.ghost, partner_entity_id, scope, view or self.ghost.snapshot(capture=False)))
        return include_outcomes(view, selected, scope) if view is not None else selected

    def can_admit_routine_workflow(self, dispatch: ActionDispatch, partner_entity_id: int | None,
                                   scope: RecordScope) -> bool:
        """Check the current workflow policy at the interaction commit boundary.

        The caller holds the store lock and validates the interaction's source,
        accepted intentions, and critical epoch before asking for admission.
        """
        catalogue = self.workflow_catalogue_owner
        expected = ActionType.ToolCall if dispatch.workflow_name == "assistant" else ActionType.ToolCallAndReply
        if (catalogue is None or dispatch.action_type != expected.value
                or dispatch.status != "dispatched" or not dispatch.correlation_id
                or dispatch.presentation.mode != "candid" or dispatch.depends_on or dispatch.requires_completed):
            return False
        args = dispatch.arguments
        if {"parent_correlation", "request_id"}.intersection(args.model_extra or {}):
            return False
        if catalogue.dispatch_refusal(dispatch, []) is not None:
            return False
        if dispatch.workflow_name == "self_management":
            if args.operation not in {"status", "update", "terminate"} or not args.run_id:
                return False
            for run in self.partner_managed_runs(partner_entity_id, scope):
                if run.run_id != args.run_id or run.workflow_name is None:
                    continue
                if args.operation == "update" and (not run.updates_open or run.state not in {"accepted", "running", "waiting_for_input"}):
                    return False
                spec = catalogue.supervisor.workflows.get(run.workflow_name)
                return spec is not None and spec.routine_start
            return False
        spec = catalogue.supervisor.workflows.get(dispatch.workflow_name)
        return (spec is not None and spec.routine_start
                and args.operation in {"", "start"} and not args.run_id and not args.workflow_name)

    def _retrieve(self, stimuli: list[Stimulus], memory_view: Snapshot,
                  sources: list[RecordBase]) -> MainRetrieval:
        """Retrieve memory candidates for the stimuli by embedding.

        Returns the candidates and the retrieval trace of ``pm.memory``. The
        trace stays an opaque mapping. The cycle stores it in record metadata.
        A user message first goes through the query rewrite provider, when the
        application supplies one.
        """
        # A late auxiliary result keeps its original basis and turn number.
        # Only the producer sequence orders it against a different basis.
        # Host events created after capture can lie outside this frozen grant.
        order = memory_view
        if any(source.id not in memory_view.revisions for source in sources):
            order = self.ghost.snapshot([source.id for source in sources], capture=False)
        through_sequence = max((order.commit_order(source.id).sequence for source in sources), default=None)
        scopes = {(item.scope.reality_id, item.scope.frame.value) for item in sources} or None
        if self.embedding_config_path and self._embeddings is None:
            from pm.memory.embeddings import EmbeddingService
            from pm.llm.config import load_config
            self._embeddings = EmbeddingService(load_config(self.embedding_config_path).embedding)
        original_query = "\n".join(item.text for item in stimuli)
        if self.retrieval_query_provider is not None and any(item.source == "user_input" for item in stimuli):
            rewrite = self.retrieval_query_provider.rewrite(original_query, self.run_stop)
        else:
            rewrite = QueryRewrite(query=original_query)
        retrieval = asyncio.run(self.ghost.retrieve_experiences(
            rewrite.query, self._embeddings, view=memory_view,
            scopes=scopes, cancel=self.run_stop,
            recall=RecallPolicy(current_event_ids=frozenset(item.knoxel_id for item in stimuli),
                through_sequence=through_sequence,
                observer_entity_id=self.ghost.get_entity_id(self.ghost.get_companion_name()),
                event_evidence=rewrite.evidence_use == "event"),
        ))
        trace = retrieval.trace
        trace.original_query = original_query
        trace.query_rewrite = rewrite
        return MainRetrieval(retrieval.matches, trace)

    def prepare_input(self, batch: list[Envelope]) -> dict[str, JsonValue]:  # pm-lint: allow PM004 -- workflow envelope serialized from CycleRequest
        """Build the typed cycle request from the batch and committed state.

        Each workflow receipt supplies one stimulus, even if a requeued
        delivery and its replay meet in this batch. The method records the
        revisions read by the cycle so a change can reject a stale commit.
        """
        if self._critical_interrupted.is_set():
            self.run_stop.set()
            raise GhostCancelled("Critical input superseded this invocation before preparation.")
        # The working target owns the frozen permitted view. Materialized host
        # events remain stimuli, but cannot expose concurrent future memory.
        memory_view = self.last_environment.ghost_view
        stimuli: list[Stimulus] = []
        self._stimulus_revisions = {}
        self._stimulus_dependencies = {}
        correlation = ""
        for envelope in batch:
            knoxel_id, text, kind = self._stimulus_from(envelope)
            if knoxel_id is None:
                continue
            if kind in {"workflow.event", "workflow.question"} and knoxel_id in self._stimulus_revisions:
                continue
            source_name = envelope.source
            if envelope.topic == "workflow.event":
                event = WorkflowEventPayload.model_validate(envelope.payload)
                source_name = event.workflow_name or source_name
            stimuli.append(Stimulus(
                knoxel_id=knoxel_id, source=source_name, text=text,
                correlation_id=envelope.correlation_id, kind=kind,
            ))
            # Event records that the host created after the view froze are
            # not in the view. Their revision comes from the store.
            if knoxel_id in memory_view.revisions:
                self._stimulus_revisions[knoxel_id] = memory_view.revisions[knoxel_id]
            else:
                with self.ghost.lock:
                    self._stimulus_revisions[knoxel_id] = self.ghost.revisions[knoxel_id]
            source_view = memory_view if knoxel_id in memory_view.revisions else self.ghost.snapshot({knoxel_id})
            self._stimulus_dependencies[knoxel_id] = capture_source(source_view, knoxel_id, current_head=True)
            if not correlation:
                correlation = envelope.correlation_id
        # A queued task event cannot take the cause of a newer user request.
        # Individual stimuli retain their own correlation for attribution.
        user_correlations = [item.correlation_id for item in stimuli if item.source == "user_input"]
        if user_correlations:
            correlation = user_correlations[-1]
        self._batch_correlation = correlation
        sources: list[RecordBase] = []
        for item in stimuli:
            record = memory_view.get_knoxel_by_id(item.knoxel_id) or self.ghost.get_knoxel_by_id(item.knoxel_id)
            if record is None:
                raise KeyError(f"Missing stimulus source {item.knoxel_id}.")
            sources.append(record)
        self_entity_id = memory_view.entity_id_for_content(self.ghost.get_companion_name(), include_aliases=True)
        for stimulus, source in zip(stimuli, sources, strict=True):
            stimulus.entity_id = self._speaker_entity(stimulus, source, self_entity_id, memory_view)
            stimulus.scope = source.scope
        # A delivered slip can ride an ordinary cycle. It never wakes a worker,
        # borrows an exchange correlation or asks anyone to answer a user again.
        for cue, details in pending_slips(memory_view, {item.scope for item in sources} or {RecordScope()}):
            stimuli.append(Stimulus(knoxel_id=cue.id, source="self", kind=SLIP_STIMULUS, text=cue.content,
                                    entity_id=details.partner_entity_id, scope=cue.scope))
            sources.append(cue)
            self._stimulus_revisions[cue.id] = memory_view.revisions[cue.id]
            self._stimulus_dependencies[cue.id] = capture_source(memory_view, cue.id, current_head=True)
        self._stimulus_ids = [item.knoxel_id for item in stimuli]
        retrieved = self._retrieve(stimuli, memory_view, sources)
        matches = list(retrieved.matches)
        trace = retrieved.trace
        self._memory_view = memory_view

        from workflows.cognitive_control.attention import active_focus, focus_versions
        from workflows.reflection.experiments import effective_inputs
        control = self.cognitive_control
        maximum_focus_bias = control.config.maximum_focus_bias if control is not None else None
        focus = active_focus(self.ghost, maximum_strength=maximum_focus_bias)
        self._focus_family_revisions = focus_versions(memory_view)
        reflection = effective_inputs(memory_view, focus)
        guidance = list(reflection.guidance)
        mental_proposals: list[MentalProposal] = []
        focus_proposals: list[FocusProposalRef] = []
        for source in sources:
            if "mental_plan" not in source.metadata:
                continue
            try:
                plan = MentalPlan.model_validate(source.metadata["mental_plan"])
                goal_changes = [GoalChange.model_validate(item) for item in plan.goal_changes]
            except ValidationError as error:
                # Old generated records can predate validation at the producer.
                # Preserve them as evidence and reject only their proposal.
                self.bus.put(new_envelope(self.module_id, "telemetry", "mental.rejected", correlation,
                    {"record_id": source.id, "reason": format_error(error)}))
                continue
            if plan.disposition != "propose":
                continue
            mental_proposals.append(MentalProposal(
                record_id=source.id, instruction=plan.instruction, summary=plan.summary,
                disposition=plan.disposition, evidence_ids=list(plan.evidence_ids),
                goal_changes=goal_changes))
            if plan.focus is not None:
                advice = plan.focus
                if maximum_focus_bias is not None:
                    advice = advice.model_copy(update={"strength": min(advice.strength, maximum_focus_bias)})
                focus_proposals.append(FocusProposalRef(record_id=source.id, focus=advice))
        # Deliberate recall can introduce sources that a literal stimulus
        # query missed. They remain original, revisioned memory candidates.
        focus_ids: set[int] = set(focus.promote_ids + focus.reduce_ids) if focus is not None else set()
        focus_ids.update(reflection.source_ids)
        for item in mental_proposals:
            focus_ids.update(item.evidence_ids)
        for item in focus_proposals:
            focus_ids.update(item.focus.promote_ids + item.focus.reduce_ids)
        self._focus_source_revisions = {}
        present = {item.knoxel_id for item in matches}
        for key in focus_ids.intersection(present):
            self._focus_source_revisions[key] = memory_view.revisions[key]
        extra_focus = focus_ids.intersection(memory_view.all_knoxels).difference(present, self._stimulus_ids)
        if extra_focus:
            # Deliberate recall can add a missed record, but cannot undo the
            # observer, scope, current-event or attribution restrictions.
            scoped = scoped_records(memory_view, frontier=trace.frontier, through_sequence=trace.through_sequence,
                scopes=set(trace.scopes) if trace.scopes is not None else None,
                record_types=MEMORY_TYPES.union(memory_view.get(key).type.value for key in extra_focus))
            RecallSources().filter(memory_view, scoped, RecallPolicy(current_event_ids=frozenset(self._stimulus_ids),
                observer_entity_id=self_entity_id, event_evidence=trace.query_rewrite is not None
                and trace.query_rewrite.evidence_use == "event"))
            for key in sorted(extra_focus.intersection(scoped.records)):
                self._focus_source_revisions[key] = memory_view.revisions[key]
                matches.append(candidate(memory_view, key, scoped.records[key], reasons=["deliberate mental recall"]))
        previous = self.ghost.latest_main_state(memory_view)
        # The appraise phase computes the EMA mental state from this history.
        # It reads the live store, like ``previous``: the cycle state and the
        # features that produced it come from the same committed ticks.
        with self.ghost.lock:
            history = features_to_history(self.ghost.all_features, self.ghost.all_codelet_percepts)
        source_scopes = {item.scope for item in sources}
        world = max((item for item in memory_view.all_knoxels.values() if isinstance(item, Feature)
                     and item.feature_type == FeatureType.WorldEvent and item.scope in source_scopes
                     and item.metadata.get("origin") == "minecraft.world"),
                    key=lambda item: (item.timestamp_world_begin, item.id), default=None)
        capabilities = self.capability_owner.snapshot() if self.capability_owner is not None else None
        public = build_public_context(self.ghost, ActionRequest(stimuli=stimuli), capabilities=capabilities)
        user_entity_id = memory_view.entity_id_for_content(self.ghost.get_user_name(), include_aliases=True)
        keys = [group_key(item, CycleRequest(user_entity_id=user_entity_id)) for item in stimuli]
        group_entities = sorted({int(key.ref) for key in keys if key.kind == "entity"})
        entity_names = {entity_id: memory_view.get_entity_name(entity_id)
                        for entity_id in group_entities}
        cycle_time = vclock.utcnow()
        # A self or workflow group can reach out to the configured user.
        # An unrelated speaker alone gives no access to that relationship.
        guidance_scopes: dict[int, list[RecordScope]] = {}  # pm-lint: allow PM004 -- scopes by actual group recipient
        for key, source in zip(keys, sources, strict=True):
            recipient = int(key.ref) if key.kind == "entity" else user_entity_id
            if recipient is not None and source.scope not in guidance_scopes.get(recipient, ()):
                guidance_scopes.setdefault(recipient, []).append(source.scope)
        situational_guidance = [build_situational_guidance(memory_view, as_of_utc=cycle_time,
            companion_name=self.ghost.get_companion_name(), user_name=self.ghost.get_user_name(),
            partner_entity_id=entity_id, supported_capabilities=self.ghost.ghost_config.supported_capabilities,
            scopes=tuple(scopes)) for entity_id, scopes in sorted(guidance_scopes.items())]
        # The previous accepted main state holds the review frontier. A cycle
        # that is not accepted leaves it unchanged, so the next one re-reads
        # the same interval.
        interval_review = build_interval_review(memory_view,
            after_record_id=previous.interval_reviewed_through if previous is not None else None,
            after_sequence=previous.interval_reviewed_sequence if previous is not None else None,
            pending_action_ids=previous.interval_pending_action_ids if previous is not None else ())
        observed_stimulus_ids = self._observed_stimulus_ids(memory_view, stimuli, sources)
        open_expectations = offered_expectations(memory_view, tuple(observed_stimulus_ids))
        known = [shard.key for shard in previous.workspace.all_shards()] if previous is not None else [SELF_SHARD]
        # The user's shard always gets a tail, so a reply to the user after a
        # thought or a workflow event still reads the latest dialogue.
        user_key = [ShardKey(kind="entity", ref=str(user_entity_id))] if user_entity_id is not None else []
        window_request = ShardContextRequest(
            companion_name=self.ghost.get_companion_name(), user_name=self.ghost.get_user_name(),
            main_tick=previous.tick_id if previous is not None else None, as_of_utc=cycle_time,
            scopes=tuple(dict.fromkeys(source.scope for source in sources)) or (RecordScope(),),
            excluded_ids=frozenset(self._stimulus_ids))
        candidates = ShardContextCandidates.read(memory_view, window_request)
        window = candidates.capture()
        screenshot = latest_screenshot(memory_view, window_request, capabilities.camera if capabilities else None)
        # A speaker can appear through recall, a recent line or a retained
        # workspace item even when the new stimulus concerns a different task.
        recent_dialogue = [line.record_id for line in candidates.dialogue[-CSM_RECENT_DIALOGUE_TURNS:]]
        relevant = {line.record_id for line in window.dialogue}
        relevant.update(recent_dialogue)
        relevant.update(item.knoxel_id for item in matches)
        if previous is not None:
            relevant.update(previous.csm.items)
            relevant.update(previous.workspace.item_ids())
        audiences = {key: set(scopes) for key, scopes in guidance_scopes.items()}
        for line in candidates.dialogue:
            if line.partner_id is not None and line.record_id in relevant:
                audiences.setdefault(line.partner_id, set()).add(line.scope)
        partner_identity_scopes = {key: tuple(scope for scope in window_request.scopes if scope in allowed)
                                   for key, allowed in audiences.items()}
        identity = capture_identity(memory_view, audience=window_request,
            character_card=self.ghost.ghost_config.character_card_story,
            partner_scopes=partner_identity_scopes)  # pm-lint: allow PM005 -- scopes indexed by partner ID
        narrative_ids = identity.narrative_ids()
        conversation_audience = window_request.model_copy(update={"excluded_ids": frozenset()})  # pm-lint: allow PM005 -- include current stimuli in the typed grant
        conversations: list[ConversationContext] = []
        for partner_id, partner_scopes in sorted(guidance_scopes.items()):
            for scope in partner_scopes:
                conversation = conversation_context(memory_view, partner_entity_id=partner_id,
                    scope=scope, audience=conversation_audience)
                conversations.append(reconsidered_conversation(memory_view, conversation, sources))
        dialogue = candidates.dialogue
        # Older cycles or an explicit recall can bring in a rejected branch
        # independently of the current native tail. Apply the same boundary
        # before any compiler can present it as a remembered thought.
        eligible_dialogue = {line.record_id for line in dialogue}
        inspected = {match.knoxel_id for match in matches}
        if previous is not None:
            inspected.update(previous.workspace.item_ids())
            inspected.update(previous.csm.items)
        excluded: set[int] = set()
        for record_id in inspected:
            record = memory_view.get(record_id)
            if not isinstance(record, Feature):
                continue
            if record.feature_type == FeatureType.Dialogue and record_id not in eligible_dialogue:
                excluded.add(record_id)
            elif record.feature_type in (FeatureType.Thought, FeatureType.InnerMonologue):
                if (not window_request.visible(record)
                        or not native_private_feature(record, window_request.companion_name, self_entity_id)):
                    excluded.add(record_id)
        matches = [match for match in matches if match.knoxel_id not in excluded]
        if previous is not None:
            previous = deepcopy(previous)
            for record_id in excluded:
                previous.csm.items.pop(record_id, None)
            for shard in previous.workspace.all_shards():
                shard.items = [item for item in shard.items if item.record_id not in excluded]
        streams = self._streams(memory_view, list(dict.fromkeys([*known, *user_key, *keys])),
                                window_request, dialogue)
        workspace_ids = ([*previous.workspace.item_ids(), *previous.workspace.tail_ids()]
                         if previous is not None else [])
        extra = [*window.source_ids, *narrative_ids, *workspace_ids, *(key for stream in streams for key in stream.record_ids),
                 *(key for context in conversations for key in context.reconsidered_turn_ids),
                 *(int(item.id) for item in active_intentions(memory_view)[:8]),
                 *(item.record_id for item in open_expectations)]
        if world is not None:
            extra.append(world.id)
        records = self._record_views(memory_view, sources, matches, previous, [*extra, *recent_dialogue])
        for line in dialogue:
            if line.record_id in records:
                records[line.record_id].dialogue_partner_id = line.partner_id
                if line.partner_id is not None and line.partner_id not in entity_names:
                    entity_names[line.partner_id] = memory_view.get_entity_name(line.partner_id)
        add_entity_context_records(memory_view, records, situational_guidance)
        if previous is not None:
            reserve_entity_context(previous.workspace, records, situational_guidance, tick=previous.tick_id)
        interaction_sources: list[int] = []
        task_sources: set[int] = set()
        accepted_main = any(turn.slot_id == "main" for turn in memory_view.gwt_turns.values())
        if control is not None and self.interaction_enabled:
            user_sources = [stimulus.knoxel_id for stimulus in stimuli if stimulus.source == "user_input"]
            task_sources = control.routine_task_sources(user_sources)
        if control is not None and accepted_main and self.interaction_enabled:
            ordinary_groups: dict[ShardKey, list[int]] = {}
            main_groups: set[ShardKey] = set()
            grouping = CycleRequest(user_entity_id=user_entity_id)
            for stimulus in stimuli:
                if stimulus.knoxel_id in task_sources:
                    continue
                key = group_key(stimulus, grouping)
                assessment = control.triage_result([stimulus.knoxel_id]) if stimulus.source == "user_input" else None
                if assessment is not None and assessment.items[0].category != "Critical":
                    ordinary_groups.setdefault(key, []).append(stimulus.knoxel_id)
                elif assessment is not None and assessment.items[0].category == "Critical":
                    main_groups.add(key)
            for key, source_ids in ordinary_groups.items():
                if key not in main_groups:
                    interaction_sources.extend(source_ids)
        required_image_ids: set[str] = set()
        for record in records.values():
            required_image_ids.update(image_ids(record.content))
        for stimulus in stimuli:
            required_image_ids.update(image_ids(stimulus.text))
        captured_images: dict[str, RecordImage] = {}
        for source_record in memory_view.all_knoxels.values():
            for image in record_media(source_record).images:
                if image.id in required_image_ids:
                    captured_images[image.id] = image.model_copy(deep=True)
        missing_images = required_image_ids - captured_images.keys()
        if missing_images:
            raise ValueError(f"Main cognition frozen input references missing images: {sorted(missing_images)}")
        available_workflows = self.available_workflow_options()
        memory_work = None
        if any(option.name == "memory_reconsolidation" for option in available_workflows):
            memory_work = self.memory_work_reader.assess(memory_view, source_scopes, cycle_time)
        runs = managed_history(self.ghost, memory_view)
        histories: list[MinecraftHistorySelection] = []
        for stimulus in stimuli:
            if stimulus.source == "user_input" and stimulus.knoxel_id in memory_view.revisions:
                allowed_runs = frozenset(run.run_id for run in runs if run.run_id and run.audience_id is not None
                                         and run.audience_id == stimulus.entity_id and run.authority_scope == stimulus.scope)
                history_selection = select_minecraft_history(memory_view, stimulus.knoxel_id, allowed_runs)
                if history_selection is not None:
                    histories.append(history_selection)
        request = CycleRequest(
            minecraft_histories=tuple(histories),
            conversations=tuple(conversations),
            images=tuple(captured_images[key] for key in sorted(captured_images)),
            interaction_source_ids=interaction_sources,
            workflow_request_source_ids=sorted(task_sources),
            run_id=self.invocation_id or "",
            correlation_id=correlation,
            companion_name=self.ghost.get_companion_name(),
            user_name=self.ghost.get_user_name(),
            user_entity_id=user_entity_id,
            self_entity_id=self_entity_id,
            entity_names=entity_names,
            state_summary=_state_summary(self.ghost),
            previous_state=previous,
            cycle_time=cycle_time,
            memory_work=memory_work,
            state_history=history,
            appraised_partner_input_ids=sorted({source_id for state in self.ghost.read_cycles()
                if state.tick_id in memory_view.gwt_turns
                and memory_view.gwt_turns[state.tick_id].slot_id == "main"
                for source_id in state.claimed_ids()} & {item.knoxel_id for item in stimuli}),
            personality=PersonalityProfile.init_from_vector(self.ghost.ghost_config.personality_profile),
            active_goals=active_goal_texts(memory_view)[:8],
            stimuli=stimuli,
            early_triage=control.triage_result([item.knoxel_id for item in stimuli if item.source == "user_input"])
                         if control is not None else None,
            memory_candidates=matches,
            memory_trace=trace,
            active_focus=focus,
            focus_proposals=focus_proposals,
            mental_proposals=mental_proposals,
            reflection_guidance=guidance,
            wait_default_seconds=control.config.wait_seconds if control is not None else 1800,
            post_reply_seconds=control.config.post_reply_seconds if control is not None else 0.0,
            latest_body_observation_id=world.id if world else None,
            latest_body_observation=(f"Last observed at {world.timestamp_world_begin} [source {world.id}]: {world.content[:1200]}"
                                     if world else ""),
            runtime_orientation=capabilities.runtime_orientation if capabilities else "",
            capabilities=_capabilities(self.ghost),
            available_workflows=available_workflows,
            public_context=public,
            situational_guidance=situational_guidance,
            managed_runs=include_outcomes(memory_view, recent_runs(runs)),
            stimulus_revisions=dict(self._stimulus_revisions),
            active_goal_records=[
                GoalRecordView(knoxel_id=int(item.id), text=str(item.content),
                               revision=int(memory_view.revisions[int(item.id)]))
                for item in active_intentions(memory_view)[:8]
            ],
            seconds_since_user_input=seconds_since_user_input(self.ghost, self._stimulus_ids),
            character_card=self.ghost.ghost_config.character_card_story,
            codelet_definitions=self.codelet_definitions,
            records=records,
            recent_dialogue_ids=recent_dialogue,
            narrative_ids=narrative_ids,
            identity=identity,
            streams=streams,
            shard_window=window,
            latest_screenshot=screenshot,
            choice_view=ChoiceView.preview_of(memory_view, screenshot) if screenshot else None,
            open_expectations=open_expectations,
            observed_stimulus_ids=observed_stimulus_ids,
            interval_review=interval_review,
        )
        request.needs_history = capture_history(request, memory_view, sources)
        return request.model_dump(mode="json")

    def _speaker_entity(self, stimulus: Stimulus, source: RecordBase,
                        self_entity_id: int | None, memory_view: Snapshot) -> int | None:
        """Return the entity that spoke a dialogue stimulus, or None.

        Only a dialogue stimulus (kind ``user.input``) has a speaker. The
        feature names its entity, or the entity follows from its source
        name. The companion itself and an unknown speaker give None, so the
        intake phase groups the stimulus by its source as before.
        """
        if stimulus.kind == "interaction.reconsider":
            from workflows.interaction.schemas import InteractionMetadata
            receipt = InteractionMetadata.model_validate(source.metadata).interaction_receipt
            return receipt.dependencies.partner_entity_id
        if stimulus.kind == "entity.action_reconsider":
            return EntityActionMetadata.model_validate(source.metadata).entity_action_reconsideration.request.partner_entity_id
        if stimulus.kind != "user.input":
            return None
        entity_id = source.entity_id or memory_view.entity_id_for_content(source.source, include_aliases=True)
        return None if entity_id is None or entity_id == self_entity_id else int(entity_id)

    def _observed_stimulus_ids(self, memory_view: Snapshot, stimuli: list[Stimulus],
                               sources: list[RecordBase]) -> list[int]:
        """Return the stimuli that report an observed event (B07 decision D3 a).

        A host event created after the view froze is classified with a view
        of its own record.
        """
        observed: list[int] = []
        for stimulus, source in zip(stimuli, sources, strict=True):
            in_view = stimulus.knoxel_id in memory_view.revisions
            role_view = memory_view if in_view else self.ghost.snapshot({stimulus.knoxel_id}, capture=False)
            if is_observed(role_view, source):
                observed.append(stimulus.knoxel_id)
        return observed

    def _streams(self, memory_view: Snapshot, keys: list[ShardKey], request: ShardContextRequest,
                 dialogue: tuple[PublicLine, ...]) -> list[ShardStream]:
        """Return the newest stream records of each shard, oldest first.

        - Self shard: the companion's thoughts and experiences (``Thought``,
          ``ExternalThought``, ``InnerMonologue``, and ``SubjectiveExperience``
          features).
        - Entity shard: the partner's eligible dialogue from the same
          capture as the shared public window, before the 2k limit.
        - Workflow shard: the ``WorldEvent`` features that the workflow
          reported.

        Each stream holds at most ``WORKSPACE_TAIL_CANDIDATES`` records. The
        intake phase cuts it to the tail budget.
        """
        inner = {FeatureType.Thought, FeatureType.ExternalThought, FeatureType.InnerMonologue,
                 FeatureType.SubjectiveExperience}
        streams = {key: ShardStream(key=key, record_ids=[]) for key in keys}
        for line in dialogue:
            partner = ShardKey(kind="entity", ref=str(line.partner_id))
            if partner in streams:
                streams[partner].record_ids.append(line.record_id)
        self_id = memory_view.entity_id_for_content(request.companion_name, include_aliases=True)
        features = sorted((item for item in memory_view.features()
                           if item.scope in request.scopes and item.timestamp_world_begin <= request.as_of_utc),
                          key=lambda item: (item.timestamp_world_begin, item.id))
        for item in features:
            if item.feature_type in inner:
                if not native_private_feature(item, request.companion_name, self_id):
                    continue
                streams[SELF_SHARD].record_ids.append(item.id)
            elif item.feature_type == FeatureType.WorldEvent:
                workflow = ShardKey(kind="workflow", ref=item.source)
                if workflow in streams:
                    streams[workflow].record_ids.append(item.id)
        for stream in streams.values():
            stream.record_ids = stream.record_ids[-shard_constants.WORKSPACE_TAIL_CANDIDATES:]
        return list(streams.values())

    def _record_views(self, memory_view: Snapshot, sources: list[RecordBase], matches: list[MemoryCandidate],
                      previous: CycleState | None,
                      extra_ids: list[int]) -> dict[int, RecordView]:  # pm-lint: allow PM004 -- views keyed by knoxel ID
        """Return the record views that the CSM and its recent windows can hold.

        The views cover the records of the previous CSM, the stimuli, the
        last ``CSM_RECENT_DIALOGUE_TURNS`` dialogue turns before the stimuli,
        the memory candidates, and ``extra_ids`` (narratives, goals, the
        previous workspace items and tails, and the stream records). The
        previous CSM and workspace hold committed records only, so each of
        them is in the frozen view. A missing record is a bug and raises
        KeyError.

        A view of a memory that was read from the character database carries no
        vector. ``workflows.main_cognition.csm_view.Embedder`` supplies the vectors
        it compares from the store's vector index, so the views of a cycle do not
        hold copies of vectors they may never compare.
        """
        views = {source.id: record_view(source) for source in sources}
        held = list(previous.csm.items) if previous is not None else []
        for key in [*held, *(item.knoxel_id for item in matches), *extra_ids]:
            if key not in views:
                views[key] = record_view(memory_view.get(key))
        return views  # pm-lint: allow PM005 -- views keyed by knoxel ID

    def _workflow_record(self, envelope: Envelope, event: WorkflowEventPayload, content: str) -> int:
        """Return the WorldEvent ID owned by a supervisor receipt or local delivery.

        A supervisor replay may have a new bus ID and delivery time. Its
        append-only observation depends only on the persisted receipt, so it
        survives recovery independently of the interrupted cycle's reads.
        A local message without that authority keeps its provisional lifetime.
        """
        commit_id = (f"workflow-receipt:{event.event_id}" if event.event_id
                     else f"workflow-delivery:{envelope.id}")
        with self.ghost.lock:
            receipt = self.ghost.applied_commits.get(commit_id)
        if receipt is None:
            artifact = event.artifact_path.strip()
            # The Minecraft worker journals live progress. Its terminal hook
            # owns artifact consolidation after the final body checkpoint.
            if envelope.topic == "workflow.event" and artifact and event.workflow_name != "minecraft":
                self.consolidator.consolidate(event.run_id.strip(), artifact)
            with ReadScope() if event.event_id else nullcontext():
                changes = self.ghost.begin_batch(commit_id)
                if event.event_id:
                    changes.preserve_on_recovery()
                new_feature(
                    self.ghost, content, FeatureType.WorldEvent, changes=changes,
                    source=event.workflow_name or envelope.source or "workflow", source_kind=SourceKind.Workflow,
                    metadata={  # pm-lint: allow PM005 -- serialize the original envelope at the WorldEvent storage boundary
                        "origin": envelope.topic,
                        "correlation_id": envelope.correlation_id,
                        "run_id": event.run_id.strip(),
                        "event": event.event.strip(),
                        "artifact_path": artifact,
                        "evidence": dict(envelope.payload),
                        "executed_at": event.executed_at or vclock.utcnow().isoformat(),
                    },
                )
                receipt = self.ghost.commit(changes)
        record_id, = receipt.added_ids
        record = self.ghost.get_knoxel_by_id(record_id)
        if (not isinstance(record, Feature) or record.content != content
                or record.metadata["origin"] != envelope.topic or record.metadata["run_id"] != event.run_id.strip()):
            raise ValueError(f"Workflow receipt {commit_id} conflicts with its original observation {record_id}.")
        return record_id

    def _stimulus_from(self, envelope: Envelope) -> tuple[int | None, str, str]:
        """Resolve a bus stimulus. Keep this batch's workflow references available for inspection."""
        if envelope.topic in {"workflow.question", "workflow.event"} and envelope.kind == "telemetry":
            event = WorkflowEventPayload.model_validate(envelope.payload)
            if envelope.topic == "workflow.question":
                text = event.question.strip()
                if not text:
                    return None, "", ""
                content = f"Workflow question from {envelope.source}: {text}"
            else:
                run_id = event.run_id.strip()
                state = event.event.strip()
                if not run_id or not state:
                    return None, "", ""
                detail = (event.detail or event.message).strip()
                text = f"Managed run {run_id} {state}"
                if detail:
                    text += f": {detail}"
                content = text
            result = self._workflow_record(envelope, event, content), text, envelope.topic
            self._event_stimuli[envelope.id] = result
            return result
        knoxel_id = KnoxelPayload.model_validate(envelope.payload).knoxel_id
        if knoxel_id is None:
            return None, "", ""
        knoxel = self._input_knoxel(knoxel_id)
        if envelope.topic in {"cognition.wake", "system.lifecycle", "interaction.reconsider", "entity.action_reconsider"}:
            return knoxel_id, str(knoxel.content), envelope.topic
        kind = "user.input"
        if envelope.topic == "minecraft.world":
            kind = "minecraft.world"
            catalogue = self.workflow_catalogue_owner
            later = catalogue.subsequent_body_run(knoxel_id) if catalogue is not None else None
            if later is not None:
                text = (f"Earlier observation, before body run {later.run_id} ({later.state}). "
                        "A failed task may still have changed the world. Check the outcome or a fresh view "
                        f"before acting again.\n{knoxel.content}")
                return knoxel_id, text, kind
        elif knoxel.feature_type in {FeatureType.Thought, FeatureType.InnerMonologue}:
            kind = "thought.created"
        elif knoxel.feature_type == FeatureType.SystemMessage:
            kind = "system.lifecycle"
        elif knoxel.feature_type == FeatureType.WorldEvent:
            kind = "workflow.event"
        return knoxel_id, str(knoxel.content), kind

    def _input_knoxel(self, knoxel_id: int) -> RecordBase:
        """Resolve a supplied ID through the frozen invocation grant."""
        view = self.last_environment.ghost_view
        if knoxel_id not in view.revisions:
            raise KeyError(f"Stimulus is outside the invocation view: {knoxel_id}")
        return view.get(knoxel_id)

    def publish_output(self, report: dict[str, JsonValue], batch: list[Envelope]) -> None:
        """Commit one finished cycle in one write batch, then publish its events.

        The batch holds the appraisal, goal changes, beliefs, the episodic
        summary, the codelet percepts, the structures, the subjective
        experience, the decision record, one action
        schema per released dispatch with its expectations, the expectation
        check results, the GWT turn with the shard changes, and the cycle
        state. An enabled backup follows the commit and precedes all bus events.
        A backup error propagates after memory acceptance. A stale source,
        incompatible expectation resolution or concurrent focus change
        aborts the whole batch.
        """
        if self.stop_event.is_set() or self.run_stop.is_set():
            return
        work = CycleWork.model_validate(report)
        request = work.request
        user_stimuli = {item.knoxel_id for item in request.stimuli if item.source == "user_input"}
        cause = batch[0].id if batch else None
        changes = self.ghost.begin_batch(
            self.invocation_id or new_id(), new_tick=True, cancel=self.run_stop,
        )
        changes.depend_on(self.last_environment.ghost_view.revisions,
                          manifest={"kind": "main_cognition", "invocation_id": self.invocation_id,
                                    "request": work.request.model_dump(mode="json")})
        changes.depend_on_commits(self.last_environment.ghost_view.commit_ids)
        tick = changes.tick_id
        view = changes.view()
        if request.shard_window is None:
            raise RuntimeError(f"Main cognition tick {tick} has no captured shard context.")
        if self._memory_view is None:
            raise RuntimeError(f"Main cognition tick {tick} lost its input snapshot.")
        conversation_ids = {key for context in request.conversations for key in context.source_ids()}
        if request.latest_screenshot is not None:
            conversation_ids.add(request.latest_screenshot.record_id)
        if request.identity is not None:
            conversation_ids.update(request.identity.source_ids())
        for source_id in set(request.shard_window.source_revisions()).union(conversation_ids):
            changes.expect_source(capture_source(self._memory_view, source_id, current_head=True))
        changes.expect_metadata_version("control_kind", "attention_focus", self._focus_family_revisions)
        if request.needs_history is not None:
            if work.needs_review is None:
                raise ValueError("A main appraisal must return the needs specialist's receipt.")
            if request.interval_review is None:
                raise ValueError("A needs appraisal requires its frozen action interval.")
            changes.expect_metadata_version("needs_appraisal", True, review_versions(self._memory_view))
            selected = frozenset(entry.move.action.record_id for entry in request.interval_review.moves
                                 if entry.move.status == "selected")
            for grant in request.needs_history.granted:
                if grant.key.record_id not in self._stimulus_dependencies:
                    guard_needs_record(changes, self._memory_view, grant, request.interval_review.pending_action_ids,
                                       selected_purpose_ids=selected)
            for grant in request.needs_history.context:
                if grant.key.record_id not in self._stimulus_dependencies:
                    guard_needs_record(changes, self._memory_view, grant, request.interval_review.pending_action_ids)
        for dependency in self._stimulus_dependencies.values():
            changes.expect_source(dependency)
        for selection in request.minecraft_histories:
            for record in selection.records:
                changes.expect_source(capture_source(self._memory_view, record.record_id, current_head=False))
        for source_id, revision in self._focus_source_revisions.items():
            changes.expect_revision(source_id, revision)
        for guidance in request.situational_guidance:
            guard_guidance(changes, self._memory_view, guidance)
        for memory in work.selected_memories:
            changes.expect_source(capture_source(self._memory_view, memory.knoxel_id,
                                                 current_head=memory.knoxel_id in self._memory_view.all_knoxels))
            for source_id in memory.source_ids:
                if source_id in self._memory_view.revisions:
                    changes.expect_source(capture_source(self._memory_view, source_id,
                                                         current_head=source_id in self._memory_view.all_knoxels))

        # Apply the appraisal and goal proposals into this same batch before the
        # turn record. A failure here aborts the whole batch, so stale proposals never
        # partly update accepted state. The appraise phase already computed the
        # appraisal affect and the EMA mental state; the commit stores them.
        assert request.memory_trace is not None
        memory_trace = request.memory_trace.model_copy(deep=True)
        memory_trace.fitted_ids = work.context.fitted_ids
        memory_trace.context_selected_ids = tuple(item.knoxel_id for item in work.selected_memories)
        memory_trace.retained_ids = work.context.retained_ids
        memory_trace.pruned_ids = work.context.pruned_ids
        memory_trace.activated_goals = tuple(work.context.active_goals)
        if any(phase.name == "goals" for phase in work.phases):
            memory_trace.goal_context_ids = tuple(work.context.candidate_ids)
        appraisal_feature = apply_appraisal(
            changes, work.appraisal, work.affect,
            needs_review=work.needs_review,
            evidence_ids=list(self._stimulus_ids),
            companion_name=self.ghost.get_companion_name(),
            memory_trace=memory_trace,
        )
        goal_records = apply_goal_changes(
            changes, view, work.goals.changes, drafts=work.intention_drafts,
            evidence_ids=list(self._stimulus_ids),
            appraisal_id=appraisal_feature.id,
        )
        created_goal_ids = [
            int(record["intention_id"]) for record in goal_records
            if record["created"] and record["intention_id"] is not None
        ]
        goal_ids = [int(item.id) for item in active_intentions(changes.view())]
        changes.depend_on(goal_ids)
        entity_updates = MainEntityUpdates()
        generic_beliefs = work.context.belief_updates
        if self.entity_context_owner is not None:
            if request.self_entity_id is None:
                raise ValueError("Main entity maintenance requires the configured companion identity.")
            entity_updates = prepare_entity_beliefs(self.entity_context_owner, self._memory_view,
                work.context.belief_updates, observer_entity_id=request.self_entity_id,
                permitted_source_ids=set(self._stimulus_ids), checks=work.context.correction_checks)
            generic_beliefs = entity_updates.generic_updates
            perspective_updates = prepare_perspective_revisions(self.entity_context_owner, self._memory_view,
                self._stimulus_ids, observer_entity_id=request.self_entity_id)
            entity_updates.proposals.extend(perspective_updates.proposals)
            entity_updates.rejected.extend(perspective_updates.rejected)
        belief_receipt = update_beliefs(changes, generic_beliefs, user_name=self.ghost.get_user_name(),
                                        permitted_source_ids=set(self._stimulus_ids))
        belief_receipt["rejected"].extend(entity_updates.rejected)
        experience_ids = consolidate_cycle(changes, self._stimulus_ids, appraisal_feature, work.affect.felt)
        # Codelet percepts, recommendations, and structures become records
        # now. The CSM, the codelet state, the workspace, and the attention
        # trace held pending ids until here. A percept that entered a shard
        # is staged as causal (see stage_percepts).
        pending = stage_percepts(changes, work)
        structure_ids = stage_structures(changes, work, pending)
        experience_feature = new_feature(self.ghost, work.experience.text, FeatureType.SubjectiveExperience,
            source=self.ghost.get_companion_name(), source_kind=SourceKind.Self, changes=changes,
            metadata={"memory_kind": "interpretation", "operation": "subjective_experience",
                      "original_text": work.experience.original_text, "seed": work.experience.seed})
        # A cycle with several significant groups also has one experience for each group.
        group_experiences = {item.record_id: new_feature(
            self.ghost, item.text, FeatureType.SubjectiveExperience, source=self.ghost.get_companion_name(),
            source_kind=SourceKind.Self, changes=changes,
            metadata={"memory_kind": "interpretation", "operation": "subjective_experience", "seed": item.seed,
                      "original_text": item.original_text, "group": item.key.model_dump(mode="json")}).id
            for item in work.experience.groups}
        mapping = {**pending, **structure_ids, work.experience.record_id: experience_feature.id, **group_experiences}
        remap_pending(work, mapping)
        caused = mark_causal(changes, view, work)
        experience = work.experience
        created_order: list[int] = [appraisal_feature.id, *created_goal_ids, *experience_ids,
                                    *pending.values(), *structure_ids.values(), experience_feature.id,
                                    *group_experiences.values(),
                                    *belief_receipt["accepted_ids"]]
        from pm.records.lineage import RecordLineage
        parent = next((view.get(key) for key in self._stimulus_ids if view.get(key).lineage is not None), None)
        lineage = RecordLineage(
            episode_id=parent.lineage.episode_id if parent is not None else changes.commit_id,
            sequence=parent.lineage.sequence + 1 if parent is not None else 0,
            operation="main_appraisal", parent_record_ids=list(self._stimulus_ids),
            source_event_ids=list(self._stimulus_ids), intention_ids=goal_ids,
            topic_hints=list(parent.lineage.topic_hints) if parent is not None else [])
        for key in set(created_order) & changes.created_ids:
            changes.annotate_lineage(key, lineage)
        focus = work.attention.focus
        selected_ids = {memory.knoxel_id for memory in work.selected_memories}
        reflection_versions = {}
        for item in request.reflection_guidance:
            effective_id = item.effective_record_id
            if (item.owner == "attention" and focus is not None and focus.control_record_id == effective_id
                    or item.owner == "belief" and effective_id in selected_ids):
                reflection_versions[str(item.experiment_id)] = effective_id
        # The decision record keeps the operation name "action_selection",
        # because reflection finds its experiments' effects by it. The turn
        # record names it as ``decision_id``.
        original_text = "\n".join(item.text for item in work.state.decisions)
        decision_text = "\n".join(item.intent or item.text for item in work.state.decisions)
        selection = new_feature(self.ghost, decision_text or work.summary,
            FeatureType.StateUpdate, source=self.ghost.get_companion_name(), source_kind=SourceKind.Self,
            changes=changes, metadata={"operation": "action_selection",
                                       "original_text": original_text or work.summary,
                                       "interaction_source_ids": list(request.interaction_source_ids),
                                       "workflow_request_source_ids": list(request.workflow_request_source_ids),
                                       "decisions": [item.model_dump(mode="json") for item in work.state.decisions],
                                       "routes": [item.model_dump(mode="json") for item in work.routes],
                                       "reflection_versions": reflection_versions},
            lineage=lineage.model_copy(update={"operation": "action_selection",
                                              "parent_record_ids": [experience_feature.id]}))
        created_order.append(selection.id)
        if focus is not None and focus.fresh and focus.accept:
            from workflows.cognitive_control.attention import stage_focus, FocusStagingSettings
            accepted_focus = stage_focus(changes, self._memory_view,
                instruction=focus.instruction, focus=focus,
                companion_name=self.ghost.get_companion_name(),
                expires_at=(vclock.utcnow() + timedelta(seconds=focus.seconds)).isoformat(),
                settings=FocusStagingSettings(lineage=RecordLineage(episode_id=lineage.episode_id,
                    operation="focus_acceptance", sequence=lineage.sequence, parent_record_ids=list(lineage.parent_record_ids),
                    source_event_ids=list(lineage.source_event_ids), intention_ids=list(lineage.intention_ids),
                    topic_hints=list(lineage.topic_hints), reality=lineage.reality)))
            created_order.append(accepted_focus.id)
        memory_evidence = [item.model_dump(mode="json") for item in work.selected_memories]
        stimuli = {item.knoxel_id: item for item in request.stimuli}
        published: list[tuple[ActionDispatch, int, ActionRequest]] = []
        rejected: list[ActionDispatch] = []
        queued = []
        duplicates = []
        reserved_sources = request.reserved_selection_sources()
        for dispatch in work.dispatches:
            if (reserved_sources.intersection(dispatch.stimulus_ids)
                    or reserved_sources.intersection(dispatch.answer_ids or ())):
                rejected.append(dispatch.model_copy(update={"status": "rejected",
                    "rejection_reason": "Another workflow owns selection for this input."}))
                continue
            if dispatch.status == "queued":
                queued.append(dispatch)
                continue
            if dispatch.status != "dispatched":
                rejected.append(dispatch)
                continue
            terminal_context = self._terminal_reconsideration_request(dispatch)
            if terminal_context.rejection_reason is not None:
                rejected.append(dispatch.model_copy(update={"status": "rejected", "rejection_reason": terminal_context.rejection_reason}))
                continue
            action_stimuli = [stimuli[key] for key in dispatch.stimulus_ids]
            if dispatch.action_type != "Reply" and any(item.kind == SLIP_STIMULUS for item in action_stimuli):
                action_stimuli = [item for item in action_stimuli if item.kind != SLIP_STIMULUS]
                if not action_stimuli:
                    rejected.append(dispatch.model_copy(update={"status": "rejected", "rejection_reason":
                        "A doubt about an earlier line can prompt a correction or stay private. It grants no task."}))
                    continue
            terminal_reply = terminal_context.request
            if terminal_reply is not None and not terminal_context.only_terminal_cause:
                action_stimuli = [item for item in action_stimuli if item.kind != "entity.action_reconsider"]
                terminal_reply = None
            if terminal_reply is not None and dispatch.action_type != "Reply":
                rejected.append(dispatch.model_copy(update={"status": "rejected", "rejection_reason":
                    "Terminal task reply reconsideration can revise speech or remain quiet; it cannot restart the task."}))
                continue
            if self.workflow_catalogue_owner is not None:
                refusal = self.workflow_catalogue_owner.dispatch_refusal(dispatch, action_stimuli)
                if refusal is not None:
                    refused = dispatch.model_copy()
                    refused.status = "rejected"
                    refused.rejection_reason = refusal
                    rejected.append(refused)
                    continue
            active_run = self._active_managed_request(dispatch, dispatch.correlation_id, batch)
            if active_run is not None:
                rejected.append(dispatch.model_copy(update={"status": "rejected", "rejection_reason":
                    f"Managed run {active_run} already owns this request. Use its management controls."}))
                continue
            existing = self._existing_action_identity(dispatch)
            if existing is not None:
                duplicates.append((dispatch, existing))
                continue
            presentation = dispatch.presentation
            if presentation.mode == "deceive" and (
                not presentation.purpose or not presentation.known_fact_ids
                or any(key not in view.revisions for key in presentation.known_fact_ids)
            ):
                raise ValueError("The proposed deception lacks retained factual context.")
            partner = partner_key(dispatch.group, request.user_entity_id)
            action_request = ActionRequest(
                action_id=dispatch.action_id, workflow_name=dispatch.workflow_name, gwt_tick=tick,
                limit_review=dispatch.limit_review,
                answer_ids=dispatch.answer_ids if terminal_reply is None else None,
                content=dispatch.content, arguments=dispatch.arguments, group=dispatch.group,
                partner_entity_id=int(partner.ref) if partner is not None else None,
                partner_name=shard_label(partner, request) if partner is not None else request.user_name,
                stimuli=action_stimuli,
                shard_window=request.shard_window if dispatch.workflow_name in {"assistant", "tool_call"}
                             or dispatch.arguments.workflow_name in {"assistant", "tool_call"} else None,
                workspace_receipt=request.shard_window.receipt(),
                shards=request_shards(work.state.workspace, dispatch.group, partner,
                                      {key: shard_label(key, request) for key in (SELF_SHARD, dispatch.group, partner) if key is not None},
                                      hidden=experience.hidden_for(dispatch.group)),
                plan=dispatch.plan, presentation=presentation,
                workspace="\n".join((request.runtime_orientation, experience.text_for(dispatch.group))),
                affect=work.affect.felt, regulation=work.affect.regulation,
                task_receipt=terminal_reply.task_receipt if terminal_reply is not None else None,
                action_origin="task_reply" if terminal_reply is not None else "main",
                entity_contexts=[context for guidance in request.situational_guidance
                    if guidance.partner is not None and guidance.partner.entity_id == (int(partner.ref) if partner is not None else request.user_entity_id)
                    for context in guidance.partner.entity_contexts])
            if dispatch.action_type == "Reply" and terminal_reply is None:
                scopes = [context.key.scope for context in action_request.entity_contexts]
                scopes.extend(view.get(item.knoxel_id).scope for item in action_stimuli)
                action_request.conversation_frontier = capture_conversation_frontier(
                    self._memory_view, partner_entity_id=action_request.partner_entity_id or request.user_entity_id,
                    partner_name=action_request.partner_name, scopes=scopes or [RecordScope()])
            original_action = dispatch.content
            if dispatch.action_type == "Reply":
                for choice in work.state.decisions:
                    if choice.group == dispatch.group and choice.intent == dispatch.content:
                        original_action = choice.text
                        break
            action = changes.create(ActionSchemaRecord(
                content=dispatch.content,
                action_type=ACTION_BY_NAME[dispatch.action_type],
                intention_ids=list(goal_ids),
                lineage=lineage.model_copy(update={"operation": "action_dispatch",
                                                  "parent_record_ids": [selection.id]}),
                metadata={
                    "action_id": dispatch.action_id,
                    "route": dispatch.workflow_name,
                    "workflow_name": dispatch.workflow_name,
                    "depends_on": list(dispatch.depends_on),
                    "requires_completed": list(dispatch.requires_completed),
                    "arguments": dispatch.arguments.payload(),
                    "affect_summary": work.affect.felt,
                    "appraisal_id": appraisal_feature.id,
                    "evidence_ids": list(dispatch.stimulus_ids),
                    "group": dispatch.group.model_dump(mode="json"),
                    "decision": dispatch.content,
                    "original_text": original_action,
                    "self_origin": dispatch.independent_activity or not user_stimuli.intersection(dispatch.stimulus_ids),
                    "regulation": work.affect.regulation,
                    "memory_evidence": memory_evidence,
                    "memory_trace": memory_trace.model_dump(mode="json"),
                    "belief_updates": belief_receipt,
                    "presentation": presentation.model_dump(mode="json"),
                    "dispatch_status": "pending",
                    "dispatch_target": dispatch.workflow_name,
                    "dispatch_correlation": dispatch.correlation_id,
                    "dispatch_payload": action_request.payload(),
                },
            ))
            created_order.append(action.id)
            published.append((dispatch, action.id, action_request))
        summary = experience.text.strip() or work.affect.felt.strip() or work.summary
        state = self._accepted_state(work, tick, summary, published, experience_feature.id)
        codelets = work.codelets
        trace = CycleTrace(
            codelet_budget=codelets.budget,
            codelet_runs=[CodeletRunRef.model_validate(run.model_dump(include=set(CodeletRunRef.model_fields)))
                          for run in codelets.runs],
            codelet_ratings=dict(codelets.ratings),
            codelet_similarities={item.codelet: item.vector for item in codelets.scores},  # pm-lint: allow PM005 -- cosine by name
            codelet_ranking_seed=codelets.ranking_seed,
            selector_patterns=codelets.patterns, echo_ids=list(codelets.echo_ids),
            pathway_boosts=[PathwayBoostRef.model_validate(boost.model_dump(include=set(PathwayBoostRef.model_fields)))
                            for boost in codelets.pathway_boosts],
            definitions_version=codelets.definitions_version, definitions_digest=codelets.definitions_digest,
            percept_ids=sorted(pending.values()), structure_ids=sorted(structure_ids.values()),
            causal_percept_ids=caused, llm_calls=codelets.cost.llm_calls,
            input_tokens_estimate=codelets.cost.input_tokens_estimate,
            output_tokens_estimate=codelets.cost.output_tokens_estimate)
        # ``knoxel_ids`` keeps its meaning for its readers: the stimuli, the
        # created records, the selected memories, and every workspace item
        # and tail record. ``shard_changes`` is the v2 change record.
        turn = GwtTurnRecord(
                tick_id=tick, stimulus_ids=list(self._stimulus_ids),
                knoxel_ids=list(dict.fromkeys([*self._stimulus_ids, *created_order,
                                             *(item.knoxel_id for item in work.selected_memories),
                                             *state.workspace.item_ids(), *state.workspace.tail_ids(),
                                             *request.shard_window.source_ids])),
                summary=summary,
                shard_changes=[deepcopy(change) for change in work.attention.changes],
                experience_id=experience_feature.id,
                decision_id=selection.id,
                trace=trace,
            )
        changes.set_gwt(turn, state)
        # Serialize acceptance and outbox enqueue with Critical assessment.
        with self.ghost.lock:
            if work.expectations:
                # Private thought can finish even during staging. Consult the
                # live heads only at acceptance, never as new prompt evidence.
                apply_expectation_outcomes(changes, self._memory_view, work,
                                           current=self.ghost.snapshot(capture=False))
            entity_outcomes: list[EntityUpdateResult] = []
            staged_proposals: list[EntityContextProposal] = []
            reissued: dict[str, str] = {}  # pm-lint: allow PM004 -- fresh child proposal ID to original deferred ID
            if self.entity_context_owner is not None:
                for proposal in entity_updates.proposals:
                    staged_proposals.append(proposal)
                    outcome = self.entity_context_owner.stage_update(changes, proposal)
                    entity_outcomes.append(outcome)
                    if outcome.reason == "stale_parent":
                        child = self.entity_context_owner.fresh_correction(changes, proposal, outcome)
                        if child is not None:
                            reissued[child.proposal_id] = proposal.proposal_id
                            staged_proposals.append(child)
                            entity_outcomes.append(self.entity_context_owner.stage_update(changes, child))
            selection.metadata["correction_checks"] = [
                check.model_dump(mode="json") for check in work.context.correction_checks  # pm-lint: allow PM007 -- persist individual target reviews
            ]
            selection.metadata["entity_correction_origins"] = reissued
            selection.metadata["entity_update_proposals"] = [
                proposal.model_dump(mode="json") for proposal in staged_proposals  # pm-lint: allow PM007 -- durable proposals aligned with outcomes
            ]
            selection.metadata["entity_update_outcomes"] = [outcome.model_dump(mode="json") for outcome in entity_outcomes]
            allowed: list[tuple[ActionDispatch, int, ActionRequest]] = []
            entity_deferred: list[ActionDispatch] = []
            reconsiderations: list[Feature] = []
            for dispatch, action_id, action_request in published:
                reason = self._stale_entity_direction(changes, action_request, action_id=action_id)
                if reason is not None:
                    action = changes.view().get(action_id).copy_for_edit()
                    action.metadata = {**action.metadata, "dispatch_status": "deferred", "entity_context_reason": reason}
                    changes.revise(action)
                    reconsiderations.append(self._stage_entity_reconsideration(changes,
                        action_request.model_copy(update={"knoxel_id": action_id}), reason))
                    entity_deferred.append(dispatch.model_copy(update={"status": "deferred", "rejection_reason": reason}))
                    continue
                allowed.append((dispatch, action_id, action_request))
                turn.knoxel_ids.extend(stage_expectations(changes, changes.view(), work, dispatch, action_id))
            published = allowed
            selection.metadata["entity_deferred_actions"] = [dispatch.model_dump(mode="json") for dispatch in entity_deferred]
            allowed_ids = {action_id for _, action_id, _ in published}
            state.dispatches = [reference for reference in state.dispatches if reference.action_id in allowed_ids]
            for proposal, outcome in zip(staged_proposals, entity_outcomes, strict=True):
                if outcome.disposition != "staged":
                    continue
                staged_view = changes.view()
                key = proposal.key
                query = EntityProjectionQuery(key=key,
                    claim_keys=list(dict.fromkeys(claim.claim_key for claim in active_claims(staged_view, key=key))),
                    token_budget=shard_constants.WORKSPACE_TAIL_TOKENS)
                context = project_entity_context(staged_view, query=query, as_of_utc=vclock.utcnow())
                situation = next((item for item in request.situational_guidance
                                  if item.partner is not None and item.partner.entity_id == key.subject_entity_id), None)
                if situation is not None and situation.partner is not None:
                    updated_situation = situation.model_copy(deep=True)
                    updated_situation.partner.entity_contexts = [context]
                    add_entity_context_records(staged_view, work.records, [updated_situation])
                    reserve_entity_context(state.workspace, work.records, [updated_situation], tick=tick)
                if outcome.staged_receipt_id is not None and outcome.staged_receipt_id not in turn.knoxel_ids:
                    turn.knoxel_ids.append(outcome.staged_receipt_id)
            for source_id in self._stimulus_ids:
                source = stimulus_record(self._memory_view, self.ghost, source_id)
                if "speech_slip" in source.metadata:
                    changes.set_lifecycle(source_id, speech_slip_status="appraised")
                if "entity_action_reconsideration" in source.metadata:
                    payload = EntityActionMetadata.model_validate(source.metadata).entity_action_reconsideration
                    changes.set_lifecycle(source_id, entity_reconsideration_status="accepted", accepted_by=changes.commit_id)
                    changes.set_lifecycle(payload.action_record_id, execution_status="reconsidered")
            control = self.cognitive_control
            profiler = self.application.profiler
            commit_scope: AbstractContextManager[ProfileEvent | None] = nullcontext(None)
            if profiler is not None:
                if self.invocation_id is None:
                    raise RuntimeError("The profiled cognition commit requires an invocation ID.")
                evidence = SpanEvidence(kind=SpanKind.Commit, commit_id=changes.commit_id,
                                        control_generation=self._control_generation, private_only=self._private_only,
                                        knoxel_ids=list(self._stimulus_ids))
                commit_scope = profiler.operation("Commit cognition and save checkpoint", self.invocation_id, evidence)
            with commit_scope as commit_span:
                if control is None:
                    receipt = self.ghost.commit(changes)
                else:
                    # The phase could not know which drafts would become stale.
                    # Use the final outbox for both speech and worker-owned waits.
                    released = [dispatch for dispatch, _, _ in published]
                    wait = wait_request(work, released=released)
                    for dispatch, action_id, _ in published:
                        if dispatch.starts_memory_sleep():
                            wait = WaitRequest(memory_action_id=action_id, reason=dispatch.content)
                    receipt = control.commit(changes, wait, self._control_generation,
                        envelope_ids={item.id for item in batch},
                        wake_ids=[KnoxelPayload.model_validate(item.payload).knoxel_id
                                  for item in batch if item.topic == "cognition.wake"],
                        private_generation=self._control_generation if self._private_only else None,
                        source_ids=list(self._stimulus_ids))
                self._active_batch_committed = True
                if commit_span is not None:
                    commit_span.evidence.outputs = list(receipt.added_ids)
                    commit_span.evidence.tick = receipt.tick_id
                # Failed attempts must leave the last completed cycle's backup intact.
                if self.ghost_backups:
                    self.ghost.backup()
            tick = receipt.tick_id

            self.bus.put(new_envelope(self.module_id, "data", "gwt.updated", "", {"gwt_tick": tick}))
            for reconsideration in reconsiderations:
                self._publish_entity_reconsideration(reconsideration)
            for dispatch, created_id, action_request in published:
                # A repeated commit returns the original receipt and does not apply
                # the new batch. Resolve the accepted action by durable identity and
                # tick so the published id is always committed.
                committed_id = self._committed_action_id(dispatch, tick) or created_id
                self.publish_cycle_action(new_envelope(
                    self.module_id, "data", "action.request", dispatch.correlation_id,
                    action_request.model_copy(update={"knoxel_id": committed_id, "gwt_tick": tick}).payload(),
                    target=dispatch.workflow_name,
                    causation_id=cause,
                ))
            for dispatch in entity_deferred:
                self._publish_receipt(dispatch.correlation_id, dispatch, "deferred", cause)
            for dispatch in queued:
                self._publish_receipt(dispatch.correlation_id, dispatch, "queued", cause)
            for dispatch in rejected:
                self._publish_receipt(dispatch.correlation_id, dispatch, "rejected", cause)
            for dispatch, existing_id in duplicates:
                self._publish_receipt(
                    dispatch.correlation_id, dispatch, "duplicate", cause,
                    detail=f"active action {existing_id} has identity {dispatch.action_id}",
                )

    def _terminal_reconsideration_request(self, dispatch: ActionDispatch) -> TerminalReconsideration:
        """Retain terminal outcome authority when this cause only asks to revise its reply."""
        if self._memory_view is None:
            raise RuntimeError(f"Action {dispatch.action_id} has no frozen input for reconsideration.")
        terminal: dict[int, ActionRequest] = {}
        dialogue_ids: set[int] = set()
        for source_id in dispatch.stimulus_ids:
            source = stimulus_record(self._memory_view, self.ghost, source_id)
            if "entity_action_reconsideration" not in source.metadata:
                if (isinstance(source, Feature) and source.feature_type == FeatureType.Dialogue
                        and source.provenance is not None and source.provenance.source_kind in {SourceKind.User, SourceKind.Agent}):
                    dialogue_ids.add(source_id)
                continue
            original = EntityActionMetadata.model_validate(source.metadata).entity_action_reconsideration.request
            if original.action_origin == "task_reply":
                if original.knoxel_id is None:
                    raise ValueError("A terminal reply marker requires its exact selected reply identity.")
                terminal[original.knoxel_id] = original
        if len(terminal) > 1:
            return TerminalReconsideration(rejection_reason="Distinct terminal task replies require separate public actions; no receipt was discarded.")
        if not terminal:
            return TerminalReconsideration()
        original = next(iter(terminal.values()))
        return TerminalReconsideration(request=original,
            only_terminal_cause=dialogue_ids.issubset(item.knoxel_id for item in original.stimuli))

    def _newer_speech_input(self, request: ActionRequest) -> int | None:
        """Find the actual pending exchange that can replace an obsolete spoken move.

        A new user input already has its own triage and cognition event. Interaction
        will wait for that assessment, skip Critical or task-owned inputs, and
        respect any previously selected silence. Never turn a receipt into work.
        """
        frontier = request.conversation_frontier
        if (not self.interaction_enabled or frontier is None or request.action_origin != "main"
                or request.task_receipt is not None or request.recovery_outcome):
            return None
        current = self.ghost.snapshot(capture=False)
        try:
            later = frontier.late_partner_lines(current)
        except PartnerFrontierChanged:
            # A change in the earlier evidence requires full reconsideration.
            return None
        if not later:
            return None
        source = current.get(later[-1])
        if isinstance(source, Feature) and is_public_player_dialogue(source) and source.metadata.get("exchange_correlation"):
            return source.id
        return None

    def _stage_entity_reconsideration(self, changes: WriteBatch, request: ActionRequest, reason: str) -> Feature:
        """Retain selected intent and terminal task evidence as a new causal event."""
        if request.knoxel_id is None:
            raise ValueError("A deferred public action requires its durable action identity.")
        action = changes.view().get(request.knoxel_id)
        metadata = ActionMetadata.model_validate(action.metadata)
        refresh_id = self._newer_speech_input(request)
        payload = EntityActionReconsideration(action_record_id=request.knoxel_id, request=request, reason=reason,
                                              correlation_id=metadata.dispatch_correlation, refresh_input_id=refresh_id)
        task_evidence = ""
        if request.task_receipt:
            from workflows.public_speech.task_receipts import render_task_receipt
            task_evidence = "\nThe task already has this terminal receipt; do not execute it again:\n" + render_task_receipt(
                request.task_receipt)
        if refresh_id is not None:
            content = f"An unsent reply expired. The next choice belongs to the conversation at #{refresh_id}."
        elif request.action_origin == "main" and request.conversation_frontier is not None:
            content = f"An unsent reply expired. {reason} Consider the partner's current wishes and any open question."
        else:
            content = f"A selected public action awaits reconsideration: {reason}\nOriginal selected move: {request.content}{task_evidence}"
        return changes.create(Feature(content=content,
            feature_type=FeatureType.StateUpdate, interlocus=InterlocusType.PrivateInternal, causal=True,
            scope=action.scope, provenance=Provenance(source_kind=SourceKind.System, source_ref="entity.action_reconsider"),
            metadata={"entity_action_reconsideration": payload.model_dump(mode="json")},
            lineage=RecordLineage(episode_id=f"entity-reconsider:{request.knoxel_id}",
                operation="entity.action_reconsider", parent_record_ids=[request.knoxel_id])))

    def _publish_entity_reconsideration(self, feature: Feature) -> None:
        """Wake the newer exchange's owner or send the unresolved cause back to main."""
        if feature.id in self._published_entity_reconsiderations:
            return
        payload = EntityActionMetadata.model_validate(feature.metadata).entity_action_reconsideration
        self._published_entity_reconsiderations.add(feature.id)
        if payload.refresh_input_id is not None:
            source = self.ghost.snapshot({payload.refresh_input_id}, capture=False).get(payload.refresh_input_id)
            if source.metadata.get("exchange_status") == "pending":
                # The ordinary selector coalesces by ID. Target it directly so
                # this wake-up cannot reclassify, appraise or execute a task twice.
                trigger = InputSourcePayload(knoxel_id=source.id)
                self.bus.put(new_envelope("user_input", "data", "user.input",
                    str(source.metadata["exchange_correlation"]), trigger.model_dump(mode="json"), target="interaction"))  # pm-lint: allow PM007 -- targeted bus envelope
            return
        self.bus.put(new_envelope(self.module_id, "data", "entity.action_reconsider",
            payload.correlation_id, {"knoxel_id": feature.id}))

    def entity_reconsider_source_ids(self) -> set[int]:
        """Exclude original sources from legacy redispatch after an explicit action disposition."""
        sources: set[int] = set()
        for feature in self.ghost.all_features:
            if "entity_action_reconsideration" in feature.metadata:
                payload = EntityActionMetadata.model_validate(feature.metadata).entity_action_reconsideration
                sources.update(stimulus.knoxel_id for stimulus in payload.request.stimuli)
        return sources

    def resume_entity_actions(self) -> None:
        """Restore only unappraised durable reconsideration causes after clean restart."""
        claimed = {key for state in self.ghost.read_cycles() for key in state.claimed_ids()}
        for feature in self.ghost.all_features:
            if "entity_action_reconsideration" in feature.metadata and feature.id not in claimed:
                self._publish_entity_reconsideration(feature)

    def defer_public_action(self, request: ActionRequest) -> None:
        """Record an actual stale main/task reply without repeating its original task."""
        action_id = request.knoxel_id
        if action_id is None:
            raise ValueError("Public reconsideration requires its actual accepted action identity.")
        with self.ghost.lock:
            for feature in self.ghost.all_features:
                if "entity_action_reconsideration" in feature.metadata:
                    payload = EntityActionMetadata.model_validate(feature.metadata).entity_action_reconsideration
                    if payload.action_record_id == action_id:
                        self.resume_entity_actions()
                        return
            action = self.ghost.snapshot({action_id}).get(action_id)
            if not isinstance(action, ActionSchemaRecord):
                raise TypeError("Public reconsideration requires an accepted action record.")
            if ActionMetadata.model_validate(action.metadata).action_id != request.action_id:
                raise ValueError("Public reconsideration must retain its actual selected action identity.")
            changes = self.ghost.begin_batch(f"entity-reconsider:{action_id}", embed=False)
            changes.depend_on([action_id], authority=action_id)
            changes.set_lifecycle(action_id, dispatch_status="deferred", execution_status="awaiting_reconsideration")
            marker = self._stage_entity_reconsideration(changes, request, "The evidence that guided this public action has changed.")
            self.ghost.commit(changes)
            self._publish_entity_reconsideration(marker)

    def _stale_entity_direction(self, changes: WriteBatch, request: ActionRequest, *, action_id: int) -> str | None:
        """Keep historical appraisal while withholding an obsolete current move.

        The caller holds the store lock through acceptance and outbox enqueue.
        Conversation progress is read from committed memory, never this cycle's
        staged records. Tool execution and terminal task replies keep their
        own authority; conversation movement alone does not restart them.
        """
        action = changes.view().get(action_id)
        if not isinstance(action, ActionSchemaRecord):
            raise TypeError("A selected direction requires its action record.")
        if request.action_origin == "main" and action.action_type == ActionType.Reply:
            reason = self._stale_conversation_direction(request)
            if reason is not None:
                return reason
        now = vclock.utcnow()
        for captured in request.entity_contexts:
            try:
                validate_entity_context(self.ghost, captured, as_of_utc=now)
            except EntityContextChanged as error:
                return str(error)
            pending = project_entity_context(changes.view(), query=captured.query, as_of_utc=now)
            if pending.projected_meaning_fingerprint != captured.projected_meaning_fingerprint:
                return "This cycle's entity update changed the meaning that governed its selected action."
        return None

    def _stale_conversation_direction(self, request: ActionRequest) -> str | None:
        """Find partner dialogue that overtook this cycle's claimed inputs.

        A newly committed utterance already owns its conversational move even
        while publication is pending. It must not be duplicated by an older
        main decision. Private thoughts and other partners or realities do
        not advance this conversation. The deferred action remains historical
        evidence and receives the existing durable reconsideration cause.
        """
        frozen = self._memory_view
        if frozen is None:
            raise ValueError("Current-direction acceptance requires the cycle's frozen memory view.")
        current = self.ghost.snapshot(capture=False)
        frontier = request.conversation_frontier
        if frontier is None:
            raise ValueError("A main reply must retain its frozen conversation.")
        partner_id = frontier.partner_entity_id
        scopes = frontier.scopes
        try:
            frontier.validate_current(current)
        except PartnerFrontierChanged as error:
            return str(error)
        # A second message can commit while this batch waits for triage,
        # before the snapshot opens. It then appears in the frozen history
        # even though its own main cycle is still queued. Let that cycle
        # reconsider the unsent reply together with the new message.
        latest_id = frontier.latest_partner_input_id
        claimed_inputs = [item.knoxel_id for item in request.stimuli if item.source == "user_input"]
        if latest_id is not None and claimed_inputs and latest_id not in self._stimulus_ids:
            claimed_id = frozen.latest_committed(claimed_inputs)
            if (frozen.commit_order(latest_id) > frozen.commit_order(claimed_id)
                    and current.get(latest_id).metadata.get("exchange_status") == "pending"):
                return f"Partner input {latest_id} arrived after admission of input {claimed_id}."
        companion_name = self.ghost.get_companion_name()
        user_id = self.ghost.get_entity_id(self.ghost.get_user_name())
        for record in current.all_knoxels.values():
            if record.id in frozen.revisions or not isinstance(record, Feature):
                continue
            if (record.feature_type != FeatureType.Dialogue or not record.causal
                    or record.interlocus != InterlocusType.Public or record.scope not in scopes
                    or record.provenance is None or record.provenance.source_kind != SourceKind.Self
                    or record.source != companion_name):
                continue
            addressee_id = record.addressee_entity_id or user_id
            if addressee_id == partner_id:
                return (f"Companion utterance {record.id} was committed to this conversation "
                        "while this main decision was being calculated.")
        return None

    def _accepted_state(self, work: CycleWork, tick: int, summary: str, published: list[tuple],
                        experience_id: int) -> CycleState:
        """Finish the cycle state that the phases changed and return it.

        The phases changed the previous state in place. The appraise phase set
        the mental state, and the decide phase set the decisions. Here the
        state gets its tick, time, dispatch references, and the new broadcast
        with the subjective experience. The broadcast queue keeps the last
        ``CCQ_LENGTH`` turns. A dispatch reference exists only for a
        published action, with its action record id.
        """
        state = work.state
        # The phases used the provisional tick. Items and codelets that this
        # cycle touched get the real tick.
        expected = provisional_tick(work)
        for item in state.csm.items.values():
            item.entered_tick = tick if item.entered_tick == expected else item.entered_tick
            item.last_boost_tick = tick if item.last_boost_tick == expected else item.last_boost_tick
        for runtime in state.codelets.codelets.values():
            runtime.last_fired_tick = tick if runtime.last_fired_tick == expected else runtime.last_fired_tick
        entered = [item for shard in state.workspace.all_shards() for item in shard.items]
        entered += [item for change in work.attention.changes for item in change.entered]
        for item in entered:
            item.entered_tick = tick if item.entered_tick == expected else item.entered_tick
        state.tick_id = tick
        state.timestamp = vclock.utcnow()
        state.control_generation = self._control_generation
        review = work.request.interval_review
        if review is None:
            raise ValueError("An accepted main cycle requires the interval review it was built with.")
        # Preserve the snapshot's ID for Story and its commit order for the next review.
        state.interval_reviewed_through = review.through_record_id
        state.interval_reviewed_sequence = review.through_sequence
        state.interval_pending_action_ids = review.pending_action_ids
        state.dispatches = [ActionDispatchRef(
            action_id=created_id, group=dispatch.group, correlation_id=dispatch.correlation_id,
            workflow=dispatch.workflow_name, action_type=dispatch.action_type,
        ) for dispatch, created_id, _ in published]
        state.broadcasts = [*state.broadcasts, BroadcastRef(tick_id=tick, summary=summary,
                                                            experience_id=experience_id)][-CCQ_LENGTH:]
        return state

    def _committed_action_id(self, dispatch: ActionDispatch, tick: int) -> int | None:
        """Return the accepted action id for this identity and tick, if any."""
        for knoxel in self.ghost.all_knoxels.values():
            if not isinstance(knoxel, ActionSchemaRecord):
                continue
            if int(knoxel.tick_id) != int(tick):
                continue
            if ActionMetadata.model_validate(knoxel.metadata).action_id == dispatch.action_id:
                return int(knoxel.id)
        return None

    def _active_managed_request(self, dispatch: ActionDispatch, correlation: str,
                                batch: list[Envelope]) -> str | None:
        """Keep task progress from starting another run on the same resource.

        Read the current durable run table before committing an action. A new
        user input permits another request. Updates and cancellation still use
        the existing management controls. Completed runs release this boundary.
        An action without an operation is a start, or an update when it names
        a run id.
        """
        route = dispatch.workflow_name
        arguments = dispatch.arguments
        operation = arguments.operation or ("update" if arguments.run_id else "start")
        if operation != "start":
            return None
        if route == "self_management" and arguments.operation == "start":
            route = arguments.workflow_name
        catalogue = self.workflow_catalogue_owner
        if catalogue is None or not correlation or any(item.source == "user_input" for item in batch):
            return None
        spec = catalogue.supervisor.workflows.get(route)
        if spec is None:
            return None
        with self.ghost.lock:
            return next((run["run_id"] for run in self.ghost.managed_runs.values()
                         if (run["workflow_name"] == route or
                             spec.singleton and run.get("singleton_key") == (spec.singleton_key or route))
                         and run["parent_correlation"] == correlation
                         and run["state"] in {"accepted", "running", "waiting_for_input"}), None)

    def _existing_action_identity(self, dispatch: ActionDispatch) -> int | None:
        """Return the existing non-reply action with this identity, if any.

        Replies may repeat their content. A tool or start action keeps its
        durable identity, so a repeated request does not start another task.
        """
        if ACTION_BY_NAME[dispatch.action_type] == ActionType.Reply:
            return None
        for knoxel in self.ghost.all_knoxels.values():
            if not isinstance(knoxel, ActionSchemaRecord):
                continue
            if ActionMetadata.model_validate(knoxel.metadata).action_id == dispatch.action_id:
                return int(knoxel.id)
        return None

    def _publish_receipt(self, correlation: str, dispatch: ActionDispatch, status: str,
                         cause: str | None, detail: str = "") -> None:
        payload = {
            "action_id": dispatch.action_id,
            "workflow_name": dispatch.workflow_name,
            "status": status,
            "rejection_reason": dispatch.rejection_reason,
        }
        if detail:
            payload["detail"] = detail
        self.bus.put(new_envelope(
            self.module_id, "telemetry", "action.receipt", correlation, payload,
            causation_id=cause,
        ))


class InnerThoughtLoop(CognitiveWorkflow):
    DATA_TOPICS = frozenset()

    def publish_output(self, report: dict, batch: list[Envelope]) -> None:
        changes = self.ghost.begin_batch(self.invocation_id or new_id(), cancel=self.stop_event)
        new_feature(
            self.ghost, report["thought"], FeatureType.InnerMonologue,
            source=self.ghost.get_companion_name(), changes=changes,
            source_kind=SourceKind.Self,
        )
        receipt = self.ghost.commit(changes)
        self.bus.put(new_envelope(
            self.module_id, "data", "thought.created", "", {"knoxel_id": receipt.added_ids[0]},
        ))


def stage_percepts(changes: WriteBatch, work: CycleWork) -> dict[int, int]:
    """Stage one ``CodeletPercept`` record for each percept and recommendation.

    Returns ``{pending id: record id}``. Each percept record stores its
    appraisal state and its delta (the mini-appraisal). A recommendation
    record stores the mean appraisal state and the summed delta of its
    percepts.

    A record that is a workspace item after attention is staged with
    ``causal=True``: it entered the story. ``features_to_history`` then reads
    its delta, so it changes the EMA mental state of the next cycle. A
    percept that never entered a shard stays non-causal and changes nothing.
    """
    mapping: dict[int, int] = {}
    companion = work.request.companion_name
    conscious = set(work.state.workspace.item_ids())
    # Outputs are in run order. A variant can be about a percept of an
    # earlier run, and that percept already has its record id here.
    for output in work.codelets.outputs:
        for index, variant in enumerate(output.variants):
            shared = {"codelet": output.codelet, "mode": output.mode, "wave": output.wave, "variant": index,
                      "target_shard": variant.target_shard.model_dump(mode="json"), "source": companion}
            recommendation = changes.create(CodeletPercept(
                content=variant.recommendation, codelet_name=output.codelet,
                explanation=variant.recommendation, reasoning_trace=variant.recommendation,
                affect=AffectMeta(affective_valence=variant.valence, incentive_salience=variant.salience),
                mental_state_appraisal_vec=list(variant.recommendation_vec),
                mental_state_delta_vec=list(variant.recommendation_delta_vec),
                causal=variant.recommendation_id in conscious,
                provenance=Provenance(source_kind=SourceKind.Self, source_ref=f"codelet:{output.codelet}"),
                metadata={**shared, "percept_type": RECOMMENDATION, "original_text": variant.original_text,
                          "about_ids": [mapping.get(key, key) for key in variant.about_ids]}))
            mapping[variant.recommendation_id] = recommendation.id
            for percept in variant.percepts:
                record = changes.create(CodeletPercept(
                    content=percept.text, codelet_name=output.codelet,
                    explanation=variant.recommendation, reasoning_trace=variant.recommendation,
                    affect=AffectMeta(affective_valence=percept.valence, incentive_salience=percept.salience),
                    mental_state_appraisal_vec=list(percept.appraisal_vec),
                    mental_state_delta_vec=list(percept.delta_vec),
                    causal=percept.record_id in conscious,
                    provenance=Provenance(source_kind=SourceKind.Self, source_ref=f"codelet:{output.codelet}"),
                    metadata={**shared, "original_text": percept.original_text,
                              "percept_type": percept.percept_type, "details": dict(percept.details),
                              "recommendation_id": recommendation.id,
                              "appraisal_general": percept.appraisal_general.model_dump(mode="json"),
                              "appraisal_social": percept.appraisal_social.model_dump(mode="json"),
                              "csm_activation": percept.activation}))
                mapping[percept.record_id] = record.id
    return mapping


def stage_structures(changes: WriteBatch, work: CycleWork, pending: dict[int, int]) -> dict[int, int]:
    """Stage one ``Structure`` record for each structure of the cycle.

    ``pending`` maps the pending percept ids to record ids, so a structure
    names its percepts by record id. Returns ``{pending structure id: record
    id}``. The structure content is its theme and its reason. The metadata
    names the builder, the kind, and the attention scores of each shard.
    """
    scores: dict[int, list[dict]] = {}
    for shard in work.attention.ratings:
        for rated in shard.ratings:
            scores.setdefault(rated.structure_id, []).append(
                {"shard": shard.key.model_dump(mode="json"), "rating": rated.rating, "aux": rated.aux,
                 "score": rated.score, "won": rated.won, "reasoning": rated.reasoning})
    mapping: dict[int, int] = {}
    for draft in work.structures.structures:
        record = changes.create(Structure(
            content=f"{draft.theme}: {draft.reason}",
            internal_knoxel_ids=[pending.get(key, key) for key in draft.record_ids],
            relations=[relation.model_copy(update={"source_id": pending.get(relation.source_id, relation.source_id),
                                                   "target_id": pending.get(relation.target_id, relation.target_id)})
                       for relation in draft.relations],
            affect=AffectMeta(affective_valence=max(-1.0, min(1.0, draft.valence)),
                              incentive_salience=max(0.0, min(1.0, draft.salience))),
            target_shard=draft.target_shard,
            provenance=Provenance(source_kind=SourceKind.Self, source_ref=f"structures:{draft.builder}"),
            primitive_metadata={"builder": draft.builder, "kind": draft.kind, "theme": draft.theme,
                                "reason": draft.reason},
            metadata={"attention": scores[draft.record_id] if draft.record_id in scores else []}))
        mapping[draft.record_id] = record.id
    return mapping


def mark_causal(changes: WriteBatch, view: Snapshot, work: CycleWork) -> list[int]:
    """Return percept IDs that entered a workspace shard in this cycle.

    The GWT trace records later participation without changing old percepts.
    Call after remap_pending, when entered items have durable record IDs.
    """
    created = changes.created_ids
    entered = [item.record_id for change in work.attention.changes for item in change.entered]
    caused = []
    for record_id in entered:
        if record_id in created:
            caused.append(record_id)
            continue
        if work.records[record_id].record_class != "CodeletPercept":
            continue
        # The GWT entry records this later participation. The percept stays immutable.
        caused.append(record_id)
    return [record_id for record_id in caused if work.records[record_id].record_class == "CodeletPercept"]


def remap_pending(work: CycleWork, mapping: dict[int, int]) -> None:
    """Replace pending percept and structure ids by record ids in the state and the traces.

    ``work.records`` keeps its pending keys and gets a second entry under
    each record id, so later readers can look up both.
    """
    work.state.csm.rekey(mapping)
    work.state.codelets.rekey(mapping)
    work.state.workspace.rekey(mapping)
    work.state.structure_ids = [mapping.get(key, key) for key in work.state.structure_ids]
    for boost in work.codelets.pathway_boosts:
        boost.precursor_ids = [mapping.get(key, key) for key in boost.precursor_ids]
    for change in work.attention.changes:
        change.rekey(mapping)
    for shard in work.attention.ratings:
        for rated in shard.ratings:
            rated.structure_id = mapping.get(rated.structure_id, rated.structure_id)
    for pending_id, record_id in mapping.items():
        if pending_id in work.records:
            work.records[record_id] = work.records[pending_id].model_copy(update={"record_id": record_id})
    work.experience.rekey(mapping)


def guard_guidance(changes: WriteBatch, view: Snapshot, guidance: SituationalGuidance) -> None:
    """Keep live authority for every source, including ones cited in more than one role.

    A selected move tells the cycle what the companion chose. Its subsequent
    run receipt belongs to a later observation. Independent uses of the same
    action as evidence still require its full original meaning.
    """
    for source_id in guidance.source_revisions(include_selected_actions=False):
        changes.expect_source(capture_source(view, source_id, current_head=True))
    for move in guidance.recent_moves:
        if move.status == "selected":
            changes.expect_source(capture_purpose_source(view, move.action.record_id))


def stage_expectations(changes: WriteBatch, view: Snapshot, work: CycleWork, dispatch: ActionDispatch,
                       action_id: int) -> list[int]:
    """Stage provisional predictions. Only an executed action displaces earlier forecasts.

    Port of the record part of ``_generate_expectations_for_action``. Each
    record links the action, the group's stimuli, and the intention versions
    that governed the action (``goal_ids``, the action's ``intention_ids``). Keep
    the proposed replacement links until delivery is known. A selection
    cannot be evidence for or against an earlier forecast.
    """
    created = []
    by_id = {item.record_id: item for item in work.request.open_expectations}
    action = view.get(action_id)
    if not isinstance(action, ActionSchemaRecord):
        raise TypeError(f"Expectation source {action_id} is not the staged action record.")
    for draft in dispatch.expectations:
        replaces = [key for key in draft.supersedes_ids if key in by_id
                    and set(by_id[key].about_entity_ids) == set(draft.about_entity_ids)]
        record = changes.create(ExpectationRecord(
            content=draft.content, anticipation=draft.content, expected_outcome=draft.content,
            scope=action.scope,
            status="pending", expected_valence=draft.expected_valence, urgency=draft.urgency,
            about_entity_ids=list(draft.about_entity_ids), created_from_action_id=action_id,
            goal_ids=list(action.intention_ids),
            evidence_ids=list(dispatch.stimulus_ids),
            provenance=Provenance(source_kind=SourceKind.Self, source_ref=EXPECTATION_SOURCE),
            metadata={"decision": dispatch.content, "action_id": dispatch.action_id,  # pm-lint: allow PM005 -- durable forecast metadata
                      "replaces_expectation_ids": replaces}))
        created.append(record.id)
    return created


def stimulus_record(memory_view: Snapshot, ghost: MemoryStore, record_id: int) -> RecordBase:
    """Read one stimulus record from the frozen view, then from the store.

    ``prepare_input`` materializes a workflow event or question as a new record
    after the working view froze, so that stimulus id is absent from the view by
    design. The store always owns it. A record in neither place is our own
    broken invariant and raises.
    """
    record = memory_view.get_knoxel_by_id(record_id)
    if record is not None:
        return record
    stored = ghost.get_knoxel_by_id(record_id)
    if stored is None:
        raise RuntimeError(f"Stimulus record {record_id} is in neither the frozen view nor the store.")
    return stored


def apply_expectation_outcomes(changes: WriteBatch, view: Snapshot, work: CycleWork, *,
                               current: Snapshot | None = None) -> None:
    """Stage the check results of the appraise phase on the checked expectations.

    Every still-open record gets its new fulfillment and adds the rated stimuli
    to ``counted_observation_ids``, also when it stays pending and did not
    move: a later cycle that presents the same observation again does not
    rate it again (B07 decision D3 b). A supported or contradicted record
    also gets its status, its observations (the stimuli of the check), and the
    resolution tick. If private thought resolved the same forecast during
    inference, preserve its compatible resolution and its causal history.
    Keep the assessment of the earlier evidence in the commit manifest.
    Guard the action and observations using the original input view. When
    inference and staging used different views, the caller supplies the
    current heads under the acceptance lock solely to reconcile a resolution.
    """
    heads = current if current is not None else view
    retained: list[int] = []
    for outcome in work.expectations:
        changes.expect_revision(outcome.record_id, outcome.revision)
        record = view.get(outcome.record_id).copy_for_edit()
        if not isinstance(record, ExpectationRecord):
            raise TypeError(f"Checked record {outcome.record_id} is not an expectation.")
        counted = list(record.counted_observation_ids)
        for observation_id in outcome.observation_ids:
            if observation_id in counted:
                raise ValueError(f"Observation {observation_id} was already counted for expectation {record.id}.")
            counted.append(observation_id)
        guard_effect(changes, view, record, outcome.observation_ids)
        if record.id not in heads.all_knoxels:
            winner = concurrent_resolution(heads, record, outcome)
            # The private turn can postdate begin_batch. Record the dependency
            # so recovery also preserves that turn and its single resolution.
            changes.include_reference(heads, winner.id)
            changes.expect_head(winner.id, heads.revisions[winner.id])
            retained.append(winner.id)
            continue
        record.counted_observation_ids = counted
        record.fulfillment = outcome.fulfillment
        if outcome.status != "pending":
            record.status = outcome.status
            record.observation_ids = list(outcome.observation_ids)
            record.resolved_tick_id = changes.tick_id
        record.metadata = {**record.metadata, "prediction_tick": prediction_tick(record),
                           "last_check": outcome.model_dump(mode="json"),
                           "last_check_tick": changes.tick_id, "resolved_by": EXPECTATION_SOURCE}
        changes.replace(record)
    if retained:
        checks = [check.model_dump(mode="json") for check in work.expectations]  # pm-lint: allow PM007 -- serialize original assessments to the causal journal
        changes.depend_on(retained, manifest={  # pm-lint: allow PM005 -- causal receipt for skipped expectation writes
            "retained_private_resolutions": retained, "expectation_checks": checks})


__all__ = ["InnerThoughtLoop", "MainCogLoop", "apply_expectation_outcomes",
           "dialogue_partner",
           "mark_causal", "remap_pending", "seconds_since_user_input", "stage_expectations", "stage_percepts",
           "stage_structures"]
