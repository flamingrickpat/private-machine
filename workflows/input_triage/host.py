"""Classify incoming partner input before full cognition and public speech.

This is the canonical overview of early triage. ``InputTriage`` owns one
lightweight kernel invocation per mailbox batch. It reads the accepted
workspace, the relevant partners' recent dialogue, character identity, and
current situational guidance. Its Python role calls the input-triage compiler
to select and present that frozen evidence. Main cognition owns its own builder.

With its entity owner injected, the same model call also proposes bounded,
attributed entity claims. The host hydrates original evidence and the owner
stages accepted claims beside the classification in one recovery-preserved
batch. A stale immediate proposal holds classification acceptance until fresh
extraction succeeds. Entity claims remain estimates, not speech permissions.

The same receipt preserves which conversational matters the speaker opened,
corrected, postponed or withdrew. Each partner has a separate projection
within the current reality. A request for quiet has its own source so that
postponing a question need never forbid talking about something else.

``CognitiveControl`` accepts the assessment into the memory store. Unclassified
input temporarily holds publication; a Critical assessment requires an accepted
main cycle containing its sources. Main cognition consumes that assessment
instead of classifying those inputs again. The publication boundary, rather
than cooperative cancellation, prevents an obsolete draft from becoming speech.

The module runs independently from the main module. Both retain foreground
admission, so a main cycle waiting for classification cannot block its model
call. Provider/model-format failures retain diagnostics and retry with visible
status and cancellation. A prompt that still exceeds its budget splits the
batch. An indivisible oversized source retains its text and receives a
terminal budget rejection. Restart derives pending work from durable input
and assessment records. Internal errors propagate.

The companion assembly withholds direct workflow grants. Every request,
including body status and explicit work, goes through main action selection.
The standalone workflow can inspect earlier direct-dispatch captures with
their original grants. Supplying such a catalogue to both triage and control
enables direct dispatch, so the companion gives it only to main cognition.

This first boundary covers ``user.input``, including attributed peer input.
Other stimulus kinds retain their existing full-cycle triage.
"""
from __future__ import annotations

import traceback
from collections import deque
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import dataclass, field, replace
from datetime import datetime
from typing import TYPE_CHECKING

from pydantic import BaseModel, JsonValue

from pm import shard_constants, vclock
from pm.utils.llm_validation import format_error
from pm.bus.envelopes import Envelope, new_envelope
from pm.constants import CYCLE_RETRY_DELAY_SECONDS, CYCLE_RETRY_MAX_DELAY_SECONDS
from pm.context_render.identity import capture_identity
from pm.context_render.story import record_view
from pm.context_render.window import ShardContextCandidates, ShardContextRequest, WindowIdentities, native_private_feature
from pm.context_render.provenance import REPOSITORY, RuleCapture
from pm.context_render.compiler.records import CommittedRecordKey, GrantedRecord, ReadGrant, RecordEnvelope
from pm.context_render.budget import RequiredContextTooLarge
from pm.llm.http_client import ModelError
from pm.llm.structured import ModelFormatError
from pm.llm.completion import AnswerAttemptsExhausted
from pm.memory.bash_view import MemoryBashEnvironment
from pm.memory.conversation import conversation_context
from pm.memory.store import MemoryStore
from pm.llm.concurrency import InferenceRole, inference_role
from pm.memory.snapshot import GhostConflict, Snapshot
from pm.records.enums import FeatureType
from pm.records.base import persisted_type_name
from pm.records.conversation import ConversationContext
from pm.records.memory_records import Feature
from pm.records.media import RecordImage, image_ids
from pm.records.workspace import SELF_SHARD, ShardKey
from pm.runs.workflow_module import CognitiveWorkflow
from workflows.minecraft_body.capabilities import CapabilitySnapshotOwner
from workflows.input_triage.schemas import EarlyTriageAssessment, InputSourcePayload, InputTriageRequest, TriageEvidence, TriageSource
from workflows.main_cognition.cycle_commits import active_intentions
from workflows.main_cognition.catalogue import WorkflowCatalogue
from workflows.main_cognition.cycle_work import CycleRequest
from workflows.main_cognition.host import dialogue_partner
from workflows.main_cognition.run_outcomes import include_outcomes, partner_runs, recent_runs
from workflows.main_cognition.schemas import PendingDispatch, ShardStream, Stimulus, TriageResult
from pm.memory.dependencies import SourceDependency, source_fingerprint
from pm.memory.evidence import evidence_role
from workflows.public_speech.situational_guidance import build_situational_guidance
from workflows.entity_context.owner import EntityContextOwner
from workflows.input_triage.entity_updates import capture_entity_extraction
from workflows.main_cognition.phases.triage import TRIAGE_STIMULI_PER_BATCH
from workflows.main_cognition.entity_shards import add_entity_context_records, reserve_entity_context

if TYPE_CHECKING:
    from workflows.cognitive_control.host import CognitiveControl


class TriageRejection(BaseModel):
    reason: str
    artifact_path: str
    source_ids: list[int]
    retry_delay_seconds: float | None


class RejectionDiagnostic(BaseModel):
    error_type: str
    reason: str
    traceback: str
    source_ids: list[int]


class AcceptedTriageEvent(BaseModel):
    source_ids: list[int]
    reconsideration_epoch: int
    guidance_tick: int | None
    result: TriageResult


@dataclass(frozen=True, order=True, slots=True)
class TimedFeature:
    world_time: datetime
    record_id: int
    record: Feature = field(compare=False)


class InputTriage(CognitiveWorkflow):
    """Own early classification, leaving state acceptance to cognitive control."""

    DATA_TOPICS = frozenset({"user.input"})
    WORKFLOW_NAME = "input_triage"

    cognitive_control: CognitiveControl
    entity_context_owner: EntityContextOwner | None = None
    capability_owner: CapabilitySnapshotOwner | None = None
    workflow_catalogue: WorkflowCatalogue | None = None

    def deliver(self, envelope: Envelope) -> None:
        """Register replayed input before queueing its classification."""
        if envelope.kind != "control":
            self.cognitive_control.register_input(InputSourcePayload.model_validate(envelope.payload).knoxel_id)
        super().deliver(envelope)

    def handle_batch(self, batch: list[Envelope]) -> None:
        """Retry transient failures and isolate input that exceeds a compact prompt."""
        remaining: list[Envelope] = []
        for envelope in batch:
            source_id = InputSourcePayload.model_validate(envelope.payload).knoxel_id
            if not self.cognitive_control.has_assessment(source_id):
                remaining.append(envelope)
        pending: deque[list[Envelope]] = deque()
        for start in range(0, len(remaining), TRIAGE_STIMULI_PER_BATCH):
            pending.append(remaining[start:start + TRIAGE_STIMULI_PER_BATCH])
        while pending and not self.stop_event.is_set():
            current = pending.popleft()
            try:
                self.classify_batch(current)
            except RequiredContextTooLarge as error:
                self.record_rejection(current, error, retry_delay_seconds=None)
                if len(current) == 1:
                    raise
                else:
                    middle = len(current) // 2
                    pending.appendleft(current[middle:])
                    pending.appendleft(current[:middle])

    def classify_batch(self, batch: list[Envelope]) -> None:
        """Classify one batch, retrying only failures that can change on retry."""
        delay = CYCLE_RETRY_DELAY_SECONDS
        format_rejections = 0
        while not self.stop_event.is_set():
            try:
                with inference_role(InferenceRole.Triage):
                    super().handle_batch(batch)
                return
            except (ModelError, ModelFormatError, GhostConflict) as error:
                if isinstance(error, ModelFormatError):
                    format_rejections += 1
                    assert self.stage_model is not None
                    if format_rejections >= self.stage_model.connection.io.validation_attempts:
                        self.record_rejection(batch, error, retry_delay_seconds=None)
                        raise AnswerAttemptsExhausted("", "Input triage exhausted its format retries.") from error
                self.record_rejection(batch, error, retry_delay_seconds=delay)
                if self.stop_event.wait(delay):
                    return
                delay = min(delay * 2, CYCLE_RETRY_MAX_DELAY_SECONDS)

    def record_rejection(self, batch: list[Envelope], error: Exception, *, retry_delay_seconds: float | None) -> None:
        """Keep the original exception and traceback with the invocation."""
        source_ids = [InputSourcePayload.model_validate(envelope.payload).knoxel_id for envelope in batch]
        diagnostic = RejectionDiagnostic(error_type=type(error).__name__, reason=format_error(error),
            traceback=traceback.format_exc(), source_ids=source_ids)
        path = self.runtime_root / "kernel" / str(self.invocation_id) / "triage-rejected.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(diagnostic.model_dump_json(indent=2), encoding="utf-8")  # pm-lint: allow PM007 -- exception receipt on disk
        rejection = TriageRejection(reason=diagnostic.reason, artifact_path=str(path), source_ids=source_ids,
                                   retry_delay_seconds=retry_delay_seconds)
        self.bus.put(new_envelope(self.module_id, "telemetry", "triage.rejected", batch[-1].correlation_id,
            rejection.model_dump(mode="json")))  # pm-lint: allow PM007 -- serialize typed telemetry at the bus boundary

    def prepare_input(self, batch: list[Envelope]) -> dict[str, JsonValue]:  # pm-lint: allow PM004 -- workflow driver's serialized request boundary
        """Freeze identity, accepted guidance, and only the relevant dialogue."""
        assert self.ghost is not None, "Early triage requires its injected memory store."
        assert isinstance(self.last_environment, MemoryBashEnvironment), "Early triage requires a frozen memory environment."
        view = self.last_environment.ghost_view
        assert view is not None, "Early triage requires a frozen memory snapshot."
        tracing = RuleCapture((REPOSITORY / "workflows/entity_context/projection.py",))
        request = build_input_request(self.ghost, view, batch, run_id=self.invocation_id or "", tracing=tracing,
                                      check_prior_tasks=self.workflow_catalogue is not None)
        request.renderer_returns = tuple(tracing.returns)
        request.tracing_warning = tracing.warning
        heads = set(request.evidence.current_head_ids)
        sources: list[TriageSource] = []
        ghost_id = self.ghost.ghost_config.companion_name
        granted: list[GrantedRecord] = []
        for record_id, fingerprint in sorted(request.evidence.record_fingerprints.items()):
            record = view.get(record_id)
            dependency = SourceDependency(record_id=record_id, revision=view.revisions[record_id],
                                          fingerprint=fingerprint, current_head=record_id in heads)
            identity = GrantedRecord(key=CommittedRecordKey(ghost_id=ghost_id, record_id=record_id),
                                     revision=dependency.revision, fingerprint=fingerprint, scope=record.scope)
            granted.append(identity)
            seeded = "seed_sha256" in record.metadata
            envelope = RecordEnvelope.capture(record, identity, event_time_known=not seeded)
            sources.append(TriageSource(dependency=dependency, scope=record.scope, evidence_role=evidence_role(view, record),
                envelope=envelope, record_type=persisted_type_name(type(record)),
                time_provenance="seed_record_time" if seeded else "record_world_time"))
        request.compiler_sources = tuple(sources)
        request.compiler_grant = ReadGrant(ghost_id=ghost_id, invocation_id=request.cycle.run_id, records=tuple(granted))
        if self.workflow_catalogue is not None:
            request.body_target = self.workflow_catalogue.body_target()
            request.direct_workflows = self.workflow_catalogue.direct_request_options()
            if len(request.cycle.stimuli) == 1:
                source_id = request.cycle.stimuli[0].knoxel_id
                with self.ghost.lock:
                    current = self.ghost.snapshot(capture=False)
                    pending = self.cognitive_control.pending_body_report(current, source_id)
                if pending is not None and pending in request.evidence.record_fingerprints:
                    request.pending_report_id = pending
        if self.capability_owner is not None:
            capabilities = self.capability_owner.snapshot()
            request.cycle.runtime_orientation = capabilities.runtime_orientation
            request.allow_idle_status = (
                self.workflow_catalogue is not None and capabilities.minecraft.status == "connected"
                and (request.body_target is None or request.body_target.state == "cancelled"))
        if self.entity_context_owner is not None:
            observer_id = request.cycle.self_entity_id
            if observer_id is None:
                raise ValueError("Immediate entity maintenance requires the configured companion identity.")
            request.entity_extraction_input = capture_entity_extraction(self.entity_context_owner, view,
                subject_ids=[item.entity_id for item in request.cycle.stimuli], incoming_speakers=True,
                observer_entity_id=observer_id, source_ids=[item.knoxel_id for item in request.cycle.stimuli],
                evidence_ids=list(request.evidence.record_fingerprints), as_of_utc=request.cycle.cycle_time,
                token_budget=shard_constants.WORKSPACE_TAIL_TOKENS)
        return request.model_dump(mode="json")  # pm-lint: allow PM007 -- serialize request to the workflow driver

    def publish_output(self, report: dict[str, JsonValue], batch: list[Envelope]) -> None:  # pm-lint: allow PM004 -- incoming workflow driver report
        """Accept the durable assessment before waking cognition and speech."""
        assert self.ghost is not None
        assessment = EarlyTriageAssessment.model_validate(report)
        accepted = self.cognitive_control.accept_triage(assessment)
        for envelope in batch:
            source_id = InputSourcePayload.model_validate(envelope.payload).knoxel_id
            action_id = accepted.routine_task_action_ids.get(source_id)
            if action_id is None:
                continue
            action = self.ghost.snapshot({action_id}).get(action_id)
            pending = PendingDispatch.model_validate(action.metadata)
            self.bus.put(new_envelope(self.module_id, "data", "action.request",
                pending.dispatch_correlation, pending.dispatch_payload.payload(),
                target=pending.dispatch_target, causation_id=envelope.id))
        event = AcceptedTriageEvent(source_ids=accepted.source_ids, reconsideration_epoch=accepted.reconsideration_epoch,
                                  guidance_tick=accepted.guidance_tick, result=accepted.result)
        self.bus.put(new_envelope(self.module_id, "telemetry", "triage.accepted", "",
                                 event.model_dump(mode="json")))  # pm-lint: allow PM007 -- bus event serialization

def build_input_request(ghost: MemoryStore, view: Snapshot, batch: list[Envelope], *,
                        run_id: str, tracing: RuleCapture | None = None,
                        check_prior_tasks: bool = False) -> InputTriageRequest:
    """Freeze attributed input and accepted guidance for triage or ordinary selection."""
    with ghost.lock:
        companion = ghost.get_companion_name()
        user = ghost.get_user_name()
        previous = deepcopy(ghost.latest_main_state(view))
        sources = [view.all_knoxels[InputSourcePayload.model_validate(item.payload).knoxel_id] for item in batch]
        source_scopes = tuple(source.scope for source in sources)
        now = vclock.utcnow()
        window_request = ShardContextRequest(companion_name=companion, user_name=user, as_of_utc=now,
            main_tick=previous.tick_id if previous is not None else None,
            scopes=source_scopes, excluded_ids=frozenset(source.id for source in sources))
        identities = WindowIdentities.from_view(view, window_request)
        user_id = identities.user_id
        self_id = identities.companion_id
        stimuli = [Stimulus(knoxel_id=source.id, source="user_input", text=source.content,
            correlation_id=envelope.correlation_id, scope=source.scope,
            entity_id=dialogue_partner(source, identities.names, user_id, self_id)  # pm-lint: allow PM005 -- actual entity IDs indexed by name or alias
                      if isinstance(source, Feature) else user_id)
            for source, envelope in zip(sources, batch, strict=True)]
        partner_ids = {item.entity_id for item in stimuli if item.entity_id is not None}
        partner_scopes = {partner_id: tuple(source.scope for stimulus, source in zip(stimuli, sources, strict=True)
                                            if stimulus.entity_id == partner_id)
                          for partner_id in partner_ids}
        direct_partner = next(iter(partner_ids)) if len(partner_ids) == 1 else None
        shared = len(partner_ids) > 1
        audience = window_request.model_copy(update={  # pm-lint: allow PM005 -- restrict the same window to the observed speakers
            "partner_entity_id": direct_partner, "partner_entity_ids": frozenset(partner_ids) if shared else frozenset(),
            "partner_name": None if partner_ids else user, "address_dialogue": shared})
        candidates = ShardContextCandidates.read(view, audience)
        if shared and len(set(source_scopes)) > 1:
            # Each speaker contributes history in just the scopes of their own inputs.
            candidates = replace(candidates, dialogue=tuple(line for line in candidates.dialogue
                if line.partner_id is not None and line.scope in partner_scopes[line.partner_id]))
        window = candidates.capture()
        if not partner_ids and user_id is not None:
            partner_scopes[user_id] = source_scopes
        identity = capture_identity(view, audience=audience, character_card=ghost.ghost_config.character_card_story,
                                    partner_scopes=partner_scopes)  # pm-lint: allow PM005 -- scopes per speaker ID
        narrative_ids = identity.narrative_ids()
        # Current input is already rendered as a stimulus. Include it here so
        # Interaction can see its own accepted classification on a fresh view.
        conversation_audience = audience.model_copy(update={"excluded_ids": frozenset()})  # pm-lint: allow PM005 -- change a single audience constraint
        conversations: list[ConversationContext] = []
        for partner_id in sorted(partner_ids):
            scopes_for_partner = set(partner_scopes[partner_id])
            if len(scopes_for_partner) != 1:
                # The entity shard cannot present two distinct realities as one.
                continue
            scope = next(iter(scopes_for_partner))
            conversations.append(conversation_context(view, partner_entity_id=partner_id,
                scope=scope, audience=conversation_audience))
        dialogue = {line.record_id: line for line in candidates.dialogue}
        ordered_features = sorted(TimedFeature(record.timestamp_world_begin, record.id, record)
            for record in view.features() if record.id in view.revisions and audience.visible(record)
            and native_private_feature(record, companion, self_id))
        features = [item.record for item in ordered_features]
        keys = [SELF_SHARD, *(ShardKey(kind="entity", ref=str(key)) for key in sorted(partner_ids))]
        streams: list[ShardStream] = []
        records = {source.id: record_view(source) for source in sources}
        for record_id in (*window.source_ids, *narrative_ids):
            records[record_id] = record_view(view.get(record_id))
        if previous is not None:
            previous.workspace.entity_shards = {key: shard for key, shard in previous.workspace.entity_shards.items()
                                                if key in partner_ids}
            previous.workspace.workflow_shards.clear()
            for shard in previous.workspace.all_shards():
                # The current grant can exclude a matter held by the previous
                # cycle. Only the fresh scoped projection above crosses here.
                shard.conversation = None
                scopes = partner_scopes[int(shard.key.ref)] if shard.key.kind == "entity" else source_scopes
                eligible: set[int] = set()
                for record_id in [*shard.item_ids(), *shard.tail_ids]:
                    record = view.get(record_id)
                    if (record_id not in view.all_knoxels or record_id not in view.revisions
                            or record.scope not in scopes or not audience.visible(record)):
                        continue
                    if isinstance(record, Feature) and not native_private_feature(record, companion, self_id):
                        continue
                    if isinstance(record, Feature) and record.feature_type == FeatureType.Dialogue:
                        if record_id not in dialogue:
                            continue
                        if shard.key.kind == "entity" and dialogue[record_id].partner_id != int(shard.key.ref):
                            continue
                    eligible.add(record_id)
                    records[record_id] = record_view(record)
                shard.items = [item for item in shard.items if item.record_id in eligible]
                shard.tail_ids = [record_id for record_id in shard.tail_ids if record_id in eligible]
        for key in keys:
            if key == SELF_SHARD:
                thought_types = {FeatureType.Thought, FeatureType.ExternalThought,
                                 FeatureType.InnerMonologue, FeatureType.SubjectiveExperience}
                selected = [record for record in features if record.feature_type in thought_types]
            else:
                partner_id = int(key.ref)
                selected = [record for record in features if record.id in dialogue and dialogue[record.id].partner_id == partner_id]
            selected = selected[-shard_constants.WORKSPACE_TAIL_CANDIDATES:]
            streams.append(ShardStream(key=key, record_ids=[record.id for record in selected]))
            for record in selected:
                records[record.id] = record_view(record)
        for record in records.values():
            if record.record_id in dialogue:
                line = dialogue[record.record_id]
                record.dialogue_partner_id = line.partner_id
                if shared:
                    record.display_source = f"{line.speaker} to {line.listener or 'unknown listener'}"
            record.embedding = []  # Triage renders text and performs no similarity calculation.
        guidance_partners: list[int | None] = list(sorted(partner_ids)) if partner_ids else [user_id]
        guidance = [build_situational_guidance(
            view, as_of_utc=now, companion_name=companion, user_name=user,
            partner_entity_id=partner_id,
            supported_capabilities=ghost.ghost_config.supported_capabilities,
            scopes=partner_scopes[partner_id] if partner_id in partner_scopes else source_scopes)
            for partner_id in guidance_partners]
        goals = [item for item in active_intentions(view) if item.scope in source_scopes][:8]
        with tracing.recording() if tracing else nullcontext():
            add_entity_context_records(view, records, guidance)  # pm-lint: allow PM005 -- projected records indexed by knoxel ID
        if previous is not None:
            reserve_entity_context(previous.workspace, records, guidance, tick=previous.tick_id)  # pm-lint: allow PM005 -- projected records indexed by knoxel ID
        world = next((record for record in reversed(features)
                      if record.feature_type == FeatureType.WorldEvent and record.metadata.get("origin") == "minecraft.world"), None)
        required_images: set[str] = set()
        for record in records.values():
            required_images.update(image_ids(record.content))
        images: list[RecordImage] = []
        for image_id in sorted(required_images):
            image = ghost.find_image(image_id)
            if image is not None:
                images.append(image)
        cycle = CycleRequest(
            images=tuple(images), shard_window=window, conversations=tuple(conversations),
            latest_body_observation_id=world.id if world else None,
            latest_body_observation=(f"Last observed at {world.timestamp_world_begin} [source {world.id}]: {world.content[:1200]}"
                                     if world else ""),
            run_id=run_id, correlation_id=batch[-1].correlation_id, companion_name=companion, user_name=user,
            user_entity_id=user_id, self_entity_id=self_id,
            entity_names={key: view.get(key).content for key in partner_ids},  # pm-lint: allow PM005 -- names indexed by participant entity ID
            previous_state=previous, stimuli=stimuli, records=records, streams=streams,  # pm-lint: allow PM005 -- frozen records indexed by knoxel ID
            character_card=ghost.ghost_config.character_card_story,
            identity=identity, narrative_ids=narrative_ids,
            state_summary=previous.broadcasts[-1].summary if previous and previous.broadcasts else "",
            active_goals=[item.content for item in goals], cycle_time=now,
            situational_guidance=guidance,
        )
        evidence_ids = set(records.keys())
        # A follow-up can arrive after the worker finished but before the
        # companion spoke about it. Bind the report to this dispatch decision.
        if check_prior_tasks and direct_partner is not None and len(set(source_scopes)) == 1:
            scope = source_scopes[0]
            runs = partner_runs(ghost, direct_partner, scope, view)
            for run in include_outcomes(view, recent_runs(runs), scope):
                if run.outcome_id is not None:
                    cycle.managed_runs.append(run)
                    cycle.records[run.outcome_id] = record_view(view.get(run.outcome_id))
                    evidence_ids.add(run.outcome_id)
        evidence_ids.update(identity.source_ids())
        for conversation in conversations:
            evidence_ids.update(conversation.source_ids())
        evidence_ids.update(window.source_revisions())
        if world is not None:
            evidence_ids.add(world.id)
        evidence_ids.update(item.id for item in goals)
        for item in guidance:
            evidence_ids.update(item.source_revisions())
        request = InputTriageRequest(cycle=cycle,
            source_fingerprints={source.id: source_fingerprint(source) for source in sources},  # pm-lint: allow PM005 -- stimulus fingerprints by record ID
            guidance_tick=previous.tick_id if previous is not None else None,
            evidence=TriageEvidence(record_fingerprints={key: source_fingerprint(view.get(key))  # pm-lint: allow PM005 -- evidence fingerprints by record ID
                                                        for key in evidence_ids},
                                    commit_ids=sorted(view.commit_ids),
                                    current_head_ids=sorted(evidence_ids.intersection(view.all_knoxels))))
    return request
