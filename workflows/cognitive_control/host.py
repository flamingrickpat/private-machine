"""Durable inference pauses and replayable timeout stimuli.

The memory store owns every transition. No transition calls a model. A timeout
commits a pending wake record before bus publication. Main cognition consumes
that record in its own commit. Restart replays unconsumed records, not elapsed
private work. Bus publication alone is not an acknowledgment.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import datetime, timedelta, timezone
import logging
from threading import Condition, Event
from time import monotonic
from typing import TYPE_CHECKING, Any

from pm.bus.envelopes import Envelope, new_envelope, new_id
from pm.constants import REPLY_WAIT_WARNING_SECONDS
from pm.host.application import Application, BusModule
from pm.memory.snapshot import GhostCancelled, GhostConflict, Snapshot
from pm.memory.checkpoint import CommitReceipt
from pm.memory.reconsolidation.coordination import ReconsolidationCoordinator
from pm.llm.concurrency import InferenceAdmission, InferenceRole
from pm.memory.dependencies import source_fingerprint
from pm.memory.write_batch import WriteBatch
from pm.memory.read_scope import ReadScope
from pm.records.enums import FeatureType, InterlocusType, SourceKind
from pm.records.base import Provenance
from pm.records.memory_records import ActionSchemaRecord, Feature, new_feature
from pm.records.lineage import RecordLineage
from workflows.cognitive_control.schemas import ControlConfig, WaitRequest
from workflows.public_speech.publication_control import PublicationControl, ReplySuperseded, validate_unmanaged_selection, validate_unmanaged_action
from workflows.input_triage.schemas import EarlyTriageAssessment
from workflows.input_triage.workflow_requests import stage_workflow_requests
from workflows.public_speech.dependencies import is_public_player_dialogue, latest_partner_input
from workflows.main_cognition.catalogue import WorkflowCatalogue
from workflows.main_cognition.schemas import ActionRequest, TriageResult
from workflows.entity_context.owner import EntityContextOwner
from workflows.entity_context.schemas import EntityUpdateResult

if TYPE_CHECKING:
    from pm.memory.store import MemoryStore
    from workflows.interaction.host import Interaction
    from workflows.main_cognition.host import MainCogLoop


class CognitiveControl(BusModule):
    """Own waits, external-input fences, and the wake outbox.

    The process clock supplies UTC wall time. Persisted deadlines survive process stops.
    A backward clock change delays a deadline. A forward change can expire it.
    Elapsed-time receipts never claim cognition during the gap.
    """

    def __init__(self, module_id: str, application: Application, tick_seconds: float | None,
                 *, ghost: MemoryStore, config: ControlConfig | None = None,
                 reconsolidation: ReconsolidationCoordinator | None = None) -> None:
        super().__init__(module_id, application, tick_seconds)
        self.ghost = ghost
        self.config = config or ControlConfig()
        self.reconsolidation = reconsolidation or ReconsolidationCoordinator(ghost, application.clock)
        # Accepted cycles retain the generation across process stops. Without
        # this watermark, restart can discard a valid continuing episode.
        self.generation = max([0,
            *(int(item.metadata.get("control_generation", 0)) for item in ghost.all_features),
            *(item.control_generation for item in ghost.states),
            *(int(item.metadata.get("generation", 0)) + 1 for item in ghost.all_features
              if item.metadata.get("control_kind") == "inference_wait")])
        self.inference_admission: InferenceAdmission | None = None
        self.cancel_private: Callable[[], None] = lambda: None
        self._pending_inputs: set[str] = set()
        self._seen_inputs: set[str] = set()
        self._enqueued_wakes: set[int] = set()
        # Evidence that arrived during a wait and was held for the next cycle.
        # This list is in memory only, like the poller that produced it.
        self._deferred: list[Envelope] = []
        self.input_triage_enabled: bool = False
        self._assessments: dict[int, EarlyTriageAssessment] = {}
        self._pending_triage: set[int] = set()
        # Private acceptance waits on this condition while input is
        # unclassified. Waiting on it releases the store lock completely, also
        # when the caller holds that lock around its own staging.
        self._classification_changed: Condition = Condition(ghost.lock)
        self._critical_sources: set[int] = set()
        self._reconsideration_epoch: int = 0
        self._critical_accepted_tick: int = 0
        self.cancel_critical_private: Callable[[], None] = lambda: None
        self.prioritize_critical: Callable[[set[int]], None] = lambda source_ids: None
        self.cancel_public_drafts: Callable[[int], None] = lambda epoch: None
        self.interaction: Interaction | None = None
        self.main_cognition: MainCogLoop | None = None
        self.entity_context_owner: EntityContextOwner | None = None
        self.workflow_catalogue: WorkflowCatalogue | None = None

    def validate_selection(self, selection_id: str) -> None:
        if self.interaction is None:
            validate_unmanaged_selection(selection_id)
        else:
            self.interaction.validate_selection(selection_id)

    def refresh_selection(self, selection_id: str) -> None:
        if self.interaction is None:
            validate_unmanaged_selection(selection_id)
        else:
            self.interaction.refresh_selection(selection_id)

    def refresh_action(self, request: ActionRequest) -> None:
        if request.interaction_selection_id:
            self.refresh_selection(request.interaction_selection_id)
        elif self.main_cognition is not None and request.knoxel_id is not None:
            self.main_cognition.defer_public_action(request)
        else:
            validate_unmanaged_action(request)

    def enable_input_triage(self) -> None:
        """Reconstruct unresolved classification and reconsideration from memory.

        Historical input already claimed by accepted cognition needs no new
        classification. Durable Critical assessments remain required until an
        accepted cycle actually claims their sources.
        """
        with self.ghost.lock:
            self.input_triage_enabled = True
            claimed = {source_id: state.tick_id for state in self.ghost.states
                       for source_id in state.claimed_ids()}
            for record in self.ghost.all_features:
                if record.metadata.get("control_kind") != "input_triage":
                    continue
                assessment = EarlyTriageAssessment.model_validate(record.metadata["assessment"])
                if assessment.entity_proposals is not None:
                    if assessment.entity_outcomes is None or len(assessment.entity_outcomes) != len(assessment.entity_proposals):
                        raise ValueError("An entity-aware assessment requires every atomic update outcome.")
                    if any(item.disposition == "deferred" for item in assessment.entity_outcomes):
                        raise ValueError("A retained assessment cannot bypass a deferred immediate entity update.")
                self._reconsideration_epoch = max(self._reconsideration_epoch, assessment.reconsideration_epoch)
                for source_id in assessment.source_ids:
                    self._assessments[source_id] = assessment
                for item in assessment.result.items:
                    if item.category == "Critical" and assessment.reminded_source_id is None:
                        if item.knoxel_id in claimed:
                            self._critical_accepted_tick = max(self._critical_accepted_tick, claimed[item.knoxel_id])
                        elif self.ghost.get_knoxel_by_id(item.knoxel_id).metadata.get("exchange_status") == "pending":
                            self._critical_sources.add(item.knoxel_id)
            for record in self.ghost.all_features:
                if (record.metadata.get("exchange_correlation") and record.metadata.get("exchange_status") == "pending"
                        and record.id not in claimed and record.id not in self._assessments):
                    self._pending_triage.add(record.id)

    def register_input(self, source_id: int) -> None:
        """Fence a committed input under the same store lock as publication."""
        if not self.input_triage_enabled:
            return
        with self.ghost.lock:
            self.ghost.snapshot({source_id}).get(source_id)
            if source_id not in self._assessments:
                self._pending_triage.add(source_id)

    def has_assessment(self, source_id: int) -> bool:
        """Return whether this source already has an accepted early assessment."""
        with self.ghost.lock:
            return source_id in self._assessments

    def pending_body_report(self, view: Snapshot, source_id: int) -> int | None:
        """Offer the immediately preceding unanswered report from this player in this scope.

        A chain of reminders can point back to a single original request. A
        different intervening instruction ends the chain, even if a later
        message happens to repeat the original wording.
        """
        source = view.get(source_id)
        if not isinstance(source, Feature) or not is_public_player_dialogue(source):
            return None
        previous = latest_partner_input(view, partner_entity_id=source.entity_id or None,
                                        partner_name=source.source, scopes=[source.scope], before=source.id)
        if previous is None:
            return None
        with self.ghost.lock:
            prior = self._assessments.get(previous)
            if prior is None:
                return None
            root = prior.reminded_source_id or previous
            assessment = self._assessments[root]
            action_id = assessment.routine_task_action_ids.get(root)
            if action_id is None or not any(item.knoxel_id == root and item.body_operation in {"status", "stop", "yield"}
                                            for item in assessment.result.items):
                return None
        if root not in view.all_knoxels or action_id not in view.all_knoxels:
            return None
        original = view.get(root)
        if (not isinstance(original, Feature) or original.metadata.get("exchange_status") != "pending"
                or original.scope != source.scope
                or original.source != source.source or original.entity_id != source.entity_id):
            return None
        action = view.get(action_id)
        if action.metadata.get("dispatch_status") in {"cancelled", "deferred"}:
            return None
        if action.metadata.get("dispatch_target") == "dialogue_assistant":
            return root if action.metadata.get("dispatch_status") == "pending" else None
        # A management request may still be settling. A failed or retired
        # final speech action must never absorb a new player turn.
        for reply in reversed(list(view.all_knoxels.values())):
            if (isinstance(reply, ActionSchemaRecord) and reply.metadata.get("source_action_schema_id") == action_id
                    and reply.metadata.get("dispatch_target") == "dialogue_assistant"):
                return root if reply.metadata.get("dispatch_status") == "pending" else None
        return root

    def classification_pending(self) -> bool:
        """Check the unknown-input barrier while holding the publication lock."""
        with self.ghost.lock:
            return bool(self._pending_triage)

    def report_reminders(self, source_id: int) -> set[int]:
        """Read only host-verified links, including those recovered after a restart."""
        with self.ghost.lock:
            return {key for key, assessment in self._assessments.items() if assessment.reminded_source_id == source_id}

    def accept_triage(self, assessment: EarlyTriageAssessment) -> EarlyTriageAssessment:
        """Commit classification before releasing its unknown-input barrier."""
        critical = {item.knoxel_id for item in assessment.result.items if item.category == "Critical"}
        with self.ghost.lock, ReadScope() as acceptance_reads:
            if assessment.compilation is not None:
                assessment.compilation.check_deadline(datetime.now(timezone.utc))
            # A control receipt preserves its exact supplied evidence, not
            # speculative branches captured by the surrounding workflow view.
            acceptance_reads.collecting = False
            source_ids = set(assessment.source_ids)
            if (len(assessment.source_ids) != len(source_ids)
                    or not source_ids.issubset(assessment.evidence.record_fingerprints)
                    or set(assessment.source_fingerprints) != source_ids
                    or {item.knoxel_id for item in assessment.result.items} != source_ids
                    or len(assessment.result.items) != len(source_ids)):
                raise ValueError("Early triage must classify exactly its supplied source IDs.")
            for source_id in source_ids:
                if source_fingerprint(self.ghost.snapshot({source_id}).get(source_id)) != assessment.source_fingerprints[source_id]:
                    raise GhostConflict(f"Triage source {source_id} changed during classification.")
                if source_id in self._assessments:
                    raise ValueError(f"Source {source_id} already has an accepted assessment.")
            evidence_view = self.ghost.recovery_snapshot(capture=False)
            required_heads = set(assessment.evidence.current_head_ids) | source_ids
            for source_id, fingerprint in assessment.evidence.record_fingerprints.items():
                if source_id in required_heads and source_id not in evidence_view.all_knoxels:
                    raise GhostConflict(f"Triage evidence {source_id} acquired an accepted successor.")
                if source_fingerprint(evidence_view.get(source_id)) != fingerprint:
                    raise GhostConflict(f"Triage evidence {source_id} changed during classification.")
            if assessment.reminded_source_id is not None:
                root = assessment.reminded_source_id
                if (len(source_ids) != 1 or assessment.result.items[0].body_operation != "reminder"
                        or root not in assessment.evidence.record_fingerprints
                        or root != self.pending_body_report(self.ghost.snapshot(capture=False), assessment.source_ids[0])):
                    raise GhostConflict("The previous body report is no longer pending. Reclassify the player turn.")
                # Reasserting the exact same hold adds no new directive. Keep
                # the original Critical barrier and existing draft alive.
                critical.clear()
            epoch = self._reconsideration_epoch + int(bool(critical))
            batch = self.ghost.begin_batch("input-triage-" + new_id(), embed=False)
            batch.depend_on(assessment.evidence.record_fingerprints,
                            manifest={"kind": "input_triage", "evidence": assessment.evidence.model_dump(mode="json")})
            batch.depend_on_commits(assessment.evidence.commit_ids)
            batch.preserve_on_recovery()
            entity_outcomes: list[EntityUpdateResult] | None = None
            if assessment.entity_proposals is not None:
                if self.entity_context_owner is None:
                    raise RuntimeError("Entity-aware early triage requires its injected staging owner.")
                entity_outcomes = []
                for proposal in assessment.entity_proposals:
                    outcome = self.entity_context_owner.stage_update(batch, proposal)
                    if outcome.disposition == "deferred":
                        raise GhostConflict(f"Immediate entity update requires fresh extraction: {outcome.reason}.")
                    entity_outcomes.append(outcome)
            task_actions: dict[int, int] = {}  # pm-lint: allow PM004 -- action IDs indexed by source knoxel ID
            if self.workflow_catalogue is not None:
                allow_start = not (critical or self._critical_sources or self._pending_triage.difference(source_ids))
                task_actions = stage_workflow_requests(
                    self.ghost, evidence_view, batch, assessment, self.workflow_catalogue, allow_start=allow_start)
            accepted = assessment.model_copy(update={"reconsideration_epoch": epoch, "entity_outcomes": entity_outcomes,
                                                     "routine_task_action_ids": task_actions})
            batch.create(Feature(
                content="; ".join(f"{item.category}: {item.reasoning}" for item in assessment.result.items),
                feature_type=FeatureType.StateUpdate, interlocus=InterlocusType.PrivateInternal,
                provenance=Provenance(source_kind=SourceKind.System, source_ref="input_triage"),
                metadata={"control_kind": "input_triage", "assessment": accepted.model_dump(mode="json")},
                lineage=RecordLineage(episode_id=batch.commit_id, operation="input_triage",
                                     source_event_ids=assessment.source_ids)))
            if assessment.compilation is not None:
                assessment.compilation.check_deadline(datetime.now(timezone.utc))
            self.ghost.commit(batch)
            self._reconsideration_epoch = epoch
            self._critical_sources.update(critical)
            self._pending_triage.difference_update(source_ids)
            self._classification_changed.notify_all()
            for source_id in source_ids:
                self._assessments[source_id] = accepted
            if critical:
                # A Critical assessment changes what the character may do, so it
                # advances the generation that fences every private grant. Work
                # captured before it can never commit afterwards, even once the
                # required sources have been appraised and the barrier clears.
                self.generation += 1
                # Mark the old main invocation interrupted before another
                # writer can observe the required sources at its commit fence.
                self.prioritize_critical(critical)
                self.cancel_public_drafts(epoch)
        if critical:
            self.cancel_critical_private()
        return accepted

    def publication_control(self) -> PublicationControl:
        return self

    def validate_cognition(self, source_ids: Sequence[int]) -> None:
        """Reject an older calculation before any state or action commits."""
        with self.ghost.lock:
            if self._critical_sources.difference(source_ids):
                raise GhostCancelled("New Critical input requires a fresh cycle including its evidence.")

    def wait_for_triage(self, source_ids: Sequence[int], cancel: Event) -> bool:
        """Wait for early classification without holding a store or model slot."""
        warn_at: float | None = monotonic() + REPLY_WAIT_WARNING_SECONDS
        while not cancel.is_set():
            with self.ghost.lock:
                if not self.input_triage_enabled:
                    return True
                missing_sources = set(source_ids).difference(self._assessments)
                if not missing_sources:
                    return True
                if warn_at is not None and monotonic() >= warn_at:
                    logging.getLogger(__name__).warning("Waiting for input triage: source_ids=%s", sorted(missing_sources))
                    warn_at = None
                if self.application.draining.is_set() and not self.application.shutdown_can_finish_cognition(
                    missing_sources
                ):
                    return False
            cancel.wait(0.05)
        return False

    def triage_result(self, source_ids: Sequence[int]) -> TriageResult | None:
        """Return accepted classifications for the given user sources."""
        with self.ghost.lock:
            if not self.input_triage_enabled or not source_ids:
                return None
            assessments = [self._assessments[key] for key in source_ids]
            items = [next(item for item in assessment.result.items if item.knoxel_id == key)
                     for key, assessment in zip(source_ids, assessments, strict=True)]
            return TriageResult(items=items, codelet_budget=max(item.result.codelet_budget for item in assessments))

    def routine_task_sources(self, source_ids: Sequence[int]) -> set[int]:
        """Identify input already owned by a durable worker dispatch."""
        with self.ghost.lock:
            return {key for key in source_ids if key in self._assessments
                    and (key in self._assessments[key].routine_task_action_ids
                         or self._assessments[key].reminded_source_id is not None)}

    def reconsideration_required(self, stop_source: int | None = None) -> bool:
        """Return whether unknown or Critical input currently holds ordinary work."""
        with self.ghost.lock:
            if stop_source is not None and stop_source in self._assessments:
                assessment = self._assessments[stop_source]
                authorized = stop_source in assessment.routine_task_action_ids and any(
                    item.knoxel_id == stop_source and item.body_operation in {"stop", "yield", "status"} for item in assessment.result.items)
                if authorized:
                    return bool(self._pending_triage or self._critical_sources.difference({stop_source}))
            return bool(self._pending_triage or self._critical_sources)

    def wait_for_reconsideration(self, cancel: Event, stop_source: int | None = None) -> bool:
        """Defer ordinary work until required cognition is accepted or stopped."""
        warn_at: float | None = monotonic() + REPLY_WAIT_WARNING_SECONDS
        while not cancel.is_set():
            with self.ghost.lock:
                if not self.reconsideration_required(stop_source):
                    return True
                if warn_at is not None and monotonic() >= warn_at:
                    logging.getLogger(__name__).warning("Waiting for reconsideration: unclassified=%s critical=%s",
                                                       sorted(self._pending_triage), sorted(self._critical_sources))
                    warn_at = None
                if self.application.draining.is_set() and not self.application.shutdown_can_finish_cognition(
                    self._pending_triage
                ):
                    return False
            cancel.wait(0.05)
        return False

    def wait_for_classification(self, cancel: Event) -> bool:
        """Resolve unknown input before deciding whether to supersede a draft."""
        while not cancel.is_set():
            with self.ghost.lock:
                if not self._pending_triage:
                    return True
                if self.application.draining.is_set() and not self.application.shutdown_can_finish_cognition(
                    self._pending_triage
                ):
                    return False
            cancel.wait(0.05)
        return False

    def publication_epoch(self, stop_source: int | None = None) -> int:
        """Capture the Critical assessment epoch while freezing public context."""
        with self.ghost.lock:
            if self.reconsideration_required(stop_source):
                raise ReplySuperseded("Input requires classification or accepted reconsideration.")
            return self._reconsideration_epoch

    def validate_publication(self, epoch: int | None, guidance_tick: int | None, stop_source: int | None = None) -> None:
        """Atomically reject drafts composed before required reconsideration.

        Call while holding ``ghost.lock`` through the durable utterance commit.
        Delivered utterances are already events and never pass this guard again.
        """
        if not self.input_triage_enabled:
            return
        if epoch is None:
            raise ReplySuperseded("Public draft has no early-triage publication stamp.")
        if self.reconsideration_required(stop_source):
            raise ReplySuperseded("New input requires accepted reconsideration before speech.")
        if epoch != self._reconsideration_epoch:
            raise ReplySuperseded("A Critical input superseded this draft's composition context.")
        if guidance_tick is not None and guidance_tick < self._critical_accepted_tick:
            raise ReplySuperseded("Selected action predates the latest accepted Critical reconsideration.")

    #: Events that end a deliberate wait at once. Outside input and work that
    #: needs a decision cannot wait for a quiet window to expire.
    WAKING_EVENTS = frozenset({"failed", "cancelled", "interrupted", "waiting_for_input"})
    #: Events that a wait holds for the next cycle instead of answering now.
    DEFERRED_EVENTS = frozenset({"completed", "gameplay_progress"})

    @staticmethod
    def is_external(envelope: Envelope) -> bool:
        """Identify evidence that ends a deliberate wait at once."""
        if envelope.topic in {"user.input", "workflow.question", "entity.action_reconsider"}:
            return True
        if envelope.topic == "minecraft.world":
            return envelope.payload.get("vitals_alert") is True
        return envelope.topic == "workflow.event" and envelope.payload.get("event") in CognitiveControl.WAKING_EVENTS

    @staticmethod
    def is_deferred(envelope: Envelope) -> bool:
        """Identify evidence that a wait holds instead of answering inside it.

        Routine observations, recoveries and a finished run can wait. Only
        new or escalating body danger or death needs immediate attention.
        Left in the waking tier, the 120 second world poll cut a
        600 second window down to two minutes. :meth:`admit` parks these
        envelopes and the wake path replays them, so the record still reaches
        a cycle and the body poller can clear its pending observation.
        """
        if envelope.topic == "minecraft.world":
            return envelope.payload.get("vitals_alert") is not True
        return envelope.topic == "workflow.event" and envelope.payload.get("event") in CognitiveControl.DEFERRED_EVENTS

    def _record(self) -> Feature | None:
        return next((record for record in reversed(self.ghost.all_features)
                     if record.metadata.get("control_kind") == "inference_wait"), None)

    def waiting(self) -> bool:
        """Return whether a committed wait blocks routine inference."""
        with self.ghost.lock:
            sleep = self.reconsolidation.sleep
            if sleep is not None and sleep.ending:
                return True
            record = self._record()
            return record is not None and record.metadata["status"] == "waiting"

    def wake_before_input(self) -> None:
        """Checkpoint the sleeping character before creating a new user stimulus."""
        with self.ghost.lock:
            if self.reconsolidation.sleep is None:
                return
            self.finish_memory_sleep("user.input")

    def finish_memory_sleep(self, reason: str) -> None:
        """Release the current memory wait after publishing its ready queue."""
        with self.ghost.lock:
            record = self._record()
            sleep = self.reconsolidation.sleep
            if sleep is None or record is None or record.metadata.get("memory_action_id") != sleep.action_record_id:
                raise RuntimeError(f"Cannot finish memory sleep for {reason} without its committed wait.")
            if sleep.ending and record.metadata["status"] == "awake":
                # A prior save failed after the live wake committed. The next
                # input must complete that same save before it can enter.
                self.ghost.save(accept_pending_inputs=False)
                self.reconsolidation.sleep = None
                return
            if record.metadata["status"] != "waiting":
                raise RuntimeError(f"Memory sleep action {sleep.action_record_id} has unexpected state {record.metadata['status']}.")
            self._wake(record, reason, timeout=False, now=self.application.clock.utc().replace(tzinfo=None))

    def finish_memory_work_on_shutdown(self) -> None:
        """Joined workers can no longer add units, so the final save is stable."""
        with self.ghost.lock:
            if self.reconsolidation.sleep is not None:
                self.finish_memory_sleep("shutdown")
            elif self.reconsolidation.publish_ready():
                self.ghost.save(accept_pending_inputs=False)

    def paused_source_ids(self) -> set[int]:
        """Return sources handled by accepted waits, without completing exchanges.

        Restart must not recast a deliberate pause as fresh outside input.
        Original user records keep their pending public-exchange status.
        """
        with self.ghost.lock:
            return {key for record in self.ghost.all_features
                    if record.metadata.get("control_kind") == "inference_wait"
                    for key in record.metadata.get("source_event_ids", [])}

    def observe(self, envelope: Envelope) -> None:
        """Wake before queueing outside input without judging it yet.

        Pending input also prevents a wait between mailbox drain and run start.
        Main cognition clears it only after its result commits successfully.

        Arrival alone does not supersede independent private work. Input is not
        classified yet, so this method cannot know whether it is Critical, and
        an unrelated ordinary message must not discard a bounded private step
        that is already calculating. :meth:`accept_triage` owns the Critical
        cancellation, and :meth:`commit_private` holds acceptance until the
        classification exists. Only a Critical epoch change, an accepted wait,
        or a wake advances the generation that fences private work.
        """
        external = self.is_external(envelope)
        memory_event = (envelope.topic == "workflow.event"
                        and envelope.payload.get("workflow_name") == "memory_reconsolidation"
                        and envelope.payload.get("event") in {"completed", "failed", "cancelled", "interrupted", "start_rejected"})
        if not external and not memory_event:
            return
        woke = False
        with self.ghost.lock:
            memory_terminal = False
            sleep = self.reconsolidation.sleep
            if memory_event and sleep is not None:
                run_id = envelope.payload["run_id"]
                if not isinstance(run_id, str):
                    raise ValueError(f"Memory workflow event {envelope.id} needs a managed run ID, received {run_id!r}.")
                run = self.ghost.managed_runs[run_id]
                if run["authority_record_id"] != sleep.action_record_id:
                    return
                memory_terminal = True
            if not memory_terminal and not external:
                return
            completing_wake = sleep is not None and sleep.ending
            if envelope.id in self._seen_inputs and not completing_wake:
                return
            self._seen_inputs.add(envelope.id)
            self._pending_inputs.add(envelope.id)
            record = self._record()
            reason = f"memory work {envelope.payload['event']}" if memory_terminal else envelope.topic
            if completing_wake:
                self.finish_memory_sleep(reason)
                woke = True
            elif record is not None and record.metadata["status"] == "waiting":
                self._wake(record, reason, timeout=False, now=self.application.clock.utc().replace(tzinfo=None))
                woke = True
        if woke or envelope.topic == "user.input":
            self._flush_deferred()

    def admit(self, envelopes: list[Envelope]) -> tuple[list[Envelope], int]:
        """Discard consumed wakes and private output from an older generation.

        Waiting never consumes fresh outside input: ``observe`` ends the wait
        before delivery. Self-generated frames and old goals cannot end it.

        The result of a selected mental action is kept across generations.
        Main cognition asked for that work, and its result reached appraisal
        after a wait before the work moved into the shared private slot.
        """
        with self.ghost.lock:
            if self.waiting():
                # Hold routine evidence for the next cycle. The parked record
                # stays unclaimed, so the body poller keeps its pending
                # observation and clears it when a later cycle reads it.
                for item in envelopes:
                    if self.is_deferred(item) and item.id not in {held.id for held in self._deferred}:
                        self._deferred.append(item)
                return [], self.generation
            accepted = []
            for envelope in envelopes:
                record = self.ghost.get_knoxel_by_id(envelope.payload.get("knoxel_id", -1))
                if envelope.topic == "cognition.wake":
                    if record is None or record.metadata.get("wake_status") != "pending":
                        continue
                if envelope.topic == "thought.created" and record is not None:
                    generation = record.metadata.get("control_generation")
                    mental_action_result = record.metadata.get("mental_action_id") is not None
                    if generation is not None and generation != self.generation and not mental_action_result:
                        continue
                accepted.append(envelope)
            return accepted, self.generation

    def commit(self, batch: WriteBatch, wait: WaitRequest | None, generation: int,
               *, envelope_ids: set[str] | None = None, wake_ids: Sequence[int] = (),
               private_generation: int | None = None, source_ids: Sequence[int] = ()) -> CommitReceipt:
        """Commit cognition, wake acknowledgment, and a possible wait together.

        Newer input prevents a late Sleep from hiding that input. A private-only
        result from an older generation raises GhostCancelled without a commit.
        Failed commits retain pending input and the wake outbox for recovery.
        """
        armed = False
        handled = envelope_ids or set()
        with self.ghost.lock:
            sleep = self.reconsolidation.sleep
            if sleep is not None and sleep.ending:
                self.finish_memory_sleep("pending wake checkpoint")
            if batch.commit_id in self.ghost.applied_commits:
                return self.ghost.commit(batch)
            self.validate_cognition(source_ids)
            if private_generation is not None and (self.waiting() or private_generation != self.generation):
                raise GhostCancelled("New outside input superseded private cognition.")
            for key in wake_ids:
                record = batch.view().get(key).copy_for_edit()
                if record.metadata.get("wake_status") == "pending":
                    batch.set_lifecycle(record.id, wake_status="consumed", consumed_by=batch.commit_id)
            if wait is not None:
                # Revalidate objects supplied by trusted host callers too.
                wait = WaitRequest.model_validate(wait.model_dump())
                pending_wakes = {record.id for record in self.ghost.all_features
                                 if record.metadata.get("control_kind") == "inference_wake"
                                 and record.metadata.get("wake_status") == "pending"}
                armed = (generation == self.generation and not (self._pending_inputs - handled)
                         and not (pending_wakes - set(wake_ids)))
                if wait.memory_action_id is not None and (self.reconsolidation.closing.is_set() or self._pending_triage - set(source_ids)):
                    armed = False
                paused_sources = set(source_ids)
                if armed:
                    # A wait chosen after private thought also parks earlier
                    # appraised exchanges. Unprocessed input cannot enter this
                    # set and still blocks acceptance through pending input.
                    view = batch.view()
                    appraised = {key for cycle in self.ghost.states for key in cycle.claimed_ids()}
                    for key in appraised & set(view.revisions):
                        source = view.get(key)
                        if source.metadata.get("exchange_status") == "pending":
                            paused_sources.add(key)
                now = self.application.clock.utc().replace(tzinfo=None)
                seconds = None if wait.memory_action_id is not None else min(wait.seconds, self.config.maximum_wait_seconds)
                wake_at = (now + timedelta(seconds=seconds)).isoformat() if seconds is not None else None
                new_feature(self.ghost, wait.reason, FeatureType.StateUpdate,
                    source=self.ghost.get_companion_name(), source_kind=SourceKind.Self,
                    interlocus=InterlocusType.PrivateInternal, changes=batch,
                    metadata={"control_kind": "inference_wait" if armed else "inference_wait_rejected",
                              "status": "waiting" if armed else "superseded",
                              "wake_at": wake_at, "memory_action_id": wait.memory_action_id,
                              "started_at": now.isoformat(), "seconds": seconds,
                              "reason": wait.reason, "generation": self.generation,
                              "source_event_ids": sorted(paused_sources)},
                    lineage=RecordLineage(episode_id=batch.commit_id, operation="inference_wait",
                                          parent_record_ids=list(source_ids), source_event_ids=sorted(paused_sources)))
            receipt = self.ghost.commit(batch)
            if armed and wait is not None and wait.memory_action_id is not None:
                self.reconsolidation.arm_sleep(wait.memory_action_id)
            # The host saves immediately after this commit, under the same lock.
            self.reconsolidation.publish_ready()
            accepted_critical = self._critical_sources.intersection(source_ids)
            if accepted_critical:
                self._critical_sources.difference_update(accepted_critical)
                self._critical_accepted_tick = max(self._critical_accepted_tick, batch.tick_id)
            self._pending_inputs.difference_update(handled)
            if armed:
                # A wait also invalidates output from a private run that has
                # not yet reached its commit boundary.
                self.generation += 1
        if armed:
            self.cancel_private()
        return receipt

    def commit_private(self, batch: WriteBatch, generation: int) -> Any:
        """Accept independent private work under the current scheduling authority.

        An accepted wait, a wake, or a newer Critical epoch rejects the work
        outright: those change what the character may do, not merely what it
        has just been told. Unclassified input instead holds acceptance until
        its assessment exists, because the message might still turn out to be
        Critical. The hold is cooperative and cancellable, and it never
        replaces the sources the work captured.

        The store lock covers the authority check and the durable commit.
        The hold releases that lock completely, including every level a caller
        holds around its own staging. Otherwise the classification this hold
        waits for could never be accepted, because acceptance needs the same
        lock. Other writers can therefore commit during a hold. The batch's own
        revision, source, and family guards reject it if they changed what it
        depends on. A check that the caller made before staging and that the
        batch does not guard is not repeated after a hold.
        """
        with self.ghost.lock:
            while True:
                if self.waiting() or generation != self.generation:
                    raise GhostCancelled("Private work was superseded by a wait or Critical reconsideration.")
                if not self.reconsideration_required():
                    return self.ghost.commit(batch)
                if not self._pending_triage:
                    raise GhostCancelled("Private work predates accepted Critical reconsideration.")
                batch.check_cancelled()
                if (self.stop_event.is_set()
                        or self.application.draining.is_set()
                        and not self.application.shutdown_can_finish_cognition(self._pending_triage)):
                    raise GhostCancelled("Private work stopped while its input awaited classification.")
                # The timeout bounds how late a cancellation or stop is noticed.
                self._classification_changed.wait(0.05)

    def _wake(self, record: Feature, reason: str, *, timeout: bool, now: datetime) -> None:
        memory_action_id: int | None = record.metadata.get("memory_action_id")
        if memory_action_id is not None:
            self.reconsolidation.stop_sleep_preparation(memory_action_id)
            self.reconsolidation.publish_ready()
        batch = self.ghost.begin_batch("wake-" + new_id(), cancel=self.stop_event if memory_action_id is None else None)
        if memory_action_id is not None:
            batch.depend_on([record.id], authority=memory_action_id)
        accepted = batch.view().get(record.id).copy_for_edit()
        batch.set_lifecycle(accepted.id, status="awake", wake_reason=reason, woke_at=now.isoformat())
        if timeout:
            seconds = max(0, (now - datetime.fromisoformat(record.metadata["started_at"])).total_seconds())
            new_feature(self.ghost,
                f"{seconds:.0f} seconds passed since I chose to wait. I can reconsider what to do.",
                FeatureType.WorldEvent, source="cognitive_control", source_kind=SourceKind.System,
                interlocus=InterlocusType.PrivateInternal, changes=batch,
                metadata={"origin": "cognition.wake", "control_kind": "inference_wake",
                          "wake_status": "pending", "source_event_ids": [record.id],
                          "elapsed_seconds": seconds, "memory_kind": "executed_event"},
                lineage=RecordLineage(episode_id=record.lineage.episode_id if record.lineage else batch.commit_id,
                    operation="cognition_wake", sequence=record.lineage.sequence + 1 if record.lineage else 0,
                    parent_record_ids=[record.id], source_event_ids=[record.id]))
        self.ghost.commit(batch)
        if memory_action_id is not None:
            self.generation += 1
            self.ghost.save(accept_pending_inputs=False)
            self.reconsolidation.sleep = None

    def _flush_deferred(self) -> None:
        """Re-publish evidence that a wait held, so the next cycle reads it.

        Each parked envelope goes back to the bus in arrival order with a
        fresh envelope id and its original causation, so a reader can still
        trace it to the module that produced it. The store already holds its
        record, so a stop before republish loses only the delivery: the record
        still reaches a later cycle through the shard tail of its group.
        """
        with self.ghost.lock:
            held, self._deferred = self._deferred, []
        for envelope in held:
            self.bus.put(new_envelope(envelope.source, envelope.kind, envelope.topic,
                                      envelope.correlation_id, dict(envelope.payload),
                                      target=envelope.target, causation_id=envelope.causation_id or envelope.id))

    def release_wakes(self, envelopes: list[Envelope]) -> None:
        """Permit replay after a cancelled or rejected main invocation."""
        with self.ghost.lock:
            self._enqueued_wakes.difference_update(
                int(item.payload["knoxel_id"]) for item in envelopes if item.topic == "cognition.wake")

    def handle_batch(self, batch: list[Envelope]) -> None:
        """Expire a wait, then publish pending wakes once per active invocation.

        A crash before publication leaves a pending record. A crash after main
        commit leaves a consumed record. Restart only replays the former.
        """
        try:
            self._expire_and_publish()
        except GhostCancelled:
            # Shutdown can arrive after timer admission but before checkpoint
            # replacement. It must not turn normal cancellation into a crash.
            if not self.stop_event.is_set():
                raise

    def _expire_and_publish(self) -> None:
        """Commit an expired deadline before publishing its durable outbox."""
        with self.ghost.lock:
            record = self._record()
            now = self.application.clock.utc().replace(tzinfo=None)
            if (record is not None and record.metadata["status"] == "waiting"
                    and record.metadata.get("memory_action_id") is None
                    and now >= datetime.fromisoformat(record.metadata["wake_at"])):
                self._wake(record, "timeout", timeout=True, now=now)
                self.generation += 1
            pending = [record.id for record in self.ghost.all_features
                       if record.metadata.get("control_kind") == "inference_wake"
                       and record.metadata.get("wake_status") == "pending"
                       and record.id not in self._enqueued_wakes]
            self._enqueued_wakes.update(pending)
        for key in pending:
            try:
                self.bus.put(new_envelope(self.module_id, "data", "cognition.wake", "",
                                          {"knoxel_id": key}, target="main_cog"))
            except BaseException:
                with self.ghost.lock:
                    self._enqueued_wakes.discard(key)
                raise
        if not self.waiting():
            self._flush_deferred()
