"""``PublicDialogue``: the shared bus module of Story and Assistant replies.

It validates evidence and commits each utterance before publication. Story
and Assistant subclass it. Completed drafts receive a review. Critical
reconsideration cancels obsolete calculation; its epoch still fences publication
when completion races cancellation. Story revises rejected
drafts within the configured validation budget. Internal errors reach the application. Host failure strings never become companion speech.
"""
from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING

from pm import vclock
from pm.memory.observations import CameraContinuity
from pm.bus.envelopes import Envelope, new_envelope, new_id
from pm.llm.completion import AnswerAttemptsExhausted
from pm.llm.concurrency import InferenceAdmission, InferenceRole, inference_role
from pm.memory.evidence import EvidenceItem
from pm.memory.snapshot import Snapshot
from pm.records.cognitive_records import ExpectationRecord
from pm.records.memory_records import Feature
from pm.records.world_records import BodyEpisodeRecord
from pm.runs.workflow_module import CognitiveWorkflow
from pm.utils.llm_validation import format_error
from workflows.inner_thought.expectations import effect_id
from workflows.main_cognition.schemas import ActionMetadata, ActionRequest, Stimulus
from workflows.minecraft_body.capabilities import (
    CapabilitySnapshot,
    CapabilitySnapshotOwner,
)
from workflows.public_speech.dependencies import (
    InteractionContextChanged,
    PartnerFrontierChanged,
)
from workflows.public_speech.public_context import build_public_context, order_dialogue
from workflows.public_speech.publication import (
    ReplyCoverage,
    commit_public_reply,
    exchange_record,
    publish_reply,
    retire_answered_action,
    retire_obsolete_minecraft_reply,
)
from workflows.public_speech.publication_control import (
    PublicationControl,
    ReplySuperseded,
)
from workflows.public_speech.shard_context import capture_reply_window, shard_context

if TYPE_CHECKING:
    from pydantic import JsonValue

    from pm.memory.embeddings import EmbeddingService
    from workflows.public_speech.context_planning import PlannedContext
    from workflows.public_speech.public_context import PublicContext
    from workflows.public_speech.speech_slip import PossibleSlip


@dataclass(frozen=True, slots=True)
class ReplyEvidence:
    """One grant across retrieval, story, review and repair. Never serialize the store."""

    view: Snapshot
    captured_at: datetime
    capabilities: CapabilitySnapshot | None
    permitted_runs: frozenset[str]
    outcome_ids: tuple[int, ...]


class PublicDialogue(CognitiveWorkflow):
    """Shared evidence guards and visible failures for public workflows."""

    WORKFLOW_NAME: str
    CONTEXT_PLAN: str = "story"
    capability_owner: CapabilitySnapshotOwner | None = None
    inference_admission: InferenceAdmission | None = None

    # Shared embedding service for context planning. The assembly sets it;
    # without it, planning scores lexically.
    context_embeddings: EmbeddingService | None = None

    # Input token budget from the model's serving context * context_input_fraction.
    # The assembly sets it once at startup. Without it, the plan YAML value is used.
    context_budget: int | None = None
    cognitive_control: PublicationControl | None = None
    _composing_reply: bool = False
    _reply_committed: bool = False
    _interrupted_epoch: int | None = None
    _interrupted_task_reason: str = ""

    def defer_for_critical(self, epoch: int) -> None:
        """Stop obsolete generation/review while retaining accepted utterances.

        The state owner calls this after accepting a Critical assessment.
        Explicit owner cancellation never sets the reconsideration marker.
        The durable publication guard still rejects a late model completion.
        """
        assert self.ghost is not None
        with self.ghost.lock:
            if not self._composing_reply or self._reply_committed:
                return
            self._interrupted_epoch = epoch
            self.run_stop.set()

    def partner_stimuli(self, request: ActionRequest) -> list[Stimulus]:
        """Return the spoken lines of the request's stimuli, with their accepted text.

        A spoken line is a ``Dialogue`` feature from the user or another
        agent, such as a second companion. Attribution comes from the
        accepted record, not from the request. Private thoughts and system
        events never become speech, even when their text resembles dialogue.
        A stimulus that does not exist raises KeyError.
        """
        from pm.records.enums import SourceKind
        from workflows.public_speech.utterances import is_public_dialogue
        result: list[Stimulus] = []
        assert self.ghost is not None
        with self.ghost.lock:
            companion = self.ghost.get_entity_id(self.ghost.get_companion_name())
            partner = request.partner_name or self.ghost.get_user_name()
            for item in request.stimuli:
                record = self.ghost.get_knoxel_by_id(item.knoxel_id)
                if record is None:
                    raise KeyError(f"Public stimulus does not exist: {item.knoxel_id}")
                if (isinstance(record, Feature) and is_public_dialogue(record)
                        and record.provenance is not None
                        and record.provenance.source_kind in {SourceKind.User, SourceKind.Agent}):
                    if record.addressee_entity_id and record.addressee_entity_id != companion:
                        continue
                    if self.WORKFLOW_NAME == "dialogue_assistant":
                        # Only the actual partner can issue a direct command.
                        if request.partner_entity_id and record.entity_id:
                            if record.entity_id != request.partner_entity_id:
                                continue
                        elif record.source != partner:
                            continue
                    confirmed = item.model_copy()
                    confirmed.text = record.content
                    result.append(confirmed)
        return result

    def freeze_reply(self, request: ActionRequest) -> ReplyEvidence:
        """Resume the original fast choice or start a fresh execution of a main action."""
        from workflows.public_speech.ontology import observe_ontology
        assert self.ghost is not None
        if request.action_origin != "task_reply":
            # A new binding can inform a later choice. It cannot change a choice already made.
            observe_ontology(self.ghost, authority_id=request.knoxel_id)
        prior = request.interaction_dependencies
        if prior is not None and prior.turn is not None:
            view = self.ghost.recovery_snapshot(through_commits=frozenset(prior.input_commit_ids))
            return ReplyEvidence(view, prior.turn.as_of_utc, prior.turn.capabilities,
                                 prior.turn.permitted_runs, prior.turn.outcome_ids)
        capabilities = self.capability_owner.snapshot() if self.capability_owner is not None else None
        with self.ghost.lock:
            from workflows.main_cognition.run_outcomes import (
                include_outcomes,
                partner_runs,
                recent_runs,
            )
            view = self.ghost.snapshot()
            captured_at = vclock.utcnow()
            if request.knoxel_id is None:
                return ReplyEvidence(view, captured_at, capabilities, frozenset(), ())
            scope = view.get(request.knoxel_id).scope
            runs = partner_runs(self.ghost, request.partner_entity_id, scope, view)
            recent = include_outcomes(view, recent_runs(runs), scope)
            return ReplyEvidence(view, captured_at, capabilities, frozenset(run.run_id for run in runs if run.run_id),
                                 tuple(run.outcome_id for run in recent if run.outcome_id is not None))

    def public_context(self, request: ActionRequest, planned: PlannedContext | None = None,
                       late_ids: Sequence[int] = (), evidence: ReplyEvidence | None = None,
                       writer_camera: CameraContinuity | None = None) -> PublicContext:
        """Freeze one reply's sources for the publication guard."""
        assert self.ghost is not None
        frozen = evidence or self.freeze_reply(request)
        with self.ghost.lock:
            self._public_context = build_public_context(self.ghost, request, capabilities=frozen.capabilities,
                                                        writer_camera=writer_camera,
                                                        evidence_view=frozen.view, permitted_runs=frozen.permitted_runs,
                                                        pinned_outcome_ids=frozen.outcome_ids,
                                                        planned=planned, late_ids=list(late_ids))
            if self.cognitive_control is not None:
                self._public_context.reconsideration_epoch = self.cognitive_control.publication_epoch(
                    request.task_receipt.report_source_id if request.task_receipt else None)
        return self._public_context

    def reply_context(self, request: ActionRequest, evidence: ReplyEvidence,
                      late_ids: Sequence[int] = ()) -> PlannedContext:
        """Return the reply context: shard dialogue plus planned retrieval from memory.

        The shard tail provides the verbatim transcript with the partner.
        The lane planner fills the remaining context with embedding-scored
        memories, facts, narratives, and hierarchical summaries from the
        broader store. The focus query comes from the workspace text, the
        current stimuli, and the active goals.

        With no configured embedding service, the reply uses its shard context.
        Configured service and internal planning errors propagate.
        The shard tail stops at the cycle that chose the action. Approved
        report reminders can be read from the live store and added.
        """
        import asyncio
        assert self.ghost is not None
        with self.ghost.lock:
            view = evidence.view
            state = self.ghost.latest_main_state(view)
            companion = self.ghost.get_companion_name()
            user = self.ghost.get_user_name()
            captured_at = evidence.captured_at
        window = capture_reply_window(view, request, companion, user, captured_at,
                                      state.tick_id if state is not None else None, late_ids)
        shard = shard_context(view, request, companion, window=window, late_ids=late_ids,
                              permitted_runs=evidence.permitted_runs, outcome_ids=evidence.outcome_ids)
        if request.action_origin == "task_reply":
            return shard
        # Build the focus from the workspace, stimuli, and goals.
        from workflows.public_speech.context_planning import (
            FocusInput,
            plan_reply_context,
        )
        stimulus_texts = [s.text for s in request.stimuli if s.text]
        focus = FocusInput(
            workspace=request.workspace or "",
            current_message=" ".join(stimulus_texts),
            selected_action_id=request.knoxel_id,
            current_ids=tuple(window.request.excluded_ids),
            audience=window.request,
            permitted_runs=evidence.permitted_runs, outcome_ids=evidence.outcome_ids,
            camera=evidence.capabilities.camera if evidence.capabilities is not None else None,
            attention_texts=[request.content] if request.content else [],
            exclude_ids=[s.knoxel_id for s in request.stimuli if s.knoxel_id],
        )
        # Exclude records already shown in the shard transcript.
        shard_ids = {t.knoxel_id for t in shard.dialogue if t.knoxel_id}
        focus.exclude_ids = sorted(window.request.excluded_ids.union(window.source_ids, shard_ids))
        planned = asyncio.run(plan_reply_context(
            view, self.CONTEXT_PLAN, focus, self.context_embeddings,
            total_tokens=self.context_budget, now=evidence.captured_at,
        ))
        # Merge: shard dialogue stays, planned evidence fills the rest.
        existing_ids = {item.knoxel_id for item in shard.evidence if item.knoxel_id}
        merged_evidence = list(shard.evidence)
        for item in planned.evidence:
            if item.knoxel_id not in existing_ids:
                merged_evidence.append(item)
                existing_ids.add(item.knoxel_id)
        shard.evidence = merged_evidence
        shard.observations = planned.observations
        shard.temporal_history = planned.temporal_history
        # Merge planned utterances into the spoken transcript. The shard tail
        # holds the recent window; the planner adds older real utterances. Keep
        # one copy per record and order by world time so the assistant turn
        # reads chronologically. Thoughts never reach here (they stay evidence).
        seen = {t.knoxel_id for t in shard.dialogue if t.knoxel_id}
        merged_dialogue = list(shard.dialogue)
        for turn in planned.dialogue:
            if turn.knoxel_id and turn.knoxel_id in seen:
                continue
            merged_dialogue.append(turn)
            if turn.knoxel_id:
                seen.add(turn.knoxel_id)
        shard.dialogue = order_dialogue(merged_dialogue)
        shard.trace.planned_lanes = planned.trace.lanes
        return shard

    def prepare_reply(self, request: ActionRequest) -> tuple[list[Stimulus], PlannedContext, PublicContext]:
        """Return the partner lines, the shard context, and the public context of one action.

        A new ordinary message requires a fresh choice. It cannot silently
        join this action's answer targets. Both public workflows use this
        check before planning, then recheck the same boundary at publication.
        """
        late = self.late_partner_lines(request)
        if late and request.action_origin != "task_reply":
            raise PartnerFrontierChanged(f"New partner inputs {late} arrived after selection.")
        spoken = self.partner_stimuli(request) + self.late_stimuli(request, late)
        evidence = self.freeze_reply(request)
        planned = self.reply_context(request, evidence, late)
        # Snapshotting body capabilities takes transport locks. Keep those
        # outside the memory lock, including on the fast publication path.
        prior = request.interaction_dependencies
        writer_camera = (self.capability_owner.snapshot().camera
                         if prior is not None and prior.turn is not None and self.capability_owner else None)
        # Retrieval runs outside the store lock. Refresh just the optional
        # forecast lane once before rendering. A later resolution may remove
        # an old prediction, never authorize reading its new version.
        assert self.ghost is not None
        with self.ghost.lock:
            premises: set[int] = set(prior.source_ids) if prior is not None else set()
            if request.plan is not None:
                premises.update(request.plan.evidence_ids)
            retained: list[EvidenceItem] = []
            for item in planned.evidence:
                source = evidence.view.get_knoxel_by_id(item.knoxel_id)
                if (isinstance(source, ExpectationRecord) and source.id not in premises
                        and not item.lane.startswith("shard:")):
                    if source.id not in self.ghost.all_knoxels:
                        continue
                    if source.status == "pending" and (
                            effect_id(evidence.view, source) is None or effect_id(self.ghost, source) is None):
                        continue
                retained.append(item)
            planned.evidence = retained
            public = self.public_context(request, planned, late_ids=late, evidence=evidence, writer_camera=writer_camera)
        return spoken, planned, public

    def late_stimuli(self, request: ActionRequest, late_ids: list[int]) -> list[Stimulus]:
        """Return a stimulus for each late partner line, oldest first.

        The text comes from the accepted record, as in :meth:`partner_stimuli`.
        """
        result: list[Stimulus] = []
        assert self.ghost is not None
        with self.ghost.lock:
            for record_id in late_ids:
                record = self.ghost.get_knoxel_by_id(record_id)
                if not isinstance(record, Feature):
                    raise KeyError(f"Late partner line requires a feature: {record_id}")
                result.append(Stimulus(knoxel_id=record.id, source=str(record.source or ""),
                                       text=record.content,
                                       entity_id=request.partner_entity_id))
        return result

    def late_partner_lines(self, request: ActionRequest) -> list[int]:
        """Return the partner Dialogue ids that arrived after the deciding cycle, oldest first.

        The partner is the entity the reply addresses. Only spoken lines from
        the user or another agent count, as in :meth:`partner_stimuli`. A
        task report can include only confirmed reminders of its own request.
        """
        if (request.action_origin == "task_reply" and request.task_receipt is not None
                and request.task_receipt.report_source_id is not None and self.cognitive_control is not None):
            return sorted(self.cognitive_control.report_reminders(request.task_receipt.report_source_id))
        if request.recovery_outcome or request.action_origin == "task_reply":
            return []
        assert self.ghost is not None
        frontier = request.conversation_frontier
        if frontier is None and request.interaction_dependencies is not None:
            frontier = request.interaction_dependencies.conversation_frontier
        if frontier is None:
            if request.knoxel_id is None:
                # Standalone render requests have no previously committed decision.
                return []
            raise PartnerFrontierChanged(f"Action {request.knoxel_id} lacks its original conversation frontier.")
        with self.ghost.lock:
            return frontier.late_partner_lines(self.ghost.snapshot(capture=False))

    def resolved_target_replies(self, envelope: Envelope, request: ActionRequest) -> set[int]:
        """Return the resolving replies only when every selected question has an answer.

        A reconsideration marker cannot keep an answered exchange open.
        A volunteered line has no targets. A terminal task report remains
        independent of any earlier acknowledgment of the task.
        """
        if request.recovery_outcome:
            return set()
        if (request.action_origin == "task_reply" and request.task_receipt is not None
                and not request.task_receipt.admission_only):
            return set()
        assert self.ghost is not None
        if request.answer_ids is None:
            targets = {item.knoxel_id for item in self.partner_stimuli(request)}
            exchange = exchange_record(self.ghost, envelope.correlation_id) if envelope.correlation_id else None
            if exchange is not None:
                targets.add(exchange.id)
        else:
            targets = set(request.answer_ids)
        if not targets:
            return set()
        coverage = ReplyCoverage.read(self.ghost, targets)
        return set() if coverage.pending else coverage.reply_ids

    def stale_reply_reason(self, envelope: Envelope, request: ActionRequest, *, retire: bool = False) -> str:
        """Check every explicit target and optionally retire a fully answered action under the same lock."""
        assert self.ghost is not None
        with self.ghost.lock:
            replies = self.resolved_target_replies(envelope, request)
            if not replies:
                return ""
            if retire and request.knoxel_id is not None:
                action = self.ghost.snapshot({request.knoxel_id}, capture=False).get(request.knoxel_id)
                retire_answered_action(self.ghost, action, replies)
            return f"Every selected exchange already has a reply in {sorted(replies)}."

    def deliver(self, envelope: Envelope) -> None:
        """Queue speech without reserving the endpoint between model calls."""
        super().deliver(envelope)

    def handle_batch(self, batch: list[Envelope]) -> None:
        """Prioritize individual generation and review calls as ordinary interaction."""
        with inference_role(InferenceRole.Interaction):
            self._handle_priority_batch(batch)

    def _handle_priority_batch(self, batch: list[Envelope]) -> None:
        # Each public action owns one report and one exchange resolution.
        # A second envelope must not disappear inside a merged mailbox batch.
        assert self.ghost is not None
        for envelope in batch:
            request = ActionRequest.model_validate(envelope.payload)
            action = self.ghost.get_knoxel_by_id(request.knoxel_id) if request.knoxel_id is not None else None
            if action is not None:
                action_state = ActionMetadata.model_validate(action.metadata)
                if (action_state.public_reply_id is not None or action_state.dispatch_status in {"cancelled", "deferred"}
                        or action_state.recovery_outcome == "speech_validation_exhausted"):
                    continue
            control = self.cognitive_control
            if (control is not None and request.task_receipt is not None
                    and request.task_receipt.report_source_id is not None
                    and not control.wait_for_classification(self.stop_event)):
                return
            with self.ghost.lock:
                stale = self.stale_reply_reason(envelope, request, retire=True)
                if not stale and request.action_origin == "task_reply" and request.stimuli:
                    stale = retire_obsolete_minecraft_reply(self.ghost, request.task_receipt,
                        action_id=request.knoxel_id, source_id=request.stimuli[-1].knoxel_id, control=control)
            if stale:
                # Do not spend a model call on a line that is already answered.
                self.bus.put(new_envelope(self.module_id, "telemetry", "action.receipt", envelope.correlation_id,
                    {"status": "superseded", "workflow_name": self.WORKFLOW_NAME,
                     "rejection_reason": stale, "recovery_outcome": "not_published"}, causation_id=envelope.id))
                continue
            # Preparation can fail before a new snapshot exists. A prior task
            # receipt must never become the recovery evidence for this action.
            self._public_context = None
            try:
                if request.action_origin != "task_reply" and request.answer_ids and len(request.answer_ids) > 1:
                    ReplyCoverage.read(self.ghost, set(request.answer_ids)).reject_partial()
                stop_source = request.task_receipt.report_source_id if request.task_receipt else None
                if control is not None:
                    control.validate_selection(request.interaction_selection_id)
                    if not control.wait_for_reconsideration(self.stop_event, stop_source):
                        if self.application.draining.is_set() and not self.stop_event.is_set():
                            self.supersede_reply(envelope, "Shutdown left required reconsideration pending.")
                        return
                with self.ghost.lock:
                    if control is not None:
                        control.validate_publication(control.publication_epoch(stop_source), request.gwt_tick, stop_source)
                    self._composing_reply = True
                    self._reply_committed = False
                    self._interrupted_epoch = None
                    self._interrupted_task_reason = ""
                super().handle_batch([envelope])
                if self._interrupted_task_reason:
                    self.supersede_reply(envelope, self._interrupted_task_reason)
                elif self._interrupted_epoch is not None:
                    self.supersede_reply(envelope,
                        f"Critical assessment {self._interrupted_epoch} interrupted obsolete public calculation.")
                    if request.action_origin == "task_reply":
                        self.retry_body_report(envelope, request)
                    else:
                        self.refresh_superseded_action(envelope, request)
            except AnswerAttemptsExhausted as error:
                diagnostic = format_error(error)
                logging.getLogger(__name__).error("Speech validation exhausted for %s: %s", envelope.correlation_id, diagnostic)
                if request.knoxel_id is not None:
                    with self.ghost.lock:
                        current = self.ghost.snapshot({request.knoxel_id}).get(request.knoxel_id)
                        state = ActionMetadata.model_validate(current.metadata)
                        if state.public_reply_id is None and state.dispatch_status != "cancelled":
                            changes = self.ghost.begin_batch(f"speech-validation-failed:{current.id}", embed=False)
                            changes.set_lifecycle(current.id, dispatch_status="admitted", execution_status="failed",
                                                  recovery_outcome="speech_validation_exhausted")
                            self.ghost.commit(changes)
                self.bus.put(new_envelope(self.module_id, "telemetry", "action.receipt", envelope.correlation_id,
                    {"status": "rejected", "workflow_name": self.WORKFLOW_NAME, "rejection_reason": diagnostic,
                     "recovery_outcome": "speech_validation_exhausted"}, causation_id=envelope.id))
            except (ReplySuperseded, InteractionContextChanged) as error:
                self.supersede_reply(envelope, str(error))
                self.refresh_superseded_action(envelope, request)
            finally:
                with self.ghost.lock:
                    self._composing_reply = False

    def refresh_superseded_action(self, envelope: Envelope, request: ActionRequest) -> None:
        """Reconsider an outstanding move once, even if Critical raced a publication conflict."""
        control = self.cognitive_control
        if control is None:
            return
        assert self.ghost is not None
        with self.ghost.lock:
            self._composing_reply = False
            self._interrupted_epoch = None
            if request.knoxel_id is not None:
                action = self.ghost.snapshot({request.knoxel_id}, capture=False).get(request.knoxel_id)
                state = ActionMetadata.model_validate(action.metadata)
                if state.public_reply_id is not None or state.dispatch_status != "pending":
                    return
            if self.stale_reply_reason(envelope, request, retire=True):
                return
            if request.action_origin != "task_reply":
                control.refresh_action(request)
                return
        if not self.retry_body_report(envelope, request):
            control.refresh_action(request)

    def retry_body_report(self, envelope: Envelope, request: ActionRequest) -> bool:
        """Refresh interrupted speech from its accepted action, never repeat a body command."""
        assert self.ghost is not None
        receipt = request.task_receipt
        if (request.action_origin != "task_reply" or receipt is None or receipt.report_source_id is None
                or receipt.workflow_name not in {"minecraft", "minecraft_project"} or request.knoxel_id is None
                or request.gwt_tick is not None or not request.stimuli
                or request.stimuli[-1].knoxel_id != receipt.report_source_id):
            return False
        with self.ghost.lock:
            action = self.ghost.snapshot({request.knoxel_id}).get(request.knoxel_id)
            state = ActionMetadata.model_validate(action.metadata)
            if state.dispatch_status != "pending" or state.public_reply_id is not None:
                return True
            if retire_obsolete_minecraft_reply(self.ghost, receipt, action_id=request.knoxel_id,
                                               source_id=receipt.report_source_id, control=self.cognitive_control):
                return True
        # The queued action repeats classification and lifecycle checks before
        # building fresh evidence. Server actions have their own distinct IDs.
        super().deliver(envelope)
        return True

    def supersede_reply(self, envelope: Envelope, reason: str) -> None:
        """Retain obsolete draft evidence without speech or application failure."""
        self.bus.put(new_envelope(self.module_id, "telemetry", "action.receipt", envelope.correlation_id,
            {"status": "superseded", "workflow_name": self.WORKFLOW_NAME,
             "rejection_reason": reason, "recovery_outcome": "not_published",
             "invocation_id": self.invocation_id}, causation_id=envelope.id))

    def reject_reply(self, batch: list[Envelope], reason: str, *, status: str = "rejected") -> None:
        """Retain a rejection and stop execution without invented speech.

        The workflow artifacts retain the rejected draft. The application owns
        the error and shutdown. The user request remains pending for recovery.
        """
        envelope = batch[0]
        self.bus.put(new_envelope(self.module_id, "telemetry", "action.receipt", envelope.correlation_id,
                               {"status": status, "workflow_name": self.WORKFLOW_NAME,
                                "rejection_reason": reason, "recovery_outcome": "not_published"},
                               causation_id=envelope.id))
        raise RuntimeError(f"Public reply {status} in {self.module_id}: {reason}")

    def accept_reply(self, text: str, batch: list[Envelope], *,
                     observation: BodyEpisodeRecord | None = None,
                     tool_receipts: list[dict[str, JsonValue]] | None = None, recovery_outcome: str = "",
                     review_reason: str = "", review_judgment: str = "",
                     possible_slip: PossibleSlip | None = None) -> None:
        """Commit an evidence-guarded reply, or raise with its rejection evidence.

        ``tool_receipts`` are already JSON-shaped receipt mappings; they cross
        the bus with the published reply. ``review_reason`` records why the
        agentic review accepted this reply.
        """
        from pm.memory.snapshot import GhostConflict
        assert self.ghost is not None
        assert self._public_context is not None, "A public draft requires its captured evidence."
        envelope = batch[0]
        request = ActionRequest.model_validate(envelope.payload)
        if self.cognitive_control is not None:
            if not self.cognitive_control.wait_for_classification(self.stop_event):
                if self.application.draining.is_set() and not self.stop_event.is_set():
                    self.supersede_reply(envelope, "Shutdown left required input classification pending.")
                return
        try:
            if self.capability_owner is not None:
                current = self.capability_owner.snapshot()
                if current.public_authority() != self._public_context.capabilities.public_authority():
                    receipt = self._public_context.task_receipt
                    if receipt is not None and receipt.report_source_id is not None:
                        raise InteractionContextChanged("The body connection changed. Refresh the pending report.")
                    raise InteractionContextChanged("The body connection, life or capabilities changed during generation.")
            task_receipt = self._public_context.task_receipt
            if task_receipt is not None and (task_receipt.task_verified or task_receipt.file_checks):
                from workflows.public_speech.reply_recovery import task_evidence
                current_task = task_evidence(task_receipt)
                self._public_context.task_receipt = current_task
                if task_receipt.task_verified and not current_task.task_verified:
                    raise GhostConflict("Verified task bytes changed during public generation.")
                if current_task.file_checks != task_receipt.file_checks:
                    raise GhostConflict("Reported artifact bytes changed during public generation.")
            with self.ghost.lock:
                reply_id = commit_public_reply(
                    self.ghost, text, envelope.correlation_id, commit_id=self.invocation_id or new_id(),
                    action_id=None if recovery_outcome else request.knoxel_id, context=self._public_context,
                    addressee_entity_id=request.partner_entity_id,
                    recovery=recovery_outcome, review_reason=review_reason, review_judgment=review_judgment,
                    possible_slip=possible_slip,
                    cognitive_control=self.cognitive_control,
                    action_guidance_tick=request.gwt_tick,
                    observation=observation,
                    cancel=self.run_stop,
                )
                # A committed utterance remains an event if Critical arrives
                # before its outbox publication or this invocation's exit.
                self._reply_committed = True
        except InteractionContextChanged as error:
            self.supersede_reply(envelope, str(error))
            self.refresh_superseded_action(envelope, request)
            return
        except GhostConflict as error:
            self.reject_reply(batch, str(error), status="stale")
            return
        if reply_id is not None:
            publish_reply(self.bus, self.module_id, envelope.correlation_id, reply_id, cause=envelope.id,
                          action_id=request.action_id, tool_receipts=tool_receipts or [],
                          recovery_outcome=recovery_outcome, review_reason=review_reason,
                          review_judgment=review_judgment)

