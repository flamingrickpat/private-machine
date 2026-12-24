"""Ordinary conversational selection while main cognition calculates asynchronously.

The host reads recovery-safe accepted guidance and independently classified
partner input. Its real kernel reuses character decision and routing. Local
speech and quiet choices become append-only recovery roots. Consequential
choices remain proposals for main cognition. This host changes no intention,
appraisal, wait, or main workspace.

The critical publication epoch and source meaning fence selection under the
store lock. Speech still belongs to PublicDialogue. Its accepted action request
survives restart without another choice. Quiet receipts suppress reply recovery.
Consequential receipts return as distinct main stimuli, so original dialogue
does not receive a second appraisal merely to request deliberation.

Read schemas.py for frozen contracts, steps.py for choice, and records.py for
the shared durable receipt projection. Provider failures retry visibly. Source
conflicts requeue original causes with newer input. Internal errors propagate.
"""
from __future__ import annotations

from pm.utils.llm_validation import format_error
from pm.records.workspace import SELF_SHARD

import hashlib
import json
import logging
from dataclasses import dataclass
from time import monotonic
from typing import TYPE_CHECKING

from pydantic import JsonValue

from pm.bus.envelopes import Envelope, new_envelope
from pm.constants import CYCLE_RETRY_DELAY_SECONDS, CYCLE_RETRY_MAX_DELAY_SECONDS, REPLY_WAIT_WARNING_SECONDS
from pm.llm.concurrency import InferenceRole, inference_role
from pm.llm.http_client import ModelError
from pm.llm.structured import ModelFormatError
from pm.memory.bash_view import MemoryBashEnvironment
from pm.memory.checkpoint import CommitReceipt
from pm.memory.read_scope import ReadScope
from pm.memory.snapshot import GhostConflict, Snapshot
from pm.memory.observations import ChoiceView, screenshot_pair
from workflows.main_cognition.run_outcomes import include_outcomes, partner_runs, recent_runs
from pm.memory.store import MemoryStore
from pm.records.base import Provenance, RecordScope
from pm.records.enums import ActionType, FeatureType, InterlocusType, SourceKind
from pm.records.lineage import RecordLineage
from pm.records.memory_records import ActionSchemaRecord, Feature
from pm.runs.workflow_module import CognitiveWorkflow
from workflows.input_triage.host import build_input_request
from workflows.input_triage.schemas import InputSourcePayload
from workflows.interaction.records import interaction_owned_sources, interaction_receipts
from workflows.interaction.schemas import InteractionMetadata, InteractionOutcome, InteractionReceipt, InteractionRequest
from workflows.interaction.steps import prepare_work
from workflows.main_cognition.action_request import partner_key, prepare_request_workspace, request_shards
from workflows.main_cognition.cycle_commits import active_intentions
from workflows.main_cognition.schemas import ActionDispatch, ActionMetadata, ActionRequest
from workflows.main_cognition.story_prefix import shard_label
from workflows.public_speech.minecraft_history import select_minecraft_history
from workflows.public_speech.dependencies import (
    FastTurn,
    InteractionContextChanged, PartnerFrontierChanged, capture_dependencies, is_public_player_dialogue,
    validate_dependencies,
)
from workflows.public_speech.publication import ReplyCoverage
from workflows.public_speech.publication_control import ReplySuperseded

if TYPE_CHECKING:
    from workflows.cognitive_control.host import CognitiveControl
    from workflows.main_cognition.host import MainCogLoop


@dataclass(frozen=True, slots=True)
class PartnerScope:
    """One ordinary exchange's identity and reality boundary."""

    entity_id: int | None
    scope: RecordScope


class UnchangedSelectionConflict(GhostConflict):
    """A refreshed request still presents the evidence of a rejected selection."""


class _SelectionInput(InputSourcePayload):
    """An explicit speech rejection only reopens its own unsent selection."""

    refresh_selection_id: str = ""


class Interaction(CognitiveWorkflow):
    """Own ordinary local choices, leaving main state and public effects to their owners."""

    WORKFLOW_NAME = "interaction"
    DATA_TOPICS = frozenset({"user.input"})
    ghost: MemoryStore
    cognitive_control: CognitiveControl
    main_cognition: MainCogLoop
    _rejected_selection_id: str | None = None
    _prepared_selection_id: str | None = None

    def validate_selection(self, selection_id: str) -> None:
        """Reject a selected action after a newer local choice replaces its sources."""
        if not selection_id:
            return
        with self.ghost.lock:
            view = self.ghost.recovery_snapshot(capture=False)
            owners = interaction_receipts(view)
            matching = [record for record in view.all_knoxels.values()
                        if isinstance(record, Feature) and "interaction_receipt" in record.metadata
                        and InteractionMetadata.model_validate(record.metadata).interaction_receipt.selection_id == selection_id]
            if len(matching) != 1:
                raise ValueError("A selected ordinary action requires exactly one durable selection receipt.")
            receipt = InteractionMetadata.model_validate(matching[0].metadata).interaction_receipt
            if any(owners[key].selection_id != selection_id for key in receipt.source_ids):
                raise ReplySuperseded("A newer ordinary choice superseded this selected reply.")

    def unsent_reply(self, receipt: InteractionReceipt, view: Snapshot) -> bool:
        """Only a live pending action can return its old inputs to the selector.

        A reply may have deliberately left a question open. Once that action
        commits, the matter survives as context without renewing permission
        to act on the earlier message. The caller holds the store lock.
        """
        if receipt.outcome != InteractionOutcome.Reply:
            return False
        request = receipt.action_request
        if request is None or request.knoxel_id is None:
            raise ValueError("An accepted reply must identify its action.")
        # A main cycle after restart can admit an older selection into the
        # recovered history without restoring its executable action. Resolve
        # the receipt in its own snapshot, then require a live pending action.
        action = view.get_knoxel_by_id(request.knoxel_id)
        if not isinstance(action, ActionSchemaRecord):
            raise ValueError(f"Missing action {request.knoxel_id} for accepted selection {receipt.selection_id}.")
        state = ActionMetadata.model_validate(action.metadata)
        if state.dispatch_status != "pending" or state.public_reply_id is not None:
            return False
        live = self.ghost.get_knoxel_by_id(request.knoxel_id)
        if live is None:
            return False
        current = ActionMetadata.model_validate(live.metadata)
        return current.dispatch_status == "pending" and current.public_reply_id is None

    def refresh_selection(self, selection_id: str) -> None:
        """Queue unresolved original causes when their selected direction becomes stale."""
        if not selection_id:
            return
        with self.ghost.lock:
            view = self.ghost.recovery_snapshot(capture=False)
            receipts = interaction_receipts(view)
            matches = [receipt for receipt in receipts.values() if receipt.selection_id == selection_id]
            if not matches:
                # A newer accepted selection already owns every original cause.
                return
            receipt = matches[0]
            if not self.unsent_reply(receipt, view):
                return
            pending = [view.get(key) for key in receipt.source_ids
                       if view.get(key).metadata.get("exchange_status") == "pending"]
        for source in pending:
            refresh = _SelectionInput(knoxel_id=source.id, refresh_selection_id=selection_id)
            self.deliver(new_envelope(self.module_id, "data", "user.input",
                str(source.metadata["exchange_correlation"]),
                refresh.model_dump(mode="json")))  # pm-lint: allow PM007 -- typed mailbox envelope boundary

    def remaining_inputs(self, batch: list[Envelope]) -> list[Envelope]:
        """Exclude classified Critical inputs and sources already selected by an owner."""
        with self.ghost.lock:
            view = self.ghost.recovery_snapshot(capture=False)
            task_sources = self.cognitive_control.routine_task_sources(
                [InputSourcePayload.model_validate(item.payload).knoxel_id for item in batch])
            receipts = interaction_receipts(view)
            owned = interaction_owned_sources(view)
            claimed = {source_id for state in self.ghost.read_cycles()
                       if state.tick_id in view.gwt_turns and view.gwt_turns[state.tick_id].slot_id == "main"
                       for source_id in state.claimed_ids()}
            result: list[Envelope] = []
            for envelope in batch:
                item = _SelectionInput.model_validate(envelope.payload)
                source_id = item.knoxel_id
                if source_id in task_sources:
                    continue
                if view.get(source_id).metadata.get("exchange_status") == "resolved":
                    continue
                if source_id in receipts:
                    receipt = receipts[source_id]
                    if not self.unsent_reply(receipt, view):
                        continue
                    # The writer can discover a changed fact outside the
                    # selector's narrower grant. Its explicit rejection must
                    # survive ordinary duplicate suppression.
                    if item.refresh_selection_id and item.refresh_selection_id != receipt.selection_id:
                        continue
                    stale = bool(item.refresh_selection_id) or self.cognitive_control.reconsideration_required()
                    if not stale:
                        stale = receipt.dependencies.critical_epoch != self.cognitive_control.publication_epoch()
                    if not stale:
                        try:
                            validate_dependencies(self.ghost, receipt.dependencies, current_partner_input=True)
                        except InteractionContextChanged:
                            stale = True
                    if not stale:
                        continue
                assessment = self.cognitive_control.triage_result([source_id])
                if assessment is None or assessment.items[0].category == "Critical":
                    continue
                if source_id in claimed and source_id not in owned:
                    # Cold-start and pre-B03 input already passed main selection.
                    continue
                result.append(envelope)
            return result

    def handle_batch(self, batch: list[Envelope]) -> None:
        """Wait for real guidance, then select each partner's coalesced exchange."""
        source_ids = [InputSourcePayload.model_validate(item.payload).knoxel_id for item in batch]
        if not self.cognitive_control.wait_for_triage(source_ids, self.stop_event):
            return
        if not self.cognitive_control.wait_for_reconsideration(self.stop_event):
            return
        unique: dict[int, Envelope] = {}
        for envelope in batch:
            item = _SelectionInput.model_validate(envelope.payload)
            if item.refresh_selection_id or item.knoxel_id not in unique:
                unique[item.knoxel_id] = envelope
        batch = self.remaining_inputs(list(unique.values()))
        if not batch:
            return
        warn_at: float | None = monotonic() + REPLY_WAIT_WARNING_SECONDS
        while not self.stop_event.is_set():
            with self.ghost.lock:
                view = self.ghost.recovery_snapshot(capture=False)
                has_guidance = any(turn.slot_id == "main" for turn in view.gwt_turns.values())
            if has_guidance:
                break
            if warn_at is not None and monotonic() >= warn_at:
                logging.getLogger(__name__).warning("Waiting for first accepted main guidance: source_ids=%s", source_ids)
                warn_at = None
            if self.application.draining.is_set() and not self.application.shutdown_can_finish_cognition(set()):
                return
            if self.stop_event.wait(0.5):
                return
        else:
            return
        remaining = self.remaining_inputs(batch)
        if not remaining:
            return
        # The shared builder derives attribution and scope from actual records.
        with self.ghost.lock:
            view = self.ghost.recovery_snapshot(capture=False)
            request = build_input_request(self.ghost, view, remaining, run_id="")
        groups: dict[PartnerScope, list[Envelope]] = {}
        for envelope, stimulus in zip(remaining, request.cycle.stimuli, strict=True):
            key = PartnerScope(stimulus.entity_id, view.get(stimulus.knoxel_id).scope)
            groups.setdefault(key, []).append(envelope)
        for partner_batch in groups.values():
            self._select_batch(self.coalesce_pending(partner_batch))

    def coalesce_pending(self, batch: list[Envelope]) -> list[Envelope]:
        """Carry an older unsent local reply into the newest exchange's selection."""
        with self.ghost.lock:
            view = self.ghost.recovery_snapshot(capture=False)
            base = build_input_request(self.ghost, view, batch, run_id="")
            partner_id = base.cycle.stimuli[0].entity_id
            scopes = [view.get(item.knoxel_id).scope for item in base.cycle.stimuli]
            sources = {InputSourcePayload.model_validate(item.payload).knoxel_id: item for item in batch}
            for source_id, receipt in interaction_receipts(view).items():
                if source_id in sources or receipt.dependencies.partner_entity_id != partner_id:
                    continue
                source = view.get(source_id)
                if source.scope not in scopes or source.metadata.get("exchange_status") != "pending":
                    continue
                if not self.unsent_reply(receipt, view):
                    continue
                sources[source_id] = new_envelope(self.module_id, "data", "user.input",
                    str(source.metadata["exchange_correlation"]), {"knoxel_id": source_id})
            return [sources[source_id] for source_id in sorted(sources.keys(), key=view.commit_order)]

    def _select_batch(self, batch: list[Envelope]) -> None:
        """Retry provider output, or coalesce a source conflict with queued newer input."""
        delay = CYCLE_RETRY_DELAY_SECONDS
        format_rejections = 0
        self._rejected_selection_id = None
        while not self.stop_event.is_set():
            if not self.cognitive_control.wait_for_reconsideration(self.stop_event):
                return
            remaining = self.remaining_inputs(batch)
            if not remaining:
                return
            batch = self.coalesce_pending(remaining)
            self._prepared_selection_id = None
            try:
                with inference_role(InferenceRole.Interaction):
                    super().handle_batch(batch)
                return
            except UnchangedSelectionConflict as error:
                logging.getLogger(__name__).error("%s", error)
                return
            except (GhostConflict, ReplySuperseded) as error:
                self.bus.put(new_envelope(self.module_id, "telemetry", "interaction.superseded", "",
                    {"reason": str(error), "source_ids": [InputSourcePayload.model_validate(item.payload).knoxel_id
                                                         for item in batch]}))
                # Intake can reopen triage while the frozen memory view is loading.
                # If it already finished, the newer partner input still invalidates
                # the view. Regroup in the next batch without repeating intake.
                interrupted = self._prepared_selection_id is None and isinstance(error, ReplySuperseded)
                if interrupted or isinstance(error, PartnerFrontierChanged):
                    for envelope in batch:
                        self.deliver(envelope)
                    return
                self.reject_selection(error)
                continue
            except (ModelError, ModelFormatError) as error:
                if isinstance(error, ModelFormatError):
                    format_rejections += 1
                    assert self.stage_model is not None
                    if format_rejections >= self.stage_model.connection.io.validation_attempts:
                        logging.getLogger(__name__).error("Selection exhausted its format retries: %s", format_error(error))
                        return
                self.bus.put(new_envelope(self.module_id, "telemetry", "interaction.rejected", "",
                    {"reason": format_error(error), "retry_delay_seconds": delay}))
                if self.stop_event.wait(delay):
                    return
                delay = min(delay * 2, CYCLE_RETRY_MAX_DELAY_SECONDS)

    def reject_selection(self, error: GhostConflict | ReplySuperseded) -> None:
        """Require changed evidence before repeating a prepared selection in this batch."""
        if self._prepared_selection_id is None:
            raise error
        self._rejected_selection_id = self._prepared_selection_id
        logging.getLogger(__name__).warning("Refreshing selection %s: %s", self._prepared_selection_id, error)

    def prepare_input(self, batch: list[Envelope]) -> dict[str, JsonValue]:
        """Freeze recovery-safe evidence and accepted guidance for the real kernel."""
        assert isinstance(self.last_environment, MemoryBashEnvironment)
        view = self.last_environment.ghost_view
        assert view is not None, "Ordinary interaction requires its frozen memory view."
        owner = self.main_cognition.capability_owner
        capabilities = owner.snapshot() if owner else None
        available = self.main_cognition.available_workflow_options()
        with self.ghost.lock:
            base = build_input_request(self.ghost, view, batch, run_id=self.invocation_id or "")
            base.cycle.runtime_orientation = capabilities.runtime_orientation if capabilities else ""
            previous = base.cycle.previous_state
            if previous is None:
                raise ValueError("Ordinary interaction requires an accepted main cycle.")
            from workflows.main_cognition.phases.intake import refresh_workspace_tails
            refresh_workspace_tails(previous.workspace, base.cycle)
            source_ids = [item.knoxel_id for item in base.cycle.stimuli]
            base.cycle.early_triage = self.cognitive_control.triage_result(source_ids)
            base.cycle.available_workflows = available
            base.cycle.capabilities = list(self.ghost.ghost_config.supported_capabilities)
            partner = base.cycle.stimuli[0].entity_id
            scope = view.get(source_ids[0]).scope
            runs = partner_runs(self.ghost, partner, scope, view)
            permitted_runs = frozenset(run.run_id for run in runs if run.run_id)
            base.cycle.managed_runs = include_outcomes(view, recent_runs(runs), scope)
            selection = select_minecraft_history(view, view.latest_committed(source_ids), permitted_runs)
            source_dependencies = set(base.evidence.record_fingerprints)
            if base.cycle.shard_window is None:
                raise ValueError("An ordinary choice needs an authorized shard window.")
            frames = screenshot_pair(view, base.cycle.shard_window.request, capabilities.camera if capabilities else None,
                                     previous.workspace.self_shard.latest_screenshot)
            if frames:
                base.cycle.choice_view = ChoiceView.preview_of(view, frames[0])
                if len(frames) == 2:
                    base.cycle.shard_view = ChoiceView.preview_of(view, frames[1])
                source_dependencies.update(ref.record_id for ref in frames)
            outcomes = tuple(run.outcome_id for run in base.cycle.managed_runs if run.outcome_id is not None)
            source_dependencies.update(outcomes)
            if selection is not None:
                base.cycle.minecraft_histories = (selection,)
                source_dependencies.update(record.record_id for record in selection.records)
            dependencies = capture_dependencies(view, sorted(source_dependencies),
                turn=FastTurn(as_of_utc=base.cycle.cycle_time, capabilities=capabilities, outcome_ids=outcomes,
                              permitted_runs=permitted_runs),
                guidance_tick=previous.tick_id, critical_epoch=self.cognitive_control.publication_epoch(),
                partner_entity_id=partner, scopes=[view.get(key).scope for key in source_ids],
                selected_through_id=view.latest_committed(source_ids),
                entity_contexts=[context for guidance in base.cycle.situational_guidance
                                 if guidance.partner is not None for context in guidance.partner.entity_contexts])
            identity_text = json.dumps(base.source_fingerprints, sort_keys=True)
            if dependencies.conversation_frontier is None:
                raise ValueError("An ordinary selection must capture the conversation it read.")
            identity_text += dependencies.conversation_frontier.input_digest
            identity_text += str(dependencies.critical_epoch)
            identity_text += "".join(context.projected_meaning_fingerprint for context in dependencies.entity_contexts)
            identity_text += "".join(source.fingerprint for source in dependencies.sources)
            intention_ids = [goal.id for goal in active_intentions(view) if goal.scope in dependencies.scopes][:8]
            identity_text += json.dumps([previous.tick_id, intention_ids, dependencies.latest_partner_input_id,
                                         dependencies.later_reply_id])
            # A refreshed choice needs a distinct idempotency key even if
            # its narrow selection inputs have exactly the same digest.
            refresh = {_SelectionInput.model_validate(item.payload).refresh_selection_id for item in batch}
            refresh.discard("")
            if refresh:
                identity_text += ":refresh"
            identity = identity_text.encode("utf-8")
            selection_id = "interaction-" + hashlib.sha256(identity).hexdigest()[:24]
            reply_id = dependencies.later_reply_id
            request = InteractionRequest(selection_id=selection_id, cycle=base.cycle,
                                         dependencies=dependencies, intention_ids=intention_ids,
                                         later_reply=view.get(reply_id).content if reply_id is not None else None)
            self._request: InteractionRequest = request
            self._prepared_selection_id = selection_id
            if self._rejected_selection_id == selection_id or selection_id in refresh:
                raise UnchangedSelectionConflict(f"Selection {selection_id} still has rejected evidence for {source_ids}.")
            validate_dependencies(self.ghost, dependencies, current_partner_input=True)
        return request.model_dump(mode="json")

    def publish_output(self, report: dict[str, JsonValue], batch: list[Envelope]) -> None:
        """Accept selection before any speech dispatch or reconsideration event."""
        proposed = InteractionReceipt.model_validate(report)
        accepted = self.accept_selection(proposed)
        record = self.ghost.snapshot({accepted.added_ids[-1]}).get(accepted.added_ids[-1])
        receipt = InteractionMetadata.model_validate(record.metadata).interaction_receipt
        if receipt.action_request is not None:
            request = receipt.action_request
            self.publish_cycle_action(new_envelope(self.module_id, "data", "action.request",
                self._request.cycle.correlation_id, request.payload(), target=request.workflow_name,
                causation_id=batch[0].id))
        if receipt.needs_reconsideration:
            self.bus.put(new_envelope(self.module_id, "data", "interaction.reconsider",
                self._request.cycle.correlation_id, {"knoxel_id": record.id}, causation_id=batch[0].id))
        self.bus.put(new_envelope(self.module_id, "telemetry", "interaction.accepted",
            self._request.cycle.correlation_id, {"knoxel_id": record.id, "selection_id": receipt.selection_id,
                                               "outcome": receipt.outcome.value}))

    def accept_selection(self, receipt: InteractionReceipt) -> CommitReceipt:
        """Atomically fence the epoch and source meaning, then retain an append-only root."""
        with self.ghost.lock, ReadScope() as acceptance_reads:
            acceptance_reads.collecting = False
            if receipt.selection_id in self.ghost.applied_commits:
                accepted = self.ghost.applied_commits[receipt.selection_id]
                self.retire_replaced_replies(accepted)
                return accepted
            control = self.cognitive_control
            control.validate_publication(receipt.dependencies.critical_epoch, receipt.dependencies.guidance_tick)
            validate_dependencies(self.ghost, receipt.dependencies, current_partner_input=True)
            # A previous writer can finish while its unsent question is being
            # considered together with a follow-up. The frozen selection did
            # not see that answer. Rebuild it from the still pending inputs.
            coverage = ReplyCoverage.read(self.ghost, set(receipt.source_ids))
            if coverage.resolved:
                raise ReplySuperseded(f"Ordinary inputs {sorted(coverage.resolved)} were answered during selection.")
            current_intentions = [goal.id for goal in active_intentions(self.ghost.recovery_snapshot(capture=False))
                                  if goal.scope in receipt.dependencies.scopes][:8]
            if current_intentions != self._request.intention_ids:
                raise GhostConflict("Accepted governing intentions changed during ordinary selection.")
            batch = self.ghost.begin_batch(receipt.selection_id, embed=False)
            batch.start_subtick(receipt.dependencies.guidance_tick)
            batch.preserve_on_recovery()
            batch.depend_on([source.record_id for source in receipt.dependencies.sources],
                            manifest={"kind": "interaction", "dependencies": receipt.dependencies.model_dump(mode="json")})
            batch.depend_on_commits(receipt.dependencies.input_commit_ids)
            for source in receipt.dependencies.sources:
                batch.expect_source(source)
            request = self._request.cycle
            if request.previous_state is None:
                raise ValueError("Ordinary selection lost its accepted main state.")
            view = self.ghost.recovery_snapshot(capture=False)
            prior_receipts = interaction_receipts(view)
            retired_actions: set[int] = set()
            for source_id in receipt.source_ids:
                prior = prior_receipts.get(source_id)
                if prior is None or prior.outcome != InteractionOutcome.Reply or prior.action_request is None:
                    continue
                prior_id = prior.action_request.knoxel_id
                if prior_id is None:
                    raise ValueError("An accepted reply must identify its action record.")
                if prior_id in retired_actions:
                    continue
                if self.unsent_reply(prior, view):
                    retired_actions.add(prior_id)
            receipt = receipt.model_copy(update={"replaced_reply_ids": tuple(sorted(retired_actions))})
            source_record = view.get(receipt.source_ids[0])
            scope = source_record.scope
            if receipt.outcome == InteractionOutcome.WorkflowAction:
                dispatch = receipt.dispatch
                if dispatch is None:
                    raise ValueError("A routine workflow action lost its dispatch.")
                source_matches = True
                if receipt.classified_minecraft_source_id is not None:
                    source_matches = (isinstance(source_record, Feature) and is_public_player_dialogue(source_record)
                                      and source_record.content == dispatch.arguments.instructions)
                if (not source_matches or dispatch.correlation_id != request.correlation_id
                        or not self.main_cognition.can_admit_routine_workflow(
                            dispatch, receipt.dependencies.partner_entity_id, scope)):
                    receipt = receipt.model_copy(update={"outcome": InteractionOutcome.Reconsider, "dispatch": None,
                                                         "classified_minecraft_source_id": None})
            if (receipt.outcome == InteractionOutcome.Reconsider and receipt.route is not None
                    and receipt.route.action_type == "ToolCallAndReply"):
                if not receipt.decision.variants or not receipt.decision.selected_action.strip():
                    raise ValueError("A combined reply awaiting reconsideration needs its proposed action.")
                group = prepare_work(self._request).state.stimulus_groups[0]
                reply = ActionDispatch(action_id=receipt.selection_id + ":reply", workflow_name="dialogue_story",
                    action_type="Reply", content="Answer the partner while the proposed work awaits a decision.",
                    group=group.key, correlation_id=request.correlation_id, stimulus_ids=receipt.source_ids,
                    answer_ids=receipt.decision.answer_ids, status="dispatched")
                receipt = receipt.model_copy()
                receipt.outcome = InteractionOutcome.Reply
                receipt.dispatch = reply
                receipt.reconsider_after_reply = True
            lineage = RecordLineage(episode_id=receipt.selection_id, operation="ordinary_interaction",
                                    source_event_ids=receipt.source_ids, intention_ids=list(self._request.intention_ids))
            if receipt.dispatch is not None:
                dispatch = receipt.dispatch
                partner = partner_key(dispatch.group, request.user_entity_id)
                workspace = prepare_request_workspace(request.previous_state.workspace, dispatch.group, partner)
                if request.shard_window is None:
                    raise ValueError(f"Interaction at main tick {request.previous_state.tick_id} lost its shard context.")
                action_request = ActionRequest(action_id=dispatch.action_id, workflow_name=dispatch.workflow_name,
                    content=dispatch.content, arguments=dispatch.arguments, group=dispatch.group,
                    partner_entity_id=int(partner.ref) if partner is not None else None,
                    partner_name=shard_label(partner, request) if partner is not None else request.user_name,
                    stimuli=list(request.stimuli),
                    shard_window=request.shard_window if dispatch.workflow_name in {"assistant", "tool_call"}
                                 or dispatch.arguments.workflow_name in {"assistant", "tool_call"} else None,
                    workspace_receipt=request.shard_window.receipt(),
                    shards=request_shards(workspace, dispatch.group, partner,
                                          {key: shard_label(key, request) for key in (SELF_SHARD, dispatch.group, partner) if key is not None}),
                    gwt_tick=receipt.dependencies.guidance_tick,
                    plan=dispatch.plan, presentation=dispatch.presentation,
                    workspace="\n".join((request.runtime_orientation, request.state_summary)),
                    action_origin="interaction", interaction_selection_id=receipt.selection_id,
                    conversation_frontier=receipt.dependencies.conversation_frontier,
                    answer_ids=dispatch.answer_ids,
                    workflow_deferred=receipt.reconsider_after_reply,
                    deferred_action=(receipt.intent or receipt.decision.selected_action) if receipt.reconsider_after_reply else "",
                    interaction_dependencies=receipt.dependencies, entity_contexts=list(receipt.dependencies.entity_contexts))
                action = batch.create(ActionSchemaRecord(content=dispatch.content, action_type=ActionType(dispatch.action_type),
                    scope=scope, intention_ids=list(self._request.intention_ids),
                    lineage=lineage, metadata={"action_id": dispatch.action_id, "workflow_name": dispatch.workflow_name,
                        "original_text": receipt.decision.selected_action if receipt.intent else dispatch.content,
                        "dispatch_status": "pending", "dispatch_target": dispatch.workflow_name,
                        "dispatch_correlation": request.correlation_id,
                        "presentation": dispatch.presentation.model_dump(mode="json"),
                        "evidence_ids": receipt.source_ids}))
                action_request.knoxel_id = action.id
                action.metadata["dispatch_payload"] = action_request.payload()
                if receipt.outcome == InteractionOutcome.Reply:
                    from workflows.main_cognition.host import stage_expectations
                    stage_expectations(batch, batch.view(), prepare_work(self._request), dispatch, action.id)
                receipt = receipt.model_copy(update={"action_request": action_request})
            original = "\n".join(f"[{item.knoxel_id}] {item.source}: {item.text}" for item in request.stimuli)
            decision = receipt.decision.selected_action if receipt.decision.variants else "No local move."
            route_summary = ""
            if receipt.route is not None:
                route_summary = (f"\nProposed action: {receipt.route.action_type}, {receipt.route.workflow_name}. "
                                 f"{receipt.route.reasoning}")
            if receipt.reconsider_after_reply:
                route_summary += "\nLocal speech owns the conversation. Reconsider only the pending work."
            if receipt.inhibition is not None:
                route_summary += (f"\nAction inhibition: {receipt.inhibition.verdict.value}. "
                                  f"{receipt.inhibition.reason}")
            original_text = (f"Ordinary character choice: {decision}\nEvidence:\n{original}\n"
                             f"Guidance use: {receipt.decision.guidance_disposition.value}. "
                             f"{receipt.decision.guidance_reason}{route_summary}")
            batch.create(Feature(content=receipt.intent or "No local move.",
                feature_type=FeatureType.StateUpdate, interlocus=InterlocusType.PrivateInternal,
                provenance=Provenance(source_kind=SourceKind.Self, source_ref="interaction"),
                scope=scope,
                lineage=lineage, metadata={"original_text": original_text, "interaction_receipt": receipt.model_dump(mode="json"),
                                           "exchange_correlation": request.correlation_id}))
            accepted = self.ghost.commit(batch)
            self.retire_replaced_replies(accepted)
            return accepted

    def retire_replaced_replies(self, accepted: CommitReceipt) -> None:
        """Apply the append-only selection's disposition under the caller's store lock."""
        record = self.ghost.snapshot({accepted.added_ids[-1]}).get(accepted.added_ids[-1])
        selection = InteractionMetadata.model_validate(record.metadata).interaction_receipt
        if not selection.replaced_reply_ids:
            return
        commit_id = f"{selection.selection_id}:retire-replies"
        if commit_id in self.ghost.applied_commits:
            return
        changes = self.ghost.begin_batch(commit_id, embed=False)
        changes.depend_on([record.id])
        for action_id in selection.replaced_reply_ids:
            action = self.ghost.snapshot({action_id}).get(action_id)
            state = ActionMetadata.model_validate(action.metadata)
            if state.dispatch_status == "pending" and state.public_reply_id is None:
                changes.set_lifecycle(action_id, dispatch_status="cancelled", execution_status="cancelled",
                                      recovery_outcome="superseded")
        self.ghost.commit(changes)

    def resume(self) -> None:
        """Republish unapplied consequential nominations without another local choice."""
        with self.ghost.lock:
            view = self.ghost.recovery_snapshot(capture=False)
            claimed = {key for state in self.ghost.read_cycles() for key in state.claimed_ids()}
            pending = [record for record in view.all_knoxels.values()
                       if isinstance(record, Feature) and "interaction_receipt" in record.metadata
                       and record.id not in claimed]
        for record in pending:
            receipt = InteractionMetadata.model_validate(record.metadata).interaction_receipt
            if receipt.needs_reconsideration:
                self.bus.put(new_envelope(self.module_id, "data", "interaction.reconsider",
                    str(record.metadata["exchange_correlation"]), {"knoxel_id": record.id}))
        # A local choice does not claim main appraisal. Restore that independent
        # cause even when quiet selection or pending speech suppresses reply recovery.
        for source_id in interaction_receipts(view):
            if source_id not in claimed:
                source = view.get(source_id)
                self.bus.put(new_envelope("user_input", "data", "user.input",
                    str(source.metadata["exchange_correlation"]), {"knoxel_id": source_id}))
