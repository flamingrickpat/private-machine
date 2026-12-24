"""Replay the exact accepted dispatch after a commit/publication interruption.

Main cognition stores each released action with ``dispatch_status:
pending`` and the published :class:`~workflows.main_cognition.schemas.ActionRequest`
in its metadata. A workflow that admits the action sets the status to
``admitted``. After a restart, a pending action is published again with the
same request, unless a run receipt or a resolved exchange proves that it was
already admitted.
"""
from __future__ import annotations

from pm.bus.bus import BusSystem
from pm.bus.envelopes import Envelope, new_id
from pm.memory.store import MemoryStore
from pm.records.enums import ActionType
from pm.records.memory_records import ActionSchemaRecord
from pm.runs.supervisor import ManagedRunSupervisor
from workflows.main_cognition.schemas import ActionMetadata, PendingDispatch, RecordMetadataView
from workflows.public_speech.publication import ReplyCoverage, exchange_record


def acknowledge_intent(ghost: MemoryStore, action_id: int) -> None:
    """Mark durable admission without changing the selected action or its ID.

    An unknown id, a record that is not an action, and an action that is not
    pending change nothing: an admission can arrive twice.
    """
    with ghost.lock:
        if action_id not in ghost.revisions:
            return
        action = ghost.snapshot({action_id}).get(action_id).copy_for_edit()
        if (not isinstance(action, ActionSchemaRecord)
                or ActionMetadata.model_validate(action.metadata).dispatch_status != "pending"):
            return
        batch = ghost.begin_batch(f"intent-ack:{action_id}")
        batch.depend_on([action_id], authority=action_id)
        batch.set_lifecycle(action_id, execution_status="running")
        ghost.commit(batch)


def replay_intents(ghost: MemoryStore, bus: BusSystem, supervisor: ManagedRunSupervisor) -> set[str]:
    """Replay frozen requests, or reconcile them with existing run receipts.

    An existing body receipt proves admission, even after interruption. Replay
    never resumes its worker. Speech uses the original exchange identity.
    Returns the exchange correlations reserved by the recovered actions.
    An explicit answer list can own several questions while leaving the
    dispatch envelope's own question unanswered.
    """
    handled: set[str] = set()
    receipts = supervisor.receipts()
    for item in list(ghost.all_knoxels.values()):
        if (not isinstance(item, ActionSchemaRecord)
                or ActionMetadata.model_validate(item.metadata).dispatch_status != "pending"):
            continue
        pending = PendingDispatch.model_validate(item.metadata)
        correlation = pending.dispatch_correlation
        admitted = any(row["action_id"] == pending.action_id for row in receipts.values() if "action_id" in row)
        ordinary_resolved = False
        request = pending.dispatch_payload
        ordinary = item.action_type == ActionType.Reply and request.action_origin != "task_reply"
        if ordinary and request.answer_ids is not None:
            # An empty list means speech about something else, with no claim on a question.
            if request.answer_ids:
                coverage = ReplyCoverage.read(ghost, set(request.answer_ids))
                handled.update(coverage.pending_correlations)
                ordinary_resolved = not coverage.pending
        else:
            handled.add(correlation)
            if ordinary:
                exchange = exchange_record(ghost, correlation)
                ordinary_resolved = (exchange is not None
                    and RecordMetadataView.model_validate(exchange.metadata).exchange_status == "resolved")
        if admitted or pending.public_reply_id is not None or ordinary_resolved:
            acknowledge_intent(ghost, item.id)
            continue
        request = pending.dispatch_payload.model_copy()
        request.knoxel_id = item.id
        request.recovery_outcome = "intent_replayed"
        bus.put(Envelope(id=new_id(), source="intent_recovery", kind="data", topic="action.request",
                         correlation_id=correlation, target=pending.dispatch_target, payload=request.payload()))
    return handled
