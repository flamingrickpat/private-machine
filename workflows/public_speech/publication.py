"""Durable public utterances and exchange resolution in the canonical MemoryStore.

Commit precedes bus publication. A saved delivery receipt keeps the exact
utterance in accepted recovery. Consumers deduplicate by utterance ID.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from threading import Event
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, ConfigDict

from pm import vclock
from pm.bus.bus import BusSystem
from pm.bus.envelopes import Envelope, new_id
from pm.memory.causal import public_acknowledgement_id
from pm.records.base import Provenance, RecordBase, RecordScope
from pm.records.enums import ActionType, FeatureType, InterlocusType, SourceKind
from pm.records.memory_records import ActionSchemaRecord, Feature
from pm.records.world_records import BodyEpisodeRecord
from workflows.entity_context.projection import (
    EntityContextChanged,
    expect_entity_context,
    validate_entity_context,
)
from workflows.main_cognition.experience import utterance_metadata
from workflows.public_speech.dependencies import (
    InteractionContextChanged,
    latest_partner_input,
    validate_dependencies,
)
from workflows.public_speech.publication_control import PublicationControl
from workflows.public_speech.speech_slip import PossibleSlip, SlipCue
from workflows.public_speech.speech_text import (
    reject_classifier_report,
    validate_public_speech,
)

if TYPE_CHECKING:
    from pm.memory.store import MemoryStore
    from workflows.public_speech.public_context import ActionOrigin, PublicContext
    from workflows.public_speech.task_receipts import TaskReceipt


class _ExchangeLifecycle(BaseModel):
    """Read the persisted exchange lifecycle without probing domain shapes."""

    model_config = ConfigDict(extra="ignore")
    exchange_status: Literal["pending", "resolved"] | None = None
    exchange_correlation: str | None = None
    public_reply_id: int | None = None


@dataclass(slots=True)
class ReplyCoverage:
    """Resolution of the exact selected questions, independent of the dispatch correlation."""

    pending: set[int] = field(default_factory=set[int])
    resolved: set[int] = field(default_factory=set[int])
    reply_ids: set[int] = field(default_factory=set[int])
    pending_correlations: set[str] = field(default_factory=set[str])

    @classmethod
    def read(cls, ghost: MemoryStore, targets: set[int]) -> ReplyCoverage:
        """Check lifecycle in one snapshot. A single utterance may cover several questions."""
        view = ghost.snapshot(targets, capture=False)
        coverage = cls()
        for key in targets:
            lifecycle = _ExchangeLifecycle.model_validate(view.get(key).metadata)
            if lifecycle.exchange_status == "resolved":
                coverage.resolved.add(key)
                if lifecycle.public_reply_id is not None:
                    coverage.reply_ids.add(lifecycle.public_reply_id)
            else:
                coverage.pending.add(key)
                if lifecycle.exchange_correlation:
                    coverage.pending_correlations.add(lifecycle.exchange_correlation)
        return coverage

    def reject_partial(self) -> None:
        """The old draft answers a changed set of questions. Its owner must choose again."""
        if self.resolved and self.pending:
            raise InteractionContextChanged(
                f"Already answered {sorted(self.resolved)}. Reconsider pending questions {sorted(self.pending)}.")


class _PublicActionLifecycle(BaseModel):
    """Read explicit durable action disposition without inspecting its payload."""

    model_config = ConfigDict(extra="ignore")
    dispatch_status: str = ""
    public_reply_id: int | None = None
    self_origin: bool = False


class _SpokenLine(BaseModel):
    """Evidence linking an unsolicited line to the main action that proposed it."""

    volunteered_at_tick: int | None = None
    generation_user_frontier: int | None = None


def _repeated_initiative(ghost: MemoryStore, action: ActionSchemaRecord, text: str,
                         partner_id: int, user_frontier: int | None) -> int | None:
    """Find a sibling action's identical public line under the publication lock.

    A main decision can release separate replies from different stimulus groups.
    Compare the selecting actions' ticks because private work can advance the
    clock between drafts. A new exchange or a different line ends the match.
    """
    # Do not make the entire feature history a dependency of this speech.
    # Both siblings are committed together before either one can be spoken.
    view = ghost.snapshot(capture=False)
    assert view.feature_ids is not None
    for record_id in reversed(view.feature_ids):
        if record_id <= action.id:
            break
        line = view.get(record_id)
        assert isinstance(line, Feature)
        if line.feature_type != FeatureType.Dialogue or line.interlocus != InterlocusType.Public:
            continue
        if line.scope != action.scope or line.provenance is None:
            continue
        if line.provenance.source_kind != SourceKind.Self:
            if not partner_id or line.entity_id in (0, partner_id):
                return None
            continue
        if line.addressee_entity_id != partner_id:
            continue
        if line.content.split() != text.split():
            return None
        previous = _SpokenLine.model_validate(line.metadata)
        if previous.volunteered_at_tick != action.tick_id or previous.generation_user_frontier != user_frontier:
            return None
        return line.id
    return None


def exchange_record(ghost: MemoryStore, correlation: str) -> RecordBase | None:
    """Return the accepted user record for a correlated exchange, if present."""
    source = next((item for item in ghost.all_features
                 if item.feature_type == FeatureType.Dialogue
                 and item.metadata.get("exchange_correlation") == correlation
                 and item.provenance is not None and item.provenance.source_kind == SourceKind.User), None)
    return ghost.snapshot({source.id}).get(source.id) if source is not None else None


def retire_answered_action(ghost: MemoryStore, action: RecordBase, reply_ids: set[int]) -> None:
    """Close an unsent speech action under the publication lock, retaining its resolving evidence."""
    if not reply_ids or not isinstance(action, ActionSchemaRecord) or action.action_type != ActionType.Reply:
        return
    state = _PublicActionLifecycle.model_validate(action.metadata)
    if state.dispatch_status != "pending" or state.public_reply_id is not None:
        return
    changes = ghost.begin_batch(f"answered-before-dispatch:{action.id}", embed=False)
    changes.depend_on(reply_ids)
    changes.set_lifecycle(action.id, dispatch_status="cancelled", execution_status="cancelled",
                          recovery_outcome="already_answered")
    ghost.commit(changes)


def retire_obsolete_minecraft_reply(ghost: MemoryStore, receipt: TaskReceipt | None, *,
                                    action_id: int | None, source_id: int,
                                    control: PublicationControl | None = None) -> str:
    """Retire only the unsent speech, leaving the worker, evidence and new exchange intact.

    The caller holds the publication lock. An admission can be overtaken by its
    result even without another user message. A queued task reply retains its
    original stimulus even if context capture happened after a newer message.
    """
    if receipt is None or receipt.workflow_name not in {"minecraft", "minecraft_project"} or action_id is None:
        return ""
    view = ghost.snapshot(capture=False)
    source = view.get(source_id)
    if not isinstance(source, Feature):
        raise TypeError(f"Minecraft reply {action_id} needs an exchange. Got record {source_id}.")
    latest = latest_partner_input(view, partner_entity_id=source.entity_id or None,
                                  partner_name=source.source, scopes=[source.scope])
    reminders: set[int] = set()
    if control is not None and receipt.report_source_id == source_id:
        if control.classification_pending():
            return ""
        reminders = control.report_reminders(source_id)
    replacement: int
    if latest is not None and view.commit_order(latest) > view.commit_order(source.id) and latest not in reminders:
        replacement = latest
        reason = f"Player message {latest} superseded Minecraft reply to {source.id}."
    elif receipt.awaiting_stop_observation:
        replacement = source.id
        reason = "The final stop reading or failure owns this reply."
    elif receipt.admission_only or receipt.state in {"accepted", "running", "waiting_for_input"}:
        successor = next((record for record in view.all_knoxels.values()
                          if record.id > action_id and isinstance(record, ActionSchemaRecord)
                          and record.action_type == ActionType.Reply and record.scope == source.scope
                          and record.metadata.get("task_run_id") == receipt.run_id
                          and record.metadata.get("dispatch_correlation") == source.metadata.get("exchange_correlation")
                          and record.metadata.get("dispatch_status") in {"pending", "admitted"}), None)
        if successor is None:
            return ""
        replacement = successor.id
        reason = f"Newer Minecraft receipt {replacement} superseded progress reply {action_id}."
    else:
        return ""
    action = view.get(action_id)
    state = _PublicActionLifecycle.model_validate(action.metadata)
    if state.dispatch_status == "pending" and state.public_reply_id is None:
        changes = ghost.begin_batch(f"superseded-minecraft-reply:{action_id}", embed=False)
        changes.depend_on([replacement], authority=action_id)
        changes.set_lifecycle(action_id, dispatch_status="cancelled", execution_status="cancelled",
                              recovery_outcome="superseded_task_reply")
        ghost.commit(changes)
    return reason


def commit_public_reply(ghost: MemoryStore, text: str, correlation: str, *, commit_id: str,
                        observation: BodyEpisodeRecord | None = None,
                        action_id: int | None = None, context: PublicContext | None = None,
                        recovery: str = "", review_reason: str = "", review_judgment: str = "",
                        possible_slip: PossibleSlip | None = None,
                        addressee_entity_id: int | None = None,
                        cognitive_control: PublicationControl | None = None,
                        action_guidance_tick: int | None = None,
                        action_origin: ActionOrigin = "main",
                        cancel: Event | None = None) -> int | None:
    """Commit speech and exchange resolution together, or reject stale input.

    ``addressee_entity_id`` is the entity that the reply answers, or None for
    the user. The reply record stores it, so the dialogue with a second
    entity stays in the shard of that entity. Completed exchanges return no
    new utterance. Changed evidence raises GhostConflict. Conversational
    choices also check their partner frontier. Terminal task replies retain
    their explicit origin because a new outcome can warrant later speech.
    """
    with ghost.lock:
        if cognitive_control is not None:
            if context is not None:
                cognitive_control.validate_selection(context.interaction_selection_id)
            cognitive_control.validate_publication(
                context.reconsideration_epoch if context is not None else None,
                action_guidance_tick if action_guidance_tick is not None else context.state_tick if context else None,
                context.task_receipt.report_source_id if context and context.task_receipt else None)
        exchange = exchange_record(ghost, correlation) if correlation else None
        action = ghost.snapshot({action_id}).get(action_id) if action_id is not None else None
        self_origin = False
        if action is not None:
            lifecycle = _PublicActionLifecycle.model_validate(action.metadata)
            self_origin = lifecycle.self_origin
            if lifecycle.public_reply_id is not None or lifecycle.dispatch_status == "cancelled":
                return None
            if lifecycle.dispatch_status == "deferred":
                raise InteractionContextChanged("The selected public action already awaits reconsideration.")
        explicit_targets = context is not None and context.answer_ids is not None
        covered_ids: set[int] = set(context.stimulus_user_ids) if context is not None else set()
        if context is not None and context.answer_ids is not None:
            covered_ids = set(context.answer_ids)
        elif exchange is not None:
            covered_ids.add(exchange.id)
        origin = context.action_origin if context is not None else action_origin
        reminders: set[int] = set()
        if origin == "task_reply" and context is not None and exchange is not None:
            if retire_obsolete_minecraft_reply(ghost, context.task_receipt, action_id=action_id,
                                               source_id=exchange.id, control=cognitive_control):
                return None
            if (cognitive_control is not None and context.task_receipt is not None
                    and context.task_receipt.report_source_id == exchange.id):
                reminders = cognitive_control.report_reminders(exchange.id)
                covered_ids.update(reminders)
        if origin != "task_reply" and covered_ids:
            coverage = ReplyCoverage.read(ghost, covered_ids)
            if explicit_targets:
                # Without an explicit list the stimuli may include prior
                # conversation that was already resolved at selection time.
                coverage.reject_partial()
            if not coverage.pending:
                if action is not None:
                    retire_answered_action(ghost, action, coverage.reply_ids)
                return None
            covered_ids = coverage.pending
        reject_classifier_report(text)
        validate_public_speech(text)
        volunteered_at_tick: int | None = None
        if (self_origin and origin == "main" and not covered_ids and not recovery and context is not None
                and context.task_receipt is None and isinstance(action, ActionSchemaRecord)
                and action.action_type == ActionType.Reply):
            volunteered_at_tick = action.tick_id
            previous = _repeated_initiative(ghost, action, text, addressee_entity_id or 0, context.user_frontier)
            if previous is not None:
                retire_answered_action(ghost, action, {previous})
                return None
        batch = ghost.begin_batch(commit_id, cancel=cancel)
        if origin == "interaction" and action_id is not None:
            batch.continue_subtick(action_id)
        if addressee_entity_id is not None:
            batch.thread_name = f"dialogue:{addressee_entity_id}"
        inputs: set[int] = set(context.revisions) if context is not None else set()
        if context is not None:
            inputs.update(context.input_record_ids)
            inputs.update(source.record_id for source in context.historical_sources)
            batch.depend_on_commits(context.input_commit_ids)
        inputs.update(reminders)
        if exchange is not None:
            inputs.add(exchange.id)
        authority_id = action_id if action_id is not None else context.action_schema_id if context is not None else None
        # Keep the identity of the reply context, not a second copy of it. The
        # rendered context is the largest part of a checkpoint save (megabytes
        # per reply) and nothing reads it back: the same text is already
        # retained under the run's ``logs/prompts`` and the record ids below
        # lead to the evidence it was built from.
        batch.depend_on(inputs, authority=authority_id,
                        manifest={"kind": "public_reply",
                                  "context_schema": context.schema_version if context is not None else None,
                                  "context_input_record_ids": list(context.input_record_ids) if context is not None else [],
                                  "context_commit_ids": list(context.input_commit_ids) if context is not None else []})
        if context is not None:
            validate_public_context(ghost, context)
            for entity_context in context.entity_contexts:
                try:
                    expect_entity_context(batch, entity_context, as_of_utc=vclock.utcnow())
                except EntityContextChanged as error:
                    raise InteractionContextChanged(str(error)) from error
            for key in context.revisions:
                batch.expect_revision(key, ghost.revisions[key])
            for source in context.historical_sources:
                batch.expect_source(source)
            if context.interaction_dependencies is not None:
                for dependency in context.interaction_dependencies.sources:
                    batch.expect_source(dependency)
        utterance_scope = RecordScope()
        if exchange is not None:
            utterance_scope = exchange.scope
        elif action is not None:
            utterance_scope = action.scope
        if context is not None and context.interaction_dependencies is not None:
            scopes = context.interaction_dependencies.scopes
            if len(scopes) != 1:
                raise ValueError("An ordinary utterance requires exactly one interaction scope.")
            utterance_scope = scopes[0]
        if observation is not None:
            observation.scope = utterance_scope
            batch.create(observation)
        responding_to_ids: list[int] = []
        if reminders or explicit_targets:
            responding_to_ids = sorted(covered_ids)
        elif context is not None:
            responding_to_ids = [key for key in context.stimulus_user_ids if key in covered_ids]
        reply = batch.create(Feature(
            content=text, feature_type=FeatureType.Dialogue, interlocus=InterlocusType.Public,
            scope=utterance_scope,
            causal=True, override_source=ghost.get_companion_name(),
            addressee_entity_id=addressee_entity_id or 0,
            provenance=Provenance(source_kind=SourceKind.Self, source_ref=str(action_id or "public_recovery")),
            metadata={**utterance_metadata(batch.view(), action_id),
                      "reply_correlation": correlation, "publication_status": "pending",
                      "recovery_outcome": recovery, "review_reason": review_reason,
                      "review_judgment": review_judgment,
                      "volunteered_at_tick": volunteered_at_tick,
                      "generation_user_frontier": context.user_frontier if context is not None else None,
                      "generation_state_tick": context.state_tick if context is not None else None,
                      "generation_source_revisions": dict(context.revisions) if context is not None else {},
                      "answered_matter_ids": list(context.answered_matter_ids) if context is not None else [],
                      "responding_to_ids": responding_to_ids,
                      "executed_at": vclock.now_aware().isoformat()},
        ))
        for key in covered_ids:
            source = ghost.snapshot({key}).get(key).copy_for_edit()
            if source.metadata.get("exchange_status") == "pending":
                batch.set_lifecycle(key, exchange_status="resolved", public_reply_id=reply.id, recovery_outcome=recovery)
        if action_id is not None and action_id in ghost.revisions:
            batch.set_lifecycle(action_id, dispatch_status="admitted", execution_status="completed", public_reply_id=reply.id)
            # Keep dormant evidence on the private action. Nothing enters cognition before delivery.
            if (possible_slip is not None and not recovery and review_judgment != "block"
                    and context is not None and isinstance(action, ActionSchemaRecord)
                    and "deception_intent_id" not in reply.metadata
                    and ghost.get_entity_id(context.partner_name or context.user_name)
                    == (addressee_entity_id or ghost.get_entity_id(ghost.get_user_name()))
                    and possible_slip.can_attach(batch.view(), action, context, text)):
                batch.set_lifecycle(action_id, delivery_check=possible_slip.model_dump(mode="json"))  # pm-lint: allow PM007 -- durable outbox guard
        ghost.commit(batch)
        return reply.id


def validate_public_context(ghost: MemoryStore, context: PublicContext) -> None:
    """Reject changed sources before publication or grounding recovery.

    The caller holds the MemoryStore lock. Recovery must not replace old revision
    guards with a fresh snapshot after their original evidence changed.
    """
    if context.action_schema_id is not None:
        action = ghost.snapshot({context.action_schema_id}, capture=False).get(context.action_schema_id)
        lifecycle = _PublicActionLifecycle.model_validate(action.metadata)
        if lifecycle.dispatch_status == "deferred":
            raise InteractionContextChanged("The selected public action already awaits reconsideration.")
    if context.conversation_frontier is not None:
        context.conversation_frontier.validate_current(ghost.snapshot(capture=False))
    if context.interaction_dependencies is not None:
        validate_dependencies(ghost, context.interaction_dependencies, current_partner_input=True)
    for entity_context in context.entity_contexts:
        try:
            validate_entity_context(ghost, entity_context, as_of_utc=vclock.utcnow())
        except EntityContextChanged as error:
            raise InteractionContextChanged(str(error)) from error
    # Every draft depends on its frozen evidence, including speech selected
    # by main cognition. A changed source sends the action for reconsideration.
    for key in context.head_ids:
        if key not in ghost.all_knoxels:
            raise InteractionContextChanged(f"Public evidence {key} acquired a successor during generation.")
    for key, revision in context.revisions.items():
        if ghost.revisions.get(key) != revision:
            from workflows.public_speech.public_context import source_fingerprint
            current = ghost.get_knoxel_by_id(key)
            if (current is None or key not in context.source_fingerprints
                    or source_fingerprint(current) != context.source_fingerprints[key]):
                raise InteractionContextChanged(f"Public evidence {key} changed during generation.")


def publish_reply(bus: BusSystem, source: str, correlation: str, reply_id: int, *,
                  cause: str | None = None, **fields: Any) -> None:
    """Publish a committed utterance. Its pending marker survives delivery failure."""
    bus.put(Envelope(id=new_id(), source=source, kind="data", topic="dialogue.reply",
                     correlation_id=correlation, payload={"knoxel_id": reply_id, **fields}, causation_id=cause))


def acknowledge_reply(ghost: MemoryStore, reply_id: int) -> None:
    """Mark a delivered utterance without changing its text or factual status."""
    with ghost.lock:
        reply = ghost.snapshot({reply_id}).get(reply_id) if reply_id in ghost.revisions else None
        if reply is None or reply.metadata.get("publication_status") != "pending":
            return
        batch = ghost.begin_batch(public_acknowledgement_id(reply_id), embed=False)
        batch.depend_on([reply_id], authority=reply_id)
        batch.set_lifecycle(reply_id, publication_status="published")
        if isinstance(reply, Feature) and "action_schema_id" in reply.metadata:
            action_id = reply.metadata["action_schema_id"]
            action = ghost.snapshot({action_id}, capture=False).get_knoxel_by_id(action_id)
            if (action is not None and action.metadata.get("public_reply_id") == reply_id
                    and "delivery_check" in action.metadata):
                check = PossibleSlip.model_validate(action.metadata["delivery_check"])
                partner_id = reply.addressee_entity_id or ghost.get_entity_id(ghost.get_user_name())
                view = batch.view()
                if partner_id and partner_id in view.revisions and check.matches(reply.content):
                    cue = SlipCue(reply_id=reply_id, action_id=action_id, partner_entity_id=partner_id, check=check)
                    cue.stage(batch, reply.scope, ghost.get_companion_name(), view.get_entity_name(partner_id))
        ghost.commit(batch)


__all__ = ["ReplyCoverage", "acknowledge_reply", "commit_public_reply", "exchange_record", "publish_reply", "validate_public_context"]
