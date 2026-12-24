"""Rebuild one partner's open matters and action limits from visible records.

The state is a projection. A rejected action has no effect, a published response
can close only questions it explicitly addressed, and a restricted snapshot
cannot recover the content of omitted messages through a triage receipt.
"""
from __future__ import annotations

from pydantic import BaseModel

from pm import shard_constants
from pm.context_render.window import ShardContextRequest, WindowIdentities, public_line
from pm.memory.snapshot import Snapshot
from pm.records.base import RecordScope
from pm.records.conversation import (
    ActionLimit,
    ConversationChange,
    ConversationContext,
    ConversationMatter,
)
from pm.records.enums import FeatureType, SourceKind


class _Assessment(BaseModel):
    """Only the conversation portion of an accepted early classification."""

    source_ids: tuple[int, ...]
    conversation_changes: tuple[ConversationChange, ...] = ()
    action_limits: tuple[ActionLimit, ...] = ()


class _Reply(BaseModel):
    answered_matter_ids: tuple[int, ...]


def conversation_context(view: Snapshot, *, partner_entity_id: int, scope: RecordScope,
                         audience: ShardContextRequest) -> ConversationContext:
    """Read partner speech, corrections and delivery in the snapshot's commit order."""
    if scope not in audience.scopes:
        raise ValueError(f"Conversation scope {scope} is outside the audience.")
    identities = WindowIdentities.from_view(view, audience)
    dialogue_ids: list[int] = []
    incoming: set[int] = set()
    pending: set[int] = set()
    classified: set[int] = set()
    events: dict[int, _Assessment | _Reply] = {}  # pm-lint: allow PM004 -- visible receipts and replies by record ID
    for record in view.features():
        if record.metadata.get("control_kind") == "input_triage":
            # One control record can carry classifications from multiple frames.
            # The original inputs below enforce the precise audience of each change.
            if (record.id in view.revisions and not record.tombstone and record.id not in audience.excluded_ids
                    and record.timestamp_world_begin <= audience.as_of_utc
                    and (audience.before_creation is None or record.timestamp_creation < audience.before_creation)):
                assessment = _Assessment.model_validate(record.metadata["assessment"])
                classified.update(assessment.source_ids)
                if assessment.conversation_changes or assessment.action_limits:
                    events[record.id] = assessment
            continue
        if record.scope != scope or record.feature_type != FeatureType.Dialogue:
            continue
        line = public_line(view, record, audience, identities)
        if line is None or line.partner_id != partner_entity_id:
            continue
        dialogue_ids.append(record.id)
        if line.speaker_id == partner_entity_id:
            incoming.add(record.id)
            if record.metadata.get("exchange_correlation") and record.metadata.get("exchange_status") == "pending":
                pending.add(record.id)
        elif (record.provenance is not None and record.provenance.source_kind == SourceKind.Self
              and record.metadata.get("publication_status") == "published" and "answered_matter_ids" in record.metadata):
            events[record.id] = _Reply.model_validate(record.metadata)

    matters: dict[int, ConversationMatter] = {}  # pm-lint: allow PM004 -- ordered by latest change, keyed by opening source
    limits: list[ActionLimit] = []
    quiet_source_id: int | None = None
    for key in sorted(events.keys(), key=view.commit_order):
        event = events[key]
        if isinstance(event, _Reply):
            for source_id in event.answered_matter_ids:
                matters.pop(source_id, None)
            continue
        # A reply, a new question or a change of topic cannot revoke a limit.
        # One turn may impose independent limits even on the same kind of work.
        for limit in event.action_limits:
            if limit.partner_entity_id != partner_entity_id or limit.scope != scope:
                continue
            if limit.source_id not in event.source_ids:
                raise ValueError(f"Action limit at {key} lacks its classified source {limit.source_id}.")
            if limit.source_id not in incoming or not incoming.issuperset(limit.evidence_ids):
                continue
            if limit.release_source_id is None:
                limits.append(limit)
            else:
                limits = [prior for prior in limits if not (
                    prior.source_id == limit.release_source_id
                    and prior.effect == limit.effect and prior.topic == limit.topic)]
        for change in event.conversation_changes:
            if change.partner_entity_id != partner_entity_id or change.scope != scope:
                continue
            if change.source_id not in event.source_ids:
                raise ValueError(f"Conversation change at {key} lacks its classified source {change.source_id}.")
            if change.source_id not in incoming or not incoming.issuperset(change.evidence_ids):
                continue
            if change.action == "quiet":
                quiet_source_id = change.source_id
                continue
            if change.action == "resume":
                quiet_source_id = None
                continue
            if change.action == "open" and quiet_source_id != change.source_id:
                # A fresh invitation to answer releases prior quiet. Keep an
                # explicit request for silence made in the very same turn.
                quiet_source_id = None
            target = change.matter_id
            if target is None:
                raise ValueError(f"Conversation change at {key} has no opening message.")
            previous = matters.pop(target, None)
            if change.action == "withdraw":
                continue
            if previous is None and change.action != "open":
                # The root can have been answered during classification or
                # omitted from a restricted view. An update cannot resurrect it.
                continue
            prior_ids = previous.evidence_ids if previous else (target,)
            evidence = tuple(dict.fromkeys((*prior_ids, *change.evidence_ids, change.source_id)))
            topic = change.topic
            if not topic and previous is not None:
                topic = previous.topic
            matters[target] = ConversationMatter(source_id=target, topic=topic,
                state="deferred" if change.action == "defer" else "open",
                weight=change.weight, evidence_ids=evidence)
            # Evict while replaying. Removing an answered question later must
            # never promote a long-forgotten one back into the active shard.
            if len(matters.keys()) > shard_constants.CONVERSATION_ACTIVE_MATTERS:
                oldest = next(iter(matters.keys()))
                del matters[oldest]
    dialogue_ids.sort(key=view.commit_order)
    return ConversationContext(partner_entity_id=partner_entity_id, scope=scope, quiet_source_id=quiet_source_id,
        action_limits=tuple(limits),
        unclassified_input_ids=tuple(key for key in dialogue_ids if key in pending and key not in classified),
        matters=matters,  # pm-lint: allow PM005 -- opening message index
        recent_dialogue_ids=tuple(dialogue_ids[-shard_constants.CONVERSATION_RECENT_LINES:]))
