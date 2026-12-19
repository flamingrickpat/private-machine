"""The expectation lifecycle helpers for the private loop.

An expectation is recorded before the outcome it anticipates. A later
observation resolves it to ``supported``, ``contradicted``, or ``unmet``. The
absence of a user reply is not evidence: a pending expectation stays pending
until an accepted record resolves it. The main loop's appraisal of the
resolution can then use surprise or disappointment without inventing intent.

All helpers stage records on the caller's open batch. The caller commits, so
the expectation lifecycle shares the loop's commit boundary and cancellation
behavior.
"""
from __future__ import annotations

from collections.abc import Iterable

from pydantic import BaseModel

from pm.constants import EXPECTATION_MIN_RECENCY, EXPECTATION_OPEN_LIMIT, EXPECTATION_RELEVANCE_DECAY
from pm.memory.dependencies import capture_source
from pm.memory.evidence import OBSERVED_EVIDENCE_ROLES, evidence_role
from pm.memory.snapshot import GhostConflict, RecordView, Snapshot
from pm.memory.write_batch import WriteBatch
from pm.records.cognitive_records import ExpectationRecord
from pm.records.base import Provenance, RecordScope
from pm.records.enums import ActionType, EntityClass, FeatureType, InterlocusType, SourceKind
from pm.records.memory_records import ActionSchemaRecord, Entity, Feature

#: The provenance reference of the expectations the private loop records.
PRIVATE_SOURCE_REF = "private_loop"


class _ActionEffect(BaseModel):
    """Only a successful execution or its own acknowledged utterance counts."""

    dispatch_status: str = ""
    execution_status: str = ""
    public_reply_id: int | None = None


class _Utterance(BaseModel):
    action_schema_id: int | None = None
    publication_status: str | None = None


class _Forecast(BaseModel):
    replaces_expectation_ids: tuple[int, ...] = ()
    prediction_tick: int | None = None


def prediction_tick(record: ExpectationRecord) -> int:
    # The first assessment preserves this tick before WriteBatch.replace dates the successor.
    original = _Forecast.model_validate(record.metadata).prediction_tick
    return record.tick_id if original is None else original


def effect_id(view: RecordView, record: ExpectationRecord) -> int | None:
    """Find the event that made this prediction testable in this exact view.

    Selection does not constitute execution. A canceled or substituted
    action leaves an archival forecast, never a claim on a later response.
    """
    if record.created_from_action_id is None:
        return record.id
    action = view.all_knoxels.get(record.created_from_action_id)
    if not isinstance(action, ActionSchemaRecord) or action.scope != record.scope:
        return None
    state = _ActionEffect.model_validate(action.metadata)
    if state.dispatch_status != "admitted" or state.execution_status != "completed":
        return None
    if state.public_reply_id is None:
        return action.id if action.action_type == ActionType.ToolCall else None
    reply = view.all_knoxels.get(state.public_reply_id)
    if (not isinstance(reply, Feature) or reply.scope != record.scope or not reply.causal
            or reply.feature_type != FeatureType.Dialogue or reply.interlocus != InterlocusType.Public
            or reply.provenance is None or reply.provenance.source_kind != SourceKind.Self
            or record.about_entity_ids and reply.addressee_entity_id not in record.about_entity_ids):
        return None
    delivered = _Utterance.model_validate(reply.metadata)
    if delivered.action_schema_id != action.id or delivered.publication_status != "published":
        return None
    return reply.id


def eligible_observations(view: Snapshot, record: ExpectationRecord, candidates: Iterable[int]) -> tuple[int, ...]:
    """Restrict reaction evidence to the right speaker, audience, scope and time."""
    event = effect_id(view, record)
    if event is None:
        return ()
    original = record
    while original.supersedes_id is not None:
        previous = view.get_knoxel_by_id(original.supersedes_id)
        if not isinstance(previous, ExpectationRecord):
            break
        original = previous
    earliest = view.commit_order(original.id).sequence
    if record.created_from_action_id is not None:
        earliest = max(earliest, view.lifecycle_sequence(event))
    related = set(record.about_entity_ids)
    private = record.provenance is not None and record.provenance.source_ref == PRIVATE_SOURCE_REF
    if private and not related:
        # A private prediction can be grounded in a conversation without
        # being attached to a public action. Keep its actual interlocutors.
        for key in record.evidence_ids:
            premise = view.get_knoxel_by_id(key)
            if (isinstance(premise, Feature) and premise.scope == record.scope and premise.entity_id
                    and premise.feature_type == FeatureType.Dialogue and premise.interlocus == InterlocusType.Public
                    and premise.provenance is not None and premise.provenance.source_kind in {SourceKind.User, SourceKind.Agent}):
                related.add(premise.entity_id)
    effect = view.get(event)
    if not related and isinstance(effect, Feature) and effect.addressee_entity_id:
        related.add(effect.addressee_entity_id)
    eligible: list[int] = []
    for key in candidates:
        source = view.all_knoxels.get(key)
        if source is None or source.scope != record.scope or key in record.counted_observation_ids:
            continue
        role = evidence_role(view, source)
        if role not in OBSERVED_EVIDENCE_ROLES or view.commit_order(key).sequence <= earliest:
            continue
        if private and not related and role not in {"world_observation", "runtime_event", "user_report"}:
            continue
        if related:
            if (not isinstance(source, Feature) or source.entity_id not in related or not source.causal
                    or source.feature_type != FeatureType.Dialogue or source.interlocus != InterlocusType.Public
                    or source.provenance is None or source.provenance.source_kind not in {SourceKind.User, SourceKind.Agent}
                    or _Utterance.model_validate(source.metadata).publication_status not in {None, "published"}):
                continue
            if source.addressee_entity_id:
                listener = view.all_knoxels.get(source.addressee_entity_id)
                if not isinstance(listener, Entity) or listener.entity_class != EntityClass.Self:
                    continue
        eligible.append(key)
    return tuple(eligible)


def pending_expectations(record_source: RecordView, *, tick_id: int | None = None,
                         scope: RecordScope | None = None) -> list[ExpectationRecord]:
    """Return a short active window of unresolved predictions, oldest first.

    Old, canceled and not-yet-executed plans remain in history for deliberate
    recall. An unexecuted replacement cannot displace an active prediction.
    """
    records: dict[int, ExpectationRecord] = {}  # pm-lint: allow PM004 -- current forecasts by original source ID
    displaced: set[int] = set()
    for record in record_source.all_knoxels.values():
        if not isinstance(record, ExpectationRecord) or scope is not None and record.scope != scope:
            continue
        if effect_id(record_source, record) is None:
            continue
        displaced.update(_Forecast.model_validate(record.metadata).replaces_expectation_ids)
        if record.status == "pending":
            records[record.id] = record
    order = sorted((prediction_tick(item), item.id) for item in records.values()
                   if item.id not in displaced and item.supersedes_id not in displaced)
    pending: list[ExpectationRecord] = []
    for original_tick, key in order[-EXPECTATION_OPEN_LIMIT:]:
        if tick_id is not None:
            age = max(0, tick_id - original_tick)
            if EXPECTATION_RELEVANCE_DECAY ** age < EXPECTATION_MIN_RECENCY:
                continue
        pending.append(records[key])
    return pending


def open_expectation(batch: WriteBatch, *, anticipation: str, expected_outcome: str, expected_valence: float,
                     uncertainty: float, goal_ids: list[int], evidence_ids: list[int],
                     created_from_action_id: int | None = None, tick_id: int = 0) -> ExpectationRecord:
    """Stage one new expectation. The caller commits the batch."""
    record = ExpectationRecord(
        content=anticipation or expected_outcome,
        anticipation=anticipation,
        expected_outcome=expected_outcome,
        status="pending",
        expected_valence=expected_valence,
        uncertainty=uncertainty,
        goal_ids=list(goal_ids),
        created_from_action_id=created_from_action_id,
        evidence_ids=list(evidence_ids),
    )
    record.tick_id = tick_id or batch.tick_id
    record.provenance = Provenance(source_kind=SourceKind.Self, source_ref=PRIVATE_SOURCE_REF)
    return batch.create(record)


def resolve_expectation(batch: WriteBatch, record: ExpectationRecord, *, status: str, observation_ids: list[int],
                        reason: str, revision: int) -> ExpectationRecord:
    """Stage one resolution. The caller commits the batch.

    ``status`` must be ``supported``, ``contradicted``, or ``unmet``. An empty
    ``observation_ids`` list is rejected: a resolution without an observation
    would invent an outcome. ``revision`` is the revision the private loop
    read; the commit rejects the update when another writer changed the
    record first. The original anticipation and evidence stay unchanged on
    the updated record.
    """
    if status not in {"supported", "contradicted", "unmet"}:
        raise ValueError(f"unknown expectation status: {status}")
    if not observation_ids:
        raise ValueError("an expectation resolution needs at least one observation id")
    view = batch.view()
    guard_effect(batch, view, record, observation_ids)
    batch.expect_revision(record.id, revision)
    # A view record carries its owner reference, which deep copying cannot
    # follow. The shallow copy keeps the scalars, and every nested value the
    # resolution changes is replaced with a new object, so the read record
    # stays untouched.
    updated = record.copy_for_edit()
    updated.status = status
    updated.observation_ids = list(observation_ids)
    updated.resolved_tick_id = batch.tick_id
    metadata = dict(updated.metadata or {})
    metadata["resolution_reason"] = reason
    metadata["resolved_by"] = PRIVATE_SOURCE_REF
    updated.metadata = metadata
    return batch.replace(updated)


def guard_effect(batch: WriteBatch, view: Snapshot, record: ExpectationRecord, observations: list[int]) -> None:
    """Require the original effect and its cited observations at atomic commit."""
    for key in observations:
        if key in view.revisions and key not in view.all_knoxels:
            raise GhostConflict(f"Observation {key} of expectation {record.id} was corrected before the check committed.")
    event = effect_id(view, record)
    if event is None or not observations or eligible_observations(view, record, observations) != tuple(observations):
        raise ValueError("An expectation needs an attributed observation after its action took effect.")
    if record.created_from_action_id is not None:
        for key in {event, record.created_from_action_id}:
            batch.expect_head(key, view.revisions[key])
    for key in observations:
        batch.expect_source(capture_source(view, key, current_head=True))


__all__ = ["PRIVATE_SOURCE_REF", "effect_id", "eligible_observations", "guard_effect",
           "open_expectation", "pending_expectations", "prediction_tick", "resolve_expectation"]
