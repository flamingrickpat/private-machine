"""Freeze branch-specific appraisal credits and sources at main request intake.

The main cognition host calls this on its snapshot, including the separately
granted workflow stimuli it has just materialized. A summary, a quote and a
task report never turn into additional original observations. A private
realization retains its own identity and a link to the earlier evidence.
"""
from __future__ import annotations

from operator import attrgetter

from pydantic import BaseModel, Field

from pm.context_render.compiler.records import CommittedRecordKey, GrantedRecord
from pm.context_render.window import native_private_feature
from pm.memory.dependencies import SourceDependency, capture_source, source_fingerprint
from pm.memory.snapshot import Snapshot
from pm.memory.write_batch import WriteBatch
from pm.records.base import RecordBase
from pm.records.enums import ActionType, FeatureType
from pm.records.memory_records import ActionSchemaRecord, Feature
from workflows.inner_thought.graph_outcomes import read_graph_outcome
from workflows.inner_thought.inquiry import (
    INQUIRY_EPISODE_KEY,
    INQUIRY_RECEIPT_KEY,
    InquiryMetadata,
    inquiry_origin,
)
from workflows.main_cognition.cycle_work import CycleRequest
from workflows.main_cognition.needs_contract import NeedHistory, NeedsReview
from workflows.main_cognition.needs_evidence import (
    RECENT_QUESTIONS,
    background,
    new_stimuli,
    reviewed_moves,
)

RECENT_REVIEWS = 4
"""Earlier decisions still deduplicate outcomes after leaving the prompt."""


class ReportIdentity(BaseModel):
    """Fields of a workflow event which identify its original emission."""

    event_id: str = ""
    detail: str = ""
    message: str = ""


class WorkflowOutcome(BaseModel):
    """A managed run has one terminal result. Progress observations remain distinct."""

    run_id: str
    event: str
    evidence: ReportIdentity = Field(default_factory=ReportIdentity)


def outcome_key(record: RecordBase) -> tuple[str, str] | None:
    """Collapse terminal restatements and retried progress events independently."""
    if record.metadata.get("origin") != "workflow.event":
        return None
    outcome = WorkflowOutcome.model_validate(record.metadata)
    if outcome.event in {"completed", "failed", "cancelled", "interrupted"}:
        return outcome.run_id, "terminal"
    if outcome.evidence.event_id:
        return outcome.run_id, outcome.evidence.event_id
    return None


def review_versions(view: Snapshot) -> dict[int, int]:  # pm-lint: allow PM004 -- metadata family revision guard
    """A second publisher cannot commit against the same set of accepted judgments."""
    return {f.id: view.revisions[f.id] for f in view.features()  # pm-lint: allow PM005 -- exact revision map
            if f.metadata.get("needs_appraisal") is True}


def capture_purpose_source(view: Snapshot, record_id: int) -> SourceDependency:
    """Guard the selected purpose shown by an interval or situational guidance.

    The supervisor binds a tool action to its run on completion. Execution
    results come from separate workflow events. A selected purpose can already
    have a binding if the worker has finished but no public reply is attached.
    """
    dependency = capture_source(view, record_id, current_head=True)
    record = view.get(record_id)
    if (not isinstance(record, ActionSchemaRecord)
            or record.action_type not in {ActionType.ToolCall, ActionType.ToolCallAndReply}
            or record.metadata.get("public_reply_id") is not None):
        return dependency
    dispatch = record.metadata.get("dispatch_status")
    execution = record.metadata.get("execution_status")
    if dispatch == "pending" and execution in {None, "running"} and "run_id" not in record.metadata:
        return dependency.model_copy(update={"unbound_tool_purpose": True})  # pm-lint: allow PM005 -- declared source projection
    return dependency


def guard_needs_record(changes: WriteBatch, view: Snapshot, grant: GrantedRecord,
                       pending_action_ids: tuple[int, ...], *,
                       selected_purpose_ids: frozenset[int] = frozenset()) -> None:
    """Keep the original evidence, even when an exchange settles during appraisal.

    An incoming line still says the same thing after it has an answer. A pending
    speech action contributes only its proposed purpose, never fulfillment. Its
    delivery or cancellation is explicitly revisited in the next interval.
    A selected tool purpose has no credit. The separate outcome, published
    words and all other credits still require the original revision.
    """
    record_id = grant.key.record_id
    record = view.get(record_id)
    conversation = (isinstance(record, Feature) and record.feature_type == FeatureType.Dialogue
                    and record.metadata.get("publication_status") is None)
    purpose = (record_id in pending_action_ids and isinstance(record, ActionSchemaRecord)
               and record.action_type in {ActionType.Reply, ActionType.InitiateUserConversation})
    if record_id in selected_purpose_ids and isinstance(record, ActionSchemaRecord):
        selected = capture_purpose_source(view, record_id)
        if selected.unbound_tool_purpose:
            if (grant.revision != selected.revision or grant.fingerprint != selected.fingerprint
                    or grant.scope != record.scope):
                raise ValueError(f"Selected purpose {record_id} does not match the frozen needs grant.")
            changes.expect_source(selected)
            return
    if conversation or purpose:
        changes.expect_source(SourceDependency(record_id=record_id, revision=grant.revision,
            fingerprint=grant.fingerprint, current_head=True))
    else:
        changes.expect_revision(record_id, grant.revision)


def capture_history(request: CycleRequest, view: Snapshot, sources: list[RecordBase]) -> NeedHistory:
    """Collect just the applicable prior credits, visible questions and actual source revisions."""
    window = request.shard_window
    if window is None:
        raise ValueError("A needs history requires scoped historical context.")
    admitted = {record.id: record for record in sources}
    result = NeedHistory()
    projected = [*background(request), *reviewed_moves(request), *new_stimuli(request, result)]
    visible = {event.record_id: event.revision for event in projected}
    ghost_id = str(request.self_entity_id) if request.self_entity_id is not None else "unidentified"
    outcomes: dict[tuple[str, str], int] = {}  # pm-lint: allow PM004 -- canonical record by run and event
    for key, revision in visible.items():
        record = admitted[key] if key in admitted else view.get(key)
        if (isinstance(record, Feature)
                and not native_private_feature(record, request.companion_name, request.self_entity_id)):
            raise ValueError(f"Needs event {key} is outside the companion's accepted private history.")
        if record.scope not in window.request.scopes or record.timestamp_world_begin > request.cycle_time:
            raise ValueError(f"Needs event {key} crosses its granted scope or time.")
        if key in view.revisions and view.revisions[key] != revision:
            raise ValueError(f"Unexpected revision of needs evidence {key}.")
        result.granted.append(GrantedRecord(key=CommittedRecordKey(ghost_id=ghost_id, record_id=key),
            revision=revision, fingerprint=source_fingerprint(record), scope=record.scope))
        if record.lineage is not None:
            parents = [*record.lineage.source_event_ids, *record.lineage.parent_record_ids]
            result.sources[key] = sorted({item for item in parents if item in view.revisions
                                          and view.get(item).scope == record.scope})
            if (isinstance(record, Feature) and record.feature_type in (FeatureType.InnerMonologue, FeatureType.Thought)
                    and record.lineage.operation == "expectation_review"):
                # Only the graph's scoped resolution can attest to an outcome.
                # A review may quote a convincing earlier appraisal in its prose.
                outcome = read_graph_outcome(record)
                update = outcome.integration.expectation if outcome is not None else None
                if update is None or update.action != "resolve" or not update.observation_ids:
                    result.unverified_expectation_reviews.append(key)
        identity = outcome_key(record)
        if identity is not None:
            outcomes[identity] = min(key, outcomes.get(identity, key))
        if record.metadata.get("origin") == "workflow.event":
            report = WorkflowOutcome.model_validate(record.metadata)
            if (report.event in {"started", "updated", "accepted", "status"}
                    and not report.evidence.detail.strip() and not report.evidence.message.strip()):
                result.acknowledgments.append(key)
    if request.interval_review is not None:
        result.task_reports = [entry.move.action.record_id for entry in request.interval_review.moves
                               if entry.origin == "task_reply"]

    receipts: list[Feature] = []
    queries: dict[str, Feature] = {}  # pm-lint: allow PM004 -- latest receipt by episode ID
    for feature in view.features():
        if feature.timestamp_world_begin > request.cycle_time:
            continue
        if feature.causal and feature.metadata.get("needs_appraisal") is True:
            receipts.append(feature)
        if feature.scope not in window.request.scopes:
            continue
        if INQUIRY_RECEIPT_KEY in feature.metadata:
            episode = str(feature.metadata[INQUIRY_EPISODE_KEY])
            if episode not in queries or queries[episode].id < feature.id:
                queries[episode] = feature
        if outcomes:
            identity = outcome_key(feature)
            if identity is not None and identity in outcomes:
                outcomes[identity] = min(outcomes[identity], feature.id)

    for record in sources:
        identity = outcome_key(record)
        if identity is not None and identity in outcomes:
            result.outcomes[record.id] = outcomes[identity]
    possible = set(visible.keys())
    possible.update(result.outcomes.values())
    considered: set[int] = set()
    receipts.sort(key=attrgetter("id"))
    readable: list[int] = []
    for feature in receipts:
        review = NeedsReview.model_validate(feature.metadata["needs_review"])
        # A state sample belongs to the companion. Its reasoning can include
        # observations from more realities than the current request permits.
        considered.update(possible.intersection(review.considered))
        if feature.scope not in window.request.scopes or not set(review.scopes).issubset(window.request.scopes):
            continue
        readable.append(feature.id)
        result.recent.append(review)
    result.considered = sorted(considered)
    result.recent = result.recent[-RECENT_REVIEWS:]
    contextual = set(readable[-RECENT_REVIEWS:])
    contextual.update(goal.knoxel_id for goal in request.active_goal_records
                      if view.get(goal.knoxel_id).scope in window.request.scopes)
    pending = sorted((item for item in request.open_expectations
                      if view.get(item.record_id).scope in window.request.scopes), key=attrgetter("record_id"))
    contextual.update(item.record_id for item in pending[-RECENT_QUESTIONS:])
    for entry in queries.values():
        receipt = InquiryMetadata.model_validate(entry.metadata).inquiry_receipt
        state = receipt.state
        if state.status in ("active", "paused") and state.grant.observer_entity_id == request.self_entity_id:
            origin = inquiry_origin(view, state)
            if view.get(origin.record_id).scope not in window.request.scopes:
                continue
            contextual.update((entry.id, origin.record_id))
            result.questions.append(f"{state.status} question #{entry.id} v{view.revisions[entry.id]} {origin.question}")
    for key in sorted(contextual.difference(visible.keys())):
        record = view.get(key)
        if record.scope not in window.request.scopes or record.timestamp_world_begin > request.cycle_time:
            raise ValueError(f"Background source {key} crosses its granted scope or time.")
        result.context.append(GrantedRecord(key=CommittedRecordKey(ghost_id=ghost_id, record_id=key),
            revision=view.revisions[key], fingerprint=source_fingerprint(record), scope=record.scope))
    return result
