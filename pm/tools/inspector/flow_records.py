"""Record-side evidence for cycle flow. Read projections omit vectors, imagery and raw requests.

The checkpoint contains revisions as new IDs and some updates in place. A
supersedes link identifies a successor. A recorded status alone never proves
that the earlier version was still active after the successor was committed.
"""
from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field
from datetime import datetime

from pydantic import BaseModel, Field

from pm.records.workspace import ShardKey
from pm.tools.inspector.flow_graph import FlowGraph, FlowNode, record_key, shard_name
from pm.tools.inspector.profile_spans import wall_time


class Rating(BaseModel):
    shard: ShardKey
    score: float
    rating: float
    won: bool
    reasoning: str = ""


class Builder(BaseModel):
    builder: str = ""
    kind: str = ""


class GoalChange(BaseModel):
    change: str
    reason: str = ""


class MemoryRead(BaseModel):
    query: str = ""
    effective_method: str = ""
    selected_ids: tuple[int, ...] = ()
    context_selected_ids: tuple[int, ...] = ()
    fitted_ids: tuple[int, ...] = ()
    pruned_ids: tuple[int, ...] = ()


class ActionReference(BaseModel):
    knoxel_id: int | None = None


class Reconsideration(BaseModel):
    action_record_id: int
    refresh_input_id: int | None = None
    reason: str


class Interaction(BaseModel):
    source_ids: tuple[int, ...]
    outcome: str
    action_request: ActionReference | None = None
    replaced_reply_ids: tuple[int, ...] = ()


class Lineage(BaseModel):
    operation: str
    parent_record_ids: tuple[int, ...] = ()
    source_event_ids: tuple[int, ...] = ()


class FlowMetadata(BaseModel):
    """Only fields owned by the cognition record types projected below."""

    operation: str = ""
    original_text: str | None = None
    control_kind: str = ""
    about_ids: tuple[int, ...] = ()
    evidence_ids: tuple[int, ...] = ()
    appraisal_id: int | None = None
    attention: tuple[Rating, ...] = ()
    choice_history: tuple[GoalChange, ...] = ()
    memory_trace: MemoryRead | None = None
    interaction_source_ids: tuple[int, ...] = ()
    workflow_request_source_ids: tuple[int, ...] = ()
    interaction_receipt: Interaction | None = None
    entity_action_reconsideration: Reconsideration | None = None
    dispatch_status: str = ""
    workflow_name: str = ""
    entity_context_reason: str = ""
    action_schema_id: int | None = None
    responding_to_ids: tuple[int, ...] = ()
    publication_status: str = ""
    replaces_expectation_ids: tuple[int, ...] = ()


class RecordBody(BaseModel):
    id: int
    tick_id: int
    timestamp_creation: datetime
    content: str
    lineage: Lineage | None = None
    status: str = ""
    active: bool = False
    tombstone: bool = False
    supersedes_id: int | None = None
    metadata: FlowMetadata = Field(default_factory=FlowMetadata)
    precursor_ids: tuple[int, ...] = ()
    owner_ids: tuple[int, ...] = ()
    intention_ids: tuple[int, ...] = ()
    goal_ids: tuple[int, ...] = ()
    observation_ids: tuple[int, ...] = ()
    counted_observation_ids: tuple[int, ...] = ()
    created_from_action_id: int | None = None
    internal_knoxel_ids: tuple[int, ...] = ()
    structure_ids: tuple[int, ...] = ()
    primitive_metadata: Builder = Field(default_factory=Builder)
    codelet_name: str = ""
    causal: bool = False
    fulfillment: float | None = None
    uncertainty: float | None = None


@dataclass(slots=True)
class SavedRecord:
    """The card preserves the real stored type even if operations share a presentation group."""

    body: RecordBody
    card: FlowNode

    def describe(self) -> None:
        card, body = self.card, self.body
        meta = body.metadata
        card.status = "tombstone" if body.tombstone else body.status
        if body.lineage:
            card.details.append(f"Lineage · {body.lineage.operation}")
        if card.kind == "Structure":
            card.group = "Structures"
            builder = body.primitive_metadata
            card.subtype = " · ".join(filter(None, (builder.builder, builder.kind)))
            card.status = "won" if any(r.won for r in meta.attention) else "rated" if meta.attention else "unrated"
            for rating in meta.attention:
                outcome = "won" if rating.won else "did not win"
                card.details.append(f"{shard_name(rating.shard)} · {outcome} · score {rating.score:g} · "
                                    f"rating {rating.rating:g} · {rating.reasoning}")
        elif card.kind == "CodeletPercept":
            card.subtype = body.codelet_name
            card.group = "Codelets"
            card.status = "entered" if body.causal else ""
        elif card.kind == "Intention":
            card.group = "Intentions"
            if meta.choice_history:
                change = meta.choice_history[-1]
                card.details.append(f"{change.change} · {change.reason}")
        elif card.kind == "ExpectationKnoxel":
            card.group = "Expectations"
            if body.fulfillment is not None:
                card.details.append(f"Fulfillment {body.fulfillment:g} · uncertainty {body.uncertainty}")
        elif card.kind == "ActionSchemaKnoxel":
            card.group = "Routing"
            if meta.dispatch_status:
                card.details.append(f"Schema {body.status} · dispatch {meta.dispatch_status} · {meta.workflow_name}")
                card.status = meta.dispatch_status
            if meta.entity_context_reason:
                card.details.append(meta.entity_context_reason)
        elif card.kind == "MemoryClusterKnoxel":
            card.memory = True
            card.group = "Memory"
        elif card.subtype == "Dialogue":
            card.group = "Dialogue"
            card.status = meta.publication_status
        elif card.subtype == "SubjectiveExperience":
            card.group = "Experience"
        elif card.subtype in ("InnerMonologue", "Thought"):
            card.group = "Thought"
        elif card.feature_subtype == "appraisal":
            card.group = "Appraisal"
        elif meta.control_kind == "input_triage":
            card.group = "Triage"
        elif meta.operation == "action_selection" or meta.interaction_receipt:
            card.group = "Action selection"
        elif meta.entity_action_reconsideration:
            card.group = "Routing"
            card.status = "reconsider"
            card.details.append(meta.entity_action_reconsideration.reason)
        if meta.operation or meta.control_kind:
            card.details.append(meta.operation or meta.control_kind)

    def link(self, graph: FlowGraph) -> None:
        """Use explicit record identities. A lineage parent need not be a model prompt input."""
        card, body = self.card, self.body
        meta = body.metadata
        graph.add(card)
        if body.supersedes_id:
            graph.link(graph.record(body.supersedes_id, featured=card.kind == "Intention"), card.id,
                       f"superseded · {card.status}" if card.status else "superseded", "supersedes_id", "reference")
        if body.lineage:
            for parent in body.lineage.parent_record_ids:
                if parent > 0:
                    graph.link(graph.record(parent), card.id, "parent", "lineage.parent_record_ids", "reference")
            for source in body.lineage.source_event_ids:
                if source > 0 and source not in body.lineage.parent_record_ids:
                    graph.link(graph.record(source, featured=card.group == "Triage"), card.id, "source event",
                               "lineage.source_event_ids", "input")
        if meta.appraisal_id:
            graph.link(graph.record(meta.appraisal_id), card.id, "appraisal", "metadata.appraisal_id", "reference")
        if body.created_from_action_id:
            graph.link(graph.record(body.created_from_action_id), card.id, "predicts", "created_from_action_id", "reference")
        if meta.action_schema_id:
            graph.link(graph.record(meta.action_schema_id, featured=True), card.id, "speech action",
                       "metadata.action_schema_id", "reference")
        if meta.entity_action_reconsideration:
            review = meta.entity_action_reconsideration
            graph.link(graph.record(review.action_record_id), card.id, "reconsider",
                       "metadata.entity_action_reconsideration.action_record_id", "reference")
            if review.refresh_input_id:
                graph.link(graph.record(review.refresh_input_id, featured=True), card.id, "new input",
                           "metadata.entity_action_reconsideration.refresh_input_id", "input")
        if meta.interaction_receipt:
            receipt = meta.interaction_receipt
            card.status = receipt.outcome
            for source in receipt.source_ids:
                graph.link(graph.record(source, featured=True), card.id, "interaction input",
                           "metadata.interaction_receipt.source_ids", "input")
            if receipt.action_request and receipt.action_request.knoxel_id:
                graph.link(card.id, graph.record(receipt.action_request.knoxel_id), "requested",
                           "metadata.interaction_receipt.action_request.knoxel_id", "output")
            for old in receipt.replaced_reply_ids:
                graph.link(graph.record(old), card.id, "replaced reply", "metadata.interaction_receipt.replaced_reply_ids", "reference")
        for field_name, label, ids in (
            ("internal_knoxel_ids", "member", body.internal_knoxel_ids),
            ("structure_ids", "nested", body.structure_ids),
            ("precursor_ids", "precursor", body.precursor_ids),
            ("owner_ids", "owner", body.owner_ids),
            ("intention_ids", "intention", body.intention_ids),
            ("goal_ids", "goal", body.goal_ids),
            ("observation_ids", "observation", body.observation_ids),
            ("counted_observation_ids", "counted", body.counted_observation_ids),
            ("metadata.evidence_ids", "evidence", meta.evidence_ids),
            ("metadata.about_ids", "about", meta.about_ids),
            ("metadata.responding_to_ids", "answers", meta.responding_to_ids),
            ("metadata.replaces_expectation_ids", "replaced", meta.replaces_expectation_ids),
        ):
            for source in ids:
                if source > 0:
                    graph.link(graph.record(source), card.id, label, field_name,
                               "member" if label in ("member", "nested") else "reference")


@dataclass(frozen=True, slots=True)
class LifecycleReceipt:
    key: str
    commit: str
    tick: int
    dispatch: str | None
    execution: str | None
    publication: str | None
    exchange: str | None

    def apply(self, node: FlowNode) -> None:
        status = self.publication or self.execution or self.dispatch or self.exchange
        if status:
            previous = f"{node.status} → " if node.status else ""
            node.details.append(f"Lifecycle · #{self.tick} · {previous}{status} · {self.commit}")
            node.status = status


@dataclass(slots=True)
class FlowRecords:
    """Read the selected ticks and prior goal revisions in one pass over the checkpoint."""

    saved: dict[int, SavedRecord] = field(default_factory=dict[int, SavedRecord])  # pm-lint: allow PM004 -- recorded knoxel ID
    goals: list[SavedRecord] = field(default_factory=list[SavedRecord])
    predictions: list[SavedRecord] = field(default_factory=list[SavedRecord])
    receipts: list[LifecycleReceipt] = field(default_factory=list[LifecycleReceipt])

    def read(self, db: sqlite3.Connection, graph: FlowGraph) -> None:
        placeholders = ",".join("?" for _ in graph.cycles)
        rows = db.execute(f"""WITH selected AS MATERIALIZED (
                SELECT id,payload ->> '$.__type__' AS kind,payload ->> '$.data.tick_id' AS tick
                FROM knoxels WHERE payload ->> '$.data.tick_id' IN ({placeholders})
                OR (subtype='NoSubtype' AND payload ->> '$.__type__' IN ('Intention','ExpectationKnoxel')
                    AND payload ->> '$.data.tick_id'<=?))
              SELECT s.kind,k.subtype,k.feature_subtype,s.tick,
                     CASE WHEN s.kind IN ('Feature','Intention','ExpectationKnoxel','ActionSchemaKnoxel',
                         'Structure','CodeletPercept','MemoryClusterKnoxel','Stimulus')
                     THEN k.payload -> '$.data' END
              FROM selected s JOIN knoxels k ON k.id=s.id ORDER BY s.id""",
              (*graph.cycles, max(graph.cycles, default=0)))
        other_counts: dict[int, int] = {}  # pm-lint: allow PM004 -- ancillary records by tick
        for kind, subtype, feature, tick, raw in rows:
            if raw is None:
                other_counts[tick] = other_counts.get(tick, 0) + 1
                continue
            body = RecordBody.model_validate_json(raw)
            selected = body.tick_id in graph.cycles
            card = FlowNode(id=record_key(body.id), role="record", tick=body.tick_id, kind=kind, record_id=body.id,
                            label=f"{kind} #{body.id}", subtype="" if subtype == "NoSubtype" else subtype or "",
                            feature_subtype=feature or "", content=body.content, group="Execution",
                            timestamp=wall_time(body.timestamp_creation))
            row = SavedRecord(body, card)
            row.describe()
            self.saved[body.id] = row
            if kind == "Intention":
                self.goals.append(row)
            elif kind == "ExpectationKnoxel":
                self.predictions.append(row)
            if selected:
                card.featured = card.group in ("Intentions", "Appraisal", "Action selection", "Routing", "Dialogue", "Triage")
                if card.group == "Structures" and card.status == "won":
                    card.featured = True
                row.link(graph)
        for tick, count in other_counts.items():
            graph.workspace(tick, "other", "Memory", "Other stored records",
                            f"{count} other records at this tick. Only those referenced by the flow are expanded.",
                            featured=False)
        for successor in self.goals + self.predictions:
            previous_id = successor.body.supersedes_id
            if previous_id and previous_id in self.saved:
                previous = self.saved[previous_id]
                previous.card.status = "superseded"
                previous.card.details.append(
                    f"Stored status {previous.body.status} · superseded by #{successor.body.id} "
                    f"in cycle {successor.body.tick_id} ({successor.body.status})")

    def heads(self, graph: FlowGraph, tick: int) -> None:
        """Reconstruct open revision heads by tick, keeping the basis visible on the graph."""
        for group, rows in (("Intentions", self.goals), ("Expectations", self.predictions)):
            existing = [row for row in rows if row.body.tick_id <= tick]
            replaced = {row.body.supersedes_id for row in existing}
            active: list[SavedRecord] = []
            for row in existing:
                body = row.body
                if body.id in replaced or body.tombstone:
                    continue
                if group == "Intentions" and body.active and body.status == "active" or group == "Expectations" and body.status == "pending":
                    active.append(row)
            if not existing:
                continue
            status = "active" if group == "Intentions" else "pending"
            key = graph.workspace(tick, group, group, f"{len(active)} {status} {group.lower()}",
                                  "\n".join(f"#{r.body.id} · {r.body.content}" for r in active) or "No open heads",
                                  featured=group == "Intentions",
                                  details=[("Reconstructed at tick end from stored status and supersedes_id. "
                                           "In-place historical edits cannot be recovered.")])
            for row in active:
                graph.link(graph.record(row.body.id, featured=group == "Intentions"), key, status,
                           "Stored status at or before this tick, excluding superseded revisions", "member", inferred=True)

    def lifecycle(self, db: sqlite3.Connection, graph: FlowGraph) -> None:
        """Replay recorded delivery and execution receipts over immutable proposal statuses."""
        if not graph.cycles:
            return
        rows = db.execute("""SELECT c.id, c.causal ->> '$.tick_id', CAST(l.key AS INTEGER),
                              l.value ->> '$.dispatch_status', l.value ->> '$.execution_status',
                              l.value ->> '$.publication_status', l.value ->> '$.exchange_status',
                              l.value ->> '$.public_reply_id'
                              FROM commits c CROSS JOIN json_each(c.causal,'$.lifecycle') l
                              WHERE c.causal ->> '$.tick_id' <= ? ORDER BY c.causal ->> '$.sequence'""",
                          (max(graph.cycles),))
        for commit, tick, record_id, dispatch, execution, publication, exchange, reply in rows:
            key = record_key(record_id)
            if key not in graph.nodes and record_id not in graph.records:
                continue
            if reply:
                graph.link(key, graph.record(reply, featured=tick in graph.cycles), "public reply",
                           f"commits.causal.lifecycle.public_reply_id · {commit}", "reference")
            self.receipts.append(LifecycleReceipt(key, commit, tick, dispatch, execution, publication, exchange))

    def linked(self, db: sqlite3.Connection, graph: FlowGraph) -> None:
        """Fetch external references by primary key, preserving original creation time."""
        ids: list[int] = []
        for record_id in sorted(graph.records):
            if record_id in self.saved:
                graph.add(self.saved[record_id].card)
            else:
                ids.append(record_id)
        for offset in range(0, len(ids), 800):
            batch = ids[offset:offset+800]
            placeholders = ",".join("?" for _ in batch)
            rows = db.execute(f"""SELECT id,payload ->> '$.__type__',subtype,feature_subtype,
                    payload ->> '$.data.tick_id',payload ->> '$.data.timestamp_creation',
                    payload ->> '$.data.content',payload ->> '$.data.metadata.control_kind'
                    FROM knoxels WHERE id IN ({placeholders})""", batch)
            for record_id, kind, subtype, feature, tick, timestamp, content, control in rows:
                group = "Memory"
                if record_id in graph.featured_records:
                    group = "Triage" if control == "input_triage" else "Intake"
                graph.add(FlowNode(id=record_key(record_id), role="record", tick=tick, kind=kind, record_id=record_id,
                                   label=f"{kind} #{record_id}", subtype="" if subtype == "NoSubtype" else subtype or "",
                                   feature_subtype=feature or "", content=content, group=group, memory=group == "Memory",
                                   timestamp=wall_time(timestamp)))
        for receipt in self.receipts:
            node = graph.nodes.get(receipt.key)
            if node:
                receipt.apply(node)
