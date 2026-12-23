"""PM half of the experiment in __main__. Read a single SQLite snapshot.

The normal restart path can change operational state. For inspection we use
the same causal ledger membership in a read-only transaction and deserialize
only graph records and selected memory types. An observed claim is evidence in this model, not a live
Minecraft observation. No text extraction or model call occurs.
"""
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import sqlite3

from dev.tools.polycog.contracts import Evidence, Interpretation, Scenario
from pm.memory.causal import CausalHistory, Transaction
from pm.memory.database import open_ghost_database
from pm.memory.store import MemoryStore
from pm.memory.yaml_codec import RecordPayload
from pm.records.base import RecordScope
from pm.records.cycle_state import PersonaConfig
from pm.records.enums import FeatureType
from pm.records.graph_records import GraphEdge, GraphNode
from pm.records.memory_records import Entity, Feature
from pm.records.taxonomy import EpistemicStatus
from pm.records.world_records import WorldObjectRecord, WorldPlaceRecord


def write_demo(database: Path, scenario: Scenario) -> None:
    """Create a fresh synthetic checkpoint through PM's real write batch."""
    if database.exists():
        raise FileExistsError(database)
    store = MemoryStore(PersonaConfig(user_name="Jesse", companion_name="Spamuel"), checkpoint=database)
    anchor = store.embedding_index.anchor
    if anchor is None:
        raise RuntimeError("A fresh synthetic store requires an in-memory vector index")
    with closing(anchor):
        batch = store.begin_batch("synthetic-polycog", embed=False)
        nodes: dict[str, GraphNode] = {}  # pm-lint: allow PM004 -- unique synthetic entity names
        for key in scenario.demo_initial:
            fact = scenario.facts[key]
            text = f"{fact.source} {fact.relation} {fact.target}"
            observation = batch.create(Feature(content=text, feature_type=FeatureType.WorldEvent))
            for name in (fact.source, fact.target):
                if name not in nodes:
                    nodes[name] = batch.create(GraphNode(name=name, content=name, labels=[],
                                                         source_memory_id=observation.id, concept_id=0))
            batch.create(GraphEdge(content=text, source_id=nodes[fact.source].id, target_id=nodes[fact.target].id,
                                   label=fact.relation, fact_text=text, source_memory_id=observation.id))
        batch.preserve_on_recovery()
        store.commit(batch)
        store.save()


def accepted_heads(db: sqlite3.Connection) -> set[int]:
    """Mirror PM's accepted checkpoint view without opening a writable MemoryStore."""
    row = db.execute("SELECT state -> '$.causal_history' FROM character WHERE id=1").fetchone()
    if row is None or row[0] in (None, "null"):
        raise ValueError("This experiment requires a PM checkpoint with causal history")
    history = CausalHistory.model_validate_json(row[0])
    for key, causal in db.execute("SELECT id, causal FROM commits WHERE causal IS NOT NULL ORDER BY rowid"):
        history.transactions[key] = Transaction.model_validate_json(causal)
    return history.record_membership(history.accepted()).head_ids


@dataclass(frozen=True, slots=True)
class Observation:
    """An eligible edge together with its scoped endpoint identities."""

    source: GraphNode
    target: GraphNode
    edge: GraphEdge
    revision: int

    def evidence(self) -> Evidence:
        """Only identifiers are needed by PolyCog after the local match."""
        return Evidence(edge_id=self.edge.id, revision=self.revision, source_id=self.source.id,
                        target_id=self.target.id, memory_id=self.edge.source_memory_id)


@dataclass(frozen=True, slots=True)
class Memory:
    """Local reference for manual grounding. Descriptions stay in the PM process."""

    reference: Interpretation
    description: str


@dataclass(frozen=True, slots=True)
class Projection:
    """Graph edges and optional source memories from the same accepted snapshot."""

    claims: list[Observation]
    memories: dict[int, Memory]  # pm-lint: allow PM004 -- visible memories by knoxel ID


def observations(database: Path, scope: RecordScope, world_time: datetime, *, include_memories: bool) -> Projection:
    """Select observed in-scope, current graph claims, excluding replaced endpoints."""
    nodes: dict[int, GraphNode] = {}  # pm-lint: allow PM004 -- graph nodes by knoxel ID
    edges: list[GraphEdge] = []
    revisions: dict[int, int] = {}  # pm-lint: allow PM004 -- edge revisions by knoxel ID
    memories: dict[int, Memory] = {}  # pm-lint: allow PM004 -- eligible inputs by knoxel ID
    with closing(open_ghost_database(database.resolve(strict=True).as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("BEGIN")
        heads = accepted_heads(db)
        rows = db.execute("""
            SELECT id, payload, revision FROM knoxels
            WHERE payload ->> '$.__type__' IN ('GraphNode','GraphEdge')
               OR (? AND (payload ->> '$.__type__' IN ('WorldPlaceKnoxel','WorldObjectKnoxel','Entity')
                          OR (payload ->> '$.__type__' = 'Feature'
                              AND payload ->> '$.data.feature_type' = 'WorldEvent')))
            ORDER BY id""", (include_memories,))
        for key, payload, revision in rows:
            if key not in heads:
                continue
            record = RecordPayload.model_validate_json(payload).root
            if record.id != key:
                raise ValueError(f"Graph record #{record.id} stored as #{key}")
            if record.tombstone or record.scope != scope:
                continue
            reference = Interpretation(record_id=key, revision=revision)
            if isinstance(record, GraphNode):
                nodes[key] = record
            elif isinstance(record, Entity):
                memories[key] = Memory(reference, f"{record.entity_class.value} {record.content}")
            elif isinstance(record, WorldPlaceRecord):
                memories[key] = Memory(reference, f"{record.body_id} place {record.place_key} "
                                       f"({record.dimension}, confidence {record.confidence})")
            elif isinstance(record, WorldObjectRecord):
                memories[key] = Memory(reference, f"{record.body_id} {record.object_kind} {record.object_key} "
                                       f"({record.dimension}, confidence {record.confidence})")
            elif isinstance(record, Feature):
                memories[key] = Memory(reference, f"World event {record.timestamp_world_begin} {record.content}")
            elif isinstance(record, GraphEdge):
                if record.epistemic_status != EpistemicStatus.Observed:
                    continue
                if record.valid_at is not None and record.valid_at > world_time:
                    continue
                if record.invalid_at is not None and record.invalid_at <= world_time:
                    continue
                edges.append(record)
                revisions[key] = revision
    results: list[Observation] = []
    for edge in edges:
        if edge.source_id in nodes and edge.target_id in nodes:
            results.append(Observation(nodes[edge.source_id], nodes[edge.target_id], edge, revisions[edge.id]))
    return Projection(results, memories)  # pm-lint: allow PM005 -- typed memory index by ID


def match_facts(scenario: Scenario, claims: list[Observation]) -> dict[str, list[Evidence]]:  # pm-lint: allow PM004 -- fact ID map
    """Bind the scenario's fact IDs to matching PM edges, preserving duplicate evidence."""
    matched: dict[str, list[Evidence]] = {}  # pm-lint: allow PM004 -- evidence grouped by scenario fact ID
    for claim in claims:
        for key, fact in scenario.facts.items():
            if fact.relation != claim.edge.label:
                continue
            if fact.source not in (claim.source.name, f"#{claim.source.id}"):
                continue
            if fact.target not in (claim.target.name, f"#{claim.target.id}"):
                continue
            matched.setdefault(key, []).append(claim.evidence())
    return matched  # pm-lint: allow PM005 -- fact ID to typed evidence map
