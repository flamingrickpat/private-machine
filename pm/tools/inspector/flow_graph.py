"""Directed cycle evidence shared by the state, record and timing projections.

A knoxel has one identity across cycles. A workspace node belongs to one
snapshot. A measured operation uses exactly the profiler span ID. An edge
always says where its claim came from, including associations by text alone.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

from pm.records.workspace import ShardKey

Relation = Literal["input", "output", "member", "execution", "reference"]


class FlowNode(BaseModel):
    """One graph card. Tick zero on an operation indicates unassigned activity."""

    id: str
    role: Literal["record", "operation", "workspace"]
    tick: int
    kind: str
    subtype: str = ""
    feature_subtype: str = ""
    label: str
    content: str
    group: str
    timestamp: datetime | None = None
    record_id: int | None = None
    span_id: str = ""
    agent: str = ""
    build: str = ""
    call: str = ""
    thread: str = ""
    memory: bool = False
    featured: bool = False
    status: str = ""
    details: list[str] = Field(default_factory=list[str])


class FlowEdge(BaseModel):
    """Read left to right. Containment in a workflow does not imply a data dependency."""

    source: str
    target: str
    label: str
    basis: str
    inferred: bool = False
    relation: Relation


class CycleFlow(BaseModel):
    """All selected ticks and their linked evidence, before presentation filtering."""

    cycles: tuple[int, ...]
    nodes: list[FlowNode]
    edges: list[FlowEdge]
    notes: list[str]


def record_key(record_id: int) -> str:
    return f"k:{record_id}"


def shard_name(shard: ShardKey) -> str:
    return f"{shard.kind} {shard.ref}".strip()


@dataclass(slots=True)
class FlowGraph:
    """One request's projection. Collect IDs first so record bodies can be read in batches."""

    cycles: tuple[int, ...]
    nodes: dict[str, FlowNode] = field(default_factory=dict[str, FlowNode])  # pm-lint: allow PM004 -- node identity
    edges: list[FlowEdge] = field(default_factory=list[FlowEdge])
    notes: list[str] = field(default_factory=list[str])
    records: set[int] = field(default_factory=set[int])
    featured_records: set[int] = field(default_factory=set[int])
    seen: set[tuple[str, str, str]] = field(default_factory=set[tuple[str, str, str]])

    def add(self, node: FlowNode) -> str:
        self.nodes[node.id] = node
        return node.id

    def link(self, source: str, target: str, label: str, basis: str, relation: Relation, *, inferred: bool = False) -> None:
        key = (source, target, label)
        if key in self.seen or source == target:
            return
        self.seen.add(key)
        self.edges.append(FlowEdge(source=source, target=target, label=label, basis=basis, relation=relation, inferred=inferred))

    def record(self, record_id: int, *, featured: bool = False) -> str:
        if record_id <= 0:
            raise ValueError(f"{record_id} is not a committed knoxel ID.")
        self.records.add(record_id)
        if featured:
            self.featured_records.add(record_id)
        return record_key(record_id)

    def workspace(self, tick: int, name: str, group: str, label: str, content: str, *,
                  featured: bool = True, details: list[str] | None = None) -> str:
        return self.add(FlowNode(id=f"w:{tick}:{name}", role="workspace", kind=group, tick=tick,
                                 group=group, label=label, content=content, details=details or [], featured=featured))

    def finish(self) -> CycleFlow:
        """Keep missing checkpoint references visible without inventing their original type."""
        missing = 0
        for record_id in sorted(self.records):
            key = record_key(record_id)
            if key not in self.nodes:
                missing += 1
                self.add(FlowNode(id=key, role="record", tick=0, kind="Missing", label=f"Missing #{record_id}",
                                  group="Memory", content="The reference survived without a knoxel in this checkpoint.",
                                  record_id=record_id, status="absent", memory=True))
            if record_id in self.featured_records:
                self.nodes[key].featured = True
                self.nodes[key].memory = False
        for edge in self.edges:
            if edge.source not in self.nodes or edge.target not in self.nodes:
                raise ValueError(f"Missing endpoint in cycle flow edge {edge.source} → {edge.target} ({edge.label})")
        if missing:
            self.notes.append(f"{missing} linked knoxels are absent from this checkpoint.")
        return CycleFlow(cycles=self.cycles, nodes=list(self.nodes.values()), edges=self.edges, notes=self.notes)
