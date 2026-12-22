"""Explore directed references near a selected knoxel without sending the entire memory graph."""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
from itertools import chain
from operator import attrgetter

from pydantic import BaseModel, Field

from pm.records.cognitive_records import ExpectationRecord, Intention
from pm.records.memory_records import Feature
from pm.tools.inspector.model import Count, MemoryIndex, RecordLabel, RecordReference


@dataclass(frozen=True, slots=True)
class NeighborhoodQuery:
    record_id: int
    per_direction: int
    excluded_fields: frozenset[str]
    excluded_kinds: frozenset[str]
    records: tuple[int, ...] = ()
    text: str = ""
    lineage: bool = False


class RelationContent(BaseModel):
    """Unabridged text for the selected set, independent of list previews."""

    text: str
    feature_subtype: str
    status: str


class Neighborhood(BaseModel):
    focus: RecordLabel | None = None
    content: str = ""
    nodes: list[RecordLabel]
    edges: list[RecordReference]
    fields: list[Count]
    kinds: list[Count]
    incoming: int = 0
    outgoing: int = 0
    contents: dict[int, RelationContent] = Field(default_factory=dict[int, RelationContent])  # pm-lint: allow PM004 -- by knoxel ID


def graph_contents(index: MemoryIndex, ids: set[int]) -> dict[int, RelationContent]:  # pm-lint: allow PM004 -- by knoxel ID
    result: dict[int, RelationContent] = {}  # pm-lint: allow PM004 -- by knoxel ID
    for key in ids:
        record = index.records.get(key)
        if record is None:
            continue
        subtype = ""
        if isinstance(record, Feature) and record.feature_subtype is not None:
            subtype = record.feature_subtype.value
        status = record.status if isinstance(record, (Intention, ExpectationRecord)) else ""
        result[key] = RelationContent(text=record.content or "", feature_subtype=subtype, status=status)
    return result  # pm-lint: allow PM005 -- typed content by knoxel ID


def selection(index: MemoryIndex, query: NeighborhoodQuery, focus_id: int) -> Neighborhood:
    """Induce a graph on search hits, optionally following complete revision and ownership chains."""
    ids = {focus_id, *query.records}
    if query.lineage:
        pending = list(ids)
        while pending:
            for edge in index.references(pending.pop()):
                if edge.field not in {"supersedes_id", "owner_ids", "precursor_ids"}:
                    continue
                for key in (edge.source_id, edge.target_id):
                    if key not in ids:
                        ids.add(key)
                        pending.append(key)
    edges = [edge for key in sorted(ids) for edge in index.references(key)
             if edge.source_id == key and edge.target_id in ids and (not query.lineage or
             edge.field in {"supersedes_id", "owner_ids", "precursor_ids"})]
    kinds = Counter(index.label(key).kind for key in ids)
    fields = Counter(edge.field for edge in edges)
    contents = graph_contents(index, ids)
    return Neighborhood(focus=index.label(focus_id), nodes=index.labels(sorted(ids)), edges=edges,
                        content=contents[focus_id].text if focus_id in contents else "", contents=contents,
                        incoming=sum(edge.target_id == focus_id for edge in edges),
                        outgoing=sum(edge.source_id == focus_id for edge in edges),
                        fields=[Count(name=name, count=n) for name, n in fields.most_common()],
                        kinds=[Count(name=name, count=n) for name, n in kinds.most_common()])


def diverse_page(index: MemoryIndex, edges: list[RecordReference], *, incoming: bool, limit: int) -> list[RecordReference]:
    """Offer one recent example of each reference field and record type before repeating a group."""
    groups: dict[tuple[str, str], deque[RecordReference]] = {}  # pm-lint: allow PM004 -- reference buckets indexed by field and neighboring record kind
    for edge in edges:
        adjacent = edge.source_id if incoming else edge.target_id
        group = (edge.field, index.label(adjacent).kind)
        groups.setdefault(group, deque()).append(edge)
    remaining = deque(groups.values())
    page: list[RecordReference] = []
    while remaining and len(page) < limit:
        bucket = remaining.popleft()
        page.append(bucket.popleft())
        if bucket:
            remaining.append(bucket)
    return page


def neighborhood(index: MemoryIndex, query: NeighborhoodQuery) -> Neighborhood:
    """Filter the whole neighborhood before paging so rare reference types remain discoverable."""
    if query.record_id < 0 or not 1 <= query.per_direction <= 10000:
        raise ValueError("Select a positive record ID and between 1 and 10000 references per direction.")
    focus_id = query.record_id or (query.records[0] if query.records else 0)
    if not focus_id:
        if not index.records:
            return Neighborhood(nodes=[], edges=[], fields=[], kinds=[])
        # A decision has a tractable mix of inputs and outputs. A companion
        # entity often has thousands of inbound references and no outputs.
        for tick in sorted(index.turns, reverse=True):
            decision = index.turns[tick].decision_id
            if decision and decision in index.records:
                focus_id = decision
                break
    if not focus_id:
        companion_id = index.store.get_entity_id(index.companion_name)
        if companion_id and next(index.references(companion_id), None):
            focus_id = companion_id
        else:
            for candidate in sorted(index.records, reverse=True):
                if next(index.references(candidate), None) is not None:
                    focus_id = candidate
                    break
            else:
                focus_id = max(index.records)
    if query.records or query.lineage:
        return selection(index, query, focus_id)
    needle = query.text.strip().casefold()
    kinds: Counter[str] = Counter()
    fields: Counter[str] = Counter()
    incoming: list[RecordReference] = []
    outgoing: list[RecordReference] = []
    for edge in index.references(focus_id):
        outbound = edge.source_id == focus_id
        neighbor = edge.target_id if outbound else edge.source_id
        kind = index.label(neighbor).kind
        fields[edge.field] += 1
        kinds[kind] += 1
        if kind in query.excluded_kinds or edge.field in query.excluded_fields:
            continue
        if needle:
            record = index.records.get(neighbor)
            content = record.content if record else ""
            if needle not in f"{neighbor} {kind} {index.label(neighbor).subtype} {content}".casefold():
                continue
        if outbound:
            outgoing.append(edge)
        else:
            incoming.append(edge)
    # Show the most recently created related records first on each side.
    incoming.sort(key=attrgetter("source_id"), reverse=True)
    outgoing.sort(key=attrgetter("target_id"), reverse=True)
    visible = list(chain(diverse_page(index, incoming, incoming=True, limit=query.per_direction),
                         diverse_page(index, outgoing, incoming=False, limit=query.per_direction)))
    ids = {focus_id}
    for edge in visible:
        ids.add(edge.source_id)
        ids.add(edge.target_id)
    # A recorded reference can survive the payload it points at, including across checkpoints.
    focus_record = index.records.get(focus_id)
    return Neighborhood(focus=index.label(focus_id), content=focus_record.content if focus_record is not None else "",
        nodes=index.labels(sorted(ids)), edges=visible, contents=graph_contents(index, ids),
        incoming=len(incoming), outgoing=len(outgoing),
        fields=[Count(name=field, count=number) for field, number in fields.most_common()],
        kinds=[Count(name=kind, count=number) for kind, number in kinds.most_common()])
