"""Explore directed references near a selected knoxel without sending the entire memory graph."""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
from itertools import chain
from operator import attrgetter
from pydantic import BaseModel

from pm.tools.inspector.model import Count, MemoryIndex, RecordLabel, RecordReference


@dataclass(frozen=True, slots=True)
class NeighborhoodQuery:
    record_id: int
    per_direction: int
    excluded_fields: frozenset[str]
    excluded_kinds: frozenset[str]


class Neighborhood(BaseModel):
    focus: RecordLabel | None = None
    content: str = ""
    nodes: list[RecordLabel]
    edges: list[RecordReference]
    fields: list[Count]
    kinds: list[Count]
    incoming: int = 0
    outgoing: int = 0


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
    if query.record_id < 0 or not 1 <= query.per_direction <= 200:
        raise ValueError("Select a positive record ID and between 1 and 200 neighbors per direction.")
    focus_id = query.record_id
    if not focus_id:
        if not index.records:
            return Neighborhood(nodes=[], edges=[], fields=[], kinds=[])
        # A named companion is a recognizable starting point in a large memory.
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
        nodes=[index.label(number) for number in sorted(ids)], edges=visible, incoming=len(incoming), outgoing=len(outgoing),
        fields=[Count(name=field, count=number) for field, number in fields.most_common()],
        kinds=[Count(name=kind, count=number) for kind, number in kinds.most_common()])
