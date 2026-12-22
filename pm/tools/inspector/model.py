"""Read-only index over one loaded memory checkpoint.

The inspector answers questions about what a companion actually stored. This
module reads the loaded ``MemoryStore`` and builds the small derived views
that the browser asks for: record counts per kind, record search, the records
that point at a record, and the shards that held a record in each cycle.

Nothing here writes. The store comes from ``MemoryStore.from_checkpoint`` and
is never saved. No model, no embedder, and no bus runs. Embeddings stay
unread: a plain checkpoint load has none, and these views do not need them.

Record views come from ``pm.context_render.story.record_view``, so a rendered
line in the inspector is the line that the cycle of that checkpoint showed.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Iterator, Mapping
from datetime import datetime
from operator import attrgetter, itemgetter
from pathlib import Path
from typing import TypedDict

from pydantic import BaseModel, Field, JsonValue

from pm.constants import INSPECTOR_PAGE_SIZE
from pm.context_render.story import RecordView, record_view
from pm.memory.store import MemoryStore
from pm.records.base import RecordBase, persisted_type_name
from pm.records.cycle_records import StimulusGroup
from pm.records.cycle_state import CycleState
from pm.records.global_workspace import GwtTurnRecord
from pm.records.memory_records import MemoryClusterRecord
from pm.records.workspace import ShardKey, WorkspaceShard

#: Fields that hold a number that is not a record id. ``id`` is the record's
#: own id. The tick fields identify time and auxiliary turns.
NOT_RECORD_IDS = {"id", "tick_id", "basis_tick_id", "sub_tick_id"}

#: Fields that hold record ids as one comma-separated string.
CSV_ID_FIELDS = {"included_event_ids", "included_cluster_ids"}


class RecordLabel(BaseModel):
    """One record, small enough to list. ``preview`` is the start of its content."""

    record_id: int
    kind: str = ""
    record_class: str = ""
    subtype: str = ""
    preview: str = ""
    content_chars: int = 0
    tick_id: int = 0
    timestamp: datetime | None = None
    in_checkpoint: bool = True
    historical: bool = False

    @classmethod
    def from_content(cls, record_id: int, record_class: type[RecordBase], subtype: str, content: str,
                     tick_id: int, timestamp: datetime | None) -> RecordLabel:
        """One label for a record, whether read from a live object or its stored columns."""
        return cls(record_id=record_id, kind=persisted_type_name(record_class), record_class=record_class.__name__,
                   subtype=subtype, preview=_preview(content), content_chars=len(content), tick_id=tick_id,
                   timestamp=timestamp)


class Count(BaseModel):
    """A name and how often it occurs."""

    name: str
    count: int


class Relation(BaseModel):
    """One reference from one record to another. ``field`` names the field it came from."""

    field: str
    record_id: int
    target: RecordLabel


class RecordReference(BaseModel):
    """Stored field on source_id that names target_id."""

    source_id: int
    target_id: int
    field: str


class ShardHit(BaseModel):
    """One cycle where a record sat in a workspace shard."""

    tick_id: int
    shard: ShardKey
    where: str = "item"


class TickRow(BaseModel):
    """One accepted cycle, with the size of the content it carried."""

    tick_id: int
    timestamp: datetime | None = None
    slot_id: str = ""
    summary: str = ""
    csm_items: int = 0
    shard_items: int = 0
    tail_items: int = 0
    shards: int = 0
    stimulus_ids: list[int] = Field(default_factory=list[int])
    token_estimate: int = 0
    llm_calls: int = 0


class SubtypeRow(TypedDict):
    subtype: str
    count: int


class KindRow(TypedDict):
    kind: str
    count: int
    subtypes: list[SubtypeRow]


class CountRow(TypedDict):
    name: str
    count: int


class OverviewRow(TypedDict):
    companion_name: str
    user_name: str
    checkpoint: str
    records: int
    entities: int
    cycles: int
    first_tick: int
    last_tick: int
    kinds: list[CountRow]
    subtypes: list[CountRow]
    relations: list[CountRow]
    character_card_chars: int


type FieldValue = str | int | float | bool | datetime | None


class RecordDetail(BaseModel):
    """Everything the index knows about one record."""

    label: RecordLabel
    content: str = ""
    fields: dict[str, FieldValue] = Field(default_factory=dict[str, FieldValue])  # pm-lint: allow PM004 -- display fields by stored field name
    outgoing: list[Relation] = Field(default_factory=list[Relation])
    incoming: list[Relation] = Field(default_factory=list[Relation])
    shard_hits: list[ShardHit] = Field(default_factory=list[ShardHit])


def _preview(content: str, limit: int = 160) -> str:
    """Return one line of at most ``limit`` characters of ``content``."""
    text = " ".join(str(content or "").split())
    return text if len(text) <= limit else text[:limit - 1] + "…"


def _csv_ids(value: str) -> list[int]:
    """Return the record ids of one comma-separated id string."""
    return [int(part) for part in (value or "").replace(" ", "").split(",") if part.lstrip("-").isdigit()]


def _hidden_field(name: str, value: JsonValue | datetime | BaseModel) -> bool:
    """Return True for a field that the inspector must not show.

    Embeddings are vectors of hundreds of floats. They are noise in a text
    view, and the owner asked to keep them out of the reading surface.
    """
    if name.startswith("_") or name in {"embedding", "emotion_embedding"}:
        return True
    return isinstance(value, list) and len(value) > 32 and all(isinstance(item, float) for item in value)


class ReferenceMetadata(BaseModel):
    """Only fields naming durable records, never invocation-local action IDs."""

    evidence_ids: tuple[int, ...] = ()
    about_ids: tuple[int, ...] = ()
    responding_to_ids: tuple[int, ...] = ()
    replaces_expectation_ids: tuple[int, ...] = ()
    interaction_source_ids: tuple[int, ...] = ()
    workflow_request_source_ids: tuple[int, ...] = ()
    appraisal_id: int | None = None
    action_schema_id: int | None = None


def _positive_ids(values: JsonValue | tuple[int, ...]) -> list[int]:
    if not isinstance(values, (list, tuple)):
        return []
    ids: list[int] = []
    for value in values:
        if not isinstance(value, int) or isinstance(value, bool):
            return []
        if value > 0:
            ids.append(value)
    return ids


def relation_edges(record: RecordBase) -> list[tuple[str, int]]:
    """Return the ``(field, record_id)`` pairs that one record points at.

    The record classes name their references in many different fields, and no
    shared interface declares them. This scanner reads the fields of the
    loaded model instead: an integer field that ends in ``_id``, a list of
    integers that ends in ``ids``, and the cluster id strings. The relation
    view then stays complete for record classes that nobody has listed here.
    Fields in ``NOT_RECORD_IDS`` hold numbers that name something else.
    """
    edges: list[tuple[str, int]] = []
    for name, value in record:
        if name.startswith("_") or name in NOT_RECORD_IDS or isinstance(value, bool):
            continue
        if isinstance(value, int) and name.endswith("_id"):
            if value > 0:
                edges.append((name, value))
        elif name.endswith("ids") and value:
            edges.extend((name, item) for item in _positive_ids(value))
        elif isinstance(value, str) and name in CSV_ID_FIELDS:
            edges += [(name, item) for item in _csv_ids(value)]
    if record.lineage:
        edges.extend(("parent_record_ids", key) for key in record.lineage.parent_record_ids if key > 0)
        edges.extend(("source_event_ids", key) for key in record.lineage.source_event_ids if key > 0)
        edges.extend(("lineage.intention_ids", key) for key in record.lineage.intention_ids if key > 0 and key != record.id)
    if record.metadata:
        meta = ReferenceMetadata.model_validate(record.metadata)
        edges.extend(("metadata.evidence_ids", key) for key in meta.evidence_ids if key > 0)
        edges.extend(("metadata.about_ids", key) for key in meta.about_ids if key > 0)
        edges.extend(("metadata.responding_to_ids", key) for key in meta.responding_to_ids if key > 0)
        edges.extend(("metadata.replaces_expectation_ids", key) for key in meta.replaces_expectation_ids if key > 0)
        edges.extend(("metadata.interaction_source_ids", key) for key in meta.interaction_source_ids if key > 0)
        edges.extend(("metadata.workflow_request_source_ids", key) for key in meta.workflow_request_source_ids if key > 0)
        if meta.appraisal_id:
            edges.append(("metadata.appraisal_id", meta.appraisal_id))
        if meta.action_schema_id:
            edges.append(("metadata.action_schema_id", meta.action_schema_id))
    return edges


class ClusterSummary(BaseModel):
    record_id: int
    cluster_type: str
    level: int
    temporal_key: str
    token: int
    content_chars: int
    preview: str
    content: str = Field(exclude=True)
    events: list[int]
    clusters: list[int]
    timestamp: datetime | None

    @classmethod
    def from_record(cls, record: MemoryClusterRecord) -> ClusterSummary:
        content = record.content or ""
        return cls(record_id=record.id, cluster_type=record.cluster_type.value, level=record.level,
                   temporal_key=record.temporal_key or "", token=record.token, content_chars=len(content),
                   preview=_preview(content, 220), content=content, events=_csv_ids(record.included_event_ids or ""),
                   clusters=_csv_ids(record.included_cluster_ids or ""), timestamp=record.timestamp_world_begin)

    @property
    def event_count(self) -> int:
        return len(self.events)

    @property
    def child_count(self) -> int:
        return len(self.clusters)  # pm-lint: allow PM003 -- length of stored list


class ClusterPage(BaseModel):
    total: int
    offset: int
    items: list[ClusterSummary]

    @classmethod
    def select(cls, records: Iterable[ClusterSummary], search: str, column: str, descending: bool,
               offset: int, limit: int) -> ClusterPage:
        fields = {"level", "record_id", "cluster_type", "temporal_key", "preview", "token", "events", "clusters"}
        if column not in fields or offset < 0 or limit < 1:
            raise ValueError(f"Invalid cluster query: sort={column}, offset={offset}, limit={limit}")
        sort = {"events":"event_count", "clusters":"child_count"}.get(column, column)
        needle = search.strip().casefold()
        matches: list[ClusterSummary] = []
        for cluster in records:
            text = f"{cluster.record_id} {cluster.cluster_type} {cluster.temporal_key} {cluster.content}"
            if needle in text.casefold():
                matches.append(cluster)
        matches.sort(key=attrgetter("record_id"))
        matches.sort(key=attrgetter(sort), reverse=descending)
        return cls(total=len(matches), offset=offset, items=matches[offset:offset+limit])


class MemoryIndex:
    """The derived views of one loaded checkpoint. Build it once per run.

    Record details and neighborhood inspection build the relation maps and
    workspace shard memberships on first use. Lists use the compact catalog.

    Record views and record labels build lazily and stay cached. A view holds
    a reference to the record's embedding list, so building every view up
    front would touch the whole checkpoint for records that nobody opens.
    """

    @classmethod
    def open_checkpoint(cls, checkpoint: Path, *, raw: bool = False) -> MemoryIndex:
        """Index one ghost on demand. Raw reads include provisional memory records."""
        if not checkpoint.is_file():
            raise FileNotFoundError(f"No ghost checkpoint at {checkpoint}.")
        return cls(MemoryStore.from_checkpoint(checkpoint, raw=raw))

    def __init__(self, store: MemoryStore) -> None:
        self.store = store
        self.companion_name = store.get_companion_name()
        self.user_name = store.get_user_name()
        self.entity_names = {entity.id: entity.content for entity in store.all_entities}
        self.user_entity_id = store.get_entity_id(self.user_name) or 0
        # A successor points backward to a record which is no longer a live head.
        self.history = store.snapshot(capture=False).historical_records
        # RecordMembership.items() shares one SQLite reader over a whole scan.
        records = dict(store.all_knoxels.items())
        records.update(self.history.items())
        self.records: Mapping[int, RecordBase] = records  # pm-lint: allow PM004 -- current and historical records by ID
        self.states: dict[int, CycleState] = {state.tick_id: state for state in store.states}  # pm-lint: allow PM004 -- by tick
        self.turns: dict[int, GwtTurnRecord] = dict(store.gwt_turns)  # pm-lint: allow PM004 -- by tick
        self._views: dict[int, RecordView] = {}  # pm-lint: allow PM004 -- by knoxel ID
        self._labels: dict[int, RecordLabel] = {}  # pm-lint: allow PM004 -- by knoxel ID
        self._outgoing: dict[int, list[tuple[str, int]]] = {}  # pm-lint: allow PM004 -- by knoxel ID
        self._incoming: dict[int, list[tuple[str, int]]] = {}  # pm-lint: allow PM004 -- by knoxel ID
        self._shards: dict[int, list[ShardHit]] = {}  # pm-lint: allow PM004 -- by knoxel ID
        self._scan_relations()
        self._scan_shards()

    # ---------------------------------------------------------------- records

    def _scan_relations(self) -> None:
        """Fill the outgoing and incoming reference maps of the whole checkpoint."""
        for record_id, record in self.records.items():
            self._outgoing[record_id] = relation_edges(record)
            for field, target in self._outgoing[record_id]:
                self._incoming.setdefault(target, []).append((field, record_id))

    def _scan_shards(self) -> None:
        """Fill the map from a record id to the shards that held it."""
        for tick_id, state in self.states.items():
            for shard in self.shards(state):
                for item in shard.items:
                    self._shards.setdefault(item.record_id, []).append(
                        ShardHit(tick_id=tick_id, shard=shard.key, where="item"))
                for record_id in shard.tail_ids:
                    self._shards.setdefault(record_id, []).append(
                        ShardHit(tick_id=tick_id, shard=shard.key, where="tail"))

    @staticmethod
    def shards(state: CycleState) -> list[WorkspaceShard]:
        """Return the shards of one cycle in story order: self, entities, workflows."""
        workspace = state.workspace
        return [workspace.self_shard, *workspace.entity_shards.values(), *workspace.workflow_shards.values()]

    def label(self, record_id: int) -> RecordLabel:
        """Return the list row of one record. A missing record is labeled, not hidden."""
        cached = self._labels.get(record_id)
        if cached is not None:
            return cached
        record = self.records.get(record_id)
        if record is None:
            row = RecordLabel(record_id=record_id, kind="(absent)", content_chars=0,
                              preview="(no such record in this checkpoint)", in_checkpoint=False)
        else:
            row = RecordLabel.from_content(record_id, type(record), record.subtype.value, record.content or "",
                                          record.tick_id, record.timestamp_world_begin)
            row.historical = record_id in self.history
        self._labels[record_id] = row
        return row

    def labels(self, record_ids: Iterable[int]) -> list[RecordLabel]:
        """Return the list rows of many records, in the given order."""
        return [self.label(record_id) for record_id in record_ids]

    def view(self, record_id: int) -> RecordView:
        """Return the renderable view of one record, or a labeled stub when it is absent.

        The stub keeps the renderers intact. A shard of an old checkpoint can
        name a record id that the checkpoint does not hold, and the inspector
        then shows that gap inside the rendered text instead of failing to
        render the shard at all.
        """
        cached = self._views.get(record_id)
        if cached is not None:
            return cached
        record = self.records.get(record_id)
        view = (record_view(record) if record is not None else
                RecordView(record_id=record_id, kind="(absent)", content="(no such record in this checkpoint)"))
        self._views[record_id] = view  # pm-lint: allow PM003 -- view is a RecordView instance
        return view  # pm-lint: allow PM003 -- view is a RecordView instance

    def views(self, record_ids: Iterable[int]) -> dict[int, RecordView]:  # pm-lint: allow PM004 -- by knoxel ID
        """Return the ``{record_id: view}`` map that the story renderers take."""
        return {record_id: self.view(record_id) for record_id in dict.fromkeys(record_ids)}  # pm-lint: allow PM005 -- by knoxel ID

    def detail(self, record_id: int, *, limit: int = INSPECTOR_PAGE_SIZE) -> RecordDetail:
        """Return one record with its own fields, its relations, and its shard history."""
        record = self.records.get(record_id)
        fields: dict[str, FieldValue] = {}  # pm-lint: allow PM004 -- stored names identify fields
        if record is not None:
            for name, value in record:
                if _hidden_field(name, value):
                    continue
                fields[name] = (value if isinstance(value, (int, float, str, bool, type(None), datetime))
                                else str(value))
        return RecordDetail(
            label=self.label(record_id),
            content=record.content if record is not None else "",
            fields=fields,  # pm-lint: allow PM005 -- explicitly typed display values by field name
            outgoing=self.relations_out(record_id, limit),
            incoming=self.relations_in(record_id, limit),
            shard_hits=self.shard_hits(record_id),
        )

    def relations_out(self, record_id: int, limit: int = INSPECTOR_PAGE_SIZE) -> list[Relation]:
        """Return the records that this record points at."""
        return [Relation(field=field, record_id=target, target=self.label(target))
                for field, target in self._outgoing.get(record_id, [])[:limit]]

    def relations_in(self, record_id: int, limit: int = INSPECTOR_PAGE_SIZE) -> list[Relation]:
        """Return the records that point at this record."""
        return [Relation(field=field, record_id=source, target=self.label(source))
                for field, source in self._incoming.get(record_id, [])[:limit]]

    def references(self, record_id: int) -> Iterator[RecordReference]:
        """Walk both sides of one stored neighborhood, preserving each field's direction."""
        for field, target in self._outgoing.get(record_id, ()):
            yield RecordReference(source_id=record_id, target_id=target, field=field)
        for field, source in self._incoming.get(record_id, ()):
            if source != record_id:
                yield RecordReference(source_id=source, target_id=record_id, field=field)

    def relation_census(self) -> list[Count]:
        """Return how many edges each reference field carries in this checkpoint."""
        counts: Counter[str] = Counter()
        for edges in self._outgoing.values():
            for field, _ in edges:
                counts[field] += 1
        return [Count(name=name, count=count) for name, count in counts.most_common()]

    def shard_hits(self, record_id: int) -> list[ShardHit]:
        """Return the cycles and shards that held this record, oldest cycle first."""
        return sorted(self._shards.get(record_id, []), key=attrgetter("tick_id"))

    def matching(self, *, text: str = "", kind: str = "", subtype: str = "") -> list[int]:
        """Return the record ids that pass the filters, newest id first.

        ``text`` matches the content, the speaker, or the type name, without
        case. The scan is a plain pass over the checkpoint: at this size it
        costs a few tens of milliseconds, so there is no search index to keep
        in step with the data.
        """
        needle = text.strip().casefold()
        found: list[int] = []
        for record_id in sorted(self.records, reverse=True):
            row = self.label(record_id)
            if kind and row.kind != kind:
                continue
            if subtype and row.subtype != subtype:
                continue
            if needle and needle not in self._searchable(record_id, row):
                continue
            found.append(record_id)
        return found

    def _searchable(self, record_id: int, row: RecordLabel) -> str:
        """Return the one lowercase text that a search may match for this record."""
        record = self.records[record_id]
        view = self.view(record_id)
        return " ".join(part for part in (str(record_id), row.kind, row.subtype, view.source, record.content) if part).casefold()

    def records_page(self, *, text: str = "", kind: str = "", subtype: str = "",
                     limit: int = INSPECTOR_PAGE_SIZE, offset: int = 0) -> list[RecordLabel]:
        """Return one page of the records that pass the filters."""
        return self.labels(self.matching(text=text, kind=kind, subtype=subtype)[offset:offset + limit])

    # ------------------------------------------------------------- statistics

    def counts(self) -> tuple[list[Count], list[Count]]:
        """Return the record counts per kind and per ``(kind, subtype)`` pair."""
        kinds: Counter[str] = Counter()
        pairs: Counter[tuple[str, str]] = Counter()
        for record_id in self.records:
            row = self.label(record_id)
            kinds[row.kind] += 1
            pairs[(row.kind, row.subtype)] += 1
        return ([Count(name=name, count=count) for name, count in kinds.most_common()],
                [Count(name=f"{kind} / {subtype or '-'}", count=count)
                 for (kind, subtype), count in pairs.most_common()])

    def tree(self) -> list[KindRow]:
        """Return the kind and subtype hierarchy with counts.

        The hierarchy uses the persisted type name and the record's own
        subtype. Both come from the records, so the inspector invents no
        classification of its own.
        """
        kinds: dict[str, Counter[str]] = {}  # pm-lint: allow PM004 -- by stored kind
        for record_id in self.records:
            row = self.label(record_id)
            kinds.setdefault(row.kind, Counter())[row.subtype] += 1
        rows = [KindRow(kind=kind, count=sum(subtypes.values()),
                        subtypes=[SubtypeRow(subtype=name or "-", count=count)
                                  for name, count in subtypes.most_common()])
                for kind, subtypes in kinds.items()]
        rows.sort(key=itemgetter("count"), reverse=True)
        return rows

    def clusters(self) -> list[ClusterSummary]:
        """Project the cluster records visible in this memory view."""
        return [ClusterSummary.from_record(record) for record in self.store.all_episodic_memories]

    # --------------------------------------------------------------- timeline

    def tick_ids(self) -> list[int]:
        """Return every tick that has a cycle state or a GWT turn, ascending."""
        return sorted(set(self.states) | set(self.turns))

    def tick_row(self, tick_id: int) -> TickRow:
        """Return the timeline row of one cycle."""
        state = self.states.get(tick_id)
        turn = self.turns.get(tick_id)
        shards = self.shards(state) if state is not None else []
        trace = turn.trace if turn is not None else None
        stamp = state.timestamp if state is not None else (turn.timestamp if turn is not None else None)
        return TickRow(
            tick_id=tick_id,
            timestamp=stamp,
            slot_id=turn.slot_id if turn is not None else "(no turn)",
            summary=_preview(turn.summary, 120) if turn is not None else "",
            csm_items=len(state.csm.items) if state is not None else 0,
            shard_items=sum(len(shard.items) for shard in shards),
            tail_items=sum(len(shard.tail_ids) for shard in shards),
            shards=len(shards),  # pm-lint: allow PM003 -- length of stored list
            stimulus_ids=[record.id for record in self.stimulus_of(tick_id)],
            token_estimate=(trace.input_tokens_estimate + trace.output_tokens_estimate) if trace else 0,
            llm_calls=trace.llm_calls if trace else 0,
        )

    def timeline(self, *, limit: int = INSPECTOR_PAGE_SIZE, offset: int = 0,
                 slot: str = "") -> list[TickRow]:
        """Return one page of cycles, newest first."""
        rows = [self.tick_row(tick_id) for tick_id in reversed(self.tick_ids())]
        if slot:
            rows = [row for row in rows if row.slot_id == slot]
        return rows[offset:offset + limit]

    def stimulus_of(self, tick_id: int) -> list[RecordBase]:
        """Return the stimulus records that this cycle claimed, in group order.

        The cycle state stores only the ids, so the records come from the map.
        The renderer needs a view for each of them.
        """
        state = self.states.get(tick_id)
        if state is None:
            return []
        return [self.records[record_id] for record_id in state.claimed_ids() if record_id in self.records]

    def groups_of(self, tick_id: int) -> list[StimulusGroup]:
        """Return the stimulus groups of one cycle (the shard keys that cycle read)."""
        state = self.states.get(tick_id)
        return list(state.stimulus_groups) if state is not None else []

    def summary(self) -> OverviewRow:
        """Return the overview block: names, sizes, and the tick range."""
        kinds, pairs = self.counts()
        ticks = self.tick_ids()
        return OverviewRow(
            companion_name=self.companion_name,
            user_name=self.user_name,
            checkpoint=str(self.store.checkpoint or ""),
            records=len(self.records),
            entities=len(self.entity_names),
            cycles=len(ticks),
            first_tick=ticks[0] if ticks else 0,
            last_tick=ticks[-1] if ticks else 0,
            kinds=[CountRow(name=row.name, count=row.count) for row in kinds],
            subtypes=[CountRow(name=row.name, count=row.count) for row in pairs[:40]],
            relations=[CountRow(name=row.name, count=row.count) for row in self.relation_census()],
            character_card_chars=len(self.store.ghost_config.character_card_story or ""),
        )


__all__ = [
    "CSV_ID_FIELDS",
    "NOT_RECORD_IDS",
    "Count",
    "MemoryIndex",
    "RecordDetail",
    "RecordLabel",
    "Relation",
    "ShardHit",
    "TickRow",
    "relation_edges",
]
