"""Read public dialogue and searchable memory labels without loading workspace or model payloads.

The read connection holds one short transaction per request. SQLite's data version
invalidates the cached causal membership and labels when another writer commits.
Record detail, render and relation views continue to use their full memory projection.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from operator import attrgetter
from pathlib import Path
import sqlite3
from threading import Lock

from pydantic import BaseModel, TypeAdapter

from pm.context_render.story import expectation_source_label, feature_source_label, narrative_source_label
from pm.memory.causal import CausalHistory, Transaction
from pm.memory.store import DialogueTurn, read_dialogue_turns
from pm.memory.yaml_codec import KNOXEL_TYPE_REGISTRY
from pm.records.base import persisted_type_name
from pm.records.memory_records import MemoryClusterRecord
from pm.tools.inspector.model import ClusterPage, ClusterSummary, RecordLabel
from pm.tools.inspector.chat import ChatEvidence, ChatHistory, ChatPage, ChatQuery, ChatUnchanged, read_chat_evidence


class SubtypeCount(BaseModel):
    subtype: str
    count: int


class KindCount(BaseModel):
    kind: str
    count: int
    subtypes: list[SubtypeCount]


class RecordTree(BaseModel):
    tree: list[KindCount]


class KnoxelType(BaseModel):
    """Stored type fields for one reference in an inspector view."""

    record_id: int
    kind: str
    subtype: str | None
    feature_subtype: str | None


class KnoxelTypes(BaseModel):
    items: list[KnoxelType]


class RecordPage(BaseModel):
    total: int
    offset: int
    items: list[RecordLabel]


@dataclass(slots=True)
class CatalogRow:
    label: RecordLabel
    search: str


@dataclass(slots=True)
class VisibleRecords:
    raw: set[int]
    accepted: set[int]
    history: set[int]
    companion: str
    accepted_ticks: set[int]


class GhostCatalog:
    """Keep compact rows for the current committed revision of one ghost."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.lock = Lock()
        self.connection: sqlite3.Connection | None = None
        self.version = -1
        self.visible: VisibleRecords | None = None
        self.rows: list[CatalogRow] | None = None
        self.kinds: RecordTree | None = None
        self.chat_history: ChatHistory | None = None

    def close(self) -> None:
        """Release one participant's labels and read connection after a workspace switch."""
        with self.lock:
            if self.connection is not None:
                self.connection.close()
                self.connection = None
            self.version = -1
            self.visible = None
            self.rows = None
            self.kinds = None
            self.chat_history = None

    def begin(self) -> sqlite3.Connection:
        """Caller holds the lock. The transaction closes after that one read."""
        if self.connection is None:
            self.connection = sqlite3.connect(self.path.resolve().as_uri() + "?mode=ro", uri=True,
                                              check_same_thread=False, timeout=30)
        db = self.connection
        db.execute("BEGIN")
        version, = db.execute("PRAGMA data_version").fetchone()
        if self.version != version:
            self.visible = None
            self.rows = None
            self.kinds = None
            self.chat_history = None
            self.version = version
        return db

    def membership(self, db: sqlite3.Connection) -> VisibleRecords:
        if self.visible is not None:
            return self.visible
        header, companion = db.execute("""SELECT state -> '$.causal_history',
            state ->> '$.state.companion_name' FROM character WHERE id=1""").fetchone()
        if db.execute("SELECT 1 FROM sqlite_master WHERE name='character_position'").fetchone():
            saved_name, = db.execute("SELECT persona ->> '$.companion_name' FROM character_position WHERE id=1").fetchone()
            companion = saved_name or companion
        if header is None or header == "null":
            raw = {key for key, in db.execute("SELECT id FROM knoxels")}
            ticks = {tick for tick, in db.execute("SELECT tick FROM workspace UNION SELECT tick FROM cycles")}
            result = VisibleRecords(raw, raw, raw, companion, ticks)
        else:
            ledger = CausalHistory.model_validate_json(header)
            # A request can carry multi-megabyte prompts. It has no role in causal admission.
            rows = db.execute("""SELECT id,json_remove(causal,'$.manifest.request') FROM commits
                WHERE causal IS NOT NULL ORDER BY rowid""")
            for key, transaction in rows:
                ledger.transactions[key] = Transaction.model_validate_json(transaction)
            raw_members = ledger.record_membership(set(ledger.transactions))
            accepted = ledger.record_membership(ledger.accepted())
            result = VisibleRecords(raw_members.head_ids, accepted.head_ids, set(raw_members.record_ids),
                                    companion, accepted.ticks)
        self.visible = result
        return result

    def chat(self, user: str | None) -> list[DialogueTurn]:
        with self.lock, self.begin() as db:
            view = self.membership(db)
            return read_dialogue_turns(db, view.accepted, view.companion, user)

    def chat_page(self, query: ChatQuery) -> ChatPage | ChatUnchanged:
        with self.lock, self.begin() as db:
            view = self.membership(db)
            if self.chat_history is None:
                turns = read_dialogue_turns(db, view.accepted, view.companion, None)
                self.chat_history = ChatHistory.from_turns(turns)
            return self.chat_history.page(query, view.companion)

    def chat_evidence(self, record_id: int) -> ChatEvidence:
        with self.lock, self.begin() as db:
            view = self.membership(db)
            return read_chat_evidence(db, record_id, view.accepted, view.accepted_ticks)

    def knoxel_types(self, ids: list[int]) -> KnoxelTypes:
        """Resolve only the referenced IDs. A retained reference can point outside this checkpoint."""
        keys = TypeAdapter(list[int]).dump_json(ids).decode()
        with self.lock, self.begin() as db:
            rows = db.execute("""SELECT id,payload ->> '$.__type__',subtype,feature_subtype FROM knoxels
                WHERE id IN (SELECT value FROM json_each(?))""", (keys,))
            return KnoxelTypes(items=[KnoxelType(record_id=key, kind=kind, subtype=subtype, feature_subtype=feature)
                                      for key, kind, subtype, feature in rows])

    def load_rows(self, db: sqlite3.Connection) -> None:
        if self.rows is not None:
            return
        visible = self.membership(db)
        entities = {key: name for key, name in db.execute("""SELECT id,payload ->> '$.data.content'
            FROM knoxels WHERE payload ->> '$.__type__'='Entity'""") if key in visible.history}
        data = db.execute("""SELECT id,payload ->> '$.__type__',subtype,payload ->> '$.data.content',
            payload ->> '$.data.tick_id',payload ->> '$.data.timestamp_world_begin',
            payload ->> '$.data.override_source',payload ->> '$.data.entity_id',payload ->> '$.data.feature_type',
            payload ->> '$.data.codelet_name',payload ->> '$.data.narrative_type',
            payload ->> '$.data.status' FROM knoxels ORDER BY id""")
        rows: dict[int, CatalogRow] = {}  # pm-lint: allow PM004 -- visible rows by knoxel ID
        for key, kind, subtype, content, tick, at, override, entity, feature, codelet, narrative, status in data:
            if key not in visible.raw:
                continue
            record_class = KNOXEL_TYPE_REGISTRY[kind]
            label = RecordLabel.from_content(key, record_class, subtype, content or "", tick,
                                              datetime.fromisoformat(at) if at else None)
            source = ""
            if kind == "Feature":
                source = feature_source_label(override or entities.get(entity, ""), feature)
            elif kind == "CodeletPercept":
                source = codelet
            elif kind == "Narrative":
                source = narrative_source_label(narrative, entities.get(entity, ""))
            elif record_class.__name__ == "ExpectationRecord":
                source = expectation_source_label(status)
            search = " ".join(part for part in (str(key), kind, subtype, source, content) if part).casefold()
            rows[key] = CatalogRow(label, search)

        kinds: dict[str, Counter[str]] = {}  # pm-lint: allow PM004 -- subtype census by persisted record kind
        for key in visible.raw:
            row = rows[key].label
            kinds.setdefault(row.kind, Counter())[row.subtype] += 1
        kind_counts: list[KindCount] = []
        for kind, counts in kinds.items():
            subtypes = [SubtypeCount(subtype=name or "-", count=amount) for name, amount in counts.most_common()]
            kind_counts.append(KindCount(kind=kind, count=sum(counts.values()), subtypes=subtypes))
        kind_counts.sort(key=attrgetter("count"), reverse=True)
        self.rows = [rows[key] for key in sorted(visible.raw, reverse=True)]
        self.kinds = RecordTree(tree=kind_counts)

    def clusters(self, search: str, column: str, descending: bool, offset: int, limit: int) -> ClusterPage:
        """Only deserialize cluster records. Search the complete summary before paging."""
        with self.lock, self.begin() as db:
            visible = self.membership(db)
            rows = db.execute("""SELECT id,payload -> '$.data' FROM knoxels
                WHERE payload ->> '$.__type__' IN (?,?)""",
                (persisted_type_name(MemoryClusterRecord), MemoryClusterRecord.__name__))
            summaries = [ClusterSummary.from_record(MemoryClusterRecord.model_validate_json(body))
                         for key, body in rows if key in visible.raw]
            return ClusterPage.select(summaries, search, column, descending, offset, limit)

    def tree(self) -> RecordTree:
        with self.lock, self.begin() as db:
            self.load_rows(db)
            assert self.kinds is not None
            return self.kinds

    def records(self, text: str, kind: str, subtype: str, sort: str, descending: bool,
                offset: int, limit: int) -> RecordPage:
        if sort not in {"record_id", "kind", "subtype", "tick_id", "timestamp", "preview", "content_chars"}:
            raise ValueError(f"Unknown record sort column {sort}")
        with self.lock, self.begin() as db:
            self.load_rows(db)
            assert self.rows is not None
            term = text.strip().casefold()
            labels = [r.label for r in self.rows if (not kind or r.label.kind == kind)
                      and (not subtype or r.label.subtype == subtype) and term in r.search]
            if sort == "record_id":
                if not descending:
                    labels.reverse()
            elif sort == "timestamp":
                labels.sort(key=record_timestamp, reverse=descending)  # pm-lint: allow PM003 -- standard list.sort key for optional timestamps
            else:
                labels.sort(key=attrgetter(sort), reverse=descending)
            return RecordPage(total=len(labels), offset=offset, items=labels[offset:offset + limit])


def record_timestamp(row: RecordLabel) -> str:
    return row.timestamp.isoformat() if row.timestamp else ""
