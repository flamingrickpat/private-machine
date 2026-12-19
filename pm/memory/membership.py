"""Shared identity and pinned bodies for one knoxel collection.

A character holds three views of the same memory: the complete history, the
visible heads, and the working set a workflow may read. Each view must describe
the same knoxel with the same lifecycle overlay and the same identity. This
module owns that shared state so a caller can never compare two knoxels that
disagree about which lifecycle values apply or which revision is current.

A ``StoredRecord`` is the shared per-knoxel state. The record body is held with
a strong reference so a scan of the collection costs one SQLite read per knoxel
across all views that share its lifecycle state.

Bodies are read, parsed, validated, and frozen without holding the store lock.
Concurrent readers of the same stored record share its load lock. Each bulk
scan owns its reader connection until the iterator closes. See ``pm/memory/store.py`` for the canonical overview of
who publishes those views and when.
"""
from __future__ import annotations

from collections.abc import ItemsView, Iterable, Iterator, Mapping, Sequence, ValuesView
from contextlib import closing
from dataclasses import dataclass, field
import base64
import json
import logging
from pathlib import Path
import sqlite3
import time
from threading import RLock
from typing import TYPE_CHECKING, overload

from pydantic import JsonValue

from pm.memory.database import open_ghost_database
from pm.memory.yaml_codec import RecordPayload
from pm.records.base import RecordBase
from pm.records.immutable import freeze_record

if TYPE_CHECKING:
    from pm.memory.store import MemoryStore

_LOGGER = logging.getLogger(__name__)


@dataclass(slots=True)
class StoredRecord:
    """One knoxel's shared lifecycle state and its body, when resident."""

    key: int
    lifecycle: dict[str, JsonValue] = field(default_factory=dict)
    cached: RecordBase | None = None
    load_lock: RLock = field(default_factory=RLock, repr=False)


class RecordMembership(Mapping[int, RecordBase]):
    """One view over shared stored records, with lazily loaded bodies."""

    def __init__(self, owner: MemoryStore, path: Path, members: dict[int, StoredRecord]) -> None:
        self.owner = owner
        self.path = path
        self.members = members
        self.db_loads = 0

    def copy(self) -> RecordMembership:
        # Every map here is keyed by knoxel ID, which is the domain structure.
        return RecordMembership(self.owner, self.path, dict(self.members))  # pm-lint: allow PM005 -- knoxel-ID keyed stored records

    def select(self, ids: Iterable[int]) -> RecordMembership:
        """Return a view that shares member state but exposes only ``ids``."""

        members = {key: self.members[key] for key in ids}  # pm-lint: allow PM005 -- knoxel-ID keyed stored records
        return RecordMembership(self.owner, self.path, members)

    def with_lifecycle(self, updates: Mapping[int, Mapping[str, JsonValue]]) -> RecordMembership:
        """Return a view whose named knoxels carry an additional lifecycle overlay."""

        members = dict(self.members)
        for key, fields in updates.items():
            member = members[key]
            # A new StoredRecord keeps this view's overlay private: a captured
            # snapshot must keep reporting the lifecycle that was current when
            # it was taken. The merged map is that knoxel's typed lifecycle.
            members[key] = StoredRecord(key, {**member.lifecycle, **fields})  # pm-lint: allow PM005 -- typed lifecycle metadata of one knoxel
        return RecordMembership(self.owner, self.path, members)

    def __getitem__(self, key: int) -> RecordBase:
        # The store admits a derived-vector write only from the object it holds
        # centrally (MemoryStore.index_embedding compares identity), so a read
        # must hand out that one instance and never a per-view copy.
        member = self.members[key]
        return self._body(member, None)

    def _body(self, member: StoredRecord, reader: sqlite3.Connection | None) -> RecordBase:
        cached = member.cached
        if cached is not None:
            return cached
        with member.load_lock:
            if member.cached is None:
                member.cached = self._load(member, reader)
            return member.cached

    def __iter__(self) -> Iterator[int]:
        return iter(self.members)

    def __len__(self) -> int:
        return len(self.members)

    def __contains__(self, key: object) -> bool:
        # Mapping's default probes __getitem__, which would read a body from
        # SQLite just to answer a membership question.
        return key in self.members

    def open_reader(self) -> sqlite3.Connection:
        # A SELECT can require SQLite to roll back an interrupted writer. Give
        # SQLite recovery access to the existing file while blocking SQL writes.
        db = open_ghost_database(f"{self.path.resolve().as_uri()}?mode=rw", uri=True)
        try:
            db.execute("PRAGMA query_only=ON")
        except sqlite3.Error:
            db.close()
            raise
        return db

    def _load(self, member: StoredRecord, reader: sqlite3.Connection | None) -> RecordBase:
        """Read, validate, and freeze one body outside the store lock, with its overlay.

        Image bytes come from the media table. Similarity consumers read vectors
        separately from the FP16 column. A captured view keeps its own lifecycle
        overlay when another view advances.
        """

        key = member.key
        started = time.perf_counter()
        if reader is not None:
            record = self._read(reader, key)
        else:
            with closing(self.open_reader()) as db:
                record = self._read(db, key)
        record.metadata = {**record.metadata, **member.lifecycle}
        freeze_record(record)
        record._owner = self.owner
        self.db_loads += 1
        seconds = time.perf_counter() - started
        if seconds >= 0.25:
            _LOGGER.warning("Lazy knoxel load membership=%s loads=%s seconds=%.3f", id(self), self.db_loads, seconds)
        return record

    def _read(self, db: sqlite3.Connection, key: int) -> RecordBase:
        """Build one unfrozen body from an open read connection."""

        row = db.execute("select payload from knoxels where id = ?", (key,)).fetchone()
        if row is None:
            raise KeyError(key)
        payload, = row
        data = json.loads(payload)  # pm-lint: allow PM005 -- persisted knoxel payload decoded at the SQLite boundary
        metadata = data["data"]["metadata"]
        for image in metadata.get("media", {}).get("images", []):  # pm-lint: allow PM005 -- optional media block of the persisted payload
            content, = db.execute("select content from media where id = ?", (image["id"],)).fetchone()
            image["data_b64"] = base64.b64encode(content).decode("ascii")
        return RecordPayload.model_validate(data).root  # pm-lint: allow PM005 -- persisted knoxel payload validated into a typed record

    def items(self) -> ItemsView[int, RecordBase]:
        return RecordItems(self)

    def values(self) -> ValuesView[RecordBase]:
        return RecordValues(self)

    def iter_records(self) -> Iterator[RecordBase]:
        """Yield every body in this view, loading the ones that are not resident."""

        started = time.perf_counter()
        loads_before = self.db_loads
        reader: sqlite3.Connection | None = None
        try:
            for member in self.members.values():
                cached = member.cached
                if cached is not None:
                    yield cached
                    continue
                if reader is None:
                    reader = self.open_reader()
                yield self._body(member, reader)
        finally:
            if reader is not None:
                reader.close()
        seconds = time.perf_counter() - started
        loaded = self.db_loads - loads_before
        level = logging.INFO if loaded else logging.DEBUG
        _LOGGER.log(level, "Memory membership scan members=%s loads=%s seconds=%.3f",
                    len(self.members), loaded, seconds)


class RecordValues(ValuesView[RecordBase]):
    """Iterate a membership's bodies without building an intermediate dict."""

    def __init__(self, membership: RecordMembership) -> None:
        super().__init__(membership)
        self.membership = membership

    def __iter__(self) -> Iterator[RecordBase]:
        return self.membership.iter_records()


class RecordItems(ItemsView[int, RecordBase]):
    def __init__(self, membership: RecordMembership) -> None:
        super().__init__(membership)
        self.membership = membership

    def __iter__(self) -> Iterator[tuple[int, RecordBase]]:
        for record in self.membership.iter_records():
            yield record.id, record


class RecordSequence(Sequence[RecordBase]):
    """Keep the ordered IDs of one typed index bucket."""

    def __init__(self, membership: RecordMembership, ids: Iterable[int]) -> None:
        self.records = membership.select(ids)
        self.ids = tuple(self.records)

    def __len__(self) -> int:
        return len(self.ids)

    def __iter__(self) -> Iterator[RecordBase]:
        return self.records.iter_records()

    @overload
    def __getitem__(self, index: int) -> RecordBase: ...
    @overload
    def __getitem__(self, index: slice) -> list[RecordBase]: ...
    def __getitem__(self, index: int | slice) -> RecordBase | list[RecordBase]:
        if isinstance(index, slice):
            return [self.records[key] for key in self.ids[index]]
        return self.records[self.ids[index]]
