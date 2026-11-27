"""Shared identity and pinned bodies for one knoxel collection.

A character holds three views of the same memory: the complete history, the
visible heads, and the working set a workflow may read. Each view must describe
the same knoxel with the same lifecycle overlay and the same identity. This
module owns that shared state so a caller can never compare two knoxels that
disagree about which lifecycle values apply or which revision is current.

A ``StoredRecord`` is the shared per-knoxel state. The record body is held with
a strong reference so a scan of the collection costs one SQLite read per knoxel
ever, not once per view or per cycle. ``RecordMembership`` keeps at most
``pm.constants.MEMORY_PINNED_RECORDS`` bodies at a time and evicts the
least-recently-used one, so the resident cost stays bounded as a character grows
while ordinary reads keep hitting the cache.

Bodies are read, parsed, validated, and frozen without holding the store lock.
The lock a caller already holds protects publication of shared state, not
deserialization; holding it across thousands of SQLite reads starves every other
thread in the process. See ``pm/memory/store.py`` for the canonical overview of
who publishes those views and when.
"""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterable, Iterator, Mapping, Sequence, ValuesView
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

import numpy as np
from pydantic import JsonValue

from pm.constants import MEMORY_PINNED_RECORDS
from pm.memory.yaml_codec import RecordPayload
from pm.records.base import RecordBase
from pm.records.immutable import freeze_record

if TYPE_CHECKING:
    from pm.memory.store import MemoryStore

_LOGGER = logging.getLogger(__name__)


@dataclass(slots=True)
class ScanConnection:
    """The one read connection a bulk scan of this view reuses for its bodies.

    A scan sets it for its own duration so thousands of loads share one SQLite
    open. A read outside a scan opens and closes a connection of its own, so no
    idle membership keeps a database file handle alive.
    """

    connection: sqlite3.Connection | None = None


@dataclass(slots=True)
class StoredRecord:
    """One knoxel's shared lifecycle state and its body, when resident."""

    key: int
    lifecycle: dict[str, JsonValue] = field(default_factory=dict)
    cached: RecordBase | None = None


class RecordMembership(Mapping[int, RecordBase]):
    """One view over shared stored records, with lazily loaded bodies."""

    def __init__(self, owner: MemoryStore, path: Path | None, members: dict[int, StoredRecord],
                 *, pin_limit: int = MEMORY_PINNED_RECORDS) -> None:
        self.owner = owner
        self.path = path
        self.members = members
        self._pin_limit = pin_limit
        self._pin_order: OrderedDict[int, None] = OrderedDict()
        self._cache_lock = RLock()
        self._scan = ScanConnection()
        self.db_loads = 0

    def copy(self) -> RecordMembership:
        # Every map here is keyed by knoxel ID, which is the domain structure.
        return RecordMembership(self.owner, self.path, dict(self.members), pin_limit=self._pin_limit)  # pm-lint: allow PM005 -- knoxel-ID keyed stored records

    def select(self, ids: Iterable[int]) -> RecordMembership:
        """Return a view that shares member state but exposes only ``ids``."""

        members = {key: self.members[key] for key in ids}  # pm-lint: allow PM005 -- knoxel-ID keyed stored records
        return RecordMembership(self.owner, self.path, members, pin_limit=self._pin_limit)

    def with_lifecycle(self, updates: Mapping[int, Mapping[str, JsonValue]]) -> RecordMembership:
        """Return a view whose named knoxels carry an additional lifecycle overlay."""

        members = dict(self.members)
        for key, fields in updates.items():
            member = members[key]
            # A new StoredRecord keeps this view's overlay private: a captured
            # snapshot must keep reporting the lifecycle that was current when
            # it was taken. The merged map is that knoxel's typed lifecycle.
            members[key] = StoredRecord(key, {**member.lifecycle, **fields}, member.cached)  # pm-lint: allow PM005 -- typed lifecycle metadata of one knoxel
        return RecordMembership(self.owner, self.path, members, pin_limit=self._pin_limit)

    def __getitem__(self, key: int) -> RecordBase:
        # The store admits a derived-vector write only from the object it holds
        # centrally (MemoryStore.index_embedding compares identity), so a read
        # must hand out that one instance and never a per-view copy.
        member = self.members[key]
        if member.cached is None:
            self._install(key, self._load(member))
        return member.cached

    def __iter__(self) -> Iterator[int]:
        return iter(self.members)

    def __len__(self) -> int:
        return len(self.members)

    def __contains__(self, key: object) -> bool:
        # Mapping's default probes __getitem__, which would read a body from
        # SQLite just to answer a membership question.
        return key in self.members

    def _open_reader(self) -> sqlite3.Connection:
        connection = sqlite3.connect(f"{self.path.resolve().as_uri()}?mode=ro", uri=True)
        connection.execute("pragma busy_timeout=30000")
        return connection

    def _load(self, member: StoredRecord) -> RecordBase:
        """Read, validate, and freeze one body outside the store lock, with its overlay.

        The knoxel payload omits its vector and image bytes; both are restored
        here so a resident body is indistinguishable from one created in this
        process. The member's lifecycle overlay is folded in at load because a
        read hands out this object as the central instance, and only the object
        that replaces this member can present different lifecycle values.
        """

        key = member.key
        if self.path is None:
            raise KeyError(key)
        started = time.perf_counter()
        scan = self._scan.connection
        if scan is not None:
            record = self._read(scan, key)
        else:
            with closing(self._open_reader()) as db:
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

        row = db.execute("select payload, embedding from knoxels where id = ?", (key,)).fetchone()
        if row is None:
            raise KeyError(key)
        data = json.loads(row[0])  # pm-lint: allow PM005 -- persisted knoxel payload decoded at the SQLite boundary
        metadata = data["data"]["metadata"]
        for image in metadata.get("media", {}).get("images", []):  # pm-lint: allow PM005 -- optional media block of the persisted payload
            content, = db.execute("select content from media where id = ?", (image["id"],)).fetchone()
            image["data_b64"] = base64.b64encode(content).decode("ascii")
        data["data"]["embedding"] = np.frombuffer(row[1], dtype="<f2").tolist() if row[1] else []
        return RecordPayload.model_validate(data).root  # pm-lint: allow PM005 -- persisted knoxel payload validated into a typed record

    def _install(self, key: int, record: RecordBase) -> None:
        """Publish a loaded body, keeping the resident set inside the pin limit."""

        with self._cache_lock:
            member = self.members.get(key)
            if member is not None and member.cached is None:
                member.cached = record
            self._pin_order[key] = None
            self._pin_order.move_to_end(key)
            while len(self._pin_order) > self._pin_limit:
                stale_key, _ = self._pin_order.popitem(last=False)
                stale = self.members.get(stale_key)
                if stale is not None:
                    stale.cached = None

    def values(self) -> ValuesView[RecordBase]:
        return RecordValues(self)

    def iter_records(self) -> Iterator[RecordBase]:
        """Yield every body in this view, loading the ones that are not resident."""

        started = time.perf_counter()
        loads_before = self.db_loads
        outer = self._scan.connection
        if outer is None and self.path is not None:
            self._scan.connection = self._open_reader()
        try:
            for key in list(self.members):
                member = self.members[key]
                if member.cached is None:
                    self._install(key, self._load(member))
                yield member.cached
        finally:
            if outer is None:
                connection = self._scan.connection
                self._scan.connection = None
                if connection is not None:
                    connection.close()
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
