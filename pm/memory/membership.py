"""Lightweight membership for a persistent character and its captured views."""
from __future__ import annotations

import base64
from collections.abc import Iterable, Iterator, Mapping, Sequence, ValuesView
from contextlib import closing
from dataclasses import dataclass
import json
import logging
from pathlib import Path
import sqlite3
from time import monotonic
from typing import TYPE_CHECKING, overload
from weakref import ReferenceType, ref

import numpy as np
from pydantic import JsonValue

from pm.memory.yaml_codec import RecordPayload
from pm.records.base import RecordBase
from pm.records.immutable import freeze_record

if TYPE_CHECKING:
    from pm.memory.store import MemoryStore

_LOGGER = logging.getLogger(__name__)


@dataclass(slots=True)
class StoredRecord:
    id: int
    lifecycle: dict[str, JsonValue]
    cached: ReferenceType[RecordBase] | None = None


class RecordMembership(Mapping[int, RecordBase]):
    """A snapshot owns ID references. Each reference keeps its own lifecycle overlay."""

    def __init__(self, owner: MemoryStore, path: Path, members: dict[int, StoredRecord]) -> None:
        self.owner = owner
        self.path = path
        self.members = members
        #: Diagnostics: how many records this collection had to read back from SQLite.
        self.db_loads = 0

    def select(self, ids: Iterable[int]) -> RecordMembership:
        return RecordMembership(self.owner, self.path, {key: self.members[key] for key in ids})

    def __getitem__(self, key: int) -> RecordBase:
        member = self.members[key]
        record = member.cached() if member.cached else None
        if record is not None:
            return record
        started = monotonic()
        with closing(sqlite3.connect(self.path.resolve().as_uri()+"?mode=ro", uri=True)) as db:
            record = self.load_member(db, member)
        self.db_loads += 1
        elapsed = monotonic() - started
        if self.db_loads % 500 == 0 or elapsed > 0.2:
            _LOGGER.info("Lazy knoxel load membership=%s loads=%s seconds=%.3f",
                         id(self), self.db_loads, elapsed)
        return record

    def load_member(self, db: sqlite3.Connection, member: StoredRecord) -> RecordBase:
        with self.owner.lock:
            record = member.cached() if member.cached else None
            if record is not None:
                return record
            payload, embedding = db.execute("select payload,embedding from knoxels where id=?", (member.id,)).fetchone()
            data = json.loads(payload)
            metadata = data["data"]["metadata"]
            for image in metadata.get("media", {}).get("images", []):
                content, = db.execute("select content from media where id=?", (image["id"],)).fetchone()
                image["data_b64"] = base64.b64encode(content).decode("ascii")
            metadata.update(member.lifecycle)
            data["data"]["embedding"] = np.frombuffer(embedding, dtype="<f2").tolist() if embedding else []
            record = RecordPayload.model_validate(data).root
            freeze_record(record)
            record._owner = self.owner
            member.cached = ref(record)
            return record

    def iter_records(self) -> Iterator[RecordBase]:
        """Use one read connection on the scanning thread. Release the store lock before yielding."""
        started = monotonic()
        loads_before = self.db_loads
        with closing(sqlite3.connect(self.path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            for member in self.members.values():
                yield self.load_member(db, member)
                self.db_loads += 1
        _LOGGER.info("Lazy knoxel scan membership=%s members=%s loads=%s seconds=%.3f",
                     id(self), len(self.members), self.db_loads - loads_before, monotonic() - started)

    def values(self) -> ValuesView[RecordBase]:
        return RecordValues(self)

    def __iter__(self) -> Iterator[int]:
        return iter(self.members)

    def __len__(self) -> int:
        return len(self.members)

    def __contains__(self, key: object) -> bool:
        return key in self.members

class RecordValues(ValuesView[RecordBase]):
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
