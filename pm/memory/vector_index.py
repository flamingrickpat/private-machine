"""Exact cosine search over FP16 SQLite blobs. Visibility belongs to the caller."""
from __future__ import annotations

from collections.abc import Iterable, Sequence
from contextlib import closing
import json
from pathlib import Path
import sqlite3
from uuid import uuid4
from threading import RLock

import numpy as np
import sqlite_vector

from pm.records.base import RecordBase


class VectorIndex:
    def __init__(self, path: Path | None = None) -> None:
        self.lock = RLock()
        self.path = path
        self.uri = path.resolve().as_uri() if path is not None else f"file:{uuid4().hex}?mode=memory&cache=shared"
        self.anchor = None if path else sqlite3.connect(self.uri, uri=True)
        if self.anchor is not None:
            self.anchor.execute("create table knoxels(id integer primary key, embedding blob)")

    @property
    def ids(self) -> set[int]:
        with self.lock, closing(sqlite3.connect(self.uri, uri=True)) as db:
            return {row[0] for row in db.execute("select id from knoxels where embedding is not null")}

    def rebuild(self, records: Iterable[RecordBase]) -> None:
        if self.path is None:
            indexed = [record for record in records if record.embedding]
            self.rebuild_vectors([record.id for record in indexed], [record.embedding for record in indexed])

    def rebuild_vectors(self, ids: Sequence[int], vectors: Sequence[Sequence[float]]) -> None:
        if self.path is not None:
            raise ValueError("Persistent vectors are written with their character records.")
        with self.lock, closing(sqlite3.connect(self.uri, uri=True)) as db, db:
            db.execute("delete from knoxels")
            db.executemany("insert into knoxels values (?,?)", (
                (key, np.asarray(vector, dtype="<f2").tobytes()) for key, vector in zip(ids, vectors, strict=True)))

    def update(self, record: RecordBase) -> None:
        vector = np.asarray(record.embedding, dtype="<f2").tobytes() if record.embedding else None
        with self.lock, closing(sqlite3.connect(self.uri, uri=True)) as db, db:
            if self.path is None:
                db.execute("insert or replace into knoxels values (?,?)", (record.id, vector))
            else:
                db.execute("update knoxels set embedding=?,payload=json_set(payload,'$.data.embedding_model',?) where id=?", (vector, record.embedding_model, record.id))

    def remove(self, record_id: int) -> None:
        if self.path is None:
            with self.lock, closing(sqlite3.connect(self.uri, uri=True)) as db, db:
                db.execute("delete from knoxels where id=?", (record_id,))

    def search(self, vector: list[float], visible_ids: Iterable[int], *, limit: int | None = None) -> list[tuple[int, float]]:
        visible = list(visible_ids)
        if not visible or not vector:
            return []
        with self.lock, closing(sqlite3.connect(self.uri, uri=True)) as db:
            db.enable_load_extension(True)
            db.load_extension(str(Path(sqlite_vector.__file__).parent / "binaries" / "vector.dll"))
            db.enable_load_extension(False)
            db.execute("select vector_init('knoxels','embedding',?)",
                       (f"type=FLOAT16,dimension={len(vector)},distance=COSINE",))
            query = np.asarray(vector, dtype="<f2").tobytes()
            return db.execute("""select rowid, 1.0-distance from vector_full_scan('knoxels','embedding',?)
                where rowid in (select value from json_each(?))
                order by distance, rowid limit ?""", (query, json.dumps(visible), -1 if limit is None else limit)).fetchall()
