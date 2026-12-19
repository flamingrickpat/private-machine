"""Exact cosine search over FP16 SQLite blobs. Visibility belongs to the caller."""
from __future__ import annotations

from collections.abc import Iterable, Sequence
from contextlib import closing
import json
from pathlib import Path
from uuid import uuid4
from threading import RLock

import numpy as np
import sqlite_vector

from pm.memory.database import open_ghost_database
from pm.records.base import RecordBase
from pm.memory.echo_calibration import EchoCalibration
from pm.memory.visual_index import VisualIndex


#: The stored similarity vectors of a group of records, keyed by knoxel ID. A record
#: with no stored vector is absent. This is the shape a caller of
#: :meth:`VectorIndex.vectors` receives; a body read from the database carries no
#: vector of its own, so a comparison asks the index for these.
RecordVectors = dict[int, list[float]]


class VectorIndex:
    def __init__(self, path: Path | None = None) -> None:
        self.lock = RLock()
        self.path = path
        self.echo_calibration: EchoCalibration | None = None
        self.uri = path.resolve().as_uri() if path is not None else f"file:{uuid4().hex}?mode=memory&cache=shared"
        self.visual = VisualIndex(self.uri)
        self.anchor = None if path else open_ghost_database(self.uri, uri=True)
        if self.anchor is not None:
            self.anchor.execute("create table knoxels(id integer primary key, embedding blob)")

    def read_calibration(self) -> EchoCalibration | None:
        """A missing row denotes a legacy checkpoint or an unfinished first boot."""
        with self.lock, closing(open_ghost_database(self.uri, uri=True)) as db:
            if not db.execute("select 1 from sqlite_master where type='table' and name='echo_calibration'").fetchone():
                return None
            row = db.execute("select receipt from echo_calibration where id=1").fetchone()
        return EchoCalibration.model_validate_json(row[0]) if row else None

    def save_calibration(self, calibration: EchoCalibration) -> None:
        """Publish the new fit only after every batch succeeded."""
        with self.lock, closing(open_ghost_database(self.uri, uri=True)) as db, db:
            db.execute("create table if not exists echo_calibration(id integer primary key check(id=1), receipt text not null)")
            db.execute("insert or replace into echo_calibration values (1,?)", (calibration.model_dump_json(),))
        self.echo_calibration = calibration

    def export_similarity(self, destination: Path) -> None:
        """Preserve the fit and only vectors with media in a newly written checkpoint."""
        receipt = self.read_calibration()
        if receipt is not None:
            VectorIndex(destination).save_calibration(receipt)
        with closing(open_ghost_database(destination, uri=True)) as db, db:
            db.execute("attach database ? as original", (self.uri,))
            if db.execute("select 1 from original.sqlite_master where name='media_embeddings'").fetchone():
                VisualIndex.ensure_schema(db)
                db.execute("""insert or replace into main.media_embeddings
                    select v.* from original.media_embeddings v join main.media m on m.id=v.media_id""")

    @property
    def ids(self) -> set[int]:
        with self.lock, closing(open_ghost_database(self.uri, uri=True)) as db:
            return {row[0] for row in db.execute("select id from knoxels where embedding is not null")}

    def vectors(self, record_ids: Iterable[int]) -> RecordVectors:
        """Return the stored vector of each requested record, read in one query.

        Vectors are FP16 blobs in the ``knoxels.embedding`` column, written when
        the record is stored. Resident record bodies deliberately carry no vector
        after a disk load (see :meth:`pm.memory.membership.RecordMembership._read`),
        so anything that compares records asks here. A record with no vector is
        absent from the result; the caller decides whether that is a gap to fill.
        """
        keys = list(dict.fromkeys(record_ids))
        found: RecordVectors = {}
        if not keys:
            return found  # pm-lint: allow PM005 -- stored vectors keyed by knoxel ID, read at the SQLite vector boundary
        with self.lock, closing(open_ghost_database(self.uri, uri=True)) as db:
            for start in range(0, len(keys), 400):
                chunk = keys[start:start + 400]
                placeholders = ",".join("?" * len(chunk))
                # The chunk size bounds the SQL variable count, not the record count.
                rows = db.execute(f"select id, embedding from knoxels where id in ({placeholders})", chunk)
                for key, blob in rows:
                    if blob is not None:
                        found[key] = np.frombuffer(blob, dtype="<f2").tolist()
        return found  # pm-lint: allow PM005 -- stored vectors keyed by knoxel ID, read at the SQLite vector boundary

    def count_vectors(self, record_ids: Iterable[int]) -> int:
        """Return how many of these records have a stored vector.

        Counts in SQL instead of reading the blobs, so a report over all of memory
        does not pay for the vectors it only wants to count.
        """
        keys = list(dict.fromkeys(record_ids))
        if not keys:
            return 0
        found = 0
        with self.lock, closing(open_ghost_database(self.uri, uri=True)) as db:
            for start in range(0, len(keys), 400):
                chunk = keys[start:start + 400]
                placeholders = ",".join("?" * len(chunk))
                row = db.execute(
                    f"select count(*) from knoxels where embedding is not null and id in ({placeholders})",
                    chunk).fetchone()
                found += int(row[0])
        return found

    def stored_vector(self, record_id: int) -> list[float]:
        """Return the stored vector of one record. Empty when it has none."""
        stored = self.vectors((record_id,))
        return stored.get(record_id, [])

    def require_encoding(self, record_ids: Iterable[int], model: str, dimensions: int) -> list[int]:
        keys = json.dumps(list(record_ids))
        with self.lock, closing(open_ghost_database(self.uri, uri=True)) as db:
            rows = db.execute("""select id from knoxels where id in (select value from json_each(?))
                and (embedding is null or length(embedding) != ? or payload ->> '$.data.embedding_model' is not ?)""",
                              (keys, dimensions * 2, model))
            return [key for key, in rows]

    def replace_stored_vectors(self, vectors: RecordVectors, model: str) -> None:
        with self.lock, closing(open_ghost_database(self.uri, uri=True)) as db, db:
            for key, vector in vectors.items():
                blob = np.asarray(vector, dtype="<f2").tobytes()
                updated = db.execute(
                    "update knoxels set embedding=?,payload=json_set(payload,'$.data.embedding_model',?) where id=?",
                    (blob, model, key))
                if updated.rowcount != 1:
                    raise KeyError(key)

    def rebuild(self, records: Iterable[RecordBase]) -> None:
        if self.path is None:
            indexed = [record for record in records if record.embedding]
            self.rebuild_vectors([record.id for record in indexed], [record.embedding for record in indexed])

    def rebuild_vectors(self, ids: Sequence[int], group_vectors: Sequence[Sequence[float]]) -> None:
        if self.path is not None:
            raise ValueError("Persistent vectors are written with their character records.")
        with self.lock, closing(open_ghost_database(self.uri, uri=True)) as db, db:
            db.execute("delete from knoxels")
            db.executemany("insert into knoxels values (?,?)", (
                (key, np.asarray(vector, dtype="<f2").tobytes())
                for key, vector in zip(ids, group_vectors, strict=True)))

    def update(self, record: RecordBase, *, model_only: bool = False) -> None:
        if model_only:
            if self.path is not None:
                with self.lock, closing(open_ghost_database(self.uri, uri=True)) as db, db:
                    db.execute("update knoxels set payload=json_set(payload,'$.data.embedding_model',?) where id=?",
                               (record.embedding_model, record.id))
            return
        vector = np.asarray(record.embedding, dtype="<f2").tobytes() if record.embedding else None
        with self.lock, closing(open_ghost_database(self.uri, uri=True)) as db, db:
            if self.path is None:
                db.execute("insert or replace into knoxels values (?,?)", (record.id, vector))
            else:
                db.execute("update knoxels set embedding=?,payload=json_set(payload,'$.data.embedding_model',?) where id=?", (vector, record.embedding_model, record.id))

    def remove(self, record_id: int) -> None:
        if self.path is None:
            with self.lock, closing(open_ghost_database(self.uri, uri=True)) as db, db:
                db.execute("delete from knoxels where id=?", (record_id,))

    def search(self, vector: list[float], visible_ids: Iterable[int], *, limit: int | None = None) -> list[tuple[int, float]]:
        visible = list(visible_ids)
        if not visible or not vector:
            return []
        with self.lock, closing(open_ghost_database(self.uri, uri=True)) as db:
            # The extension writes metadata during registration. Acquire the SQLite
            # writer reservation first so a concurrent checkpoint gets the normal
            # busy timeout instead of an opaque DLL initialization error.
            db.execute("begin immediate")
            db.enable_load_extension(True)
            db.load_extension(str(Path(sqlite_vector.__file__).parent / "binaries" / "vector.dll"))
            db.enable_load_extension(False)
            db.commit()
            db.execute("select vector_init('knoxels','embedding',?)",
                       (f"type=FLOAT16,dimension={len(vector)},distance=COSINE",))
            query = np.asarray(vector, dtype="<f2").tobytes()
            return db.execute("""select rowid, 1.0-distance from vector_full_scan('knoxels','embedding',?)
                where rowid in (select value from json_each(?))
                order by distance, rowid limit ?""", (query, json.dumps(visible), -1 if limit is None else limit)).fetchall()
