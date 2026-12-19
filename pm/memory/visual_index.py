"""Index the pixels owned by committed knoxels independently of their prose.

The immutable image ID identifies bytes, never access. Readers must select
occurrences through a captured memory view before asking for their vectors.
The queue is derived from committed media, so an interrupted request can be
recovered on the next boot without replaying a movement or a camera command.
"""
from __future__ import annotations

import asyncio
from itertools import islice
from collections.abc import Iterable, Mapping, Sequence
from contextlib import closing
from threading import Event, Lock
import sqlite3
from typing import TYPE_CHECKING

import numpy as np

from pm.memory.database import open_ghost_database
from pm.llm.call_receipt import PromptWriteWait
from pm.records.media import MEDIA_KEY, RecordImage, metadata_media

if TYPE_CHECKING:
    from pm.memory.embeddings import EmbeddingService
    from pm.records.base import RecordBase


ImageVectors = dict[str, list[float]]
ImageScores = dict[str, float]
ImageOwners = dict[int, tuple[str, ...]]
PendingImages = dict[str, RecordImage]
RecordLookup = Mapping[int, "RecordBase"]


class VisualIndex:
    """One ghost's content-addressed image vectors and bounded HTTP batches."""

    def __init__(self, uri: str) -> None:
        self.uri = uri
        self.profile: str | None = None
        self.dimensions = 0
        self._pending: PendingImages = {}
        self._ready: set[str] = set()
        self._owners: ImageOwners = {}
        self._lock = Lock()
        self.available = Event()

    @staticmethod
    def ensure_schema(db: sqlite3.Connection) -> None:
        db.execute("""create table if not exists media_embeddings(
            profile text not null, media_id text not null, embedding blob not null,
            primary key(profile, media_id))""")

    def initialize(self, service: EmbeddingService, records: RecordLookup) -> None:
        """Discover missing committed images, including older untagged episode frames."""
        from pm.memory.membership import RecordMembership
        self.profile = service.config.compiler_profile().identity()
        self.dimensions = service.dimensions
        self._pending.clear()
        self.available.clear()
        self._owners.clear()
        with closing(open_ghost_database(self.uri, uri=True)) as db, db:
            self.ensure_schema(db)
            self._ready = {key for key, in db.execute(
                "select media_id from media_embeddings where profile=? and length(embedding)=?",
                (self.profile, self.dimensions * 2))}
            if isinstance(records, RecordMembership):
                ids: set[int] = set()
                for key, image_id in db.execute("""
                    select k.id, json_extract(im.value, '$.id') from knoxels k,
                    json_each(k.payload, '$.data.metadata.media.images') im
                    where instr(k.payload, '"media"') > 0"""):
                    if key in records:
                        self._owners[key] = (*self._owners.get(key, ()), image_id)
                        if image_id not in self._ready:
                            ids.add(key)
                self.enqueue(records.select(ids).values())
            else:
                self.enqueue(records.values())

    def enqueue(self, records: Iterable[RecordBase]) -> None:
        """Called only after publication. Never run inference under the store lock."""
        if self.profile is None:
            return
        with self._lock:
            for record in records:
                if record.tombstone or MEDIA_KEY not in record.metadata:
                    continue
                images = metadata_media(record.metadata).images
                self._owners[record.id] = tuple(image.id for image in images)
                for image in images:
                    if image.id not in self._ready:
                        self._pending.setdefault(image.id, image)
            if self._pending:
                self.available.set()

    def owners(self, permitted: Iterable[int]) -> ImageOwners:
        """Intersect the derived membership with the caller's frozen read grant."""
        with self._lock:
            keys = self._owners.keys() & permitted
            return ImageOwners((key, self._owners[key]) for key in keys)

    def scores(self, query: Sequence[float], image_ids: Sequence[str]) -> ImageScores:
        """Compute exact cosine against pixels in batches without a quadratic matrix."""
        vector = np.asarray(query, dtype=np.float64)
        norm = np.linalg.norm(vector)
        if not np.isfinite(norm) or norm == 0 or vector.shape != (self.dimensions,):
            raise ValueError("Invalid visual retrieval vector.")
        vector = vector / norm
        results = ImageScores()
        for start in range(0, len(image_ids), 256):
            batch = self.vectors(image_ids[start:start + 256])
            if batch:
                matrix = np.asarray(list(batch.values()), dtype=np.float64)
                similarities = (matrix @ vector) / np.linalg.norm(matrix, axis=1)
                results.update(zip(batch, similarities.tolist(), strict=True))
        return results

    async def encode_pending(self, service: EmbeddingService, cancel: Event | None = None) -> None:
        """Network time has no SQLite transaction open. A single worker owns encoding."""
        if self.profile is None or self.profile != service.config.compiler_profile().identity():
            raise ValueError("The visual index belongs to a different embedding profile.")
        while True:
            if cancel is not None and cancel.is_set():
                raise asyncio.CancelledError
            with self._lock:
                if not self._pending:
                    self.available.clear()
                    return
                batch = list(islice(self._pending.values(), 4))
            vectors = await service.embed_images(batch, cancel=cancel)
            blobs: list[tuple[str, str, bytes]] = []
            for image, vector in zip(batch, vectors, strict=True):  # pm-lint: allow PM003 -- encoded rows in request order
                values = np.asarray(vector, dtype="<f2")
                if not np.isfinite(values).all() or not np.any(values != 0):
                    raise ValueError(f"Image {image.id} cannot be represented in FP16.")
                blobs.append((self.profile, image.id, values.tobytes()))
            # If another publisher holds the SQLite writer, retry only this
            # transaction. Cancellation leaves the durable occurrences intact.
            wait = PromptWriteWait("saving image embeddings", cancel)
            while True:
                try:
                    with closing(sqlite3.connect(self.uri, uri=True, timeout=0)) as db, db:
                        db.executemany("insert or replace into media_embeddings values (?,?,?)", blobs)
                    break
                except sqlite3.OperationalError as error:
                    await wait.wait(error)
            with self._lock:
                for image in batch:
                    self._ready.add(image.id)
                    del self._pending[image.id]

    def vectors(self, image_ids: Sequence[str]) -> ImageVectors:
        """Look up only the caller's authorized media. Pending images remain displayable."""
        found = ImageVectors()
        if not image_ids or self.profile is None:
            return found
        with closing(open_ghost_database(self.uri, uri=True)) as db:
            for start in range(0, len(image_ids), 400):
                group = image_ids[start:start + 400]
                slots = ",".join("?" * len(group))
                rows = db.execute(f"""select media_id, embedding from media_embeddings
                    where profile=? and media_id in ({slots})""", (self.profile, *group))
                for key, blob in rows:
                    found[key] = np.frombuffer(blob, dtype="<f2").tolist()
        return found
