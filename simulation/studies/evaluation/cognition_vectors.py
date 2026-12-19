"""Meter only newly worded development excerpts, after original CSM parity.

The campaign opts in per trial. Each cache key includes the full embedding
profile and exact UTF-8 bytes. Cache rows contain vectors and hashes, never
source text or credentials. A single SQLite writer prevents concurrent
arms from buying the same vector twice.
"""

from __future__ import annotations

from contextlib import closing
from hashlib import sha256
import sqlite3
from uuid import uuid4

from pydantic import BaseModel, TypeAdapter

from pm.memory.embeddings import EmbeddingReceipt, EmbeddingService, run_embedding_work, valid_vector
from pm.records.media import image_ids
from simulation.studies.contracts import Trial

from .contracts import save
from .cognition_state import MissingBoundary

type ExcerptVectors = dict[str, list[float]]  # pm-lint: allow PM004 -- exact excerpt text indexes its comparison vector


class VectorReceipt(BaseModel):
    model: str
    input_digests: list[str]
    purchased: list[str]
    posts: int
    provider: EmbeddingReceipt | None


def fill_vectors(trial: Trial, texts: list[str], vectors: ExcerptVectors) -> None:
    """Add missing vectors for one verified conversion. Never call another model or a media service."""
    cache = trial.embedding_cache
    if cache is None:
        raise MissingBoundary("A changed excerpt has no exact archived vector. Embeddings are disabled.")
    config = trial.config.embedding
    if any(image_ids(text) or len(text.encode("utf-8")) > 8000 for text in texts):
        raise MissingBoundary("The excerpt requires media or long-source processing beyond this replay.")
    profile = config.compiler_profile().model_dump_json()  # pm-lint: allow PM007 -- versioned, non-secret cache namespace
    prefix = profile.encode("utf-8") + b"\x00"
    keys = {text: sha256(prefix + text.encode("utf-8")).hexdigest() for text in texts if text not in vectors}
    receipt = VectorReceipt(
        model=config.model, input_digests=list(keys.values()), purchased=[], posts=0, provider=None
    )
    evidence = trial.output / "embeddings.json"
    if evidence.exists():
        # A previous attempt can have a bill even if the trial did not finish.
        evidence = trial.output / f"embeddings.{uuid4().hex}.json"
    cache.mkdir(parents=True, exist_ok=True)
    adapter = TypeAdapter(list[float])
    with closing(sqlite3.connect(cache / "vectors.db", timeout=120)) as db, db:
        db.execute("CREATE TABLE IF NOT EXISTS embeddings(digest TEXT PRIMARY KEY, vector BLOB NOT NULL)")
        db.execute("BEGIN IMMEDIATE")
        missing: list[str] = []
        for text, key in keys.items():
            row = db.execute("SELECT vector FROM embeddings WHERE digest=?", (key,)).fetchone()
            if row:
                vectors[text] = valid_vector(adapter.validate_json(row[0]), config.dimensions)
            else:
                missing.append(text)
        if missing:
            service = EmbeddingService(config)
            service.client.study_budget = trial.budget
            # These are already bounded, plain-text excerpts. The provider's
            # embeddings endpoint is the only permitted POST for this batch.
            try:
                fresh = run_embedding_work(service.request_vectors(missing, trial.stop))
                receipt.purchased = [keys[text] for text in missing]
            finally:
                receipt.posts = service.client.request_count
                receipt.provider = service.last_receipt
                save(evidence, receipt)
            for text, vector in zip(missing, fresh, strict=True):
                key = keys[text]
                db.execute("INSERT INTO embeddings VALUES (?,?)", (key, adapter.dump_json(vector)))
                vectors[text] = vector
        else:
            save(evidence, receipt)
