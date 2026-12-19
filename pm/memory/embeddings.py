"""Encode text and pixels independently in the same searchable vector space."""
from __future__ import annotations


import asyncio
import logging
import math
from dataclasses import dataclass
from itertools import combinations
from collections.abc import Callable, Coroutine, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any, TypedDict, TypeVar

from pm.records.base import RecordBase
from pm.memory.vector_index import RecordVectors, VectorIndex
from threading import Event
from urllib.parse import urlsplit, urlunsplit

import httpx
from pydantic import BaseModel, ConfigDict, JsonValue

from pm.llm.http_client import JsonClient, ModelError, ModelRequestRejected, cancellable, EndpointRetry
from pm.llm.config import Connection, EmbeddingConfig
from pm.llm.workflow_sessions import serving_context
from pm.records.media import IMAGE_TAG, RecordImage, alt_text_view, image_ids, media_lookup


# A token cannot represent less than one UTF-8 byte. Inputs below this byte
# length cannot fill a practical serving context, so they skip the tokenizer
# probe. Servers with a context below this size are not supported targets.
_SHORT_TEXT_BYTES = 128

# The startup probe. Five plain sentences separate a working encoder from a
# broken one. The first two say the same thing, so a real encoder must score
# that pair far above the unrelated pairs.
SMOKE_TEST_TEXTS: tuple[str, ...] = (
    "The cat sat on the mat near the window.",
    "A small feline rested beside the open window.",
    "Quantum chromodynamics binds quarks inside a proton.",
    "She folded the laundry and put it away.",
    "The referee sent off the striker in the sixty-third minute.",
)
SMOKE_PARAPHRASE_PAIR = (0, 1)
# Unrelated sentences must not look alike. A mean above this bound means the
# endpoint returns one shared direction for every text. The failed run of
# 2026-10-24 measured 0.93 here.
SMOKE_MAX_UNRELATED_MEAN = 0.60
SMOKE_MAX_UNRELATED_SINGLE = 0.85
# A real encoder must also separate the paraphrase pair. A small margin is the
# random-vector case: the vectors carry no meaning.
SMOKE_MIN_PARAPHRASE_MARGIN = 0.05
# The length of the mean of the unit probe vectors. One shared component keeps
# this near 1.0, because all the vectors point the same way. The failed run of
# 2026-10-24 measured 0.97 here. Qwen3-Embedding-0.6B measures 0.68.
SMOKE_MAX_MEAN_VECTOR_NORM = 0.90


class EmbeddingQualityError(RuntimeError):
    """The endpoint returns vectors that cannot support similarity work.

    Store vectors are durable and every similarity rule reads them, so the
    runtime stops before it writes one.
    """


def embedding_text(text: str) -> str:
    """Return the text that is embedded for ``text``: each image tag becomes its alt text.

    The base64 data of an image is never embedded. A tag whose image has no
    alt text yet reads ``[image: no description yet]``; ``embed`` completes
    the alt text first, so a stored vector always uses the description.
    """
    return alt_text_view(text) if image_ids(text) else text


def valid_vector[V: Sequence[float]](vector: V, dimensions: int) -> V:
    if len(vector) != dimensions:
        raise ValueError("The embedding dimension does not match the configured model.")
    if any(isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) for value in vector):
        raise ValueError("The embedding contains invalid vector values.")
    if math.hypot(*vector) == 0:
        raise ValueError("A zero vector cannot be used for cosine similarity.")
    return vector


def cosine_similarity(left: list[float], right: list[float]) -> float:
    valid_vector(left, len(right))
    valid_vector(right, len(left))
    left_norm, right_norm = math.hypot(*left), math.hypot(*right)
    return math.fsum((a / left_norm) * (b / right_norm) for a, b in zip(left, right))


def embedding_quality_report(vectors: list[list[float]]) -> dict[str, float]:
    """Measure how far apart the vectors of one :data:`SMOKE_TEST_TEXTS` batch are.

    ``unrelated_mean``, ``unrelated_min``, and ``unrelated_max`` cover every
    pair except the paraphrase pair. ``margin`` is the paraphrase cosine minus
    the unrelated mean. ``mean_vector_norm`` is the length of the mean of the
    unit vectors, so it measures one shared direction rather than length.
    """
    if len(vectors) != len(SMOKE_TEST_TEXTS):
        raise ValueError(f"the quality probe needs {len(SMOKE_TEST_TEXTS)} vectors, got {len(vectors)}")
    unrelated: list[float] = []
    paraphrase = 0.0
    for left, right in combinations(range(len(vectors)), 2):
        score = cosine_similarity(vectors[left], vectors[right])
        if (left, right) == SMOKE_PARAPHRASE_PAIR:
            paraphrase = score
        else:
            unrelated.append(score)
    mean = math.fsum(unrelated) / len(unrelated)
    # Cosine ignores length, so the shared-direction measure must too. It runs
    # on unit vectors, and stays comparable across servers that do not return
    # normalized vectors.
    units = [[value / math.hypot(*vector) for value in vector] for vector in vectors]
    average = [math.fsum(column) / len(units) for column in zip(*units, strict=True)]
    return {
        "unrelated_mean": mean,
        "unrelated_min": min(unrelated),
        "unrelated_max": max(unrelated),
        "paraphrase": paraphrase,
        "margin": paraphrase - mean,
        "mean_vector_norm": math.hypot(*average),
    }


def check_embedding_quality(vectors: list[list[float]], *, model: str = "", dimensions: int = 0) -> dict[str, float]:
    """Return :func:`embedding_quality_report`, or raise :class:`EmbeddingQualityError`.

    The failure this catches is a degenerate endpoint: every text scores about
    0.9 against every other text, so all memories look alike and every merge,
    retrieval, and clustering rule quietly misfires. The error text carries
    the numbers and the settings, because the operator has to fix the server.
    """
    report = embedding_quality_report(vectors)
    problems = []
    if report["unrelated_mean"] > SMOKE_MAX_UNRELATED_MEAN:
        problems.append(f"unrelated sentences average {report['unrelated_mean']:.3f} cosine, over the "
                        f"{SMOKE_MAX_UNRELATED_MEAN:.2f} limit: every text looks like every other text")
    if report["unrelated_max"] > SMOKE_MAX_UNRELATED_SINGLE:
        problems.append(f"one unrelated pair reaches {report['unrelated_max']:.3f} cosine, over the "
                        f"{SMOKE_MAX_UNRELATED_SINGLE:.2f} limit")
    if report["margin"] < SMOKE_MIN_PARAPHRASE_MARGIN:
        problems.append(f"the paraphrase pair scores {report['paraphrase']:.3f}, only "
                        f"{report['margin']:.3f} above the unrelated mean, under the "
                        f"{SMOKE_MIN_PARAPHRASE_MARGIN:.2f} margin: the vectors carry no meaning")
    if report["mean_vector_norm"] > SMOKE_MAX_MEAN_VECTOR_NORM:
        problems.append(f"the batch mean vector keeps {report['mean_vector_norm']:.3f} of unit length, over "
                        f"the {SMOKE_MAX_MEAN_VECTOR_NORM:.2f} limit: one shared direction dominates")
    if not problems:
        return report
    raise EmbeddingQualityError(
        f"Embedding quality check failed for model '{model}' at {dimensions} dimensions with "
        f"{len(SMOKE_TEST_TEXTS)} probe sentences:\n"
        + "\n".join(f"  - {problem}" for problem in problems)
        + "\n  report: " + ", ".join(f"{key}={value:.4f}" for key, value in report.items())
        + "\nThe embedding endpoint must be fixed before this runtime starts. Store vectors are"
        " durable, so it refuses to write them. Usual causes: the served checkpoint lost its"
        " sentence-embedding head (a GGUF converted without --sentence-transformers-dense-modules),"
        " or a --pooling setting that does not match the model."
    )


class EmbeddingFitReceipt(TypedDict):
    context_window: int | None
    context_source: str | None
    original_tokens: int | None
    input_tokens: int | None
    truncated: bool


@dataclass(slots=True)
class TokenizerRoute:
    available: bool = True


async def fit_embedding_text(connection: Connection, text: str, cancel: Event | None = None, *,
                             live_test: bool = False, route: TokenizerRoute | None = None) -> tuple[str, EmbeddingFitReceipt]:
    """Cut text to the serving context before an embedding request.

    llama.cpp rejects an embedding when the tokenized input is larger than
    ``n_ctx``. The server's own tokenizer decides the length, so the count
    matches inference. A server can add special tokens around the input; the
    raw prefix keeps only the tokens that belong to the caller's text.

    The return value is the text to send and a receipt with the discovered
    context, original count, sent count, and truncation flag. If the endpoint
    has no serving context or tokenizer route, the text stays unchanged. A
    transport or protocol failure raises ModelError without prompt text.
    A silent endpoint is waited out: the tokenizer requests repeat every 30
    seconds until the endpoint answers. ``live_test=True`` keeps the fail-fast
    error for diagnostics and tests.
    """
    try:
        context_cancel = cancel if cancel is not None else Event()
        context, source = await serving_context(connection, context_cancel, live_test=live_test)
    except ModelError:
        return text, {"context_window": None, "context_source": None,
                      "original_tokens": None, "input_tokens": None, "truncated": False}
    parts = urlsplit(connection.base_url)
    root = urlunsplit((parts.scheme, parts.netloc, parts.path.removesuffix("/v1"), "", ""))
    key = connection.api_key.get_secret_value()
    headers = {"Authorization": "Bearer " + key} if key else {}
    async def count_with_server() -> tuple[str, EmbeddingFitReceipt]:
        """Ask the endpoint for its own token count and clipped text. Retried until it answers."""
        try:
            async with httpx.AsyncClient(timeout=10) as client:
                special = await cancellable(client.post(root + "/tokenize", headers=headers, json={
                    "content": text, "add_special": True, "parse_special": True}), cancel)
                if special.status_code in {404, 405, 501}:
                    if route is not None:
                        route.available = False
                    return text, {"context_window": context, "context_source": source,
                                  "original_tokens": None, "input_tokens": None, "truncated": False}
                special.raise_for_status()
                special_tokens = special.json()["tokens"]
                if not isinstance(special_tokens, list):
                    raise ValueError("Invalid token sequence.")
                if len(special_tokens) <= context:
                    return text, {"context_window": context, "context_source": source,
                                  "original_tokens": len(special_tokens),
                                  "input_tokens": len(special_tokens), "truncated": False}
                raw = await cancellable(client.post(root + "/tokenize", headers=headers, json={
                    "content": text, "add_special": False, "parse_special": True}), cancel)
                raw.raise_for_status()
                raw_tokens = raw.json()["tokens"]
                if not isinstance(raw_tokens, list) or any(type(token) is not int for token in raw_tokens):
                    raise ValueError("Invalid token sequence.")
                keep = context - (len(special_tokens) - len(raw_tokens))
                if keep <= 0:
                    raise ValueError("The serving context cannot hold embedding input.")
                response = await cancellable(client.post(root + "/detokenize", headers=headers,
                    json={"tokens": raw_tokens[:keep]}), cancel)
                response.raise_for_status()
                clipped = response.json()["content"]
                if not isinstance(clipped, str):
                    raise ValueError("Invalid detokenized text.")
        except (httpx.HTTPError, ValueError, KeyError, TypeError):
            raise ModelError("Embedding context fit failed. Check the selected embedding endpoint and tokenizer.") from None
        return clipped, {"context_window": context, "context_source": source,
                         "original_tokens": len(special_tokens), "input_tokens": keep, "truncated": True}

    retry = EndpointRetry(f"Embedding token count at {connection.base_url}", cancel, live_test=live_test)
    while True:
        try:
            return await count_with_server()
        except (ModelError, httpx.HTTPError) as error:
            await retry.wait(error)


class EmbeddingRow(BaseModel):
    model_config = ConfigDict(strict=True)
    index: int
    embedding: list[float]


class EmbeddingResponse(BaseModel):
    model: str
    data: list[EmbeddingRow]

    def ordered_vectors(self, count: int, config: EmbeddingConfig) -> list[list[float]]:
        if self.model not in (config.model, config.response_model):
            raise ValueError("Unexpected embedding model.")
        rows = {row.index: row for row in self.data}
        if len(self.data) != count or set(rows) != set(range(count)):
            raise ValueError("The embedding response contains incomplete or duplicate indices.")
        return [valid_vector(rows[index].embedding, config.dimensions) for index in range(count)]


class EmbeddingUsage(BaseModel):
    total_tokens: int | None = None
    cost: float | None = None


class EmbeddingReceipt(BaseModel):
    """Non-secret provider receipt for a metered batch. Missing usage stays unknown."""
    id: str | None = None
    model: str
    usage: EmbeddingUsage | None = None


def parse_embedding_response(response: dict[str, JsonValue], config: EmbeddingConfig) -> list[float]:
    """Read a single provider vector and validate its configured model alias."""
    try:
        return EmbeddingResponse.model_validate(response).ordered_vectors(1, config)[0]
    except ValueError as error:
        raise ModelError("The embedding service returned incompatible vector data.") from error


@dataclass
class IndexPlan:
    hits: list[int]
    missing: list[int]


def document_text(record: RecordBase) -> str:
    """Camera pixels have their own index. Avoid a caption request per live frame."""
    if record.metadata.get("kind") == "visual_observation":
        return IMAGE_TAG.sub("", record.content).strip() or "Camera observation"
    return record.content or record.get_story_element()


class EmbeddingService:
    """The one embedding endpoint of a run. Records own the vectors it returns."""

    def __init__(self, config: EmbeddingConfig, *, live_test: bool = False) -> None:
        self.config = config
        self.client = JsonClient(config.resolve(), live_test=live_test)
        self.dimensions = config.dimensions
        self.tokenizer_route = TokenizerRoute()
        self.last_response_model: str | None = None
        self.last_receipt: EmbeddingReceipt | None = None

    async def embed(self, text: str, *, cancel: Event | None = None) -> list[float]:
        """Embed text without a cache. Complete image alt text before inference.

        The caller stores record vectors on their knoxels. Query vectors are
        temporary. Provider errors and cancellation propagate.
        """
        return (await self.embed_many([text], cancel=cancel))[0]

    async def embed_many(self, texts: list[str], *, cancel: Event | None = None) -> list[list[float]]:
        """Embed a batch in input order. Complete image descriptions before inference."""
        if not texts:
            return []
        if cancel is not None and cancel.is_set():
            raise asyncio.CancelledError
        ids = [key for text in texts for key in image_ids(text)]
        if ids:
            lookup = media_lookup()
            if lookup is not None:
                await lookup.complete_alt_text(ids, cancel=cancel)
            texts = [embedding_text(text) for text in texts]
        inputs: list[str] = []
        for text in texts:
            if self.tokenizer_route.available and len(text.encode("utf-8")) > _SHORT_TEXT_BYTES:
                text, _ = await fit_embedding_text(self.client.connection, text, cancel,
                                                   live_test=self.client.live_test, route=self.tokenizer_route)
            inputs.append(text)
        try:
            return await self.request_vectors(inputs, cancel)
        except ModelRequestRejected as error:
            if error.status_code != 400 or len(inputs) == 1:
                raise
            # An OpenRouter backend rejected a valid multi-input request during a body
            # milestone. Each embedding is independent. Keep every input in order.
            logging.getLogger(__name__).warning("Embedding batch of %d rejected (HTTP 400). Sending each input separately.", len(inputs))
            vectors: list[list[float]] = []
            for text in inputs:
                vectors.extend(await self.request_vectors([text], cancel))
            return vectors

    async def check_image_support(self) -> None:
        """Check the encoder before converting a ghost with a new profile.

        A text-only endpoint can accept a media object but ignore the bytes.
        Two plain color swatches should then return the same stored vector.
        """
        from io import BytesIO
        from PIL import Image
        import numpy as np
        from pm.records.media import image_from_bytes

        swatches: list[RecordImage] = []
        for color in ("red", "blue"):
            buffer = BytesIO()
            Image.new("RGB", (96, 96), color).save(buffer, format="PNG")
            swatches.append(image_from_bytes(buffer.getvalue()))
        vectors = np.asarray(await self.embed_images(swatches), dtype="<f2").astype(np.float64)
        norms = np.linalg.norm(vectors, axis=1)
        if (not np.all(np.isfinite(norms) & (norms > 0))
                or np.allclose(vectors[0] / norms[0], vectors[1] / norms[1])):
            raise EmbeddingQualityError("The configured embedding endpoint did not distinguish different pictures.")

    async def embed_images(self, images: Sequence[RecordImage], *, cancel: Event | None = None,
                           max_edge: int = 1024) -> list[list[float]]:
        """One pixel document per image. Keep the original in memory, bound network input."""
        from pm.context_render.images import preview_image
        if not images:
            return []
        inputs: list[JsonValue] = []
        for image in images:
            if not image.data_b64:
                raise ValueError(f"Image {image.id} has no bytes to encode.")
            picture = preview_image(image, max_edge)
            inputs.append({"content": [{"type": "image_url", "image_url": {"url": picture.data_url()}}]})
        try:
            return await self.request_vectors(inputs, cancel)
        except ModelRequestRejected as error:
            if error.status_code == 413 and len(images) == 1 and max_edge > 256:
                return await self.embed_images(images, cancel=cancel, max_edge=max_edge // 2)
            if error.status_code not in {400, 413} or len(images) == 1:
                raise
            vectors: list[list[float]] = []
            for image in images:
                vectors.extend(await self.embed_images([image], cancel=cancel))
            return vectors

    async def query_vector(self, text: str, *, cancel: Event | None = None) -> list[float]:
        """Use the retrieval instruction for text-to-document search only."""
        text = embedding_text(text)
        if self.tokenizer_route.available and len(text.encode("utf-8")) > _SHORT_TEXT_BYTES:
            text, _ = await fit_embedding_text(self.client.connection, text, cancel,
                                               live_test=self.client.live_test, route=self.tokenizer_route)
        return (await self.request_vectors([text], cancel, query=True))[0]

    async def request_vectors(self, inputs: Sequence[JsonValue], cancel: Event | None, *, query: bool = False) -> list[list[float]]:
        """Validate the provider's batch indices and dimensions, including single images."""
        batch = list(inputs)
        payload: dict[str, JsonValue] = {  # pm-lint: allow PM004 -- embedding provider wire payload
            "model": self.client.connection.model, "input": inputs[0] if len(inputs) == 1 and isinstance(inputs[0], str) else batch,
            "encoding_format": "float"}
        if "pplx-embed-v2" in self.config.model:
            payload["input_type"] = "query" if query else "document"
        response = await self.client.request("POST", "embeddings", payload=payload, cancel=cancel)
        try:
            parsed = EmbeddingResponse.model_validate(response)
            vectors = parsed.ordered_vectors(len(inputs), self.config)
        except ValueError as error:
            raise ModelError("The embedding service returned incompatible vector data.") from error
        self.last_response_model = parsed.model
        if self.client.study_budget is not None:
            self.last_receipt = EmbeddingReceipt.model_validate(response)
        return vectors

    async def smoke_test(self) -> dict[str, float]:
        """Embed the fixed probe sentences and check that they stay separable.

        Returns the quality report. Raises :class:`EmbeddingQualityError` when
        the endpoint returns vectors that cannot support retrieval, merging,
        or clustering. Each call sends real requests, so callers run it once
        per process, before any stored vector is written.
        """
        vectors = await self.embed_many(list(SMOKE_TEST_TEXTS))
        return check_embedding_quality(vectors, model=self.config.model, dimensions=self.dimensions)

    def inspect_index(self, records: Mapping[int, RecordBase],
                      index: VectorIndex | None = None) -> IndexPlan:
        """Split records into those that have a vector and those that do not.

        Pass ``index`` when the records may come from disk. A body loaded from the
        character database carries no vector of its own, so its vector is the one
        stored in the index; without ``index`` only the vector held in this process
        counts. This method performs no network work.
        """
        stored = index.ids.intersection(records) if index is not None else set()
        hits: list[int] = []
        missing: list[int] = []
        for key in records:
            if key in stored or records[key].embedding:
                hits.append(key)
            else:
                missing.append(key)
        return IndexPlan(hits=hits, missing=missing)

    async def record_embedding(self, record: RecordBase, *, cancel: Event | None = None) -> list[float]:
        """Return the record's vector. A missing vector is stored and auto-indexed."""
        if record.embedding_model in ("", self.config.model):
            if record.embedding:
                return record.embedding
            if record._committed and record._owner is not None:
                stored = record._owner.stored_vector(record.id)
                if stored:
                    return stored
        vector = await self.embed(document_text(record), cancel=cancel)
        record.set_embedding(vector, self.config.model)
        return record.embedding

    async def prepare_index(self, records: Mapping[int, RecordBase], *, cancel: Event | None = None,
                            progress: Callable[[int, int], None] | None = None,
                            index: VectorIndex | None = None) -> IndexPlan:
        """Embed missing or stale records while leaving valid SQLite rows untouched."""
        plan = self.inspect_index(records, index)
        missing = list(plan.missing)
        hits: list[int] = []
        for key in plan.hits:
            record = records[key]
            if (record.embedding_model and record.embedding_model != self.config.model
                    or record.embedding and len(record.embedding) != self.dimensions):
                missing.append(key)
            else:
                hits.append(key)
                if record.embedding and not record.embedding_model:
                    record.embedding_model = self.config.model
        completed = len(hits)
        if progress is not None:
            progress(completed, len(records))
        gate = asyncio.Semaphore(4)

        async def one(keys: list[int]) -> None:
            nonlocal completed
            async with gate:
                vectors = await self.embed_many([document_text(records[key]) for key in keys],
                                                cancel=cancel)
                for key, vector in zip(keys, vectors, strict=True):
                    records[key].set_embedding(vector, self.config.model)
                completed += len(keys)
                if progress is not None:
                    progress(completed, len(records))

        tasks = [asyncio.create_task(one(missing[start:start + 32])) for start in range(0, len(missing), 32)]
        try:
            await asyncio.gather(*tasks)
        finally:
            # Stop unfinished requests before a caller can save or discard this work.
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
        return IndexPlan(hits=list(records), missing=[])

    async def encode_stored_records(self, records: Mapping[int, RecordBase], keys: Sequence[int],
                                    index: VectorIndex, *, cancel: Event | None = None) -> None:
        for start in range(0, len(keys), 32):
            group = [records[key] for key in keys[start:start + 32]]
            texts = [document_text(record) for record in group]
            vectors = await self.embed_many(texts, cancel=cancel)
            by_id: RecordVectors = {record.id: vector for record, vector in zip(group, vectors, strict=True)}
            index.replace_stored_vectors(by_id, self.config.model)
            for record in group:
                record.use_stored_embedding(self.config.model)

    async def search(self, query: str | list[float], records: dict[int, RecordBase], *, cancel: Event | None = None,
                     index: VectorIndex | None = None) -> list[tuple[int, float]]:
        """Search stored record vectors with SQLite after embedding missing records."""
        if not records:
            return []
        if index is not None and index.path is not None:
            missing = index.require_encoding(records, self.config.model, self.dimensions)
            if missing:
                await self.encode_stored_records(records, missing, index, cancel=cancel)
            query_vector = await self.query_vector(query, cancel=cancel) if isinstance(query, str) else query
            ranked = index.search(query_vector, records)
            if index.visual.profile != self.config.compiler_profile().identity():
                return ranked
            owners = index.visual.owners(records)
            if not owners:
                return ranked
            # A record may match through its text or any one of its original images.
            ids = list(dict.fromkeys(key for images in owners.values() for key in images))
            visual_scores = index.visual.scores(query_vector, ids)
            scores = dict(ranked)
            for record_id, images in owners.items():
                for key in images:
                    if key in visual_scores:
                        scores[record_id] = max(scores[record_id], visual_scores[key])
            ordered = sorted((-score, key) for key, score in scores.items())
            return [(key, scores[key]) for _, key in ordered]
        await self.prepare_index(records, cancel=cancel)
        # Historical grants can include versions outside the live head index.
        # Keep their vectors in a private index so model changes stay isolated.
        if index is None or not set(records).issubset(index.ids):
            index = VectorIndex()
            index.rebuild(records.values())
        if isinstance(query, str):
            # A symmetric encoder can reuse an identical stored document.
            known = None
            if "pplx-embed-v2" not in self.config.model:
                known = next((record.embedding for record in records.values() if record.content == query), None)
            query_vector = known or await self.query_vector(query, cancel=cancel)
        else:
            query_vector = query
        return index.search(query_vector, records)


T = TypeVar("T")


def run_embedding_work(work: Coroutine[Any, Any, T]) -> T:
    """Run embedding work from a synchronous host, including hosts with an active event loop."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(work)
    with ThreadPoolExecutor(max_workers=1) as worker:
        return worker.submit(asyncio.run, work).result()
