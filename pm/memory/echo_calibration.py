"""Fit one codelet repetition cutoff per embedding profile and labeled corpus.

The calibration unit is a same-speaker comparison. Score a threshold by the
mean of sensitivity and specificity, so a large pool of ordinary non-repeats
cannot win by suppressing every echo. Use stored precision for both operands.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np
from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from pm.memory.embeddings import EmbeddingService


CORPUS = Path(__file__).with_name("echo_calibration.json")
POLICY = "document-fp16-balanced-accuracy-v1"


class EchoTurn(BaseModel):
    id: int
    speaker: str = Field(min_length=1)
    text: str = Field(min_length=1)


class EchoPair(BaseModel):
    earlier_id: int
    current_id: int
    echo: bool


class EchoConversation(BaseModel):
    run: str
    turns: list[EchoTurn]
    pairs: list[EchoPair]


class EchoCorpus(BaseModel):
    schema_id: Literal["pm.echo-calibration.v2"]
    sources: list[EchoConversation]


class EchoCalibration(BaseModel):
    """The measured rule and the identity needed to reuse it after a fork."""

    profile: str
    model: str
    dimensions: int
    dataset_sha256: str
    policy: str
    threshold: float = Field(ge=-1, le=1, allow_inf_nan=False)
    balanced_accuracy: float = Field(ge=0, le=1)
    examples: int = Field(gt=0)

    def matches(self, service: EmbeddingService, digest: str) -> bool:
        return (self.profile == service.config.compiler_profile().identity()
                and self.dataset_sha256 == digest and self.policy == POLICY)


TextIndices = dict[str, int]


def corpus_bytes() -> bytes:
    """Keep calibration portable between LF and CRLF working trees."""
    return CORPUS.read_bytes().replace(b"\r\n", b"\n")


def dataset_digest() -> str:
    return hashlib.sha256(corpus_bytes()).hexdigest()


async def calibrate_echoes(service: EmbeddingService) -> EchoCalibration:
    """Embed distinct raw utterances once. Only reviewed comparisons vote."""
    raw = corpus_bytes()
    corpus = EchoCorpus.model_validate_json(raw)
    indices = TextIndices()
    earlier: list[int] = []
    current: list[int] = []
    labels: list[bool] = []
    for source in corpus.sources:
        turns = dict((turn.id, turn) for turn in source.turns)
        if len(turns) != len(source.turns):  # pm-lint: allow PM005 -- dialogue IDs are unique inside one source
            raise ValueError(f"Duplicate dialogue ID in {source.run}.")
        seen: set[tuple[int, int]] = set()
        for pair in source.pairs:
            left, right = turns[pair.earlier_id], turns[pair.current_id]
            edge = (left.id, right.id)
            if (edge in seen or left.id >= right.id or left.speaker != right.speaker
                    or left.text == right.text):
                raise ValueError(f"Invalid calibration comparison in {source.run} {edge}.")
            seen.add(edge)
            earlier.append(indices.setdefault(left.text, len(indices)))
            current.append(indices.setdefault(right.text, len(indices)))
            labels.append(pair.echo)

    texts = list(indices)
    vectors = np.empty((len(texts), service.dimensions), dtype=np.float64)
    for start in range(0, len(texts), 32):
        rows = await service.embed_many(texts[start:start + 32])
        vectors[start:start + 32] = np.asarray(rows, dtype="<f2")
    norms = np.linalg.norm(vectors, axis=1)
    if not np.all(np.isfinite(norms) & (norms > 0)):
        raise ValueError("The encoder produced an invalid FP16 utterance vector.")
    vectors /= norms[:, None]
    scores = np.einsum("ij,ij->i", vectors[earlier], vectors[current])
    positives = sum(labels)
    negatives = len(labels) - positives
    if not positives or not negatives:
        raise ValueError("Calibration requires both repeated and distinct utterances.")

    # Descending order visits the more selective threshold first on a tie.
    order = np.argsort(-scores)
    ordered = scores[order]
    boundaries = np.flatnonzero(ordered[:-1] > ordered[1:])
    if not len(boundaries):
        raise ValueError("The encoder cannot separate any labeled dialogue pairs.")
    true_hits = np.cumsum(np.asarray(labels)[order])[boundaries]
    false_hits = boundaries + 1 - true_hits
    best = int(np.argmax(true_hits * negatives - false_hits * positives))
    cut = boundaries[best]
    threshold = float((ordered[cut] + ordered[cut + 1]) / 2)
    accuracy = float((true_hits[best] / positives + 1 - false_hits[best] / negatives) / 2)
    if accuracy <= 0.5:
        raise ValueError("Echo scores do not distinguish repeats from ordinary dialogue.")
    return EchoCalibration(profile=service.config.compiler_profile().identity(), model=service.config.model,
                           dimensions=service.dimensions, dataset_sha256=hashlib.sha256(raw).hexdigest(),
                           policy=POLICY, threshold=threshold, balanced_accuracy=accuracy, examples=len(labels))
