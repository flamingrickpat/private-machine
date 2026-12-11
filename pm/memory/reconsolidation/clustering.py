"""Build topic partitions from a bounded window of authorized event embeddings.

SciPy builds one average-linkage tree from checked condensed cosine distances.
The episode policy compares distinct admissible cuts, coarser first. Session
boundaries, smoothing and chronological chunking remain owned by reconsolidation.
Tied distances follow the locked SciPy implementation's merge order.
"""
from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray
from scipy.cluster.hierarchy import cut_tree, linkage
from scipy.spatial.distance import squareform
# The third-party stubs leave sparse matrices and user-supplied metric callbacks untyped.
# These calls use dense float64 input and the library's named precomputed metric.
from sklearn.metrics import silhouette_score  # pyright: ignore[reportUnknownVariableType]
from sklearn.metrics.pairwise import cosine_similarity  # pyright: ignore[reportUnknownVariableType]
from pydantic import BaseModel

class Merge(BaseModel):
    """One merge of the dendrogram: clusters ``left`` and ``right`` form ``merged``.

    Leaf clusters have the ids ``0..n-1``. Merged clusters get the ids
    ``n, n+1, ...`` in creation order.
    """

    distance: float = 0.0
    left: int = 0
    right: int = 0
    merged: int = 0


def _vectors(vectors: Sequence[Sequence[float]]) -> NDArray[np.float64]:
    matrix = np.asarray(vectors, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[1] == 0 or not np.isfinite(matrix).all():
        raise ValueError("Embedding rows must have the same positive dimension and contain finite values.")
    return matrix


def _distances(distances: Sequence[Sequence[float]]) -> NDArray[np.float64]:
    matrix = np.asarray(distances, dtype=np.float64)
    if not len(distances):
        return np.empty((0, 0), dtype=np.float64)
    if matrix.shape != (len(distances), len(distances)) or not np.isfinite(matrix).all():
        raise ValueError("Expected a finite square distance matrix.")
    if np.any(matrix < 0) or not np.array_equal(matrix, matrix.T) or np.any(matrix.diagonal() != 0):
        raise ValueError("Distances must be nonnegative and symmetric with a zero diagonal.")
    return matrix


def cosine_distances(vectors: Sequence[Sequence[float]]) -> list[list[float]]:
    """One minus cosine similarity. Zero vectors have unit distance to every other row."""
    if len(vectors) == 0:
        return []
    matrix = _vectors(vectors)
    similarities = cosine_similarity(matrix)
    distances = 1.0 - np.clip((similarities + similarities.T) / 2.0, -1.0, 1.0)
    np.fill_diagonal(distances, 0.0)
    return distances.tolist()


def contextual_embeddings(vectors: Sequence[Sequence[float]], tokens: Sequence[int], window: int,
                          sessions: Sequence[int] | None = None) -> list[list[float]]:
    """Blend each vector with up to ``window`` neighbors on each side.

    Port of ``_compute_contextual_embeddings``. The own vector has the weight
    ``log(1 + tokens)``. A neighbor at index distance ``d`` has the weight
    ``log(1 + tokens) / (1 + d)``. The result is the weighted mean.

    ``sessions`` holds a session number for each event. New in the port: a
    neighbor in another session does not count, because a long silence
    usually ends a topic. Without ``sessions`` all events share one session.
    """
    size = len(vectors)
    if len(tokens) != size or sessions is not None and len(sessions) != size or window < 0:
        raise ValueError("Each event requires a token count and session, and a nonnegative neighbor window.")
    if size:
        _vectors(vectors)
    result: list[list[float]] = []
    for i in range(size):
        weight = math.log(1 + max(1, tokens[i]))
        combined = [value * weight for value in vectors[i]]
        total = weight
        for j in range(max(0, i - window), min(size, i + window + 1)):
            if j == i or (sessions is not None and sessions[j] != sessions[i]):
                continue
            neighbor = math.log(1 + max(1, tokens[j])) / (1 + abs(i - j))
            combined = [value + neighbor * other for value, other in zip(combined, vectors[j])]
            total += neighbor
        result.append([value / total for value in combined])
    return result


def average_linkage(distances: Sequence[Sequence[float]]) -> list[Merge]:
    """Compute one SciPy average-linkage tree with leaves numbered by event order."""
    matrix = _distances(distances)
    if len(matrix) < 2:
        return []
    tree = linkage(squareform(matrix, checks=True), method="average")
    return [Merge(left=int(row[0]), right=int(row[1]), merged=len(matrix) + i, distance=float(row[2]))
            for i, row in enumerate(tree)]


def cut(merges: Sequence[Merge], size: int, threshold: float) -> list[int]:
    """Apply strictly lower merges, then label clusters in first-event order."""
    if size < 0 or len(merges) != max(0, size - 1):
        raise ValueError("The merge list does not describe a tree of the requested size.")
    if size <= 1:
        return [0] * size
    counts = [1] * (2 * size - 1)
    tree = np.empty((size - 1, 4), dtype=np.float64)
    for index, merge in enumerate(merges):
        if merge.merged != size + index or not 0 <= merge.left < merge.merged or not 0 <= merge.right < merge.merged:
            raise ValueError(f"Invalid children or parent at merge {index}.")
        counts[merge.merged] = counts[merge.left] + counts[merge.right]
        tree[index] = (merge.left, merge.right, merge.distance, counts[merge.merged])
    labels = cut_tree(tree, height=[threshold])
    return labels[:, 0].tolist()


def silhouette(distances: Sequence[Sequence[float]], labels: Sequence[int]) -> float:
    """Score a proper partition; the historical all-singleton diagnostic has value zero."""
    matrix = _distances(distances)
    if len(labels) != len(matrix) or not len(labels):
        raise ValueError("Expected one cluster label per event in a nonempty window.")
    if len(set(labels)) == len(labels):
        return 0.0
    return float(silhouette_score(matrix, labels, metric="precomputed"))


def allowed_cluster_counts(size: int) -> range:
    """Return the cluster counts that the old code accepted for ``size`` events.

    The old rule was ``max(2, n // 20) < k < min(n, n // 8)``, so there are
    on average 8 to 20 events per topic.
    """
    return range(max(2, size // 20) + 1, min(size, size // 8))


def optimal_labels(distances: Sequence[Sequence[float]], fallback: Sequence[int] | None = None) -> list[int]:
    """Score distinct admissible partitions. The first possible window has 32 events."""
    matrix = _distances(distances)
    size = len(matrix)
    if fallback is not None and len(fallback) != size:
        raise ValueError("Fallback labels must cover the entire event window.")
    best = list(fallback) if fallback is not None else [0] * size
    allowed = allowed_cluster_counts(size)
    if not allowed:
        return best
    tree = linkage(squareform(matrix, checks=True), method="average")
    # searchsorted(left) excludes equality. Request only distinct admissible
    # counts from the same tree; each count has one partition.
    thresholds = np.arange(100, 9, -1) / 100
    counts = size - np.searchsorted(tree[:, 2], thresholds, side="left")
    choices = sorted({int(count) for count in counts if count in allowed})
    if not choices:
        return best
    partitions = cut_tree(tree, n_clusters=choices)
    best_score = -math.inf
    for column in range(len(choices)):
        labels = partitions[:, column]
        score = float(silhouette_score(matrix, labels, metric="precomputed"))
        if score > best_score:
            best_score = score
            best = labels.tolist()
    return best


def smooth_labels(labels: Sequence[int]) -> list[int]:
    """Give a single event between two equal labels the label of its neighbors."""
    result = list(labels)
    for i in range(1, len(result) - 1):
        if result[i] != result[i - 1] and result[i] != result[i + 1] and result[i - 1] == result[i + 1]:
            result[i] = result[i - 1]
    return result


def split_block(items: Sequence[int], min_size: int) -> list[list[int]]:
    """Split a block into chunks of at least ``min_size`` items, in order.

    Port of ``split_block_keep_order``. A block shorter than twice the
    minimum stays whole. The remainder spreads over the first chunks.
    """
    count = len(items)
    if count < 2 * min_size:
        return [list(items)]
    chunks = count // min_size
    sizes = [min_size] * chunks
    for index in range(count - min_size * chunks):
        sizes[index % chunks] += 1
    result: list[list[int]] = []
    start = 0
    for chunk_size in sizes:
        result.append(list(items[start:start + chunk_size]))
        start += chunk_size
    return result


def topic_blocks(labels: Sequence[int], min_size: int, sessions: Sequence[int] | None = None) -> list[list[int]]:
    """Return consecutive runs of equal labels as index blocks.

    Port of ``cluster_blocks_with_min_size``. Each run is split with
    :func:`split_block`. New in the port: a run also ends where the session
    number changes, so one episode never spans a long silence.
    """
    result: list[list[int]] = []
    run: list[int] = []
    for index, label in enumerate(labels):
        new_session = sessions is not None and run and sessions[run[-1]] != sessions[index]
        if run and (labels[run[-1]] != label or new_session):
            result.extend(split_block(run, min_size))
            run = []
        run.append(index)
    if run:
        result.extend(split_block(run, min_size))
    return result


__all__ = ["Merge", "allowed_cluster_counts", "average_linkage", "contextual_embeddings", "cosine_distances",
           "cut", "optimal_labels", "silhouette", "smooth_labels", "split_block", "topic_blocks"]
