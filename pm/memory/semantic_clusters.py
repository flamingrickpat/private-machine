"""Group a bounded set of knoxel or media vectors for one retrieval decision.

Use the same cosine geometry and average linkage as episode formation. Here
the records are ranked candidates, so temporal smoothing and minimum episode
length would join unrelated memories. Score only cuts between distinct heights.
"""
from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from scipy.cluster.hierarchy import cut_tree, linkage
from scipy.spatial.distance import squareform

from pm.memory.reconsolidation.clustering import cosine_distances, silhouette


type RankedVectors[Key] = Mapping[Key, list[float]]
type Partition[Key] = dict[int, list[Key]]


def semantic_clusters[Key](vectors: RankedVectors[Key], *, indistinguishable_distance: float = 0.0,
                           compare_leaders: bool = False) -> list[list[Key]]:
    """Keep groups in input priority order and retain the best match first.

    Two different retrieval goals can nominate the first two records. If
    these are farther apart than a typical pair, require a cut that separates
    them. Otherwise a single outlier can monopolize the second group.
    """
    keys = list(vectors)
    if not keys:
        return []
    if len(keys) == 1:
        return [keys]
    distances = cosine_distances(list(vectors.values()))
    matrix = np.asarray(distances, dtype=np.float64)
    if float(matrix.max()) <= indistinguishable_distance:
        return [keys]
    condensed = squareform(matrix)
    separate = compare_leaders and matrix[0, 1] > max(indistinguishable_distance, float(np.median(condensed)))
    tree = linkage(condensed, method="average")
    # Never split an exact tie in the merge distances, or separate a group
    # already indistinguishable at the modality's resolution.
    counts = [len(keys) - index - 1 for index in range(len(tree) - 1)
              if tree[index, 2] < tree[index + 1, 2] and tree[index + 1, 2] > indistinguishable_distance]
    if not counts:
        return [[key] for key in keys]
    counts.reverse()
    partitions = cut_tree(tree, n_clusters=counts)
    best_score = -np.inf
    best = list(range(len(keys)))
    for column in range(len(counts)):
        labels = partitions[:, column].tolist()
        if separate and labels[0] == labels[1]:
            continue
        score = silhouette(distances, labels)
        if score > best_score:
            best, best_score = labels, score
    groups: Partition[Key] = {}
    for key, label in zip(keys, best, strict=True):
        groups.setdefault(label, []).append(key)
    return list(groups.values())
