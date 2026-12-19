"""Compute a reusable, scope-bound clustering of authorized records.

Membership is an artifact-local index. The consumer chooses task-specific
representatives and must match the captured scope, frontier and record revisions.
"""
from __future__ import annotations

from hashlib import sha256
from importlib.metadata import version
from time import perf_counter

from pydantic import BaseModel, ConfigDict, Field

ALGORITHM = "session-context-average-cosine-v1"

class ClusterMember(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    key: str = Field(min_length=1)
    revision: str = Field(min_length=1)
    embedding: tuple[float, ...] = Field(min_length=1)
    token_count: int = Field(ge=0)
    session: int


class ClusterMembership(BaseModel):
    model_config = ConfigDict(frozen=True)
    key: str
    revision: str
    cluster_id: int


class ClusterArtifact(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    window_hash: str
    scope: str
    frontier: str
    embedding_profile: str
    algorithm: str
    neighbor_window: int
    max_events: int
    scipy_version: str
    sklearn_version: str
    memberships: tuple[ClusterMembership, ...]
    elapsed_seconds: float
    distance_matrix_bytes: int


class ClusterWindow(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    scope: str = Field(min_length=1)
    frontier: str = Field(min_length=1)
    embedding_profile: str = Field(min_length=1)
    members: tuple[ClusterMember, ...]
    neighbor_window: int = Field(ge=0)
    max_events: int = Field(gt=0)

    def fingerprint(self, scipy_version: str, sklearn_version: str) -> str:
        identity = self.model_dump_json() + ALGORITHM + scipy_version + sklearn_version  # pm-lint: allow PM007 -- complete frozen window and numerical versions
        return sha256(identity.encode()).hexdigest()

    def matches(self, artifact: ClusterArtifact) -> bool:
        """Check the exact authorized population and its algorithm without rerunning clustering."""
        if (artifact.scope != self.scope or artifact.frontier != self.frontier
                or artifact.embedding_profile != self.embedding_profile or artifact.algorithm != ALGORITHM
                or artifact.neighbor_window != self.neighbor_window or artifact.max_events != self.max_events
                or len(artifact.memberships) != len(self.members)):
            return False
        for source, membership in zip(self.members, artifact.memberships, strict=True):
            if source.key != membership.key or source.revision != membership.revision:
                return False
        return self.fingerprint(artifact.scipy_version, artifact.sklearn_version) == artifact.window_hash

    def partition(self) -> ClusterArtifact:
        """Build one average-linkage partition without publishing or selecting episodes."""
        from pm.memory.reconsolidation.clustering import contextual_embeddings, cosine_distances, optimal_labels

        size = len(self.members)
        if size > self.max_events:
            raise ValueError(f"{size} events exceed this clustering window's bound {self.max_events}.")
        if len({member.key for member in self.members}) != size:
            raise ValueError("A clustering window contains duplicate record keys.")
        started = perf_counter()
        vectors = [member.embedding for member in self.members]
        sessions = [member.session for member in self.members]
        token_counts = [member.token_count for member in self.members]
        contextual = contextual_embeddings(vectors, token_counts, self.neighbor_window, sessions)
        labels = optimal_labels(cosine_distances(contextual), fallback=sessions)
        memberships = tuple(ClusterMembership(key=row.key, revision=row.revision, cluster_id=label)
                            for row, label in zip(self.members, labels, strict=True))
        scipy_version, sklearn_version = version("scipy"), version("scikit-learn")
        return ClusterArtifact(window_hash=self.fingerprint(scipy_version, sklearn_version), scope=self.scope,
            frontier=self.frontier, embedding_profile=self.embedding_profile, algorithm=ALGORITHM,
            neighbor_window=self.neighbor_window, max_events=self.max_events, scipy_version=scipy_version,
            sklearn_version=sklearn_version, memberships=memberships, elapsed_seconds=perf_counter() - started,
            distance_matrix_bytes=8 * size * size)
