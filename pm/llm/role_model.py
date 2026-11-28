from __future__ import annotations

from pm_workflows.runtime import WorkflowRuntime
from pm.runs.role_runtime import PMWorkflowRuntime
from pm.llm.session import ModelSession
from pm.memory.embeddings import EmbeddingService
from pm.memory.vector_index import VectorIndex


def role_model(runtime: WorkflowRuntime | None) -> ModelSession:
    if not isinstance(runtime, PMWorkflowRuntime):
        raise TypeError("PM Python roles require PMWorkflowRuntime with a concrete model session.")
    if runtime.model_session is None:
        raise RuntimeError("The workflow owner did not supply its model session.")
    return runtime.model_session


def role_embeddings(runtime: WorkflowRuntime | None) -> EmbeddingService:
    if not isinstance(runtime, PMWorkflowRuntime):
        raise TypeError("PM embedding operations require PMWorkflowRuntime.")
    if runtime.embedding_service is None:
        raise RuntimeError("The workflow owner did not supply its embedding service.")
    return runtime.embedding_service


def role_vector_index(runtime: WorkflowRuntime | None) -> VectorIndex | None:
    """Return the vector index of this workflow's memory store, or None without one.

    A record view of a memory that was read from the character database carries no
    embedding of its own, because the store keeps that vector on disk. Code that
    compares records calls this to read the vectors it needs from the store instead
    of re-embedding text the character already encoded.

    A workflow that owns no store has no stored vector to read, so it gets None and
    embeds what it compares. That is a real difference in setup, not a fallback for
    a broken store: a workflow with a store never receives None.
    """
    if not isinstance(runtime, PMWorkflowRuntime) or runtime.memory_store is None:
        return None
    return runtime.memory_store.embedding_index
