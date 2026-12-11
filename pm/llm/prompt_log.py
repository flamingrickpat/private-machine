"""Keep logical conversation replay state and locate native agent session evidence."""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from pm.llm.cache import cache_root

_PERSONA_ROOT: Path | None = None
_SCOPED_ROOT: ContextVar[Path | None] = ContextVar("pm_prompt_log_root", default=None)
_INVOCATION: ContextVar[tuple[str, RunId] | None] = ContextVar("pm_prompt_invocation", default=None)

#: A run id that the host may assign only after module preparation started.
class InvocationOwner(Protocol):
    invocation_id: str | None


RunId = str | InvocationOwner


@dataclass(frozen=True, slots=True)
class InvocationIdentity:
    module: str
    invocation: str


def invocation_identity() -> InvocationIdentity:
    """Read the identity the workflow host attached to this model operation."""
    scope = _INVOCATION.get()
    if scope is None:
        return InvocationIdentity("", "")
    module, owner = scope
    invocation = owner if isinstance(owner, str) else owner.invocation_id
    return InvocationIdentity(module, invocation or "")


@dataclass(slots=True)
class ConversationCache:
    previous_hash: str | None = None


_CACHE: ContextVar[ConversationCache | None] = ContextVar("pm_conversation_cache", default=None)


def conversation_cache() -> ConversationCache | None:
    return _CACHE.get()


@contextmanager
def invocation_scope(module: str, run_id: RunId) -> Iterator[None]:
    """Link direct model calls to their owning workflow, including preparation.

    A run owner may receive its invocation ID after preparation starts.
    The scope follows async calls and resets after success or failure.
    """
    cache_token = _CACHE.set(ConversationCache())
    token = _INVOCATION.set((module, run_id))
    try:
        yield
    finally:
        _CACHE.reset(cache_token)
        _INVOCATION.reset(token)


@contextmanager
def log_scope(path: Path) -> Iterator[None]:
    """Keep one harness invocation's logs separate from concurrent runs."""
    token = _SCOPED_ROOT.set(Path(path))
    try:
        yield
    finally:
        _SCOPED_ROOT.reset(token)


def configure_root(path: Path | None) -> None:
    """Set the owning persona's prompt and agent directory before startup.

    Each process owns one persona. Completion caches remain separate from
    these execution logs. None restores the default cache directory.
    """
    global _PERSONA_ROOT
    _PERSONA_ROOT = Path(path) if path is not None else None


def log_directory() -> Path:
    """Return the current invocation or persona evidence directory."""
    return _SCOPED_ROOT.get() or _PERSONA_ROOT or cache_root()
