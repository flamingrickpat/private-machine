"""Run independent calls with bounded workers and stable result order.

Callbacks must use the supplied cancellation signal for external I/O. The
first failure cancels siblings. All owned workers join before it propagates.
The endpoint admission gate shares role-aware scheduling across their event
loops. See :mod:`pm.llm` for the inference subsystem overview.
"""
from __future__ import annotations

from asyncio import CancelledError
from collections.abc import AsyncGenerator, Generator
from concurrent.futures import Future, FIRST_EXCEPTION, wait
from contextvars import ContextVar
from dataclasses import dataclass
from enum import StrEnum
import logging
from pathlib import Path
from time import monotonic
from threading import Event, Lock
from typing import TypeVar
from contextlib import asynccontextmanager, contextmanager
import asyncio
from pm.host.durable_files import BodyBusy, ProcessLock
from pm.llm.config import Connection

class InferenceRole(StrEnum):
    """Identify a call's scheduling purpose without granting memory authority."""

    Triage = "triage"
    Critical = "critical"
    Interaction = "interaction"
    ActiveGameplay = "active_gameplay"
    Cognition = "cognition"
    Planner = "planner"
    Private = "private"
    Reconsolidation = "reconsolidation"


_ROLE: ContextVar[InferenceRole] = ContextVar("inference_role", default=InferenceRole.Cognition)
_ADMISSIONS: dict[tuple[str, Path | None], "InferenceAdmission"] = {}  # pm-lint: allow PM004 -- endpoint and lock identify one admission queue
_ADMISSIONS_LOCK = Lock()
_LOGGER = logging.getLogger(__name__)


@contextmanager
def inference_role(role: InferenceRole) -> Generator[None, None, None]:
    """Scope a role to this context; copied worker contexts retain its value."""
    token = _ROLE.set(role)
    try:
        yield
    finally:
        _ROLE.reset(token)


@contextmanager
def background_inference() -> Generator[None, None, None]:
    """Mark private-loop inference through the shared role context."""
    with inference_role(InferenceRole.Private):
        yield


@dataclass(eq=False, frozen=True, slots=True)
class AdmissionTicket:
    """One request's queue identity and immutable scheduling role."""

    role: InferenceRole


class InferenceAdmission:
    """Fill configured endpoint slots in queued role priority order.

    Triage, critical requests, interaction, and active gameplay receive the
    next free slot in that order. Ordinary work precedes memory reconsolidation.
    In-flight requests keep their slots
    until they finish or cancel. An optional file lock serializes requests across processes.
    """

    def __init__(self, max_concurrent_requests: int | None = None, single_slot_lock: Path | None = None) -> None:
        self.single_slot_lock: Path | None = single_slot_lock
        self._lock: Lock = Lock()
        self._waiting: list[AdmissionTicket] = []
        self._active: set[AdmissionTicket] = set()
        self.max_concurrent_requests: int = 8 if max_concurrent_requests is None else max_concurrent_requests
        self._has_configured_limit: bool = max_concurrent_requests is not None

    def apply_endpoint_limit(self, requested: int) -> None:
        """Honor the tightest configured capacity on this shared endpoint."""
        with self._lock:
            current = self.max_concurrent_requests
            if not self._has_configured_limit or current <= 0 or current >= 9999 or 0 < requested < current:
                self.max_concurrent_requests = requested
                self._has_configured_limit = True

    @property
    def background_active(self) -> bool:
        """Return whether any private call is currently in flight."""
        with self._lock:
            return any(ticket.role == InferenceRole.Private for ticket in self._active)

    def _next_ticket(self) -> AdmissionTicket | None:
        """Choose FIFO within each role, with triage first."""
        for role in (InferenceRole.Triage, InferenceRole.Critical, InferenceRole.Interaction, InferenceRole.ActiveGameplay):
            for ticket in self._waiting:
                if ticket.role == role:
                    return ticket
        for ticket in self._waiting:
            if ticket.role != InferenceRole.Reconsolidation:
                return ticket
        return self._waiting[0] if self._waiting else None

    @asynccontextmanager
    async def slot(self, cancel: Event | None = None) -> AsyncGenerator[None, None]:
        """Own one slot until HTTP finishes; cancellation removes its ticket."""
        queued_at = monotonic()
        admitted_at: float | None = None
        ticket = AdmissionTicket(role=_ROLE.get())
        shared_slot = ProcessLock(self.single_slot_lock) if self.single_slot_lock is not None else None
        with self._lock:
            self._waiting.append(ticket)
        try:
            while True:
                if cancel is not None and cancel.is_set():
                    raise asyncio.CancelledError
                with self._lock:
                    limit = self.max_concurrent_requests
                    unlimited = limit <= 0 or limit >= 9999
                    if unlimited or (len(self._active) < limit and self._next_ticket() is ticket):
                        try:
                            if shared_slot is not None:
                                shared_slot.acquire()
                        except BodyBusy:
                            pass  # Another process using this lock owns the slot.
                        else:
                            self._waiting.remove(ticket)
                            self._active.add(ticket)
                            admitted_at = monotonic()
                            break
                await asyncio.sleep(0.05 if shared_slot is not None else 0.01)
            _LOGGER.info("Inference admitted role=%s queue_seconds=%.3f limit=%s",
                         ticket.role.value, admitted_at - queued_at, limit)
            yield
        finally:
            if shared_slot is not None:
                shared_slot.close()
            with self._lock:
                if admitted_at is None:
                    self._waiting.remove(ticket)
                else:
                    self._active.remove(ticket)
            if admitted_at is not None:
                _LOGGER.info("Inference released role=%s active_seconds=%.3f",
                             ticket.role.value, monotonic() - admitted_at)


def connection_admission(connection: Connection) -> InferenceAdmission:
    return inference_admission(connection.base_url, max_concurrent_requests=connection.max_concurrent_requests,
                               single_slot_lock=connection.io.single_slot_lock)


def inference_admission(endpoint: str, *, max_concurrent_requests: int | None = None,
                        single_slot_lock: Path | None = None) -> InferenceAdmission:
    """Share configured capacity across clients using the same endpoint."""
    with _ADMISSIONS_LOCK:
        key = (endpoint, single_slot_lock)
        if key not in _ADMISSIONS:
            _ADMISSIONS[key] = InferenceAdmission(max_concurrent_requests, single_slot_lock)
            return _ADMISSIONS[key]
        admission = _ADMISSIONS[key]
        if max_concurrent_requests is not None:
            admission.apply_endpoint_limit(max_concurrent_requests)
        return admission


T = TypeVar("T")
R = TypeVar("R")

def wait_model_futures(futures: list[Future[T]], cancel: Event | None = None) -> list[T]:
    pending = set(futures)
    while pending:
        done, pending = wait(pending, timeout=0.1, return_when=FIRST_EXCEPTION)
        for future in done:
            if future.cancelled():
                if cancel is not None:
                    cancel.set()
                raise CancelledError
            error = future.exception()
            if error is not None:
                if cancel is not None:
                    cancel.set()
                for sibling in pending:
                    sibling.cancel()
                raise error
        if cancel is not None and cancel.is_set():
            for future in pending:
                future.cancel()
            raise CancelledError
    return [future.result() for future in futures]
