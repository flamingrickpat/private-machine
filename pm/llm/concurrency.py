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
from uuid import uuid4
import logging
from hashlib import sha256
from pathlib import Path
from time import monotonic
from threading import Event, Lock
from typing import TypeVar
from contextlib import asynccontextmanager, contextmanager
import asyncio
from pm.llm.capacity_pool import AdmissionRequest, InferenceRole, PoolVisit, ProcessCapacityPool
from pm.llm.config import Connection, PoolScheduling

_ROLE: ContextVar[InferenceRole] = ContextVar("inference_role", default=InferenceRole.Cognition)
_ADMISSIONS: dict[tuple[str, Path | None, bool], "InferenceAdmission"] = {}  # pm-lint: allow PM004 -- configured pool or explicit unlimited connection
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
    enqueued: float


def admission_request(invocation_id: str, character_id: str | None, cancellation_id: str,
                      deadline_monotonic: float | None, *, optimization: bool = False) -> AdmissionRequest:
    role = InferenceRole.Optimization if optimization else _ROLE.get()
    return AdmissionRequest(invocation_id=invocation_id, character_id=character_id, role=role,
                            cancellation_id=cancellation_id, deadline_monotonic=deadline_monotonic)


class InferenceAdmission:
    """Fill configured endpoint slots in queued role priority order.

    Triage, critical requests, interaction, and active gameplay receive the
    next free slot in that order. Ordinary work precedes memory reconsolidation.
    In-flight requests keep their slots
    until they finish or cancel. An optional file lock serializes requests across processes.
    """

    def __init__(self, max_concurrent_requests: int | None = None, single_slot_lock: Path | None = None,
                 scheduling: PoolScheduling = PoolScheduling(), shared_context_tokens: int | None = None) -> None:
        self.process_pool: ProcessCapacityPool | None = None
        if single_slot_lock is not None:
            directory = single_slot_lock.with_name(single_slot_lock.name + ".pool")
            self.process_pool = ProcessCapacityPool(directory, 1, scheduling, shared_context_tokens, single_slot_lock)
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

    def configure_pool(self, directory: Path, slots: int, scheduling: PoolScheduling,
                       shared_context_tokens: int | None) -> None:
        """Bind this endpoint to its finite process queue and reconcile any policy change."""
        with self._lock:
            previous = self.process_pool
            if previous is not None and previous.directory != directory:
                raise ValueError(f"Pool {previous.directory} cannot also use coordinator {directory}.")
            if previous is None or (previous.slots, previous.scheduling, previous.shared_context_tokens) != (slots, scheduling, shared_context_tokens):
                if self._active or self._waiting:
                    raise ValueError(f"Cannot reconfigure pool {directory} with local requests in flight.")
                self.process_pool = ProcessCapacityPool(directory, slots, scheduling, shared_context_tokens, self.single_slot_lock)
            self.max_concurrent_requests = slots

    @property
    def background_active(self) -> bool:
        """Return whether any private call is currently in flight."""
        with self._lock:
            return any(ticket.role == InferenceRole.Private for ticket in self._active)

    def _next_ticket(self) -> AdmissionTicket | None:
        """Only direct unconfigured in-process clients use this waiting list."""
        now = monotonic()
        best: AdmissionTicket | None = None
        best_priority = 0
        for ticket in self._waiting:
            priority = -1 if now - ticket.enqueued >= 60 else ticket.role.priority
            if best is None or priority < best_priority:
                best, best_priority = ticket, priority
        return best

    @asynccontextmanager
    async def slot(self, cancel: Event | None = None, request: AdmissionRequest | None = None) -> AsyncGenerator[None, None]:
        """Hold exactly one actual request slot, with a single scheduler across configured peers."""
        ticket_id = uuid4().hex
        if request is None:
            request = admission_request(ticket_id, None, ticket_id, None)
        ticket = AdmissionTicket(role=request.role, enqueued=monotonic())
        visit = PoolVisit(ticket_id, request)
        admitted_at: float | None = None
        with self._lock:
            pool = self.process_pool
            if pool is None:
                self._waiting.append(ticket)
        try:
            async with asyncio.timeout_at(request.deadline_monotonic):
                while True:
                    if cancel is not None and cancel.is_set():
                        raise asyncio.CancelledError
                    now = monotonic()
                    if request.deadline_monotonic is not None and now >= request.deadline_monotonic:
                        raise TimeoutError(f"Inference invocation {request.invocation_id} reached its queue deadline.")
                    if pool is None:
                        with self._lock:
                            limit = self.max_concurrent_requests
                            if limit <= 0 or limit >= 9999 or (len(self._active) < limit and self._next_ticket() is ticket):
                                self._waiting.remove(ticket)
                                self._active.add(ticket)
                                admitted_at = now
                                break
                    elif pool.advance(visit):
                        with self._lock:
                            self._active.add(ticket)
                        admitted_at = monotonic()
                        break
                    await asyncio.sleep(0.02)
                _LOGGER.info("Inference admitted invocation=%s character=%s role=%s queue_seconds=%.3f limit=%s",
                    request.invocation_id, request.character_id, request.role.value, admitted_at - ticket.enqueued,
                    self.max_concurrent_requests)
                yield
        finally:
            visit.release()
            with self._lock:
                if admitted_at is not None:
                    self._active.remove(ticket)
                elif pool is None:
                    self._waiting.remove(ticket)
            if pool is not None and visit.guard is not None:
                await asyncio.to_thread(pool.withdraw, visit)
            if admitted_at is not None:
                _LOGGER.info("Inference released invocation=%s role=%s active_seconds=%.3f",
                             request.invocation_id, request.role.value, monotonic() - admitted_at)


def connection_admission(connection: Connection) -> InferenceAdmission:
    pool_id = connection.capacity_pool_id or connection.base_url
    directory: Path | None = None
    single_slot = connection.io.single_slot_lock
    if single_slot is not None:
        single_slot = single_slot.expanduser().resolve()
        directory = single_slot.with_name(single_slot.name + ".pool")
    elif 0 < connection.max_concurrent_requests < 9999:
        digest = sha256(pool_id.encode("utf-8")).hexdigest()
        directory = connection.io.cache_directory.expanduser().resolve() / "capacity-pools" / digest
    elif connection.pool_scheduling != PoolScheduling():
        raise ValueError("Pool scheduling requires finite request capacity or a shared single-slot lock.")
    return inference_admission(pool_id, max_concurrent_requests=connection.max_concurrent_requests,
        single_slot_lock=single_slot, pool_directory=directory, scheduling=connection.pool_scheduling,
        shared_context_tokens=connection.shared_context_tokens, explicit_unlimited=directory is None)


def inference_admission(endpoint: str, *, max_concurrent_requests: int | None = None,
                        single_slot_lock: Path | None = None, pool_directory: Path | None = None,
                        scheduling: PoolScheduling = PoolScheduling(), shared_context_tokens: int | None = None,
                        explicit_unlimited: bool = False) -> InferenceAdmission:
    """Bind all finite clients of this pool to the same coordinator and OS slots."""
    with _ADMISSIONS_LOCK:
        key = (endpoint, single_slot_lock, explicit_unlimited)
        if key not in _ADMISSIONS:
            _ADMISSIONS[key] = InferenceAdmission(max_concurrent_requests, single_slot_lock, scheduling, shared_context_tokens)
        admission = _ADMISSIONS[key]
        if pool_directory is not None:
            slots = 1 if single_slot_lock is not None else max_concurrent_requests
            assert slots is not None and slots > 0
            admission.configure_pool(pool_directory, slots, scheduling, shared_context_tokens)
        elif max_concurrent_requests is not None:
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
