"""Reserve a Minecraft endpoint and serialize its commands inside one PM process."""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass
from threading import Event, Lock, RLock
from typing import AsyncGenerator, Generator
from urllib.parse import urlsplit, urlunsplit
import uuid

from pm_workflows.runtime import WorkflowTerminated
from pydantic import BaseModel, ConfigDict, PositiveInt

from pm.host.durable_files import BodyBusy


class BodyEpoch(BaseModel):
    """Server-issued token carried by each fenced Minecraft command."""

    model_config = ConfigDict(extra="ignore", frozen=True)
    owner: str
    epoch: PositiveInt
    session: str


@dataclass(slots=True)
class BodyReservation:
    """Local admission precedes the server claim and its confirmed token."""

    owner: str
    session: str
    token: BodyEpoch | None = None


class StaleEpoch(PermissionError):
    """The command belongs to an obsolete execution session."""


def body_key(endpoint: str) -> str:
    """Normalize the local host alias and remove trailing URL separators."""
    parts = urlsplit(endpoint.rstrip("/"))
    if not parts.hostname:
        return endpoint.rstrip("/")
    host = parts.hostname.lower()
    if host in {"localhost", "::1"}:
        host = "127.0.0.1"
    port = parts.port or (443 if parts.scheme == "https" else 80)
    return urlunsplit((parts.scheme.lower(), f"{host}:{port}", parts.path.rstrip("/"), "", ""))


class BodyLeases:
    """Keep local reservations and command locks keyed by body endpoint."""

    def __init__(self) -> None:
        self.lock = RLock()
        self.reservations: dict[str, BodyReservation] = {}  # pm-lint: allow PM004 -- normalized endpoint identifies each reservation
        self.command_locks: dict[str, Lock] = {}  # pm-lint: allow PM004 -- normalized endpoint identifies each command lock

    def _command_lock(self, endpoint: str) -> Lock:
        key = body_key(endpoint)
        with self.lock:
            lock = self.command_locks.get(key)
            if lock is None:
                lock = Lock()
                self.command_locks[key] = lock
            return lock

    @asynccontextmanager
    async def observation(self, endpoint: str, *, wait_seconds: float) -> AsyncGenerator[None, None]:
        """Give a running command a chance to finish without blocking the MCP event loop."""
        lock = self._command_lock(endpoint)
        loop = asyncio.get_running_loop()
        deadline = loop.time() + wait_seconds
        while not lock.acquire(blocking=False):
            remaining = deadline - loop.time()
            if remaining <= 0:
                raise BodyBusy("The body is still executing another command locally.")
            await asyncio.sleep(min(0.05, remaining))
        try:
            yield
        finally:
            lock.release()

    @contextmanager
    def command(self, endpoint: str, cancel: Event | None = None, *, wait: bool = True) -> Generator[None, None, None]:
        """Serialize reads and actions. Cancellation stops a queued call."""
        lock = self._command_lock(endpoint)
        if not wait:
            if not lock.acquire(blocking=False):
                raise BodyBusy("The Minecraft body is executing another command. No fresh observation was taken.")
        elif cancel is None:
            lock.acquire()
        else:
            while not cancel.is_set():
                if lock.acquire(timeout=0.05):
                    break
            else:
                raise WorkflowTerminated()
        try:
            if cancel is not None and cancel.is_set():
                raise WorkflowTerminated()
            yield
        finally:
            lock.release()

    @contextmanager
    def acquire(self, endpoint: str, owner: str) -> Generator[BodyReservation, None, None]:
        """Reserve the endpoint before any remote claim or action."""
        key = body_key(endpoint)
        with self.lock:
            previous = self.reservations.get(key)
            if previous is not None:
                raise BodyBusy(f"Minecraft body is busy with {previous.owner}.")
            reservation = BodyReservation(owner=owner, session=uuid.uuid4().hex)
            self.reservations[key] = reservation
        try:
            yield reservation
        finally:
            with self.lock:
                del self.reservations[key]

    def reservation_for(self, endpoint: str, owner: str) -> BodyReservation:
        """Return the active local reservation for the named owner."""
        with self.lock:
            reservation = self.reservations.get(body_key(endpoint))
            if reservation is None or reservation.owner != owner:
                raise StaleEpoch("This session does not own the Minecraft body.")
            return reservation

    def validate(self, endpoint: str, token: BodyEpoch) -> None:
        """Reject a command from a prior local reservation."""
        reservation = self.reservation_for(endpoint, token.owner)
        if reservation.token != token:
            raise StaleEpoch("The Minecraft execution epoch changed.")

    def owner(self, endpoint: str) -> str | None:
        """Return the owner of the local reservation, including before claim."""
        with self.lock:
            reservation = self.reservations.get(body_key(endpoint))
            return reservation.owner if reservation is not None else None


BODY_LEASES = BodyLeases()
