"""Durable JSON files and cross-process locks.

Managed runs and body leases both use these helpers. A write flushes and
fsyncs a temporary file before replacing the target, so a reader sees the old
receipt or the new one, never a partial one. A read retries only a brief
Windows sharing violation during that replacement, and still raises for an
absent or corrupt file.

These helpers serialize receipt mappings, not domain state: the caller owns the
meaning of the keys. Cancellation is checked only by a waiting lock, and no
helper removes a lock file, because the operating system releases the handle.
"""
from __future__ import annotations

from pm.utils.operating_system import OperatingSystem
import json
from pathlib import Path
from threading import Event
import time
from typing import IO
import uuid

from pydantic import JsonValue


class BodyBusy(RuntimeError):
    """Another process owns the resource. No new action was sent."""


def read_json(path: Path) -> dict[str, JsonValue]:
    """Read one JSON receipt object and retry brief Windows replacement locks.

    An absent or corrupt receipt still raises. The retry covers only a
    transient sharing violation, which can occur during atomic replacement.
    The returned mapping is decoded JSON: the caller validates its shape.
    """
    for attempt in range(10):
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except PermissionError:
            if attempt == 9:
                raise
            time.sleep(0.02)


def atomic_json(path: Path, value: dict[str, JsonValue]) -> None:
    """Flush a JSON receipt before atomic replacement. Keep old data on error."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.flush()
            OperatingSystem.sync_file(stream.fileno())
        for attempt in range(5):
            try:
                temporary.replace(path)
                return
            except PermissionError:
                if attempt == 4:
                    raise RuntimeError(f"Receipt replacement is locked: {path}.")
                time.sleep(0.05 * (attempt + 1))
    finally:
        temporary.unlink(missing_ok=True)


def runtime_status(run_root: Path, recorded_status: str) -> str:
    """Project a stale active receipt as crashed when the OS has released the controller lock."""
    if recorded_status not in {"starting", "running"}:
        return recorded_status
    path = run_root / ".run.lock"
    if not path.exists():
        return "indeterminate"
    try:
        stream = path.open("r+b")
    except OSError:
        return "indeterminate"
    with stream:
        try:
            OperatingSystem.lock_file(stream)
        except (PermissionError, BlockingIOError):
            return recorded_status
    return "crashed"


class ProcessLock:
    """Hold a byte lock until close or process exit. Never remove the lock file.

    Windows uses msvcrt. Other hosts use flock. A dead PID needs no timeout or
    operator takeover. The operating system releases its file handle.
    """

    def __init__(self, path: Path) -> None:
        """Bind the lock file. No system lock is held until ``acquire``."""
        self.path = Path(path)
        self.stream: IO[bytes] | None = None

    def acquire(self, *, wait: bool = False, cancel: Event | None = None) -> "ProcessLock":
        """Acquire once, or raise BodyBusy. A waiting caller checks cancellation."""
        from pm_workflows.runtime import WorkflowTerminated
        self.path.parent.mkdir(parents=True, exist_ok=True)
        stream = self.path.open("a+b")
        if self.path.stat().st_size == 0:
            stream.write(b"\0")
            stream.flush()
        while True:
            if cancel is not None and cancel.is_set():
                stream.close()
                raise WorkflowTerminated()
            try:
                stream.seek(0)
                OperatingSystem.lock_file(stream)
                self.stream = stream
                return self
            except (PermissionError, BlockingIOError) as error:
                if not wait:
                    stream.close()
                    raise BodyBusy(f"Resource is owned: {self.path}.") from error
                time.sleep(0.05)
            except OSError:
                stream.close()
                raise

    def close(self) -> None:
        """Release this handle after external cleanup."""
        if self.stream is not None:
            self.stream.close()
            self.stream = None

    def __enter__(self) -> "ProcessLock":
        """Acquire once without waiting, as a context manager."""
        return self.acquire()

    def __exit__(self, *args: object) -> None:
        """Release the system lock when the block ends."""
        self.close()

