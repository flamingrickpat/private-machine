"""Keep a model invocation distinct from its deduplicated wire request in a ghost."""

from __future__ import annotations

import asyncio
import logging
import sqlite3
import threading
import time
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType
from typing import Self
from uuid import uuid4

from pm.llm.prompt_log import invocation_identity
from pm.utils.operating_system import OperatingSystem


class PromptWriteWait:
    """Wait outside a rolled-back local transaction, without blocking the inference event loop."""

    def __init__(self, operation: str, cancel: threading.Event | None) -> None:
        self.operation = operation
        self.cancel = cancel
        self.delay_seconds = 0.025
        self.next_notice = 0.0
        self.attempts = 0

    async def wait(self, error: sqlite3.OperationalError) -> None:
        """Only retry SQLITE_BUSY and its extended codes. Surface every other storage failure."""
        if error.sqlite_errorcode & 0xFF != sqlite3.SQLITE_BUSY:
            raise error
        if self.cancel is not None and self.cancel.is_set():
            raise asyncio.CancelledError
        self.attempts += 1
        now = time.monotonic()
        if now >= self.next_notice:
            logging.getLogger(__name__).warning(
                "SQLite busy during %s. Retrying local storage only (attempt %d, wait %.3f s).",
                self.operation, self.attempts, self.delay_seconds)
            self.next_notice = now + 5.0
        await asyncio.sleep(self.delay_seconds)
        if self.cancel is not None and self.cancel.is_set():
            raise asyncio.CancelledError
        self.delay_seconds = min(self.delay_seconds * 2, 0.25)


class CallReceipt:
    """Measure one invocation, including queueing and retries. The response belongs to this call."""

    def __init__(self, database: Path | None, model: str, attempt_id: str | None = None,
                 *, cancel: threading.Event | None = None) -> None:
        self.database = database
        self.cancel = cancel
        self.model = model
        self.attempt_id = attempt_id
        self.id = uuid4().hex
        self.started = time.monotonic()
        self.request_hash: str | None = None
        self.response: bytes | None = None
        self.cached = False

    async def __aenter__(self) -> Self:
        if self.database is not None:
            self.database.parent.mkdir(parents=True, exist_ok=True)
            wait = PromptWriteWait("starting call receipt", self.cancel)
            started_at = datetime.now(UTC).isoformat()
            while True:
                try:
                    self._start(self.database, started_at)
                    break
                except sqlite3.OperationalError as error:
                    await wait.wait(error)
        return self

    def _start(self, database: Path, started_at: str) -> None:
        """Keep schema setup and the running row in one transaction on every attempt."""
        owner = invocation_identity()
        with closing(sqlite3.connect(database, timeout=0)) as db, db:
            # Concurrent slots can both encounter a ghost written before process IDs were captured.
            db.execute("BEGIN IMMEDIATE")
            db.execute("""CREATE TABLE IF NOT EXISTS model_call_instances(
                id TEXT PRIMARY KEY, agent TEXT NOT NULL, invocation TEXT NOT NULL, model TEXT NOT NULL,
                started_at TEXT NOT NULL, request_hash TEXT, seconds REAL, status TEXT NOT NULL, response BLOB,
                process_id INTEGER, thread_id INTEGER, thread_name TEXT, compiler_attempt TEXT)""")
            columns = {row[1] for row in db.execute("PRAGMA table_info(model_call_instances)")}
            for name, datatype in (("process_id","INTEGER"),("thread_id","INTEGER"),("thread_name","TEXT"),("compiler_attempt","TEXT")):
                if name not in columns:
                    db.execute(f"ALTER TABLE model_call_instances ADD COLUMN {name} {datatype}")
            db.execute("CREATE INDEX IF NOT EXISTS idx_model_call_request ON model_call_instances(request_hash)")
            db.execute("""INSERT INTO model_call_instances(id,agent,invocation,model,started_at,process_id,thread_id,
                thread_name,compiler_attempt,status) VALUES(?,?,?,?,?,?,?,?,?,'running')""",
                (self.id, owner.module, owner.invocation, self.model, started_at,
                 OperatingSystem.process_id(), threading.get_native_id(), threading.current_thread().name, self.attempt_id))

    async def __aexit__(self, kind: type[BaseException] | None, error: BaseException | None,
                        traceback: TracebackType | None) -> None:
        if self.database is None:
            return
        status = kind.__name__ if kind else ("cached" if self.cached else "completed")
        wait = PromptWriteWait("finishing call receipt", self.cancel)
        elapsed = time.monotonic() - self.started
        try:
            while True:
                try:
                    with closing(sqlite3.connect(self.database, timeout=0)) as db, db:
                        db.execute("UPDATE model_call_instances SET request_hash=?,seconds=?,status=?,response=? WHERE id=?",
                                   (self.request_hash, elapsed, status, self.response, self.id))
                    return
                except sqlite3.OperationalError as busy:
                    if isinstance(error, asyncio.CancelledError):
                        raise
                    await wait.wait(busy)
        except (sqlite3.Error, asyncio.CancelledError) as write_error:
            if error is None:
                raise
            error.add_note(f"Could not finish model receipt {self.id}: {write_error}")
