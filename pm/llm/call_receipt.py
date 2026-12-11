"""Keep a model invocation distinct from its deduplicated wire request in a ghost."""

from __future__ import annotations

from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
import sqlite3
import time
import threading
from types import TracebackType
from uuid import uuid4

from pm.llm.prompt_log import invocation_identity
from pm.utils.operating_system import OperatingSystem


class CallReceipt:
    """Measure one invocation, including queueing and retries. The response belongs to this call."""

    def __init__(self, database: Path | None, model: str, attempt_id: str | None = None) -> None:
        self.database = database
        self.model = model
        self.attempt_id = attempt_id
        self.id = uuid4().hex
        self.started = time.monotonic()
        self.request_hash: str | None = None
        self.response: bytes | None = None
        self.cached = False

    async def __aenter__(self) -> CallReceipt:
        if self.database is not None:
            owner = invocation_identity()
            self.database.parent.mkdir(parents=True, exist_ok=True)
            with closing(sqlite3.connect(self.database, timeout=30)) as db, db:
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
                    (self.id, owner.module, owner.invocation, self.model, datetime.now(timezone.utc).isoformat(),
                     OperatingSystem.process_id(), threading.get_native_id(), threading.current_thread().name, self.attempt_id))
        return self

    async def __aexit__(self, kind: type[BaseException] | None, error: BaseException | None,
                        traceback: TracebackType | None) -> None:
        if self.database is None:
            return
        status = kind.__name__ if kind else ("cached" if self.cached else "completed")
        try:
            with closing(sqlite3.connect(self.database, timeout=30)) as db, db:
                db.execute("UPDATE model_call_instances SET request_hash=?,seconds=?,status=?,response=? WHERE id=?",
                           (self.request_hash, time.monotonic() - self.started, status, self.response, self.id))
        except sqlite3.Error as write_error:
            if error is None:
                raise
            error.add_note(f"Could not finish model receipt {self.id}: {write_error}")
