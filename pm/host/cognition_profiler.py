"""Persist workflow timing and causal input identities beside a participant's runtime."""
from __future__ import annotations

from collections.abc import Generator
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path
import threading
import sqlite3
import time
from uuid import uuid4

from pm.bus.envelopes import Envelope
from pm.records.cognition_profile import ProfileEvent, SpanEvidence, SpanKind as SpanKind
from pm.utils.operating_system import OperatingSystem


class CognitionProfiler:
    """Own the append lock and trace file for one runtime in one process."""

    def __init__(self, runtime_root: Path, checkpoint: Path | None = None) -> None:
        self.process_id = OperatingSystem.process_id()
        self.path: Path = runtime_root / "profile" / f"spans-{self.process_id}.jsonl"
        self.checkpoint = checkpoint
        self.lock: threading.Lock = threading.Lock()

    def record_agents(self, modules: list[str], managed: list[str]) -> None:
        """Record the actual registered names, including agents that receive zero calls."""
        if self.checkpoint is None:
            return
        with closing(sqlite3.connect(self.checkpoint, timeout=30)) as db, db:
            db.execute("CREATE TABLE IF NOT EXISTS registered_agents(name TEXT, category TEXT, PRIMARY KEY(name, category))")
            db.execute("DELETE FROM registered_agents")
            db.executemany("INSERT INTO registered_agents VALUES(?, 'Workflow')", [(name,) for name in modules])
            db.executemany("INSERT INTO registered_agents VALUES(?, 'Managed workflow')", [(name,) for name in managed])

    def begin_workflow(self, operation_name: str, invocation_id: str, batch: list[Envelope]) -> ProfileEvent:
        """Commit a start event before acquiring services or entering the kernel."""
        event = ProfileEvent(
            span_id=uuid4().hex, invocation_id=invocation_id, operation=operation_name,
            wall_at=datetime.now(timezone.utc), monotonic_ns=time.perf_counter_ns(),
            thread_id=threading.get_native_id(), thread_name=threading.current_thread().name,
            outcome="started", input_envelope_ids=[item.id for item in batch],
            input_topics=[item.topic for item in batch],
            correlation_ids=[item.correlation_id for item in batch if item.correlation_id],
        )
        self.append(event)
        return event

    @contextmanager
    def operation(self, operation_name: str, invocation_id: str, evidence: SpanEvidence) -> Generator[ProfileEvent]:
        """Retain input before dispatch and let the owner attach output record IDs before exit."""
        event = ProfileEvent(
            span_id=uuid4().hex, invocation_id=invocation_id, operation=operation_name, evidence=evidence,
            wall_at=datetime.now(timezone.utc), monotonic_ns=time.perf_counter_ns(),
            thread_id=threading.get_native_id(), thread_name=threading.current_thread().name,
            outcome="started", input_envelope_ids=[], input_topics=[], correlation_ids=[],
        )
        self.append(event)
        try:
            yield event
        except BaseException as error:
            try:
                self.finish_workflow(event, type(error).__name__)
            except (OSError, sqlite3.Error) as trace_error:
                error.add_note(f"Profile write failed for {event.span_id}: {trace_error}")
            raise
        else:
            self.finish_workflow(event, "finished")

    def finish_workflow(self, started: ProfileEvent, outcome: str) -> None:
        """Write the observed outcome with the same identity as the start."""
        finished = started.model_copy()
        finished.wall_at = datetime.now(timezone.utc)
        finished.monotonic_ns = time.perf_counter_ns()
        finished.outcome = outcome
        self.append(finished)

    def append(self, event: ProfileEvent) -> None:
        line = event.model_dump_json()  # pm-lint: allow PM007 -- trace file serialization
        with self.lock:
            if self.checkpoint is not None:
                with closing(sqlite3.connect(self.checkpoint, timeout=30)) as db, db:
                    db.execute("""CREATE TABLE IF NOT EXISTS cognition_spans(
                        id TEXT PRIMARY KEY, process_id INTEGER NOT NULL, started TEXT NOT NULL, ended TEXT)""")
                    if event.outcome == "started":
                        db.execute("INSERT INTO cognition_spans(id,process_id,started) VALUES(?,?,?)",
                                   (event.span_id, self.process_id, line))
                    else:
                        updated = db.execute("UPDATE cognition_spans SET ended=? WHERE id=?", (line, event.span_id))
                        if updated.rowcount != 1:
                            raise ValueError(f"No recorded start for {event.operation} span {event.span_id}")
                return
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as stream:
                stream.write(line + "\n")
