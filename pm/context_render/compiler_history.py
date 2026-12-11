"""Keep study lineage, evaluations and optimizer checkpoints in the selected ghost database."""

from __future__ import annotations

from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
import sqlite3

from pydantic import BaseModel

from pm.context_render.compiler_trace import TraceStore


class StudyEvent(BaseModel):
    run_id: str
    kind: str
    title: str
    parent: str = ""
    candidate: str = ""
    build_id: str = ""
    quality: float | None = None
    input_tokens: int | None = None
    seconds: float | None = None


class StudyHistory:
    """Short transactions let the IDE read new samples while four workers evaluate candidates."""

    def __init__(self, path: Path, run_id: str) -> None:
        self.path = path
        self.run_id = run_id
        with closing(sqlite3.connect(path, timeout=30)) as db, db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS compiler_study_events(
                    id INTEGER PRIMARY KEY, run_id TEXT NOT NULL, created_utc TEXT NOT NULL,
                    event TEXT NOT NULL, detail TEXT NOT NULL REFERENCES compiler_blobs(digest));
                CREATE INDEX IF NOT EXISTS compiler_study_run ON compiler_study_events(run_id,id);
                CREATE TABLE IF NOT EXISTS compiler_study_files(
                    run_id TEXT NOT NULL, name TEXT NOT NULL, content BLOB NOT NULL,
                    PRIMARY KEY(run_id,name));
                CREATE TABLE IF NOT EXISTS compiler_experiment_requests(
                    id TEXT PRIMARY KEY, digest TEXT NOT NULL, result_build TEXT, diagnostic TEXT);
            """)

    def begin_experiment(self, identifier: str, request: str) -> str | None:
        """A repeated HTTP delivery can retrieve a completed result without resampling the model."""
        with closing(sqlite3.connect(self.path, timeout=30)) as db, db:
            digest = TraceStore.write_blob(db, request)
            inserted = db.execute("INSERT OR IGNORE INTO compiler_experiment_requests(id,digest) VALUES(?,?)",
                                  (identifier, digest))
            if inserted.rowcount:
                return None
            previous, result, failure = db.execute(
                "SELECT digest,result_build,diagnostic FROM compiler_experiment_requests WHERE id=?", (identifier,)).fetchone()
            if previous != digest:
                raise ValueError(f"Experiment {identifier} already names a different request.")
            if result is None:
                raise ValueError(f"Experiment {identifier}: {failure or 'started; inspect the original attempt'}")
            return result

    def finish_experiment(self, identifier: str, build: str | None, diagnostic: str | None) -> None:
        with closing(sqlite3.connect(self.path, timeout=30)) as db, db:
            updated = db.execute("UPDATE compiler_experiment_requests SET result_build=?,diagnostic=? "
                                 "WHERE id=? AND result_build IS NULL AND diagnostic IS NULL", (build, diagnostic, identifier))
            if updated.rowcount != 1:
                raise ValueError(f"Experiment {identifier} has no outstanding request.")

    def append(self, event: StudyEvent, detail: str) -> None:
        if self.run_id != event.run_id:
            raise ValueError(f"Event belongs to {event.run_id}, expected {self.run_id}.")
        with closing(sqlite3.connect(self.path, timeout=30)) as db, db:
            digest = TraceStore.write_blob(db, detail)
            db.execute("INSERT INTO compiler_study_events(run_id,created_utc,event,detail) VALUES(?,?,?,?)",
                       (self.run_id, datetime.now(timezone.utc).isoformat(), event.model_dump_json(), digest))  # pm-lint: allow PM007 -- persist a typed event in the SQLite journal

    def samples(self) -> list[str]:
        with closing(sqlite3.connect(self.path, timeout=30)) as db:
            rows = db.execute("""SELECT b.body FROM compiler_study_events e JOIN compiler_blobs b ON e.detail=b.digest
                WHERE e.run_id=? AND json_extract(e.event,'$.kind')='sample' ORDER BY e.id""", (self.run_id,))
            return [row[0] for row in rows]

    def archive(self, directory: Path) -> None:
        """GEPA requires a real directory. Retain its library files and the CLI manifests for resume."""
        report_names = {"identity.json", "manifest.json", "numeric.json", "gepa.json", "candidate.json",
                        "result.json", "release.json", "reflection.log", "infeasible-proposals.log"}
        with closing(sqlite3.connect(self.path, timeout=30)) as db, db:
            for path in directory.rglob("*"):
                relative = path.relative_to(directory)
                if path.is_file() and (relative.as_posix() in report_names or relative.parts[0] == "gepa"):
                    db.execute("INSERT OR REPLACE INTO compiler_study_files VALUES(?,?,?)",
                               (self.run_id, path.relative_to(directory).as_posix(), path.read_bytes()))

    def restore(self, directory: Path) -> None:
        with closing(sqlite3.connect(self.path, timeout=30)) as db:
            for name, body in db.execute("SELECT name,content FROM compiler_study_files WHERE run_id=?", (self.run_id,)):
                target = (directory / name).resolve()
                if not target.is_relative_to(directory.resolve()) or target == directory.resolve():
                    raise ValueError(f"Invalid study artifact path {name!r}.")
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(body)
