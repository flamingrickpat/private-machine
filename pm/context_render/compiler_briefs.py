"""Publish revision-bound extractive views and capture their availability for replay.

Ready entries are immutable. Old revisions stay inspectable. A new source,
scope, projection, preservation rule or writer profile produces another key.
Runtime preparation reads these records without scheduling or performing work.
"""
from __future__ import annotations

from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
import sqlite3
from typing import Literal

from pm.utils.llm_validation import format_error
from pm.context_render.compiler.briefs import BriefIdentity, BriefRejected, BriefSource
from pm.context_render.compiler.contracts import (
    BriefAvailability, BuildSnapshot, CompilerRecord, PreparedView, ResolvedSpec, TaskContract,
)
from pm.context_render.compiler.pools import project_pools


class BriefArtifact(CompilerRecord):
    identity: BriefIdentity
    status: Literal["pending", "ready", "rejected"]
    created_utc: datetime
    finished_utc: datetime | None = None
    source_build_id: str
    candidate_key: str
    writer_build_id: str | None = None
    writer_attempt_id: str | None = None
    selected_indices: tuple[int, ...] = ()
    required_indices: tuple[int, ...] = ()
    view: PreparedView | None = None
    diagnostic: str = ""


class BriefStore:
    def __init__(self, path: Path) -> None:
        self.path = path
        with closing(sqlite3.connect(path,timeout=30)) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS compiler_briefs (
                artifact_id TEXT PRIMARY KEY, status TEXT NOT NULL, body TEXT NOT NULL)""")

    def lookup(self, identity: BriefIdentity) -> BriefArtifact | None:
        with closing(sqlite3.connect(self.path,timeout=30)) as db:
            row = db.execute("SELECT status,body FROM compiler_briefs WHERE artifact_id=?",
                             (identity.fingerprint(),)).fetchone()
        if row is None:
            return None
        artifact = BriefArtifact.model_validate_json(row[1])
        if artifact.identity != identity or artifact.status != row[0]:
            raise ValueError(f"BRIEF artifact identity or publication status differs at {identity.fingerprint()}.")
        return artifact

    def begin(self, source: BriefSource, source_build_id: str) -> BriefArtifact:
        artifact = BriefArtifact(identity=source.identity,status="pending",created_utc=datetime.now(timezone.utc),
                                 source_build_id=source_build_id,candidate_key=source.candidate.key)
        with closing(sqlite3.connect(self.path,timeout=30)) as db, db:
            db.execute("INSERT OR IGNORE INTO compiler_briefs VALUES (?,?,?)",
                       (source.identity.fingerprint(),"pending",artifact.model_dump_json()))  # pm-lint: allow PM007 -- SQLite record
        stored = self.lookup(source.identity)
        assert stored is not None
        return stored

    def bind_writer(self, pending: BriefArtifact, writer_build: str) -> None:
        """Record the exact model request before the first physical POST."""
        if pending.writer_build_id is not None:
            raise ValueError(f"{pending.candidate_key}: a writer has already been bound.")
        pending = pending.model_copy(update={"writer_build_id":writer_build})  # pm-lint: allow PM005 -- immutable pending receipt
        with closing(sqlite3.connect(self.path,timeout=30)) as db, db:
            changed = db.execute("UPDATE compiler_briefs SET body=? WHERE artifact_id=? AND status='pending'"
                " AND json_extract(body,'$.writer_build_id') IS NULL",
                (pending.model_dump_json(),pending.identity.fingerprint())).rowcount  # pm-lint: allow PM007 -- SQLite artifact serialization
            if changed != 1:
                raise ValueError(f"{pending.candidate_key}: pending BRIEF writer changed.")

    def finish(self, source: BriefSource, artifact: BriefArtifact) -> None:
        if artifact.status == "pending" or (artifact.status == "ready") != (artifact.view is not None):
            raise ValueError("A completed BRIEF requires a ready view or a rejected diagnostic.")
        if artifact.identity != source.identity:
            raise ValueError("Cannot publish an excerpt for a different source or recipe.")
        if artifact.status == "ready" and artifact.view != source.extract(source.sentences(),artifact.selected_indices):
            raise ValueError("BRIEF text failed source preservation at publication.")
        if artifact.status == "rejected" and not artifact.diagnostic:
            raise ValueError("A rejected BRIEF requires a diagnostic.")
        with closing(sqlite3.connect(self.path,timeout=30)) as db, db:
            cursor = db.execute("UPDATE compiler_briefs SET status=?,body=? WHERE artifact_id=? AND status='pending'",
                (artifact.status,artifact.model_dump_json(),artifact.identity.fingerprint()))  # pm-lint: allow PM007 -- atomic publication
            if cursor.rowcount != 1:
                raise ValueError(f"Cannot replace already published BRIEF {artifact.identity.fingerprint()}.")

    def capture(self, contract: TaskContract, spec: ResolvedSpec, snapshot: BuildSnapshot) -> tuple[BriefAvailability,...]:
        snapshot.validate_read_grant(contract)
        recipes = {policy.source:policy.brief for policy in spec.sources if policy.brief is not None}
        records = {record.identity.key.record_id:record for record in snapshot.records}
        result: list[BriefAvailability] = []
        for candidate in project_pools(spec,snapshot).candidates:
            recipe = recipes.get(candidate.source)
            if recipe is None or candidate.required:
                continue
            record = records.get(candidate.record_id) if candidate.record_id is not None else None
            try:
                source = BriefSource.authorize(candidate,record,recipe,snapshot.grant)
            except BriefRejected as error:
                result.append(BriefAvailability(candidate_key=candidate.key,source=candidate.source,
                    recipe_id=recipe.fingerprint(),status="ineligible",diagnostic=format_error(error)))
                continue
            artifact = self.lookup(source.identity)
            result.append(BriefAvailability(candidate_key=candidate.key,source=candidate.source,recipe_id=recipe.fingerprint(),
                artifact_id=source.identity.fingerprint(),status=artifact.status if artifact else "missing",
                diagnostic=artifact.diagnostic if artifact else "No backfill for this exact source and recipe.",
                view=artifact.view if artifact else None,selected_indices=artifact.selected_indices if artifact else ()))
        return tuple(result)
