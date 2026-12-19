"""Combine an old per-ghost compiler journal with its checkpoint before selecting the active bundle."""

from __future__ import annotations

from contextlib import closing
from pathlib import Path
import sqlite3

from pm.context_render.compiler_briefs import BriefStore
from pm.context_render.compiler_deployment import BundleService
from pm.context_render.compiler_trace import TraceStore
from pm.llm.compiler_exchange import initialize_study_accounts


LEGACY_TABLES = (
    "compiler_blobs", "compiler_builds", "compiler_inputs", "compiler_discovery", "compiler_build_timings",
    "compiler_failures", "compiler_attempts", "compiler_posts", "deployment_bundles", "active_bundles",
    "prompt_overlays", "activation_events", "release_decisions", "release_cases", "selected_candidates",
    "development_cases", "operator_feedback", "compiler_briefs", "compiler_study_budgets", "compiler_study_posts",
    "compiler_study_charges", "compiler_billing_reconciliation",
)


def import_legacy_journal(checkpoint: Path, source: Path | None = None) -> None:
    """Copy known rows in one transaction. Divergent pointers or schema mismatches abort the import."""
    if source is None:
        source = checkpoint.with_name(checkpoint.stem + ".input-triage.sqlite")
    if not source.is_file():
        return
    with closing(sqlite3.connect(checkpoint, timeout=30)) as db:
        if db.execute("SELECT 1 FROM sqlite_master WHERE name='compiler_imports'").fetchone():
            if db.execute("SELECT 1 FROM compiler_imports WHERE name=?", (source.name,)).fetchone():
                return
    TraceStore(checkpoint)
    BundleService(checkpoint)
    BriefStore(checkpoint)
    with closing(sqlite3.connect(checkpoint.resolve().as_uri() + "?mode=rw", uri=True, timeout=30)) as db, db:
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("PRAGMA trusted_schema=OFF")
        db.execute("ATTACH DATABASE ? AS legacy", (source.resolve().as_uri() + "?mode=ro",))
        db.execute("BEGIN IMMEDIATE")
        db.execute("CREATE TABLE IF NOT EXISTS compiler_imports(name TEXT PRIMARY KEY, imported_utc TEXT NOT NULL)")
        if db.execute("SELECT 1 FROM compiler_imports WHERE name=?", (source.name,)).fetchone():
            return
        initialize_study_accounts(db)
        tables = {row[0] for row in db.execute("SELECT name FROM legacy.sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")}
        unknown = tables.difference(LEGACY_TABLES)
        if unknown or "compiler_builds" not in tables:
            raise ValueError(f"Unknown legacy journal schema at {source}: {sorted(unknown)}")
        for table in LEGACY_TABLES:
            if table not in tables:
                continue
            current_columns = [row[1] for row in db.execute(f"PRAGMA main.table_info({table})")]
            previous_columns = [row[1] for row in db.execute(f"PRAGMA legacy.table_info({table})")]
            if current_columns != previous_columns:
                raise ValueError(f"Columns differ for {table} in {source}.")
            db.execute(f"INSERT OR IGNORE INTO main.{table} SELECT * FROM legacy.{table}")
            if db.execute(f"SELECT * FROM legacy.{table} EXCEPT SELECT * FROM main.{table} LIMIT 1").fetchone():
                raise ValueError(f"Conflicting {table} records in {source} and {checkpoint}.")
        db.execute("INSERT INTO compiler_imports VALUES(?,strftime('%Y-%m-%dT%H:%M:%fZ','now'))", (source.name,))
