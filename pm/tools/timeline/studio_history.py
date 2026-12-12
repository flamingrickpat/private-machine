"""Read the recorded recipe ancestry, scores and evidence for a single ghost study.

An optimizer proposal records a parent recipe. A score measures a recipe on a case.
Selection events compare candidates and do not establish ancestry. Older studies and
the playground use different hashes for the same spec, so verify their own recorded
identity before showing a recipe as the source of a diff.
"""
from __future__ import annotations

import sqlite3
from difflib import SequenceMatcher
from enum import StrEnum
from operator import attrgetter
from pydantic import BaseModel

from pm.context_render.compiler import ResolvedSpec
from pm.context_render.compiler_deployment import Bundle, fingerprint
from pm.context_render.compiler_history import StudyEvent
from pm.context_render.compiler_trace import TraceStore


class EventSummary(StudyEvent):
    id: int
    utc: str
    agent: str | None
    split: str | None
    source_build: str | None
    attempt_id: str | None
    source_valid: bool | None
    replay_valid: bool | None
    retry_count: int | None
    initial_build: str | None


class StudySummary(BaseModel):
    run_id: str
    events: int
    updated: str
    agents: tuple[str, ...]
    ghost_run: bool


class RecipeEnvelope(BaseModel):
    spec: ResolvedSpec


class SelectedRecipe(BaseModel):
    selected: ResolvedSpec


class LineChangeKind(StrEnum):
    Equal = "equal"
    Insert = "insert"
    Delete = "delete"
    Replace = "replace"


class LineChange(BaseModel):
    """Zero-based slices into both complete YAML documents, including equal intervals."""
    kind: LineChangeKind
    before_start: int
    before_end: int
    after_start: int
    after_end: int


class RecipeComparison(BaseModel):
    before: list[str]
    after: list[str]
    changes: list[LineChange]

    @classmethod
    def compare(cls, before: ResolvedSpec, after: ResolvedSpec) -> RecipeComparison:
        before_lines = before.export_yaml().splitlines()
        after_lines = after.export_yaml().splitlines()
        matcher = SequenceMatcher(None, before_lines, after_lines, autojunk=False)
        changes = [LineChange(kind=LineChangeKind(kind), before_start=a, before_end=b, after_start=c, after_end=d)
                   for kind, a, b, c, d in matcher.get_opcodes()]
        return cls(before=before_lines, after=after_lines, changes=changes)


def recorded_recipe(spec: ResolvedSpec, identifier: str) -> ResolvedSpec:
    """Reject a mislabeled journal entry before displaying a diff against the wrong text."""
    if identifier not in (spec.fingerprint(), fingerprint(spec)):
        raise ValueError(f"Recorded candidate {identifier} does not match the retained recipe.")
    return spec


class StudyIndex:
    """Uses the caller's read-only SQLite connection; large artifacts load on selection."""

    def __init__(self, database: sqlite3.Connection, store: TraceStore, tables: set[str]) -> None:
        self.database = database
        self.store = store
        self.tables = tables

    def ghost_runs(self, run_id: str | None = None) -> list[StudySummary]:
        """Read the identity committed by the launcher before a worker can write any events."""
        if "ghost_optimizations" not in self.tables:
            return []
        columns = {row[1] for row in self.database.execute("PRAGMA table_info(ghost_optimizations)")}
        # The original schema only supported input triage. Reading an archive never migrates it.
        agent = "agent" if "agent" in columns else "'input_triage'"
        sql = f"SELECT run_id,created_utc,{agent} FROM ghost_optimizations"
        rows = (self.database.execute(sql) if run_id is None else
                self.database.execute(sql + " WHERE run_id=?", (run_id,)))
        return [StudySummary(run_id=key, events=0, updated=created, agents=(owner,), ghost_run=True)
                for key, created, owner in rows]

    def summaries(self) -> list[StudySummary]:
        runs = {run.run_id: run for run in self.ghost_runs()}
        if "compiler_study_events" in self.tables:
            rows = self.database.execute("""SELECT e.run_id, count(*), max(e.created_utc),
                group_concat(DISTINCT b.prompt_id) FROM compiler_study_events e
                LEFT JOIN compiler_builds b ON b.build_id=json_extract(e.event,'$.build_id')
                GROUP BY e.run_id ORDER BY e.run_id""")
            for key, count, updated, agent_names in rows:
                durable = runs.get(key)
                if durable is not None:
                    durable.events = count
                    durable.updated = updated
                    continue
                agents: set[str] = set(agent_names.split(",")) if agent_names else set()
                # Earlier research and playground journals can name the agent before their first replay.
                recipes = self.database.execute("""SELECT DISTINCT json_extract(b.body,'$.prompt_id')
                    FROM compiler_study_events e JOIN compiler_blobs b ON b.digest=e.detail
                    WHERE e.run_id=? AND json_extract(e.event,'$.kind') IN
                    ('baseline','agent recipe','context proposal','layout proposal','instruction proposal','reflection')""", (key,))
                agents.update(name for (name,) in recipes if name)
                runs[key] = StudySummary(run_id=key, events=count, updated=updated,
                                         agents=tuple(sorted(agents)), ghost_run=False)
        return sorted(runs.values(), key=attrgetter("updated"), reverse=True)

    def events(self, run: str) -> list[EventSummary]:
        if "compiler_study_events" not in self.tables:
            return []
        jobs = self.ghost_runs(run)
        owner = jobs[0].agents[0] if jobs else None
        rows = self.database.execute("""SELECT e.id,e.created_utc,e.event,b.prompt_id,
            CASE WHEN json_valid(d.body) THEN json_extract(d.body,'$.split') END,
            CASE WHEN json_valid(d.body) THEN coalesce(json_extract(d.body,'$.source_build'),json_extract(d.body,'$.case.key')) END,
            CASE WHEN json_valid(d.body) THEN coalesce(json_extract(d.body,'$.replay_attempt'),
                json_extract(d.body,'$.attempt_id')) END,
            CASE WHEN json_valid(d.body) THEN coalesce(json_extract(d.body,'$.prompt_id'),
                json_extract(d.body,'$.spec.prompt_id')) END,
            CASE WHEN json_valid(d.body) THEN json_extract(d.body,'$.source_valid') END,
            CASE WHEN json_valid(d.body) THEN coalesce(json_extract(d.body,'$.valid'),json_extract(d.body,'$.product.valid')) END,
            CASE WHEN json_valid(d.body) THEN json_extract(d.body,'$.generation.calls') END
            FROM compiler_study_events e LEFT JOIN compiler_builds b ON b.build_id=json_extract(e.event,'$.build_id')
            LEFT JOIN compiler_blobs d ON d.digest=e.detail AND json_extract(e.event,'$.kind') IN
                ('sample','agent replay','agent recipe','baseline','context proposal','layout proposal','instruction proposal','reflection','request preview',
                 'request sample','preview','selection')
            WHERE e.run_id=? ORDER BY e.id""", (run,))
        summary_rows: list[EventSummary] = []
        for number, utc, body, agent, split, source, attempt, spec_agent, source_valid, replay_valid, calls in rows:
            event = StudyEvent.model_validate_json(body)
            retry_count: int | None = max(0, calls - 1) if calls is not None else None
            initial_build: str | None = None
            if attempt and "compiler_attempts" in self.tables:
                # A repair can have its own compiled build. Follow the saved call lineage.
                root = self.database.execute("""WITH RECURSIVE chain(build_id,parent,depth) AS (
                    SELECT build_id,json_extract(receipt,'$.parent_attempt'),0 FROM compiler_attempts
                    WHERE attempt_id=?
                    UNION ALL
                    SELECT a.build_id,json_extract(a.receipt,'$.parent_attempt'),chain.depth+1
                    FROM chain JOIN compiler_attempts a ON a.attempt_id=chain.parent
                ) SELECT build_id,depth FROM chain WHERE parent IS NULL""", (attempt,)).fetchone()
                if root:
                    initial_build, retry_count = root
            summary_rows.append(EventSummary(id=number, utc=utc, agent=owner or agent or spec_agent, split=split,
                source_build=source, attempt_id=attempt, source_valid=source_valid, replay_valid=replay_valid,
                initial_build=initial_build, retry_count=retry_count, run_id=run, kind=event.kind, title=event.title,
                candidate=event.candidate, parent=event.parent, build_id=event.build_id,
                quality=event.quality, input_tokens=event.input_tokens, seconds=event.seconds))
        return summary_rows

    def recipe(self, run: str, candidate: str) -> ResolvedSpec | None:
        rows = self.database.execute("""SELECT json_extract(event,'$.kind'), detail,
            json_extract(event,'$.build_id') FROM compiler_study_events WHERE run_id=?
            AND json_extract(event,'$.candidate')=? ORDER BY id""", (run, candidate))
        for kind, digest, build_id in rows:
            if kind in ("baseline", "agent recipe", "context proposal", "layout proposal", "instruction proposal", "reflection"):
                return recorded_recipe(ResolvedSpec.model_validate_json(self.store.artifact_body(self.database, digest)), candidate)
            if kind in ("request preview", "request sample", "preview", "context score"):
                return recorded_recipe(RecipeEnvelope.model_validate_json(self.store.artifact_body(self.database, digest)).spec, candidate)
            if kind in ("context selection", "reflection selection"):
                return recorded_recipe(SelectedRecipe.model_validate_json(self.store.artifact_body(self.database, digest)).selected, candidate)
            if kind in ("sample", "preview ready", "accepted sample", "retained after rejection") and build_id:
                # Legacy experiment requests stored the parent build in their 'sample' event.
                resolved = self.store.load(build_id).plan.spec
                if candidate in (resolved.fingerprint(), fingerprint(resolved)):
                    return resolved
        if "deployment_bundles" in self.tables:
            row = self.database.execute("""SELECT d.manifest FROM compiler_study_events e
                JOIN compiler_blobs b ON b.digest=e.detail JOIN deployment_bundles d
                ON d.bundle_id=json_extract(b.body,'$.baseline_bundle')
                WHERE e.run_id=? AND json_extract(e.event,'$.kind')='start' LIMIT 1""", (run,)).fetchone()
            if row:
                resolved = Bundle.model_validate_json(row[0]).spec
                if candidate in (resolved.fingerprint(), fingerprint(resolved)):
                    return resolved
        # A first playground edit can change the recipe immediately. Its parent is in the input build.
        row = self.database.execute("""SELECT json_extract(event,'$.build_id') FROM compiler_study_events
            WHERE run_id=? AND json_extract(event,'$.parent')=? AND json_extract(event,'$.kind') IN
            ('preview','sample','request preview','request sample') ORDER BY id LIMIT 1""", (run, candidate)).fetchone()
        if row and row[0]:
            resolved = self.store.load(row[0]).plan.spec
            if candidate in (resolved.fingerprint(), fingerprint(resolved)):
                return resolved
        return None

    def related_runs(self, build_id: str, bundle_id: str) -> tuple[str, ...]:
        runs: set[str] = set()
        if "compiler_study_events" in self.tables:
            rows = self.database.execute("""SELECT DISTINCT run_id FROM compiler_study_events
                WHERE json_extract(event,'$.build_id')=?""", (build_id,))
            runs.update(run for (run,) in rows)
        if "selected_candidates" in self.tables:
            rows = self.database.execute("SELECT selection_run FROM selected_candidates WHERE bundle_id=?", (bundle_id,))
            runs.update(run for (run,) in rows)
        if "ghost_optimizations" in self.tables and "deployment_bundles" in self.tables:
            row = self.database.execute("""SELECT g.run_id FROM deployment_bundles b
                JOIN ghost_optimizations g ON g.run_id=json_extract(b.manifest,'$.provenance')
                WHERE b.bundle_id=?""", (bundle_id,)).fetchone()
            if row:
                runs.add(row[0])
        return tuple(sorted(runs))
