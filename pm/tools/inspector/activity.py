"""Join one ghost's accepted cycles to the timing and model evidence that names them."""

from __future__ import annotations

import sqlite3
from collections import Counter
from collections.abc import Generator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import datetime
from operator import attrgetter
from pathlib import Path
from threading import Lock

from pydantic import BaseModel, Field, TypeAdapter

from pm.records.global_workspace import CodeletRunRef
from pm.tools.inspector.archived_calls import ArchivedCalls
from pm.tools.inspector.mental_channels import (
    MentalChannel,
    RecordedState,
    mental_channels,
)
from pm.tools.inspector.profile_spans import (
    EvidencePage,
    MeasuredSpan,
    ProfileDetail,
    ProfileQuery,
    ProfileSpanIndex,
)


class InspectorAgent(BaseModel):
    name: str
    group: str
    calls: int
    optimizable: bool
    optimization_calls: int = 0


class InspectorCall(BaseModel):
    id: str
    agent: str
    invocation: str
    started_at: str
    model: str
    status: str
    seconds: float | None = None
    optimization: bool = False
    preview: str = ""
    build: str | None = None


class ProfileCycle(BaseModel):
    tick: int
    slot: str
    summary: str
    at: datetime | None
    started: datetime | None = None
    ended: datetime | None = None
    observed_until: datetime | None = None
    window_basis: str = ""
    span_count: int = 0
    mental: list[float | None] | None = None
    relationship_entity_id: int | None = None
    codelets: list[CodeletRunRef] = Field(default_factory=list[CodeletRunRef])


class GhostProfile(BaseModel):
    cycles: list[ProfileCycle]
    spans: list[MeasuredSpan]
    total_spans: int
    next_offset: int | None
    total_cycles: int
    next_cycle_offset: int | None
    unassigned_count: int
    untimed_receipts: int
    mental_channels: tuple[MentalChannel, ...] = Field(default_factory=mental_channels)


class RecentActivity(BaseModel):
    description: str
    category: str
    at: str
    key: str
    agent: str = ""


class GhostOverview(BaseModel):
    name: str
    records: int
    cycles: int
    builds: int
    studies: int
    recent: list[RecentActivity]


def has_table(db: sqlite3.Connection, name: str) -> bool:
    return db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)).fetchone() is not None


EDITABLE_PROMPTS = ("input_triage", "needs_appraisal")
"""Compiled roles with a typed recipe editor and an isolated sample path."""


def experimental_builds(db: sqlite3.Connection, agent: str) -> set[str]:
    """Use the binding saved at compile time, including on each repair build."""
    rows = db.execute("""SELECT b.build_id FROM compiler_builds b
        JOIN compiler_blobs manifest ON manifest.digest=b.digest
        LEFT JOIN compiler_blobs plan ON plan.digest=manifest.body ->> '$.plan'
        WHERE b.prompt_id=? AND coalesce(
            plan.body ->> '$.binding.offline_experiment',
            manifest.body ->> '$.plan.binding.offline_experiment', 0)=1""", (agent,))
    return {build_id for (build_id,) in rows}


def stored_profile_cycles(db: sqlite3.Connection) -> list[ProfileCycle]:
    """Project just the recorded state and workspace fields used in the profiler."""
    codelet_runs = TypeAdapter(list[CodeletRunRef])
    rows = db.execute("""WITH ticks AS (SELECT tick FROM cycles UNION SELECT tick FROM workspace)
        SELECT t.tick,coalesce(c.payload ->> '$.timestamp',w.payload ->> '$.timestamp'),
            c.payload ->> '$.mental_state',w.payload ->> '$.slot_id',w.payload ->> '$.summary',
            w.payload ->> '$.trace.codelet_runs'
        FROM ticks t LEFT JOIN cycles c ON c.tick=t.tick LEFT JOIN workspace w ON w.tick=t.tick
        ORDER BY t.tick""")
    cycles: list[ProfileCycle] = []
    channels = mental_channels()
    for tick, timestamp, mental_json, slot, summary, codelets in rows:
        state = RecordedState.model_validate_json(mental_json) if mental_json is not None else None
        cycles.append(ProfileCycle(tick=tick, at=timestamp, mental=state.values(channels) if state else None,
            relationship_entity_id=state.relationship_entity() if state else None, slot=slot or "", summary=summary or "",
            codelets=codelet_runs.validate_json(codelets) if codelets is not None else []))
    return cycles


class GhostActivity:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.archive = ArchivedCalls(path.parent)
        self.profile_lock = Lock()
        self.profile_connection: sqlite3.Connection | None = None
        self.profile_view: ProfileSnapshot | None = None

    def connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path.resolve().as_uri() + "?mode=ro", uri=True, timeout=30)

    def overview(self) -> GhostOverview:
        """Read small stored totals and recent compiler activity without loading record bodies."""
        with closing(self.connect()) as db:
            records, = db.execute("SELECT count(*) FROM knoxels").fetchone()
            cycles, = db.execute("SELECT count(*) FROM cycles").fetchone()
            name, = db.execute("SELECT state ->> '$.state.companion_name' FROM character WHERE id=1").fetchone()
            builds = studies = 0
            recent: list[RecentActivity] = []
            if has_table(db, "compiler_builds"):
                builds, = db.execute("SELECT count(*) FROM compiler_builds").fetchone()
                if has_table(db, "compiler_build_overviews"):
                    for key, stamp, excerpt, agent in db.execute("""WITH latest AS (
                        SELECT max(b.rowid) item FROM compiler_builds b
                        JOIN compiler_build_overviews o USING(build_id) GROUP BY coalesce(nullif(o.invocation,''),b.build_id))
                        SELECT b.build_id,b.created_utc,o.input_excerpt,b.prompt_id FROM latest
                        JOIN compiler_builds b ON b.rowid=latest.item JOIN compiler_build_overviews o USING(build_id)
                        ORDER BY b.created_utc DESC LIMIT 4"""):
                        recent.append(RecentActivity(description=excerpt or "Compiled prompt", category="build",
                                                     at=stamp, key=key, agent=agent))
            if has_table(db, "compiler_study_events"):
                studies, = db.execute("SELECT count(DISTINCT run_id) FROM compiler_study_events").fetchone()
                overview = has_table(db, "compiler_build_overviews")
                excerpt = "o.input_excerpt" if overview else "NULL"
                join = "LEFT JOIN compiler_build_overviews o ON o.build_id=e.event ->> '$.build_id'" if overview else ""
                rows = db.execute(f"""WITH latest AS (SELECT max(id) item FROM compiler_study_events GROUP BY run_id)
                    SELECT e.run_id,e.created_utc,e.event ->> '$.kind',e.event ->> '$.title',{excerpt}
                    FROM latest JOIN compiler_study_events e ON e.id=latest.item {join}
                    ORDER BY e.id DESC LIMIT 4""")
                for key, stamp, kind, title, source_text in rows:
                    description = f"{kind.capitalize()} · {source_text}" if source_text else title
                    if key.startswith("playground-") and not source_text:
                        description = f"Playground · {kind}"
                    recent.append(RecentActivity(description=description, category="study", at=stamp, key=key))
            return GhostOverview(name=name, records=records, cycles=cycles, builds=builds,
                                 studies=studies, recent=sorted(recent, key=attrgetter("at"), reverse=True))

    def calls(self, agent: str, focus: str = "") -> list[InspectorCall]:
        historic = [InspectorCall(id=key, agent=agent, invocation=row.start.invocation_id,
                    started_at=row.start.started_at or row.start.time, model=row.start.model,
                    status=(row.finish.error or "completed") if row.finish else "open",
                    seconds=row.finish.elapsed_seconds if row.finish else None)
                    for key, row in self.archive.read().items() if row.agent == agent]
        with closing(self.connect()) as db:
            if agent == "unattributed":
                clause = ("AND p.hash NOT IN (SELECT request_hash FROM model_call_instances WHERE request_hash IS NOT NULL)"
                          if has_table(db, "model_call_instances") else "")
                rows = db.execute(f"""SELECT hash,json_extract(request,'$.model'),completion IS NOT NULL
                    FROM prompts p WHERE 1 {clause} ORDER BY p.rowid DESC""")
                archived = [InspectorCall(id=key, agent=agent, model=model, started_at="", invocation="",
                            status="completed" if finished else "request only") for key, model, finished in rows]
            else:
                archived = []
            if agent in EDITABLE_PROMPTS and has_table(db, "compiler_builds"):
                overview = has_table(db, "compiler_build_overviews")
                fields = "o.invocation,o.model,o.input_excerpt" if overview else "'','',''"
                join = "LEFT JOIN compiler_build_overviews o USING(build_id)" if overview else ""
                rows = db.execute(f"""SELECT b.build_id,b.created_utc,{fields},
                    (SELECT a.receipt ->> '$.status' FROM compiler_attempts a WHERE a.build_id=b.build_id ORDER BY a.rowid DESC LIMIT 1)
                    FROM compiler_builds b {join} WHERE b.prompt_id=? ORDER BY created_utc DESC""", (agent,))
                experimental = experimental_builds(db, agent)
                builds = [InspectorCall(id=key, build=key, optimization=key in experimental, agent=agent, invocation=inv or "", started_at=stamp, model=model or "",
                                      status=status or "compiled only", preview=excerpt or "") for key, stamp, inv, model, excerpt, status in rows]
                if focus and has_table(db,"model_call_instances"):
                    raw = db.execute("""SELECT invocation,started_at,model,status,seconds FROM model_call_instances
                        WHERE id=? AND agent=?""", (focus, agent)).fetchone()
                    if raw:
                        builds.insert(0, InspectorCall(id=focus,agent=agent,invocation=raw[0],started_at=raw[1],
                            model=raw[2],status=raw[3],seconds=raw[4]))
                return builds + historic
            if has_table(db, "model_call_instances"):
                rows = db.execute("""SELECT id,agent,invocation,started_at,model,status,seconds FROM model_call_instances
                    WHERE agent=? ORDER BY started_at DESC""", ("" if agent == "unattributed" else agent,))
                return [InspectorCall(id=key, agent=agent, invocation=inv, started_at=start, model=model,
                                      status=status, seconds=seconds) for key, _, inv, start, model, status, seconds in rows] + historic + archived
            return historic + archived

    def agents(self) -> list[InspectorAgent]:
        with closing(self.connect()) as db:
            groups: dict[str, str] = {}  # pm-lint: allow PM004 -- agent names index their registration category
            if has_table(db, "registered_agents"):
                groups.update(db.execute("SELECT name,category FROM registered_agents ORDER BY category"))
            counts: Counter[str] = Counter()
            if has_table(db, "model_call_instances"):
                for owner, total in db.execute("SELECT coalesce(nullif(agent,''),'unattributed'),count(*) FROM model_call_instances GROUP BY agent"):
                    counts[owner] = total
                unlinked, = db.execute("""SELECT count(*) FROM prompts WHERE hash NOT IN(
                    SELECT request_hash FROM model_call_instances WHERE request_hash IS NOT NULL)""").fetchone()
            else:
                unlinked, = db.execute("SELECT count(*) FROM prompts").fetchone()
            optimization_calls: Counter[str] = Counter()
            counts["unattributed"] += unlinked
            if has_table(db, "compiler_builds"):
                for agent in EDITABLE_PROMPTS:
                    total, = db.execute("SELECT count(*) FROM compiler_builds WHERE prompt_id=?", (agent,)).fetchone()
                    if total or agent == "input_triage":
                        counts[agent] = total
                        optimization_calls[agent] = len(experimental_builds(db, agent))
                        groups.setdefault(agent, "Workflow")
            counts.update(row.agent for row in self.archive.read().values())
            for name in counts:
                groups.setdefault(name, "Captured calls" if name != "unattributed" else "Archived calls")
            groups.setdefault("input_triage", "Workflow")
            return [InspectorAgent(name=name, group=group, calls=counts[name], optimizable=name in EDITABLE_PROMPTS,
                                   optimization_calls=optimization_calls[name])
                    for name, group in sorted(groups.items())]

    def close_profile(self) -> None:
        with self.profile_lock:
            if self.profile_connection is not None:
                self.profile_connection.close()
                self.profile_connection = None
            self.profile_view = None

    @contextmanager
    def profile_snapshot(self) -> Generator[ProfileSnapshot]:
        """Hold one read transaction so span links, counts and details describe the same recording."""
        with self.profile_lock:
            if self.profile_connection is None:
                self.profile_connection = sqlite3.connect(self.path.resolve().as_uri() + "?mode=ro", uri=True,
                                                         timeout=30, check_same_thread=False)
            db = self.profile_connection
            db.execute("BEGIN")
            try:
                revision, = db.execute("PRAGMA data_version").fetchone()
                files: list[ArchiveRevision] = []
                spans: list[Path] = []
                for root in self.archive.roots():
                    for directory, pattern in ((root / "runtime/profile","spans-*.jsonl"),(root / "logs/prompts","usage-*.jsonl")):
                        for path in sorted(directory.glob(pattern)):
                            info = path.stat()
                            files.append(ArchiveRevision(path,info.st_size,info.st_mtime_ns))
                            if pattern == "spans-*.jsonl":
                                spans.append(path)
                saved = self.profile_view
                if saved is None or saved.revision!=revision or saved.files!=files:
                    if saved is None or saved.files!=files:
                        self.archive.clear()
                    index = ProfileSpanIndex.load(db,self.archive,tuple(spans))
                    cycles = stored_profile_cycles(db)
                    known = {cycle.tick for cycle in cycles}
                    for tick in index.bounds.keys() - known:
                        cycles.append(ProfileCycle(tick=tick, slot="operation", summary="", at=None))
                    cycles.sort(key=attrgetter("tick"))
                    for cycle in cycles:
                        bounds = index.bounds.get(cycle.tick)
                        if bounds:
                            cycle.started, cycle.ended, cycle.window_basis = bounds.started, bounds.ended, bounds.basis
                            cycle.observed_until = bounds.observed_until
                            cycle.span_count = index.counts[cycle.tick]
                    saved = ProfileSnapshot(db, revision, files, index, cycles)
                    self.profile_view = saved
                yield saved
            finally:
                db.rollback()

    def profile(self, request: ProfileQuery | None = None) -> GhostProfile:
        selected = request or ProfileQuery()
        with self.profile_snapshot() as snapshot:
            count = len(snapshot.cycles)
            catalog = not selected.cycles and not selected.unassigned
            next_cycle = None
            if catalog:
                stop = max(0, count - selected.cycle_offset)
                start = max(0, stop - selected.cycle_limit)
                cycles = snapshot.cycles[start:stop]
                if start:
                    next_cycle = selected.cycle_offset + selected.cycle_limit
                spans: list[MeasuredSpan] = []
            else:
                cycles = [cycle for cycle in snapshot.cycles if cycle.tick in selected.cycles]
                spans = snapshot.index.selected(selected)
            end = selected.offset + selected.limit
            return GhostProfile(cycles=cycles, spans=spans[selected.offset:end], total_spans=len(spans),
                next_offset=end if end<len(spans) else None, total_cycles=count, next_cycle_offset=next_cycle,
                unassigned_count=snapshot.index.unassigned_count, untimed_receipts=snapshot.index.untimed_receipts,
                mental_channels=mental_channels() if catalog and not selected.cycle_offset else ())

    def span_detail(self, key: str, page: EvidencePage) -> ProfileDetail:
        with self.profile_snapshot() as snapshot:
            return snapshot.index.detail(snapshot.db,key,page)


@dataclass(frozen=True, slots=True)
class ArchiveRevision:
    path: Path
    size: int
    modified_ns: int


@dataclass(slots=True)
class ProfileSnapshot:
    db: sqlite3.Connection
    revision: int
    files: list[ArchiveRevision]
    index: ProfileSpanIndex
    cycles: list[ProfileCycle]
