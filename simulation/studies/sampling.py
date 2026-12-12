"""Sample a home once per role, preserving the boundary selected for the whole batch.

Personal studies balance time windows. Research studies reserve complete scenes before
looking at a role's available captures. A dated delivery alone cannot locate a rejected
draft. Only an explicit controller interval establishes research scene membership.
"""
from __future__ import annotations

from collections import defaultdict
from contextlib import closing
from dataclasses import dataclass, field
from math import ceil
from pathlib import Path
import sqlite3

from pydantic import BaseModel

from pm.memory.retrieval import utc_time
from simulation.studies.contracts import SceneTimeline, StudyCase, StudySource
from simulation.studies.settings import OptimizationSettings
from simulation.studies.targets import StudyAgent


WINDOW_SECONDS = 120


class Decision(BaseModel, frozen=True):
    case: StudyCase
    at: float | None
    identity: str
    window: str
    category: str = "ordinary"
    exposed: bool = False
    earliest: float | None = None
    by_scene: bool = False

    @property
    def group(self) -> str:
        """One unit of evidence for ranking. Repeated draws never create extra units."""
        return self.case.scene if self.by_scene else self.window


class Split(BaseModel, frozen=True):
    development: list[Decision]
    confirmation: list[Decision]
    excluded: int = 0
    source_run_id: str = ""
    reserved_scenes: tuple[str, ...] = ()
    warning: str = ""

    @property
    def cases(self) -> list[StudyCase]:
        return [r.case for r in self.development + self.confirmation]

    @property
    def development_groups(self) -> int:
        return len({r.group for r in self.development})

    @property
    def confirmation_groups(self) -> int:
        return len({r.group for r in self.confirmation})

    @property
    def development_windows(self) -> int:
        return len({r.window for r in self.development})

    @property
    def confirmation_windows(self) -> int:
        return len({r.window for r in self.confirmation})

    @property
    def development_scenes(self) -> int:
        return len({r.case.scene for r in self.development if r.case.scene}) if self.source_run_id else 0

    @property
    def confirmation_scenes(self) -> int:
        return len({r.case.scene for r in self.confirmation if r.case.scene}) if self.source_run_id else 0

    def record(self, database: Path, agent: StudyAgent, run_id: str, confirmation: bool) -> None:
        """Record opened scenes and decisions atomically, before their first model calls."""
        with closing(sqlite3.connect(database, timeout=30)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("""CREATE TABLE IF NOT EXISTS optimization_exposure(
                agent TEXT, identity TEXT, window TEXT, run_id TEXT, confirmation INTEGER,
                PRIMARY KEY(agent, identity, run_id))""")
            db.execute("""CREATE TABLE IF NOT EXISTS optimization_scene_exposure(
                source_run_id TEXT, scene TEXT, run_id TEXT, confirmation INTEGER,
                PRIMARY KEY(source_run_id,scene,run_id,confirmation))""")
            rows = self.confirmation if confirmation else self.development
            for row in rows:
                db.execute("INSERT INTO optimization_exposure VALUES (?,?,?,?,?)",
                           (agent.value, row.identity, row.window, run_id, int(confirmation)))
            if self.source_run_id:
                for scene in {row.case.scene for row in rows if row.case.scene}:
                    db.execute("INSERT INTO optimization_scene_exposure VALUES (?,?,?,?)",
                               (self.source_run_id, scene, run_id, int(confirmation)))


@dataclass(slots=True)
class Exposure:
    """Personal decisions are role-scoped. A research holdout covers every role in the home."""

    inputs: set[str] = field(default_factory=set[str])
    windows: set[str] = field(default_factory=set[str])
    sealed: set[str] = field(default_factory=set[str])
    used_scenes: set[str] = field(default_factory=set[str])
    closed_scenes: set[str] = field(default_factory=set[str])

    def read(self, db: sqlite3.Connection, agent: StudyAgent, timeline: SceneTimeline, research: bool) -> None:
        tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if "release_cases" in tables:
            self.sealed.update(r[0] for r in db.execute("SELECT build_id FROM release_cases"))
        if "development_cases" in tables:
            self.inputs.update(r[0].split(":")[-1] for r in db.execute("SELECT evidence_key FROM development_cases"))
        if "optimization_exposure" in tables:
            for identity, window in db.execute(
                    "SELECT identity,window FROM optimization_exposure WHERE agent=?", (agent.value,)):
                self.inputs.add(identity)
                self.windows.add(window)
        if not research or not timeline.scene_windows:
            return

        # A previous confirmation remains unavailable for either side when the newest scenes shift.
        if "optimization_scene_exposure" in tables:
            for scene, confirmed in db.execute(
                    "SELECT scene,confirmation FROM optimization_scene_exposure WHERE source_run_id=?", (timeline.id,)):
                self.used_scenes.add(scene)
                if confirmed:
                    self.closed_scenes.add(scene)
        if "optimization_exposure" in tables:
            # Older optimizer receipts only identified a two-minute bucket. Treat every intersecting
            # scene as exposed rather than guessing which side of a transition supplied the case.
            query = "SELECT DISTINCT window,confirmation FROM optimization_exposure"
            if "optimization_scene_exposure" in tables:
                query += " WHERE run_id NOT IN (SELECT run_id FROM optimization_scene_exposure)"
            for window, confirmed in db.execute(query):
                if not window.isdecimal():
                    continue
                start = int(window) * WINDOW_SECONDS
                end = start + WINDOW_SECONDS
                for span in timeline.scene_windows:
                    if span.start_utc.timestamp() < end and (span.end_utc is None or span.end_utc.timestamp() > start):
                        self.used_scenes.add(span.scene_id)
                        if confirmed:
                            self.closed_scenes.add(span.scene_id)

        # A compiler release or an earlier compiler-only study can expose a sibling in another role.
        if {"compiler_builds", "compiler_inputs"}.issubset(tables) and (self.inputs or self.sealed):
            for key, identity, stamp in db.execute(
                    "SELECT build_id,compiler_inputs.digest,created_utc FROM compiler_builds JOIN compiler_inputs USING(build_id)"):
                if self.sealed_input(key, identity):
                    self.closed_scenes.add(timeline.recorded_scene(utc_time(stamp).timestamp()))
                elif key in self.inputs or identity in self.inputs:
                    self.used_scenes.add(timeline.recorded_scene(utc_time(stamp).timestamp()))

    def sealed_input(self, key: str, identity: str) -> bool:
        return bool(self.sealed.intersection((key, "build:" + key, "input:" + identity)))


def spread(rows: list[Decision], limit: int) -> list[Decision]:
    """Cover separate groups first. Evenly spaced picks keep a long burst from filling the sample."""
    if len(rows) <= limit:
        return rows
    if limit <= 0:
        return []
    groups: dict[str, list[Decision]] = defaultdict(list)  # pm-lint: allow PM004 -- rows indexed by time group
    for row in rows:
        groups[row.group].append(row)
    result: list[Decision] = []
    remaining: list[list[Decision]] = list(groups.values())
    while remaining and len(result) < limit:
        count = min(limit - len(result), len(remaining))
        result.extend(remaining[index * len(remaining) // count].pop(0) for index in range(count))
        remaining = [group for group in remaining if group]
    return result


def chronology(row: Decision) -> float:
    return row.at or 0.0


def development_sample(rows: list[Decision], slots: int) -> list[Decision]:
    """Reserve a share for repairs and corrections, then spread other inputs across groups."""
    rare = spread([r for r in rows if r.category != "ordinary"], slots // 3)
    keys = {r.identity for r in rare}
    return rare + spread([r for r in rows if r.identity not in keys], slots - len(rare))


def research_split(ordered: list[Decision], settings: OptimizationSettings, timeline: SceneTimeline,
                   exposure: Exposure, oldest: float | None) -> Split:
    """Reserve the same complete scenes for sparse and frequent roles before choosing any cases."""
    if not timeline.scene_windows:
        return Split(development=development_sample(ordered, settings.max_cases), confirmation=[],
                     excluded=max(0, len(ordered) - settings.max_cases),
                     warning="Development only. No recorded controller scene intervals in this home.")

    # Resolve generation time even for direct callers of partition. A delivery label may refer
    # to the preceding scene when the controller rejected the draft before sending it.
    resolved: list[Decision] = []
    for row in ordered:
        scene = timeline.recorded_scene(row.at)
        if not scene:
            continue
        if row.by_scene and row.case.scene == scene:
            resolved.append(row)
        else:
            case = StudyCase(key=row.case.key, group=row.case.group, scene=scene, packet=row.case.packet)
            resolved.append(row.model_copy(update={"case": case, "by_scene": True}))  # pm-lint: allow PM005 -- verified interval

    # Multiple attempts at one scene count once, including a scene that is still in progress.
    incomplete: set[str] = set()
    scenes: list[str] = []
    first: dict[str, float] = {}  # pm-lint: allow PM004 -- earliest recorded start per scene
    for span, start in zip(timeline.scene_windows, timeline.starts, strict=True):
        if not span.completed or span.end_utc is None or (oldest is not None and start < oldest):
            incomplete.add(span.scene_id)
        if not scenes or span.scene_id != scenes[-1]:
            if span.scene_id in first:
                raise ValueError(f"Scene {span.scene_id} resumed after another stage in {timeline.id}.")
            scenes.append(span.scene_id)
            first[span.scene_id] = start
    complete = [scene for scene in scenes if scene not in incomplete]
    count = min(max(0, len(complete) - 1), ceil(len(complete) * settings.holdout_fraction))
    reserved = tuple(complete[-count:]) if count else ()
    available = set(complete) - exposure.closed_scenes
    seen = exposure.used_scenes | {r.case.scene for r in resolved if r.exposed}
    held = [row for row in resolved if row.case.scene in reserved and row.case.scene in available]
    # Avoid exposing an adjacent burst when a scene starts partway through its two-minute window.
    boundary_windows = {row.window for row in held}
    if reserved:
        boundary_windows.add(str(int(first[reserved[0]] // WINDOW_SECONDS)))
    train = [row for row in resolved if row.case.scene in available and row.case.scene not in reserved
             and row.window not in boundary_windows]
    limit = min(settings.max_cases - 1, ceil(settings.max_cases * settings.holdout_fraction))
    confirmation = spread([r for r in held if r.case.scene not in seen], limit) if train else []
    development = development_sample(train, settings.max_cases - len(confirmation))
    warning = ""
    if not train:
        warning = "No eligible development scenes. Reserved scenes remain sealed."
    elif not confirmation:
        warning = "Development only. No unused complete confirmation scene for this role."
    return Split(development=development, confirmation=confirmation, source_run_id=timeline.id,
                 reserved_scenes=reserved, excluded=len(ordered) - len(development) - len(confirmation),
                 warning=warning)


def partition(rows: list[Decision], settings: OptimizationSettings, timeline: SceneTimeline | None = None,
              exposure: Exposure | None = None, oldest: float | None = None) -> Split:
    """A missing research clock never silently weakens the gate to personal time windows."""
    ordered = sorted(rows, key=chronology, reverse=True)  # pm-lint: allow PM003 -- standard timestamp sort key
    if settings.mode == "research":
        return research_split(ordered, settings, timeline or SceneTimeline(timeline=[]), exposure or Exposure(), oldest)
    windows = list(dict.fromkeys(r.window for r in ordered if r.at is not None))
    n = min(len(windows) - 1, ceil(len(windows) * settings.holdout_fraction))
    reserved: set[str] = set(windows[:max(0, n)]) if settings.max_cases > 1 else set()
    seen = {r.window for r in ordered if r.exposed}
    eligible = [r for r in ordered if r.window in reserved - seen]
    limit = min(settings.max_cases - 1, ceil(settings.max_cases * settings.holdout_fraction))
    confirmation = spread(eligible, limit)
    if not confirmation:
        reserved.clear()
    boundary = min((r.earliest or r.at or 0 for r in ordered if r.window in reserved), default=float("inf"))
    train = [r for r in ordered if r.window not in reserved and (r.at is None or r.at < boundary)]
    if not train and confirmation:
        # A long invocation can span every older group. Keep the study development-only in that case.
        train = ordered
        confirmation = []
    development = development_sample(train, settings.max_cases - len(confirmation))
    source_run_id = timeline.id if timeline and timeline.scene_windows else ""
    return Split(development=development, confirmation=confirmation, source_run_id=source_run_id,
                 excluded=len(rows) - len(development) - len(confirmation))


@dataclass(frozen=True, slots=True)
class Capture:
    at: float | None
    identity: str
    category: str


def capture(db: sqlite3.Connection, case: StudyCase, agent: StudyAgent) -> Capture:
    if agent == StudyAgent.History:
        stamp = db.execute("SELECT json_extract(payload,'$.data.timestamp_creation') FROM knoxels WHERE id=?",
                           (case.key,)).fetchone()
        return Capture(utc_time(stamp[0]).timestamp() if stamp and stamp[0] else None, case.key, "ordinary")
    if case.packet is not None:
        clock = case.packet.with_suffix(".utc")
        at = utc_time(clock.read_text(encoding="utf-8")).timestamp() if clock.is_file() else None
        return Capture(at, case.key, "ordinary")
    if agent == StudyAgent.Actor:
        stamp, digest = db.execute("SELECT started_at,request_hash FROM model_call_instances WHERE id=?",
                                   (case.key,)).fetchone()
        return Capture(utc_time(stamp).timestamp(), digest, "ordinary")
    stamp, identity, category = db.execute("""
        SELECT b.created_utc,i.digest,
            CASE WHEN EXISTS (SELECT 1 FROM compiler_attempts WHERE build_id=b.build_id
                              AND json_extract(receipt,'$.status')!='accepted') THEN 'repair'
            WHEN instr(lower(o.input_excerpt),'correct') OR instr(lower(o.input_excerpt),'critical')
                OR instr(lower(o.input_excerpt),'cancellation') THEN 'correction'
            ELSE 'ordinary' END
        FROM compiler_builds b JOIN compiler_inputs i USING(build_id)
        JOIN compiler_build_overviews o USING(build_id) WHERE b.build_id=?""", (case.key,)).fetchone()
    return Capture(utc_time(stamp).timestamp(), identity, category)


def sample(source: StudySource, agent: StudyAgent, cases: list[StudyCase], settings: OptimizationSettings,
           timeline: SceneTimeline | None = None) -> Split:
    """Read archived clocks and provenance. All roles in one batch receive the same frozen timeline."""
    archive = timeline if timeline is not None else SceneTimeline.read(source.database)
    oldest = None
    if settings.history_days:
        oldest = archive.sampled_at - settings.history_days * 86400
    database = source.database
    research = settings.mode == "research"
    exposure = Exposure()
    if not cases:
        return partition([], settings, archive, exposure, oldest)
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True, timeout=30)) as home:
        exposure.read(home, agent, archive, research)
    controller = database.with_name("simulation.db")
    if agent in (StudyAgent.Actor, StudyAgent.Draft, StudyAgent.Stage) and controller.exists():
        database = controller
    anchors: dict[str, str] = {}  # pm-lint: allow PM004 -- latest time bucket per invocation
    earliest: dict[str, float] = {}  # pm-lint: allow PM004 -- oldest sibling in each window
    invocations: dict[str, str] = {}  # pm-lint: allow PM004 -- controller scene per invocation
    ambiguous: set[str] = set()
    unique: set[str] = set()
    rows: list[Decision] = []
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as db:
        for case in cases:
            source_row = capture(db, case, agent)
            at, identity = source_row.at, source_row.identity
            if oldest is not None and at is not None and at < oldest:
                continue
            scene = archive.recorded_scene(at)
            if exposure.sealed_input(case.key, identity):
                if scene:
                    exposure.closed_scenes.add(scene)
                continue
            if identity in unique:
                continue
            unique.add(identity)
            # Actor, history and Story groups describe a relationship or controller, not an invocation.
            window = str(int(at // WINDOW_SECONDS)) if at is not None else "undated:" + case.key
            if case.group and agent not in (StudyAgent.History, StudyAgent.Story, StudyAgent.Actor):
                window = anchors.setdefault(case.group, window)
                if research and invocations.setdefault(case.group, scene) != scene:
                    ambiguous.add(case.group)
            if at is not None:
                earliest[window] = min(at, earliest.get(window, at))
            if archive.scene_windows:
                case = StudyCase(key=case.key, group=case.group, scene=scene, packet=case.packet)
            rows.append(Decision(case=case, at=at, identity=identity, window=window, category=source_row.category,
                                 by_scene=research and bool(scene), exposed=identity in exposure.inputs
                                 or case.key in exposure.inputs or window in exposure.windows))

    stamped = [r.model_copy(update={"earliest": earliest.get(r.window)}) for r in rows  # pm-lint: allow PM005 -- actual sibling timestamp
               if r.case.group not in ambiguous]
    split = partition(stamped, settings, archive, exposure, oldest)
    if ambiguous:
        return split.model_copy(update={"excluded": split.excluded + len(rows) - len(stamped)})  # pm-lint: allow PM005 -- crossed stages
    return split
