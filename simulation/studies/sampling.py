"""Form a chronological holdout before sampling any role. Personal evidence stays in this home.

A group is a real invocation and nearby decisions in the same short window. A scene can
span many windows. Old packets without a trustworthy clock remain development-only.
"""
from __future__ import annotations

from collections import defaultdict
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
from math import ceil
from pathlib import Path
import sqlite3

from pydantic import BaseModel

from simulation.studies.contracts import StudyCase, StudySource
from simulation.studies.settings import OptimizationSettings
from simulation.studies.targets import StudyAgent


class Decision(BaseModel, frozen=True):
    case: StudyCase
    at: float | None
    identity: str
    window: str
    category: str = "ordinary"
    exposed: bool = False
    earliest: float | None = None


class Split(BaseModel, frozen=True):
    development: list[Decision]
    confirmation: list[Decision]
    excluded: int = 0

    @property
    def cases(self) -> list[StudyCase]:
        return [r.case for r in self.development + self.confirmation]

    def record(self, database: Path, agent: StudyAgent, run_id: str, confirmation: bool) -> None:
        """Register exposure at first use, including a comparison interrupted after the first draw."""
        with closing(sqlite3.connect(database, timeout=30)) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS optimization_exposure(
                agent TEXT, identity TEXT, window TEXT, run_id TEXT, confirmation INTEGER,
                PRIMARY KEY(agent, identity, run_id))""")
            for row in self.confirmation if confirmation else self.development:
                db.execute("INSERT INTO optimization_exposure VALUES (?,?,?,?,?)",
                           (agent.value, row.identity, row.window, run_id, int(confirmation)))


def spread(rows: list[Decision], limit: int) -> list[Decision]:
    """Cover separate groups first. Evenly spaced picks keep a long burst from filling the sample."""
    if len(rows) <= limit:
        return rows
    if limit <= 0:
        return []
    groups: dict[str, list[Decision]] = defaultdict(list)  # pm-lint: allow PM004 -- rows indexed by time group
    for row in rows:
        groups[row.window].append(row)
    result: list[Decision] = []
    remaining: list[list[Decision]] = list(groups.values())
    while remaining and len(result) < limit:
        count = min(limit - len(result), len(remaining))
        result.extend(remaining[index * len(remaining) // count].pop(0) for index in range(count))
        remaining = [group for group in remaining if group]
    return result


def chronology(row: Decision) -> float:
    return row.at or 0.0


def partition(rows: list[Decision], settings: OptimizationSettings) -> Split:
    """The newest complete windows are sealed even when only some of their decisions are drawn."""
    ordered = sorted(rows, key=chronology, reverse=True)  # pm-lint: allow PM003 -- standard timestamp sort key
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
    slots = settings.max_cases - len(confirmation)
    rare = spread([r for r in train if r.category != "ordinary"], slots // 3)
    keys = {r.identity for r in rare}
    development = rare + spread([r for r in train if r.identity not in keys], slots - len(rare))
    return Split(development=development, confirmation=confirmation,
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
        return Capture(datetime.fromisoformat(stamp[0]).timestamp() if stamp and stamp[0] else None, case.key, "ordinary")
    if case.packet is not None:
        clock = case.packet.with_suffix(".utc")
        at = datetime.fromisoformat(clock.read_text(encoding="utf-8")).timestamp() if clock.is_file() else None
        return Capture(at, case.key, "ordinary")
    if agent == StudyAgent.Actor:
        stamp, digest = db.execute("SELECT started_at,request_hash FROM model_call_instances WHERE id=?",
                                   (case.key,)).fetchone()
        return Capture(datetime.fromisoformat(stamp).timestamp(), digest, "ordinary")
    stamp, identity, category = db.execute("""
        SELECT b.created_utc,i.digest,
            CASE WHEN EXISTS (SELECT 1 FROM compiler_attempts WHERE build_id=b.build_id
                              AND json_extract(receipt,'$.status')!='accepted') THEN 'repair'
            WHEN instr(lower(o.input_excerpt),'correct') OR instr(lower(o.input_excerpt),'critical')
                OR instr(lower(o.input_excerpt),'cancellation') THEN 'correction'
            ELSE 'ordinary' END
        FROM compiler_builds b JOIN compiler_inputs i USING(build_id)
        JOIN compiler_build_overviews o USING(build_id) WHERE b.build_id=?""", (case.key,)).fetchone()
    return Capture(datetime.fromisoformat(stamp).timestamp(), identity, category)


def sample(source: StudySource, agent: StudyAgent, cases: list[StudyCase], settings: OptimizationSettings) -> Split:
    """Read only. Keep duplicate receipts and cross-window workflow siblings on one side."""
    if not cases:
        return Split(development=[], confirmation=[])
    oldest = datetime.now(timezone.utc).timestamp() - settings.history_days * 86400
    database = source.database
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as home:
        tables = {r[0] for r in home.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        exposed: set[str] = set()
        windows: set[str] = set()
        if "optimization_exposure" in tables:
            for identity, window in home.execute(
                    "SELECT identity,window FROM optimization_exposure WHERE agent=?", (agent.value,)):
                exposed.add(identity)
                windows.add(window)
        sealed: set[str] = {r[0] for r in home.execute("SELECT build_id FROM release_cases")} if "release_cases" in tables else set()
        if "development_cases" in tables:
            exposed.update(r[0].split(":")[-1] for r in home.execute("SELECT evidence_key FROM development_cases"))
    controller = database.with_name("simulation.db")
    if agent in (StudyAgent.Actor, StudyAgent.Draft, StudyAgent.Stage) and controller.exists():
        database = controller
    anchors: dict[str, str] = {}  # pm-lint: allow PM004 -- latest time bucket per invocation
    earliest: dict[str, float] = {}  # pm-lint: allow PM004 -- oldest sibling in each window
    unique: set[str] = set()
    rows: list[Decision] = []
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as db:
        for case in cases:
            source_row = capture(db, case, agent)
            at, identity = source_row.at, source_row.identity
            if settings.history_days and at is not None and at < oldest:
                continue
            if identity in unique or sealed.intersection((case.key, "build:" + case.key, "input:" + identity)):
                continue
            unique.add(identity)
            # Keep two-minute bursts together, including simultaneous calls from one workflow.
            window = str(int(at // 120)) if at is not None else "undated:" + case.key
            if case.group and agent not in (StudyAgent.History, StudyAgent.Story, StudyAgent.Actor):
                window = anchors.setdefault(case.group, window)
            if at is not None:
                earliest[window] = min(at, earliest.get(window, at))
            rows.append(Decision(case=case, at=at, identity=identity, window=window, category=source_row.category,
                                 exposed=identity in exposed or case.key in exposed or window in windows))
    stamped = [r.model_copy(update={"earliest": earliest.get(r.window)}) for r in rows]  # pm-lint: allow PM005 -- actual sibling timestamp
    return partition(stamped, settings)
