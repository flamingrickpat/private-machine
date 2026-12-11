"""Run independent capture-backed studies on a character home, from the CLI or debugger.

The ghost database owns progress, replay receipts, candidate recipes and selection.
A native file lock prevents two processes from studying the same home at once.
The YAML in the home is an inspectable export. Explicit local adoption updates
the same scoped bundle pointer that InputTriageCompiler pins at the next call.
"""
from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor, as_completed, wait
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import sqlite3
from threading import Event, Thread
from time import time
import sys
from typing import BinaryIO, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from pm.utils.llm_validation import format_error
from pm.app.character_home import CharacterHome
from pm.context_render.compiler import ResolvedSpec
from pm.context_render.compiler.overlay import PackingEdits, SparseOverlay
from pm.context_render.compiler_deployment import BundleService, ReviewedLayout
from pm.context_render.compiler_history import StudyEvent, StudyHistory
from pm.context_render.compiler_trace import TraceStore
from pm.llm.compiler_exchange import StudyPostBudget
from pm.context_render.compiler.retrieval import ReviewedRetrieval
from pm.llm.config import ModelConfig, load_config, resolve_connection
from pm.utils.operating_system import OperatingSystem
from simulation.studies.contracts import StudyCase, StudySource, build_scenes
from simulation.studies.search import Search
from simulation.studies.targets import StudyAgent, Target
from simulation.ghost_trials import (
    CandidateRating, CaptureCounts, CapturedTriage, CaseReview, GhostTrials, ReplayMetrics, ReplaySample, ReviewPrompt,
    StudyRoute, StudyTarget,
    captured_cases, count_captures, has_capture_tables,
)

type RunState = Literal["idle", "running", "completed", "failed", "cancelled", "interrupted", "budget_exhausted", "insufficient_evidence"]


class OptimizationSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    max_concurrent_agent_optimizers: int = Field(default=8, ge=1, description="Concurrent studies on this home.")
    max_concurrent_cases: int = Field(default=16, ge=1, description="Shared workers for independent case evaluations.")
    min_replay_cases_for_optimization: int = Field(default=12, ge=1, description="Minimum eligible cases after sampling.")
    gepa: bool = Field(default=True, description="Propose edits to compiled instructions before the matched comparison.")
    max_cases: int = Field(default=24, ge=1, le=100)
    max_minutes: float = Field(default=30, gt=0, le=1440)
    rounds: int = Field(default=1, ge=1, le=20, description="Compare authored layouts and hybrid retrieval, then vary packing, ranking and instructions.")

    @property
    def candidate_limit(self) -> int:
        return 3 + 4 * self.rounds  # baseline, layout, hybrid, then cap, two retrieval mixes and instruction


class OptimizationStatus(BaseModel):
    run_id: str = ""
    state: RunState = "idle"
    message: str = ""
    completed: int = 0
    total: int = 0
    captures: int = Field(description="Replayable committed triage decisions in this home at the time of this inspection.")
    validated_captures: int
    fallback_captures: int
    sampled_captures: int = Field(default=0, description="Cases selected by this run before sampling began.")
    configured: bool
    agent: str = "input_triage"
    candidate_bundle: str = ""
    yaml_path: str = ""
    ranking_path: str = ""
    adopted: bool = False
    can_adopt: bool = False
    route_warning: str = ""
    start_blocked_reason: str = ""
    capture_scope: str = ("Cases require a workflow input, a model attempt and the triage owner's commit. Stored branches "
                          "remain eligible after restart. A host fallback supplies a validation case with no reference category.")


class StudyInputs(BaseModel):
    settings: OptimizationSettings
    cases: list[CapturedTriage]
    confirmation_records: tuple[int, ...] = ()


class ReviewCost(BaseModel):
    """Logical reviewer calls and provider-reported usage, including schema repairs."""

    calls: int
    input_tokens: int | None
    total_tokens: int | None
    elapsed_seconds: float

    @classmethod
    def read(cls, database: Path, run_id: str) -> ReviewCost:
        with closing(sqlite3.connect(database, timeout=30)) as db:
            row = db.execute("""SELECT count(*), coalesce(sum(seconds),0),
                      count(input_tokens),sum(input_tokens),count(total_tokens),sum(total_tokens)
                FROM (SELECT seconds,
                      CASE WHEN json_valid(response) THEN json_extract(response,'$.usage.prompt_tokens') END AS input_tokens,
                      CASE WHEN json_valid(response) THEN coalesce(json_extract(response,'$.usage.total_tokens'),
                        json_extract(response,'$.usage.prompt_tokens') + json_extract(response,'$.usage.completion_tokens')) END AS total_tokens
                      FROM model_call_instances WHERE invocation=? AND agent='input_triage.optimizer.reference')""", (run_id,)).fetchone()
        calls, seconds, inputs_measured, input_tokens, totals_measured, total_tokens = row
        return cls(calls=calls, elapsed_seconds=seconds,
                   input_tokens=input_tokens if inputs_measured == calls else None,
                   total_tokens=total_tokens if totals_measured == calls else None)


class Selection(BaseModel):
    baseline_bundle: str
    baseline_generation: int
    candidate_bundle: str
    selected: str
    yaml_path: str
    ranking: list[CandidateRating]
    reviewed_layout: ReviewedLayout | None = None
    reviewed_retrieval: ReviewedRetrieval | None = None
    stopped_at_time_budget: bool = False
    route: StudyRoute | None = None
    development_winner: str | None = None
    confirmation_result: str | None = None
    tradeoff_candidates: tuple[str, ...] = ()
    reviewer_cost: ReviewCost | None = None
    criterion: str = ("Prefer valid outputs across all cases, then agreement with validated captured classifications "
                      "and controls, then fewer measured input tokens.")


@dataclass(frozen=True, slots=True)
class Evaluation:
    spec: ResolvedSpec
    rating: CandidateRating
    samples: list[ReplaySample]
    development: ReplayMetrics


@dataclass(frozen=True, slots=True)
class ContextProposal:
    title: str
    spec: ResolvedSpec


@dataclass(frozen=True, slots=True)
class CaptureCountSnapshot:
    last_commit: str
    last_knoxel: int
    counts: CaptureCounts


@dataclass(frozen=True, slots=True)
class CheckedRoute:
    run_id: str
    modified_ns: int
    size: int
    warning: str


SCHEMA = """
CREATE TABLE IF NOT EXISTS ghost_optimizations(
    run_id TEXT PRIMARY KEY, created_utc TEXT NOT NULL, state TEXT NOT NULL, message TEXT NOT NULL,
    completed INTEGER NOT NULL, total INTEGER NOT NULL, captures INTEGER NOT NULL, settings TEXT NOT NULL,
    heartbeat REAL NOT NULL, cancel_requested INTEGER NOT NULL DEFAULT 0, selection TEXT, yaml TEXT,
    agent TEXT NOT NULL);
"""


class GhostOptimization:
    def __init__(self, home: Path, config: Path | None) -> None:
        self.home = CharacterHome(home.resolve(strict=True))
        self.database = self.home.ghost_db.resolve(strict=True)
        self.config = config
        self.batch: StudyBatch | None = None
        self.capture_counts: CaptureCountSnapshot | None = None
        self.checked_route: CheckedRoute | None = None

    def route_warning(self, db: sqlite3.Connection, run_id: str, expected: StudyRoute | None) -> str:
        if self.config is None or not self.config.is_file():
            return ""
        stamp = self.config.stat()
        checked = self.checked_route
        if checked and checked.run_id == run_id and checked.modified_ns == stamp.st_mtime_ns and checked.size == stamp.st_size:
            return checked.warning
        warning = ""
        try:
            config = load_config(self.config)
        except ValueError:
            warning = f"{self.config.name} is not a valid PM model configuration."
        else:
            if expected is None:
                source, replay = db.execute("""SELECT json_extract(b.body,'$.source_build'),json_extract(e.event,'$.build_id')
                    FROM compiler_study_events e JOIN compiler_blobs b ON b.digest=e.detail WHERE e.run_id=?
                    AND json_extract(e.event,'$.kind')='sample' ORDER BY e.id LIMIT 1""", (run_id,)).fetchone()
                expected = StudyRoute.from_saved_replay(TraceStore(self.database, read_only=True), source, replay)
            if not expected.configured(config):
                warning = (f"This recipe was measured on {expected.model} at {expected.endpoint}. "
                           "Check the normal triage route and reasoning settings before adoption.")
        self.checked_route = CheckedRoute(run_id, stamp.st_mtime_ns, stamp.st_size, warning)
        return warning

    def count_observations(self, db: sqlite3.Connection) -> CaptureCounts:
        """A qualifying control record commits after its source receipts. Optimization writes no control commits."""
        if not has_capture_tables(db):
            return CaptureCounts(0, 0)
        last_commit, last_knoxel = db.execute("""SELECT coalesce((SELECT id FROM commits ORDER BY rowid DESC LIMIT 1),''),
            coalesce((SELECT max(id) FROM knoxels),0)""").fetchone()
        cached = self.capture_counts
        if cached is not None and cached.last_commit == last_commit and cached.last_knoxel == last_knoxel:
            return cached.counts
        counts = count_captures(db)
        self.capture_counts = CaptureCountSnapshot(last_commit, last_knoxel, counts)
        return counts

    def status(self, run_id: str = "") -> OptimizationStatus:
        configured = self.config is not None and self.config.is_file()
        with closing(sqlite3.connect(self.database.as_uri() + "?mode=ro", uri=True, timeout=30)) as db:
            db.row_factory = sqlite3.Row
            db.execute("BEGIN")  # Read the evidence count and the commit identifying it from the same snapshot.
            ready = db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='ghost_optimizations'").fetchone()
            row = None
            if ready:
                if run_id:
                    row = db.execute("SELECT * FROM ghost_optimizations WHERE run_id=?", (run_id,)).fetchone()
                else:
                    columns = {entry[1] for entry in db.execute("PRAGMA table_info(ghost_optimizations)")}
                    where = " WHERE agent='input_triage'" if "agent" in columns else ""
                    row = db.execute("SELECT * FROM ghost_optimizations" + where + " ORDER BY created_utc DESC LIMIT 1").fetchone()
            counts = self.count_observations(db)
            if row is None:
                if run_id:
                    raise ValueError(f"No optimization {run_id} in {self.home.root}.")
                message = (f"{counts.validated} validated decisions · {counts.fallback} host fallbacks for validation replay."
                           if counts.total else "Chat with this ghost to capture a triage decision.")
                return OptimizationStatus(configured=configured, captures=counts.total, validated_captures=counts.validated,
                                          fallback_captures=counts.fallback, message=message)
            run_status = OptimizationStatus(run_id=row["run_id"], state=row["state"], message=row["message"],
                completed=row["completed"], total=row["total"], captures=counts.total,
                agent=row["agent"] if "agent" in row.keys() else "input_triage",
                validated_captures=counts.validated, fallback_captures=counts.fallback,
                sampled_captures=row["captures"], configured=configured)
            if run_status.state == "running" and time() - row["heartbeat"] > 30:
                # Check that the OS released the exclusive lock before declaring the worker dead.
                # This also recognizes a historical backup made while its source was running.
                lockfile = self.home.root / "optimizations" / "worker.lock"
                abandoned = not lockfile.exists()
                if not abandoned:
                    with lockfile.open("rb") as reader:
                        try:
                            OperatingSystem.lock_file(reader)
                            abandoned = True
                        except OSError as error:
                            if error.errno not in (11, 13):
                                raise
                if abandoned:
                    run_status.state = "interrupted"
                    run_status.message = "The optimization worker stopped. Start a new run to collect fresh samples."
            if run_status.agent != StudyAgent.Triage:
                run_status.captures = row["captures"]
                run_status.validated_captures = run_status.fallback_captures = 0
                run_status.capture_scope = "Frozen inputs for this decision. See the run folder for split and matched results."
                if run_status.state == "completed":
                    run_status.ranking_path = str(self.home.root / "optimizations" / run_status.run_id / "ranking.json")
            if row["selection"]:
                selected = Selection.model_validate_json(row["selection"])
                run_status.candidate_bundle = selected.candidate_bundle
                export = self.home.root / selected.yaml_path
                run_status.yaml_path = str(export) if export.is_file() else ""
                active = db.execute("""SELECT a.bundle_id,a.generation FROM active_bundles a JOIN deployment_bundles b
                    ON a.scope_id=b.scope_id WHERE b.bundle_id=?""", (selected.candidate_bundle,)).fetchone()
                run_status.adopted = (active["bundle_id"] == selected.candidate_bundle and
                                  selected.candidate_bundle != selected.baseline_bundle)
                if run_status.adopted:
                    run_status.message = f"Adopted on this ghost at generation {active['generation']}."
                    if selected.stopped_at_time_budget:
                        run_status.message += f" Time budget reached after {run_status.completed}/{run_status.total} samples."
                run_status.can_adopt = (configured and run_status.state == "completed" and selected.candidate_bundle != selected.baseline_bundle
                    and active["bundle_id"] == selected.baseline_bundle and active["generation"] == selected.baseline_generation)
                run_status.route_warning = self.route_warning(db, run_status.run_id, selected.route)
                if run_status.route_warning:
                    run_status.adopted = False
                    run_status.can_adopt = False
                    run_status.message += " " + run_status.route_warning
            return run_status

    def recipe_yaml(self, run_id: str) -> str:
        """Read the selected YAML from this checkpoint even after a fork to a different home."""
        if not run_id:
            raise ValueError("Select the optimization run whose recipe you want to inspect.")
        self.status(run_id)
        with closing(sqlite3.connect(self.database.as_uri() + "?mode=ro", uri=True, timeout=30)) as db:
            row = db.execute("SELECT yaml FROM ghost_optimizations WHERE run_id=?", (run_id,)).fetchone()
        if row is None or row[0] is None:
            raise ValueError(f"No selected recipe for optimization {run_id}.")
        return str(row[0])

    def start(self, settings: OptimizationSettings | None = None) -> OptimizationStatus:
        return self.start_many([StudyAgent.Triage], settings or OptimizationSettings())[0]

    def plan(self, agents: list[StudyAgent], settings: OptimizationSettings, config_path: Path) -> list[StudyJob]:
        """Read eligible inputs without starting a worker or contacting a model."""
        jobs: list[StudyJob] = []
        for agent in agents:
            run_id = agent.value + "-" + uuid4().hex
            if agent == StudyAgent.Triage:
                with closing(sqlite3.connect(self.database.as_uri() + "?mode=ro", uri=True, timeout=30)) as db:
                    cases = captured_cases(db, settings.max_cases)
                jobs.append(StudyJob(agent, run_id, cases, None))
            else:
                target = agent.target()
                source = StudySource(self.database, self.home.root / "optimization-inputs" / agent.value)
                inputs = target.cases(source)[:settings.max_cases]
                if agent in (StudyAgent.Binder, StudyAgent.Percept, StudyAgent.Claim,
                             StudyAgent.Event, StudyAgent.Memory, StudyAgent.Move, StudyAgent.Vignette):
                    scenes = build_scenes(self.database, [case.key for case in inputs])
                    for index, case in enumerate(inputs):
                        if case.key in scenes:
                            inputs[index] = StudyCase(key=case.key, group=case.group, packet=case.packet, scene=scenes[case.key])
                jobs.append(StudyJob(agent, run_id, [], AgentInputs(target, source, inputs, config_path)))
        return jobs

    def start_many(self, agents: list[StudyAgent], settings: OptimizationSettings) -> list[OptimizationStatus]:
        """Hold the native home lock until every queued study and its replays have joined."""
        if self.config is None or not self.config.is_file():
            raise ValueError("READ ONLY - NO MODEL CONFIGURED")
        if not agents or len(set(agents)) != len(agents):
            raise ValueError("Select each agent once and at least one agent.")
        config = load_config(self.config, for_optimizer=True)
        directory = self.home.root / "optimizations"
        directory.mkdir(exist_ok=True)
        lock = (directory / "worker.lock").open("a+b")
        try:
            lock.seek(0)
            OperatingSystem.lock_file(lock)
        except OSError as error:
            lock.close()
            if error.errno in (11, 13):
                raise ValueError("An optimization is already running on this ghost.") from error
            raise
        try:
            jobs = self.plan(agents, settings, self.config)
            with closing(sqlite3.connect(self.database, timeout=30)) as db, db:
                db.executescript(SCHEMA)
                if "agent" not in {entry[1] for entry in db.execute("PRAGMA table_info(ghost_optimizations)")}:
                    # Every historical row came from the input-triage-only worker.
                    db.execute("ALTER TABLE ghost_optimizations ADD COLUMN agent TEXT NOT NULL DEFAULT 'input_triage'")
                db.execute("UPDATE ghost_optimizations SET state='interrupted',message='Previous worker exited.' WHERE state='running'")
                encoded = settings.model_dump_json()  # pm-lint: allow PM007 -- immutable settings in SQLite
                for job in jobs:
                    state = "running"
                    message = "Queued for study."
                    total = 0
                    if job.count < settings.min_replay_cases_for_optimization:
                        state = "insufficient_evidence"
                        message = f"Insufficient evidence. Eligible cases {job.count}, minimum {settings.min_replay_cases_for_optimization}."
                    elif job.inputs is None:
                        total = settings.candidate_limit * job.count
                    db.execute("""INSERT INTO ghost_optimizations
                        (run_id,created_utc,state,message,completed,total,captures,settings,heartbeat,agent)
                        VALUES(?,?,?,?,0,?,?,?,?,?)""",
                        (job.run_id, datetime.now(timezone.utc).isoformat(), state, message, total,
                         job.count, encoded, time(), job.agent.value))
            self.batch = StudyBatch(self.home, config, settings, jobs, lock)
            self.batch.start()
        except BaseException:
            lock.close()
            raise
        return [self.status(job.run_id) for job in jobs]

    def cancel(self, run_id: str) -> OptimizationStatus:
        if self.config is None or not self.config.is_file():
            raise ValueError("READ ONLY - NO MODEL CONFIGURED")
        if not run_id:
            raise ValueError("Select the running optimization to cancel.")
        before = self.status(run_id)
        if before.state == "running":
            with closing(sqlite3.connect(self.database, timeout=30)) as db, db:
                db.execute("""UPDATE ghost_optimizations SET cancel_requested=1,message='Cancelling model calls.'
                              WHERE run_id=? AND state='running'""", (run_id,))
        return self.status(run_id)

    def adopt(self, run_id: str) -> OptimizationStatus:
        if not run_id:
            raise ValueError("Select the optimization run to adopt.")
        previous = self.status(run_id)
        if not previous.configured or self.config is None:
            raise ValueError("READ ONLY - NO MODEL CONFIGURED")
        if previous.route_warning:
            raise ValueError(previous.route_warning)
        if not previous.can_adopt and not previous.adopted:
            raise ValueError("This run has no selected change against the active bundle generation.")
        with closing(sqlite3.connect(self.database, timeout=30)) as db:
            row = db.execute("SELECT selection FROM ghost_optimizations WHERE run_id=?", (run_id,)).fetchone()
            source_build, = db.execute("""SELECT json_extract(b.body,'$.cases[0].source_build') FROM compiler_study_events e
                JOIN compiler_blobs b ON b.digest=e.detail WHERE e.run_id=? AND json_extract(e.event,'$.kind')='study'
                ORDER BY e.id LIMIT 1""", (run_id,)).fetchone()
        selected = Selection.model_validate_json(row[0])
        target = StudyTarget.resolve(self.database, load_config(self.config), source_build, Event())
        service = target.runtime.bundles
        proposed = service.load_bundle(selected.candidate_bundle)
        if target.deployment.scope != proposed.scope:
            raise ValueError(f"The current triage binding for {target.route.model} has a different profile, ghost or contract. "
                             "Run an optimization with the active configuration.")
        if previous.adopted and target.deployment.bundle_id == selected.candidate_bundle:
            return self.status(run_id)
        service.adopt_on_ghost(selected.baseline_bundle, selected.baseline_generation, selected.candidate_bundle, run_id)
        return self.status(run_id)


class RunMonitor(Thread):
    """Deliver cancellation from any process to blocking model calls and maintain a liveness signal."""

    def __init__(self, database: Path, run_id: str, deadline: float, stop: Event) -> None:
        super().__init__(name="ghost-optimization-monitor", daemon=True)
        self.database = database
        self.run_id = run_id
        self.deadline = deadline
        self.stop = stop
        self.finished = Event()
        self.reason = ""
        self.failure: Exception | None = None

    def run(self) -> None:
        try:
            while not self.finished.wait(0.75):
                with closing(sqlite3.connect(self.database, timeout=30)) as db, db:
                    row = db.execute("UPDATE ghost_optimizations SET heartbeat=? WHERE run_id=? RETURNING cancel_requested",
                                     (time(), self.run_id)).fetchone()
                if row[0]:
                    self.reason = "Cancelled by operator."
                elif time() >= self.deadline:
                    self.reason = "Elapsed-time budget reached."
                if self.reason:
                    self.stop.set()
                    return
        except Exception as error:
            self.failure = error
            self.stop.set()


@dataclass(frozen=True, slots=True)
class AgentInputs:
    target: Target
    source: StudySource
    cases: list[StudyCase]
    config_path: Path


@dataclass(frozen=True, slots=True)
class StudyJob:
    agent: StudyAgent
    run_id: str
    cases: list[CapturedTriage]
    inputs: AgentInputs | None

    @property
    def count(self) -> int:
        return len(self.cases) if self.inputs is None else len(self.inputs.cases)


class StudyBatch(Thread):
    """Own both pools. Only study threads wait for case futures, never the reverse."""

    def __init__(self, home: CharacterHome, config: ModelConfig, settings: OptimizationSettings,
                 jobs: list[StudyJob], lock: BinaryIO) -> None:
        super().__init__(name="ghost-studies", daemon=True)
        self.home = home
        self.config = config
        self.settings = settings
        self.jobs = jobs
        self.lock = lock

    def cancel(self) -> None:
        """Signal active monitors and queued studies together, scoped to this batch."""
        with closing(sqlite3.connect(self.home.ghost_db, timeout=30)) as db, db:
            db.executemany("""UPDATE ghost_optimizations SET cancel_requested=1,message='Cancelling model calls.'
                              WHERE run_id=? AND state='running'""", [(job.run_id,) for job in self.jobs])

    def run(self) -> None:
        connection = resolve_connection(self.config)
        agent_limit = self.settings.max_concurrent_agent_optimizers
        case_limit = self.settings.max_concurrent_cases
        if 0 < connection.max_concurrent_requests < 9999:
            case_limit = min(case_limit, connection.max_concurrent_requests)
        if connection.disable_threading:
            agent_limit = case_limit = 1
        with self.lock, ThreadPoolExecutor(case_limit, thread_name_prefix="case") as cases:
            with ThreadPoolExecutor(agent_limit, thread_name_prefix="agent") as agents:
                eligible = [job for job in self.jobs if job.count >= self.settings.min_replay_cases_for_optimization]
                futures = [agents.submit(self.study, job, cases) for job in eligible]  # pm-lint: allow PM003 -- executor worker
                for future in as_completed(futures):
                    future.result()

    def study(self, job: StudyJob, pool: ThreadPoolExecutor) -> None:
        """A queued study starts its clock only after acquiring an agent slot."""
        with closing(sqlite3.connect(self.home.ghost_db, timeout=30)) as db, db:
            cancelled = db.execute("""UPDATE ghost_optimizations SET state='cancelled',message='Cancelled before start.'
                WHERE run_id=? AND cancel_requested=1""", (job.run_id,)).rowcount
        if cancelled:
            return
        worker = OptimizationWorker(self.home, self.config, job, self.settings, pool)
        worker.run()


class OptimizationWorker:
    def __init__(self, home: CharacterHome, config: ModelConfig, job: StudyJob,
                 settings: OptimizationSettings, pool: ThreadPoolExecutor) -> None:
        self.home = home
        self.database = home.ghost_db
        self.config = config
        self.settings = settings
        self.inputs = job.inputs
        self.cases = job.cases
        self.run_id = job.run_id
        self.pool = pool
        self.stop = Event()
        self.evaluations: dict[str, Evaluation] = {}  # pm-lint: allow PM004 -- fully evaluated recipes keyed by fingerprint
        self.reviews: dict[int, CaseReview] = {}  # pm-lint: allow PM004 -- reviewer judgments keyed by captured assessment ID
        self.deadline = time() + settings.max_minutes * 60

    def run(self) -> None:
        monitor = RunMonitor(self.database, self.run_id, self.deadline, self.stop)
        monitor.start()
        try:
            # Ensure blob and journal tables exist before any durable start/failure event.
            TraceStore(self.database)
            history = StudyHistory(self.database, self.run_id)
            if self.inputs is None:
                self.optimize(history, monitor)
            else:
                rounds = self.settings.rounds if self.settings.gepa else 0
                maximum = (len(self.inputs.cases) * (8 + 4 * rounds) + 6 * rounds)
                budget = StudyPostBudget(self.database, self.run_id,
                                         maximum * self.config.inference_io.validation_attempts, self.deadline)
                search = Search(self.inputs.target, self.inputs.source, self.inputs.cases,
                                self.home.root / "optimizations" / self.run_id, self.config,
                                self.inputs.config_path, budget, history, self.stop, self.pool)
                search.compare(rounds)
        except (Exception, asyncio.CancelledError) as error:
            self.stop.set()
            if isinstance(error, TimeoutError) and not monitor.reason and time() >= self.deadline:
                monitor.reason = "Elapsed-time budget reached."
            stopped = isinstance(error, (asyncio.CancelledError, TimeoutError)) and bool(monitor.reason)
            state = "cancelled" if stopped else "failed"
            message = monitor.reason if stopped else format_error(error)
            if stopped and monitor.reason == "Elapsed-time budget reached.":
                state = "budget_exhausted"
                message += " Incomplete comparisons remain in the journal. No recipe selected."
            if monitor.failure is not None:
                state, message = "failed", f"Optimization monitor failed: {format_error(monitor.failure)}"
            detail = format_error(error, full=True)
            if monitor.failure is not None:
                detail += "\nOptimization monitor traceback\n" + format_error(monitor.failure, full=True)
            with closing(sqlite3.connect(self.database, timeout=30)) as db, db:
                db.execute("UPDATE ghost_optimizations SET state=?,message=? WHERE run_id=?", (state, message, self.run_id))
            StudyHistory(self.database, self.run_id).append(StudyEvent(run_id=self.run_id, kind=state, title=message), detail)
            if state == "failed":
                print(detail, file=sys.stderr)
        finally:
            monitor.finished.set()
            monitor.join()

    def optimize(self, history: StudyHistory, monitor: RunMonitor) -> None:
        total_samples = self.settings.candidate_limit * len(self.cases)
        reviewed_inputs = sum(len(case.observed.items) for case in self.cases)
        post_limit = (total_samples * 2 + reviewed_inputs + self.settings.rounds) * self.config.inference_io.validation_attempts
        budget = StudyPostBudget(self.database, self.run_id, post_limit, self.deadline)
        # Captures arrive newest first. The reserve is fixed before reference labels or replays exist.
        holdout_count = max(1, len(self.cases)//5) if len(self.cases) > 1 else 0
        scenes = build_scenes(self.database, [case.source_build for case in self.cases])
        if scenes:
            groups = list(dict.fromkeys(scenes.values()))
            reserved = groups[:max(1, len(groups)//5)] if len(groups) > 1 else []
            confirmation = tuple(case.source_record for case in self.cases if scenes.get(case.source_build) in reserved)
        else:
            confirmation = tuple(case.source_record for case in self.cases[:holdout_count])
        inputs = StudyInputs(settings=self.settings, cases=self.cases, confirmation_records=confirmation)
        manifest = inputs.model_dump_json()  # pm-lint: allow PM007 -- immutable control commits, observations and study settings
        history.append(StudyEvent(run_id=self.run_id, kind="study", title="Input triage · blinded decision review and replay cost"), manifest)
        trials = GhostTrials.prepare(self.database, self.config, history, self.stop, budget, self.cases)
        stopped_at_budget = False
        try:
            review_prompts: list[ReviewPrompt] = []
            for position, case in enumerate(self.cases, 1):
                self.progress(f"Checking full reviewer input {position}/{len(self.cases)} against the serving window.")
                split = "confirmation" if case.source_record in confirmation else "development"
                review_prompts.append(trials.prepare_review(case, split))
            self.progress(f"Reviewing {len(review_prompts)} frozen inputs before candidate replay.")
            transport = trials.model.ensure_client(cancel=self.stop).client
            transport.study_budget = budget
            futures = [self.pool.submit(trials.review_case, prompt) for prompt in review_prompts]  # pm-lint: allow PM003 -- executor worker
            try:
                for future in as_completed(futures):
                    review = future.result()
                    self.reviews[review.source_record] = review
                    self.progress(f"Reviewed {len(self.reviews)}/{len(review_prompts)} frozen inputs before candidate replay.")
            except BaseException:
                self.stop.set()
                for future in futures:
                    future.cancel()
                wait(futures)
                raise
            finally:
                transport.study_budget = None
            self.measure_candidates(trials)
        except (asyncio.CancelledError, TimeoutError):
            with closing(sqlite3.connect(self.database, timeout=30)) as db:
                cancelled, = db.execute("SELECT cancel_requested FROM ghost_optimizations WHERE run_id=?", (self.run_id,)).fetchone()
            if cancelled:
                monitor.reason = "Cancelled by operator."
                raise
            if monitor.failure is not None or time() < self.deadline:
                raise
            monitor.reason = "Elapsed-time budget reached."
            if len(self.evaluations) < 2:
                raise
            stopped_at_budget = True
        self.select_result(trials, stopped_at_budget)

    @staticmethod
    def allowed_setting(spec: ResolvedSpec, name: str, target: float) -> float:
        """Snap a proposed coordinate to the source YAML's authored interval and step."""
        if name not in spec.tunables:
            raise ValueError(f"{name} is fixed by the active recipe.")
        for declaration in spec.declarations:
            if declaration.name != name:
                continue
            low, high = declaration.domain_min, declaration.domain_max
            if low is None or high is None or not declaration.tune:
                raise ValueError(f"{name} needs a tunable numeric interval.")
            proposed = min(high, max(low, target))
            if declaration.domain_step is not None:
                proposed = low + round((proposed - low)/declaration.domain_step)*declaration.domain_step
            return round(proposed, 12)
        return target  # Older resolved recipes declare their permitted fields without numeric domains.

    def context_proposals(self, parent: ResolvedSpec) -> list[ContextProposal]:
        proposals: list[ContextProposal] = []
        if "candidate_cap" in parent.tunables:
            cap = int(self.allowed_setting(parent, "candidate_cap", round(parent.params.candidate_cap * 0.7)))
            proposal = SparseOverlay(params=PackingEdits(candidate_cap=cap)).apply(parent)
            proposals.append(ContextProposal(f"Up to {cap} optional candidates", proposal))
        if "lexical_weight" in parent.tunables and "salience_weight" in parent.tunables:
            for lexical_target in (0.75, 0.25):
                lexical = self.allowed_setting(parent, "lexical_weight", lexical_target)
                salience = self.allowed_setting(parent, "salience_weight", 1-lexical_target)
                proposal = SparseOverlay(params=PackingEdits(lexical_weight=lexical, salience_weight=salience)).apply(parent)
                scope = " for pools without a rank override" if any(policy.ranking for policy in parent.sources) else ""
                proposals.append(ContextProposal(f"BM25 {lexical:g} / salience {salience:g}{scope}", proposal))
        return proposals

    def measure_candidates(self, trials: GhostTrials) -> None:
        history = trials.history
        base = trials.binding.spec
        compare_layout = not bool(base.oracles)
        per_round = len(self.context_proposals(base)) + 1
        limit = 1 + int(compare_layout) + int(trials.hybrid is not None) + per_round * self.settings.rounds
        with closing(sqlite3.connect(self.database, timeout=30)) as db, db:
            db.execute("UPDATE ghost_optimizations SET total=? WHERE run_id=?", (limit*len(self.cases), self.run_id))
        best = self.evaluate(trials, base, "baseline", "Active recipe", "")
        for round_number in range(1, self.settings.rounds+1):
            parent = best.spec
            proposals = self.context_proposals(parent)
            if round_number == 1 and compare_layout:
                layout = trials.chronological
                chronological = layout.apply(parent)
                history.append(StudyEvent(run_id=self.run_id, kind="layout source", title=layout.source_file,
                    candidate=chronological.fingerprint()), layout.model_dump_json())  # pm-lint: allow PM007 -- reviewed layout source and revision
                layout_title = ("Attributed world history" if chronological.projection == "world-history-v3" else
                                "Chronological layout")
                if chronological == parent:
                    self.record_duplicate(history, parent, chronological, layout_title)
                else:
                    measured = self.evaluate(trials, chronological, "layout proposal", layout_title, parent.fingerprint())
                    if measured.development.improves(best.development):
                        best = measured
            if round_number == 1 and trials.hybrid is not None:
                hybrid = trials.hybrid.apply(parent)
                proposals.append(ContextProposal("Hybrid BM25 and embedding retrieval", hybrid))
            for context in proposals:
                proposal = context.spec
                if proposal.fingerprint() in self.evaluations:
                    self.record_duplicate(history, parent, proposal, context.title)
                    continue
                if proposal.oracles != parent.oracles and trials.hybrid is not None:
                    history.append(StudyEvent(run_id=self.run_id, kind="retrieval source", title=trials.hybrid.source_file,
                        candidate=proposal.fingerprint()), trials.hybrid.model_dump_json())  # pm-lint: allow PM007 -- authored recipe and service binding
                measured = self.evaluate(trials, proposal, "context proposal", context.title, parent.fingerprint())
                if measured.development.improves(best.development):
                    best = measured
            self.progress("Reflecting on development replays and their blinded references.")
            development_samples = [sample for sample in best.samples if sample.split == "development"]
            revised = trials.reflect(best.spec, development_samples)
            if revised.fingerprint() in self.evaluations:
                self.record_duplicate(history, best.spec, revised, f"Round {round_number} · classification instruction")
            else:
                measured = self.evaluate(trials, revised, "instruction proposal",
                    f"Round {round_number} · revised classification instruction", best.rating.candidate)
                if measured.development.improves(best.development):
                    best = measured
        if self.stop.is_set():
            raise asyncio.CancelledError

    def select_result(self, trials: GhostTrials, stopped_at_budget: bool) -> None:
        """Only fully evaluated recipes compete. Partial replays stay available in the event log."""
        base = trials.binding.spec
        baseline = self.evaluations[base.fingerprint()]
        best = baseline
        for measured in self.evaluations.values():
            if measured.development.improves(best.development):
                best = measured
        development_winner = best.rating.candidate
        confirmation = best.rating.confirmation
        original_confirmation = baseline.rating.confirmation
        if confirmation is None:
            confirmation_result = "No separate confirmation group was available. All scores are development evidence."
        elif best is baseline:
            confirmation_result = "No development candidate displaced the baseline. Confirmation captures stayed outside selection."
        elif original_confirmation is not None and confirmation.preserves_decisions(original_confirmation):
            confirmation_result = (f"The development winner preserved validation, complete claim handling and reviewer scores "
                                   f"on {confirmation.samples} reserved captures from this trace.")
        else:
            confirmation_result = (f"The development winner regressed on validation, claim handling or reviewer scores "
                                   f"on {confirmation.samples} reserved captures. Baseline retained.")
            best = baseline
        incumbent = best.spec
        history = trials.history
        bundles = BundleService(self.database)
        changed_layout = incumbent.projection != base.projection or incumbent.layout != base.layout
        changed_retrieval = incumbent.oracles != base.oracles
        if changed_retrieval:
            if trials.hybrid is None or changed_layout:
                raise ValueError("This selection has no matching approved retrieval recipe.")
            selected_id = bundles.propose_reviewed_retrieval(trials.binding.bundle_id, incumbent, self.run_id, trials.hybrid)
        elif changed_layout:
            selected_id = bundles.propose_reviewed_layout(trials.binding.bundle_id, incumbent, self.run_id, trials.chronological)
        else:
            selected_id = bundles.propose(trials.binding.bundle_id, incumbent, self.run_id)
        relative = Path("optimizations") / self.run_id / "input_triage.yaml"
        competing = tuple(entry.rating.candidate for entry in self.evaluations.values()
                          if not entry.development.preserves_decisions(best.development)
                          and not best.development.preserves_decisions(entry.development))
        criterion = ("Each replay is compared with a separate, blinded decision from the same model on the full frozen evidence. "
                     "Development candidates must preserve or improve validity, valid replies with no discarded claims, "
                     "category, publication hold and dispatch agreement. Ties prefer fewer discarded claims, more first-pass "
                     "successes, fewer calls, then lower measured token cost. Historical agreement is descriptive. "
                     + confirmation_result)
        if best.rating.review_positive_dispatches == 0:
            criterion += " The reviewer found no positive dispatch cases in this sample."
        if best.rating.review_positive_holds == 0:
            criterion += " The reviewer found no cases requiring publication to be held."
        selected = Selection(baseline_bundle=trials.binding.bundle_id, baseline_generation=trials.binding.generation,
            candidate_bundle=selected_id, selected=best.rating.candidate, yaml_path=relative.as_posix(),
            ranking=[entry.rating for entry in self.evaluations.values()], stopped_at_time_budget=stopped_at_budget,
            reviewed_layout=trials.chronological if changed_layout else None,
            reviewed_retrieval=trials.hybrid if changed_retrieval else None, route=trials.route,
            development_winner=development_winner, confirmation_result=confirmation_result, criterion=criterion,
            tradeoff_candidates=competing, reviewer_cost=ReviewCost.read(self.database, self.run_id))
        encoded = selected.model_dump_json()  # pm-lint: allow PM007 -- durable selection receipt
        body = incumbent.export_yaml()
        path = self.home.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        pending = path.with_suffix(".pending.yaml")
        pending.write_text(body, encoding="utf-8")
        if ResolvedSpec.load(pending) != incumbent:
            raise ValueError(f"Exported recipe differs from the selected specification: {pending}")
        pending.replace(path)
        same = selected_id == trials.binding.bundle_id
        message = "Baseline retained." if same else "Candidate saved for review."
        message += " " + confirmation_result
        if stopped_at_budget:
            with closing(sqlite3.connect(self.database, timeout=30)) as db:
                completed, total = db.execute("SELECT completed,total FROM ghost_optimizations WHERE run_id=?", (self.run_id,)).fetchone()
            message = (f"Time budget reached at {completed}/{total} samples. Compared {len(self.evaluations)} complete recipes. "
                       + message)
            history.append(StudyEvent(run_id=self.run_id, kind="time budget", title=message), encoded)
        history.append(StudyEvent(run_id=self.run_id, kind="selection", title=message, candidate=best.rating.candidate,
                                  quality=best.rating.agreement), encoded)
        history.append(StudyEvent(run_id=self.run_id, kind="result", title=message), encoded)
        with closing(sqlite3.connect(self.database, timeout=30)) as db, db:
            db.execute("UPDATE ghost_optimizations SET state='completed',message=?,selection=?,yaml=? WHERE run_id=?",
                       (message, encoded, body, self.run_id))

    def progress(self, message: str) -> None:
        if self.stop.is_set():
            raise asyncio.CancelledError
        with closing(sqlite3.connect(self.database, timeout=30)) as db, db:
            db.execute("UPDATE ghost_optimizations SET message=? WHERE run_id=?", (message, self.run_id))

    def record_duplicate(self, history: StudyHistory, parent: ResolvedSpec, proposal: ResolvedSpec, title: str) -> None:
        """Retain a repeated proposal in the log while charging zero extra samples."""
        event = StudyEvent(run_id=self.run_id, kind="duplicate proposal", title=title, parent=parent.fingerprint(),
                           candidate=proposal.fingerprint())
        history.append(event, "The same recipe was already measured on these cases during this run.")
        with closing(sqlite3.connect(self.database, timeout=30)) as db, db:
            db.execute("UPDATE ghost_optimizations SET total=total-? WHERE run_id=?", (len(self.cases), self.run_id))

    def evaluate(self, trials: GhostTrials, spec: ResolvedSpec, kind: str, title: str,
                 parent: str) -> Evaluation:
        self.progress(f"Replaying {title.lower()} on {len(self.cases)} captures.")
        validation_base = trials.binding.spec
        if spec.oracles != validation_base.oracles:
            if trials.hybrid is None:
                raise ValueError("This comparison requires a reviewed retrieval binding.")
            validation_base = trials.hybrid.apply(validation_base)
        elif spec.projection != validation_base.projection or spec.layout != validation_base.layout:
            validation_base = trials.chronological.apply(validation_base)
        BundleService.validate_overlay(validation_base, spec)
        digest = spec.fingerprint()
        event = StudyEvent(run_id=self.run_id, kind=kind, title=title, parent=parent, candidate=digest)
        trials.history.append(event, spec.model_dump_json())  # pm-lint: allow PM007 -- retain the exact recipe for arbitrary diffs
        samples_by_record: dict[int, ReplaySample] = {}  # pm-lint: allow PM004 -- samples indexed by the originating assessment record
        futures = [self.pool.submit(trials.sample, case, spec, case.source_record % 2**31, self.reviews[case.source_record])
                   for case in self.cases]  # pm-lint: allow PM003 -- standard executor worker method
        try:
            for future in as_completed(futures):
                replay = future.result()
                samples_by_record[replay.source_record] = replay
        except BaseException:
            self.stop.set()
            for future in futures:
                future.cancel()
            wait(futures)
            raise
        record_ids = sorted(samples_by_record.keys())
        samples = [samples_by_record[number] for number in record_ids]
        development = ReplayMetrics.measure([sample for sample in samples if sample.split == "development"])
        held_out = [sample for sample in samples if sample.split == "confirmation"]
        confirmation = ReplayMetrics.measure(held_out) if held_out else None
        rating = CandidateRating.for_candidate(digest, samples, development, confirmation)
        measured = Evaluation(spec, rating, samples, development)
        self.evaluations[digest] = measured
        return measured
