"""Run independent capture-backed studies on a character home, from the CLI or debugger.

The ghost database owns progress, replay receipts, candidate recipes and selection.
A native file lock prevents two processes from studying the same home at once.
The YAML in the home is an inspectable export. Explicit local adoption updates
the same scoped bundle pointer that the workflow pins at its next call.
"""
from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor, as_completed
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

from pydantic import BaseModel, Field

from pm.utils.llm_validation import format_error
from pm.app.character_home import CharacterHome
from pm.context_render.compiler_deployment import ReviewedLayout
from pm.context_render.compiler_history import StudyEvent, StudyHistory
from pm.context_render.compiler_trace import TraceStore
from pm.llm.compiler_exchange import StudyPostBudget
from pm.context_render.compiler.retrieval import ReviewedRetrieval
from pm.llm.config import ModelConfig, load_config, resolve_connection
from pm.utils.operating_system import OperatingSystem
from simulation.studies.contracts import SceneTimeline, StudySource
from simulation.studies.search import Search
from simulation.studies.targets import StudyAgent, Target
from simulation.ghost_trials import (
    CandidateRating, CaptureCounts, CapturedTriage,
    StudyRoute, StudyTarget,
    count_captures, has_capture_tables,
)

from simulation.studies.settings import Estimate, OptimizationSettings
from simulation.studies.sampling import Split, sample
from simulation.studies.deployment import DeploymentSelection, optimizer_config


type RunState = Literal["idle", "running", "completed", "failed", "cancelled", "interrupted", "budget_exhausted", "insufficient_evidence"]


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
    can_rollback: bool = False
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
            folder = self.home.root / "optimizations" / run_status.run_id
            if (folder / "ranking.json").is_file():
                run_status.ranking_path = str(folder / "ranking.json")
            if (folder / "selected.yaml").is_file():
                run_status.yaml_path = str(folder / "selected.yaml")
            if row["selection"] and db.execute("SELECT json_type(?, '$.agent')", (row["selection"],)).fetchone()[0] == "text":
                current = DeploymentSelection.model_validate_json(row["selection"])
                state = current.status(self.database, self.config, run_status.run_id)
                run_status.adopted = state.adopted
                run_status.can_adopt = state.can_adopt
                run_status.can_rollback = state.can_rollback
                run_status.candidate_bundle = current.candidate_bundle
                run_status.route_warning = state.route_warning
                if state.route_warning:
                    run_status.message += " " + state.route_warning
                return run_status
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
        if settings.research_variant is not None and (settings.mode != "research" or len(agents) != 1):
            raise ValueError("A fixed research variant requires research mode and one role.")
        jobs: list[StudyJob] = []
        timeline = SceneTimeline.read(self.database)
        for agent in agents:
            run_id = agent.value + "-" + uuid4().hex
            target = agent.target()
            source = StudySource(self.database, self.home.root / "optimization-inputs" / agent.value)
            split = sample(source, agent, target.cases(source), settings, timeline)
            recipes = target.recipes()
            if settings.research_variant is not None and settings.research_variant >= len(recipes):
                raise ValueError(f"{agent} has {len(recipes) - 1} authored alternatives. Check --inventory.")
            estimate = settings.estimate(len(split.development), len(split.confirmation),
                editable=bool(recipes[0].editable), contextual=bool(recipes[0].resolved and recipes[0].spec().tunables),
                deterministic=agent is StudyAgent.History,
                authored=len(recipes) + (2 if agent is StudyAgent.Triage else 0))
            jobs.append(StudyJob(agent, run_id, AgentInputs(target, source, split, config_path), estimate))
        return jobs

    def start_many(self, agents: list[StudyAgent], settings: OptimizationSettings) -> list[OptimizationStatus]:
        """Hold the native home lock until every queued study and its replays have joined."""
        if self.config is None or not self.config.is_file():
            raise ValueError("READ ONLY - NO MODEL CONFIGURED")
        if not agents or len(set(agents)) != len(agents):
            raise ValueError("Select each agent once and at least one agent.")
        config = optimizer_config(self.config)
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
                    else:
                        total = job.estimate.generations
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
            if db.execute("SELECT json_type(?, '$.agent')", (row[0],)).fetchone()[0] == "text":
                deployment = DeploymentSelection.model_validate_json(row[0])
                if not previous.adopted:
                    deployment.adopt(self.database, self.config, run_id)
                return self.status(run_id)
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


    def rollback(self, run_id: str) -> OptimizationStatus:
        """Only return to the exact previous recipe if this run is still current."""
        previous = self.status(run_id)
        if not self.config or not previous.can_rollback:
            raise ValueError("This optimization does not own the active deployment generation.")
        with closing(sqlite3.connect(self.database, timeout=30)) as db:
            row = db.execute("SELECT selection FROM ghost_optimizations WHERE run_id=?", (run_id,)).fetchone()
        DeploymentSelection.model_validate_json(row[0]).rollback(self.database, self.config, run_id)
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
    split: Split
    config_path: Path


@dataclass(frozen=True, slots=True)
class StudyJob:
    agent: StudyAgent
    run_id: str
    inputs: AgentInputs
    estimate: Estimate

    @property
    def count(self) -> int:
        return len(self.inputs.split.cases)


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
        if self.config.optimizer and self.config.optimizer.max_concurrent_requests:
            case_limit = min(case_limit, self.config.optimizer.max_concurrent_requests)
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
        self.agent = job.agent
        self.run_id = job.run_id
        self.pool = pool
        self.stop = Event()
        self.deadline = time() + settings.max_minutes * 60

    def run(self) -> None:
        monitor = RunMonitor(self.database, self.run_id, self.deadline, self.stop)
        monitor.start()
        try:
            # Ensure blob and journal tables exist before any durable start/failure event.
            TraceStore(self.database)
            history = StudyHistory(self.database, self.run_id)
            budget = StudyPostBudget(self.database, self.run_id, self.settings.max_posts or (2**63 - 1), self.deadline)
            search = Search(self.agent, self.inputs.target, self.inputs.source, self.inputs.split,
                            self.home.root / "optimizations" / self.run_id, self.config,
                            self.inputs.config_path, budget, history, self.stop, self.pool, self.settings)
            search.compare()
        except (Exception, asyncio.CancelledError) as error:
            self.stop.set()
            if isinstance(error, TimeoutError) and not monitor.reason and (time() >= self.deadline or "HTTP request limit" in str(error)):
                monitor.reason = "Elapsed-time budget reached." if time() >= self.deadline else "POST budget reached."
            stopped = isinstance(error, (asyncio.CancelledError, TimeoutError)) and bool(monitor.reason)
            state = "cancelled" if stopped else "failed"
            message = monitor.reason if stopped else format_error(error)
            if monitor.reason.endswith("budget reached."):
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
