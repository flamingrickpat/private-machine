"""Loopback browser application for persona forks, scenarios, and run evidence.

``Simulation`` is the browser-facing owner of background jobs and run
controllers: it forks persona homes, starts plan generation, holds the one
``RunEngine`` per run, and stores owner feedback. The handler below serves the
static page and a JSON API on ``0.0.0.0`` by default.

Browser/API boundary: a request body is a JSON object read from the socket, a
response is JSON or a captured artifact, and a path is resolved only after it is
checked against its owner's root. A POST must be same-origin. A rejected request
answers 400 with its reason; an unexpected exception answers 500 and is not
hidden. Nothing here advances a scenario by itself: run operations are forwarded
to the engine, which owns the durable controller document.

The package overview is in ``simulation/__init__.py``.
"""
from __future__ import annotations

import sys

import argparse
from collections.abc import Sequence
from contextlib import closing
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import sqlite3
import threading
from urllib.parse import parse_qs, unquote, urlparse
from uuid import uuid4
from typing import Literal

from pydantic import AwareDatetime, BaseModel, Field, JsonValue, TypeAdapter

from pm.utils.llm_validation import format_error
from pm.host.durable_files import atomic_json, runtime_status
from pm.utils.operating_system import OperatingSystem
from pm.memory.store import MemoryStore
from pm.llm.config import load_config
from simulation.agents import Agents
from simulation.capture_run import CaptureJobReceipt, CaptureRequest, ContinuationRequest, ParentGhost, create_capture
from simulation.actors import load_profile, suggested_start, summarize
from simulation.plans import SimulationTiming
from simulation.engine import ParticipantSelection, RunEngine, participant_body_endpoint
from simulation.personas import DEFAULT_HOMES, DiscoveredHome, canon_home, fork_home, fresh_spamuel_source, homes
from simulation.plans import ScenarioPlan
from simulation.run_files import RunFiles
from simulation.templates import SimulationTemplate, TemplateConnection, TemplateParticipant, create_run, generate_plan
from simulation.analysis import AnalysisSettings, analyze_run
from pm.tools.inspector.assets import STATIC_ROOT as DEBUGGER_STATIC
from simulation.ghost_inspector import GhostInspector, InspectorResponse
from pm.tools.inspector.api import QueryParameters, query_text
from simulation.review.catalog import captures, identifier, load_capture
from pm.introspection.record_format import present_packages, record_links, visible_data


STATIC = Path(__file__).parent / "static"


class BrowserPlanRequest(BaseModel):
    """Selected source and optional explicit date at the browser boundary."""

    home: str
    brief: str
    start_time: AwareDatetime | None = None


class BrowserRunRequest(SimulationTiming):
    """Start an explicit plan supplied directly by a workspace client."""

    plan: ScenarioPlan
    participants: list[TemplateParticipant]
    edges: list[TemplateConnection] = Field(default_factory=list[TemplateConnection])


class RunListing(BaseModel):
    id: str
    title: str
    status: str
    created_at: AwareDatetime
    step_index: int
    attempt: int
    brief: str = ""


class ScenarioBrief(BaseModel):
    """Only the human-readable situation is needed for the run browser."""

    brief: str


class CaptureListing(BaseModel):
    id: str
    title: str
    work_item: str
    sha256: str
    created_at: AwareDatetime
    path: str
    available: bool
    legacy: bool


class WorkspaceCatalog(BaseModel):
    homes: list[DiscoveredHome]
    runs: list[RunListing]
    captures: list[CaptureListing]
    config: str | None


class EmbeddingProgress(BaseModel):
    participant: str
    ready: int
    total: int

    @classmethod
    def read(cls, home: Path) -> "EmbeddingProgress":
        database = (home / "ghost.db").resolve()
        with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as db:
            total, ready = db.execute("SELECT COUNT(*),COUNT(embedding) FROM knoxels").fetchone()
        return cls(participant=home.name, ready=ready, total=total)


class Simulation:
    """Own browser jobs and run controllers. PM remains in separate processes."""

    def __init__(self, homes_root: Path, runs_root: Path, config: str | None) -> None:
        self.homes_root: Path = homes_root.resolve()
        self.runs_root: Path = runs_root.resolve()
        self.config: str | None = str(Path(config).resolve()) if config and Path(config).is_file() else None
        self.engines: dict[str, RunEngine] = {}
        self._lock = threading.RLock()
        self.capture_workers: set[threading.Thread] = set()
        self.closing = False
        self.inspectors: dict[Path, GhostInspector] = {}  # pm-lint: allow PM004 -- keyed by participant home
        self.inspected: GhostInspector | None = None

    def required_config(self) -> str:
        if self.config is None:
            raise ValueError("READ ONLY - NO MODEL CONFIGURED. Run start_simulator.py with --config pointing to a model configuration.")
        return self.config

    def participant_home(self, run_id: str, participant_id: str) -> Path:
        """Only address a ghost owned by the requested run."""
        root = self.run_root(run_id)
        if not re.fullmatch(r"[A-Za-z0-9_-]+", participant_id):
            raise ValueError("Invalid participant ID.")
        home = (root / "participants" / participant_id).resolve()
        if home.parent != (root / "participants").resolve() or not (home / "ghost.db").is_file():
            raise ValueError(f"No participant {participant_id} in run {run_id}.")
        return home

    def inspector(self, run_id: str, participant_id: str) -> GhostInspector:
        home = self.participant_home(run_id, participant_id)
        with self._lock:
            if home not in self.inspectors:
                config = Path(self.config) if self.config else None
                self.inspectors[home] = GhostInspector(home, config)
            return self.inspectors[home]

    def read_inspector(self, run_id: str, participant_id: str, path: str, query: QueryParameters) -> InspectorResponse:
        """Keep the current reader warm. Polling a background study leaves that choice alone."""
        inspector = self.inspector(run_id, participant_id)
        if path == "/api/optimization/status":
            status = inspector.optimization.status(query_text(query, "run_id"))
            status.start_blocked_reason = self.optimization_start_restriction(run_id)
            return InspectorResponse.document(status)
        if not path.startswith("/api/") or path.startswith("/api/optimization/"):
            return inspector.get(path, query)
        with self._lock:
            previous = self.inspected
            self.inspected = inspector
        if previous is not None and previous is not inspector:
            previous.release_read_views()
        try:
            return inspector.get(path, query)
        finally:
            # A request already in flight can finish after the owner switches homes.
            with self._lock:
                inactive = self.inspected is not inspector
            if inactive:
                inspector.release_read_views()

    def optimization_start_restriction(self, run_id: str) -> str:
        """Only a finished simulation offers its captured ghost for a new study."""
        if self.engine(run_id).view()["status"] == "completed":
            return ""
        return "Finish the simulation before optimizing this ghost."

    def run_root(self, run_id: str) -> Path:
        """Resolve a registered run without allowing a path outside the run root."""
        if not re.fullmatch(r"[A-Za-z0-9_-]+", run_id):
            raise ValueError("Invalid run ID.")
        return self.runs_root / "runs" / run_id

    def engine(self, run_id: str) -> RunEngine:
        """Reuse the single controller of a local run."""
        with self._lock:
            if run_id not in self.engines:
                self.engines[run_id] = RunEngine(self.run_root(run_id))
            return self.engines[run_id]

    def catalog(self) -> WorkspaceCatalog:
        """List personas and retained runs without model calls."""
        runs: list[RunListing] = []
        for path in sorted((self.runs_root / "runs").glob("*/state.json"), reverse=True):
            listing = RunListing.model_validate_json(path.read_bytes())
            listing.status = runtime_status(path.parent, listing.status)
            plan_path = RunFiles.existing(path.parent).parameters / "plan.json"
            listing.brief = ScenarioBrief.model_validate_json(plan_path.read_bytes()).brief
            runs.append(listing)
        registrations = TypeAdapter(list[CaptureListing]).validate_python(captures(self.runs_root))
        return WorkspaceCatalog(homes=self.all_homes(), runs=runs, captures=registrations, config=self.config)

    def all_homes(self) -> list[DiscoveredHome]:
        """Include immutable preset sources and run participants for template reuse and forks."""
        result = homes(self.homes_root)
        for seed in homes(self.runs_root / "seeds"):
            if re.fullmatch(r"[a-f0-9]{64}", seed.folder):
                seed.folder = f"Fresh {seed.name} canon ({seed.folder[:8]})"
                result.append(seed)
        for run in sorted((self.runs_root / "runs").glob("*/state.json")):
            for item in homes(run.parent / "participants"):
                item.folder = f"{run.parent.name} / {item.folder}"
                result.append(item)
        return result

    def home(self, value: str) -> Path:
        """Require an existing home registered under the selected persona root."""
        selected = Path(value).expanduser().resolve()
        if str(selected) not in {item.id for item in self.all_homes()}:
            raise ValueError("Choose a registered character home.")
        return selected

    def template(self, body: dict[str, JsonValue]) -> SimulationTemplate:
        """Validate and resolve template homes at the browser boundary."""
        template = SimulationTemplate.model_validate(body)
        template.participants = [TemplateParticipant(id=item.id, home=str(self.home(item.home)),
                                                     minecraft_mcp_url=item.minecraft_mcp_url)
                                 for item in template.participants]
        return template

    def checkpoint(self, home: Path, name: str) -> Path:
        """Resolve a home backup or named runtime snapshot without leaving its owner."""
        selected = (home / name).resolve()
        allowed = {home.resolve(), (home / "runtime/snapshots").resolve()}
        if selected.parent not in allowed or selected.suffix != ".db":
            raise ValueError("Choose a checkpoint in the selected home.")
        return selected

    def start_capture(self, request: CaptureRequest, parent: ParentGhost | None) -> str:
        """Publish the job ID before the browser waits on checkpoint preparation."""
        config = Path(self.required_config())
        job_id = uuid4().hex
        job_root = self.runs_root / "jobs" / job_id
        kind: Literal["capture", "continue"] = "continue" if parent else "capture"
        receipt = CaptureJobReceipt(status="running", kind=kind)
        worker = threading.Thread(target=self.prepare_capture, args=(job_root, request, parent, config, receipt),
                                  name=f"capture-{job_id}", daemon=False)
        with self._lock:
            if self.closing:
                raise ValueError("The simulation workspace is shutting down.")
            job_root.mkdir(parents=True)
            receipt.save(job_root)
            self.capture_workers.add(worker)
            worker.start()
        return job_id

    def prepare_capture(self, job_root: Path, request: CaptureRequest, parent: ParentGhost | None,
                        config: Path, receipt: CaptureJobReceipt) -> None:
        """Fork a named current ghost or the fresh canon, then start the real controller."""
        try:
            if parent:
                previous = self.engine(parent.run_id)
                if previous.view()["status"] != "completed":
                    raise ValueError("Finish the parent simulation before continuing from its ghost.")
                source = self.participant_home(parent.run_id, parent.participant)
                if self.inspector(parent.run_id, parent.participant).optimization.status().state == "running":
                    raise ValueError("Wait for this ghost's optimization to finish before continuing.")
            else:
                source = fresh_spamuel_source(self.runs_root / "seeds", config=config).root
            run_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-") + uuid4().hex[:8]
            engine = create_capture(self.run_root(run_id), source, config, request,
                                    parent.run_id if parent else None, parent.participant if parent else None)
            with self._lock:
                self.engines[run_id] = engine
                if not self.closing:
                    engine.start()
            receipt.status = "completed"
            receipt.run_id = run_id
        except Exception as error:
            receipt.status = "failed"
            receipt.error = format_error(error)
            receipt.traceback = format_error(error, full=True)
        finally:
            try:
                receipt.save(job_root)
            finally:
                with self._lock:
                    self.capture_workers.remove(threading.current_thread())

    def job(self, kind: str, body: dict[str, JsonValue]) -> str:
        """Persist a browser job before background work starts.

        The job folder and its ``running`` receipt are durable before the worker
        thread exists, so the browser can poll a job it has just created. The
        worker replaces the receipt with ``completed`` and its result, or with
        ``failed`` and the error repr. Returns the job ID.
        """
        job_id = uuid4().hex
        root = self.runs_root / "jobs" / job_id
        root.mkdir(parents=True)
        config = self.required_config()
        atomic_json(root / "state.json", {"status": "running", "kind": kind})
        def work() -> None:
            try:
                if kind == "template-plan":
                    template = self.template(body)
                    profile = load_profile(Path(template.participants[0].home))
                    plan = generate_plan(template, Agents(config, root), profile)
                    result = {"plan": plan.model_dump(mode="json")}
                elif kind == "analysis":
                    engine = self.engine(str(body["run_id"]))
                    preset_config = engine.files.parameters / "model-config.yaml"
                    report = analyze_run(engine.root, str(preset_config) if preset_config.is_file() else config)
                    result = {"report": report.relative_to(engine.root).as_posix()}
                elif kind == "plan":
                    request = BrowserPlanRequest.model_validate(body)
                    profile = load_profile(self.home(request.home))
                    start_time = request.start_time or suggested_start(profile)
                    if start_time < profile.continuity_at:
                        raise ValueError("The scenario starts before the selected character's saved history ends.")
                    atomic_json(root / "actor-profile.json", profile.model_dump(mode="json"))
                    plan = Agents(config, root).plan(request.brief, start_time, profile)
                    result = {"plan": plan.model_dump(mode="json")}
                else:
                    name = body["name"]
                    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
                        raise ValueError("Use letters, numbers, underscores, or hyphens for a home folder.")
                    target = self.homes_root / name
                    if kind == "canon":
                        created = canon_home(target, cache_root=self.runs_root / "seeds", config=config)
                    else:
                        source = self.home(body["source"])
                        selected = self.checkpoint(source, body["snapshot"]) if body.get("snapshot") else None
                        created = fork_home(source, target, snapshot=selected)
                    result = {"home": str(created.root)}
                atomic_json(root / "state.json", {"status": "completed", "kind": kind, **result})
            except BaseException as error:
                atomic_json(root / "state.json", {"status": "failed", "kind": kind, "error": format_error(error)})
        threading.Thread(target=work, name=f"simulation-job-{job_id}", daemon=False).start()
        return job_id

    def close(self) -> None:
        """Pause active runs and wait for their coordinated checkpoints."""
        with self._lock:
            self.closing = True
            workers = list(self.capture_workers)
        for worker in workers:
            worker.join()
        with self._lock:
            inspectors = tuple(self.inspectors.values())
        for inspector in inspectors:
            inspector.release_read_views()
        with self._lock:
            engines = list(self.engines.values())
        for engine in engines:
            if engine.thread is not None and engine.thread.is_alive() and engine.view()["status"] in {"starting", "running"}:
                engine.pause()
        for engine in engines:
            if engine.thread is not None:
                engine.thread.join()

    def feedback(self, path: Path, changes: dict[str, JsonValue]) -> None:
        """Merge owner notes without replacing ratings on other captured records."""
        with self._lock:
            previous = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
            review = previous.get("review", {})
            records = {**review.get("records", {}), **changes.get("records", {})}
            review.update(changes)
            review["records"] = records
            atomic_json(path, {"updated_at": datetime.now(timezone.utc).isoformat(), "review": review})


def handler(application: Simulation) -> type[BaseHTTPRequestHandler]:
    """Build same-origin browser routes. Invalid requests retain clear failures."""
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            pass

        def respond(self, status: int, body: bytes, mime: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; connect-src 'self'; img-src 'self' data:; frame-ancestors 'self'")
            self.end_headers()
            self.wfile.write(body)

        def output(self, value: JsonValue, status: int = 200) -> None:
            self.respond(status, json.dumps(value, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

        def do_GET(self) -> None:
            try:
                self.get()
            except (ValueError, KeyError, FileNotFoundError) as error:
                self.output({"error": format_error(error)}, 400)
            except ConnectionError:
                pass
            except Exception as error:
                print(format_error(error, full=True), file=sys.stderr)
                self.output({"error": format_error(error)}, 500)

        def get(self) -> None:
            path = urlparse(self.path)
            ghost = re.fullmatch(r"/ghosts/([A-Za-z0-9_-]+)/([A-Za-z0-9_-]+)(/.*)", path.path)
            if ghost:
                response = application.read_inspector(ghost[1], ghost[2], ghost[3], parse_qs(path.query))
                return self.respond(response.status, response.body, response.content_type)
            if path.path == "/workspace-theme.css":
                return self.respond(200, (DEBUGGER_STATIC / "theme.css").read_bytes(), "text/css; charset=utf-8")
            if path.path == "/favicon.ico":
                return self.respond(204, b"", "image/x-icon")
            query = {key: values[0] for key, values in parse_qs(path.query).items()}
            if path.path == "/api/catalog":
                return self.output(application.catalog().model_dump(mode="json"))
            if path.path == "/api/template-schema":
                return self.output(SimulationTemplate.model_json_schema())
            if path.path == "/api/actor-profile":
                profile = load_profile(application.home(query["home"]))
                return self.output(summarize(profile).model_dump(mode="json"))
            if path.path.startswith("/api/captures/"):
                capture_id = identifier(path.path.split("/")[3])
                if path.path.endswith("/feedback"):
                    source = application.runs_root / "reviews" / capture_id / "feedback.json"
                    return self.output(json.loads(source.read_text(encoding="utf-8")) if source.exists() else {})
                return self.output(visible_data(load_capture(capture_id, root=application.runs_root)))
            if path.path == "/api/history":
                home = application.home(query["home"])
                snapshot = query.get("snapshot", "ghost.db")
                selected = application.checkpoint(home, snapshot)
                store = MemoryStore.from_checkpoint(selected)
                return self.output({"messages": store.dialogue_history(),
                    "snapshots": [item.relative_to(home).as_posix() for item in sorted([
                        *home.glob("ghost*.db"), *(home / "runtime/snapshots").glob("*.db")])]})
            if path.path.startswith("/api/jobs/"):
                job_id = path.path.rsplit("/", 1)[1]
                if not re.fullmatch(r"[a-f0-9]+", job_id):
                    raise ValueError("Invalid job ID.")
                root = application.runs_root / "jobs" / job_id
                value = json.loads((root / "state.json").read_text(encoding="utf-8"))
                progress = root / "planning-progress.json"
                if progress.exists():
                    saved = json.loads(progress.read_text(encoding="utf-8"))
                    value["progress"] = {"completed_days": saved["completed_days"], "total_days": saved["total_days"]}
                return self.output(value)
            if path.path.startswith("/api/runs/"):
                parts = path.path.strip("/").split("/")
                engine = application.engine(parts[2])
                if len(parts) == 3:
                    state = engine.view()
                    progress: list[EmbeddingProgress] = []
                    if state["status"] == "starting":
                        for database in sorted((engine.root / "participants").glob("*/ghost.db")):
                            progress.append(EmbeddingProgress.read(database.parent))
                    return self.output({"state": state, "plan": engine.plan.model_dump(mode="json"),
                        "startup_progress": [row.model_dump(mode="json") for row in progress]})
                if parts[3] == "template":
                    saved = engine.files.parameters / "template.json"
                    if saved.exists():
                        return self.output(json.loads(saved.read_text(encoding="utf-8")))
                    value = engine.view()
                    template = SimulationTemplate.model_validate({"title": engine.plan.title, "brief": engine.plan.brief,
                        "start_time": engine.plan.start_time, "director": engine.plan.director,
                        "participants": [{"id": item["id"], "home": item["source_home"],
                                          "minecraft_mcp_url": participant_body_endpoint(item)}
                                         for item in value["participants"]],
                        "edges": value["edges"], "plan": engine.plan})
                    return self.output(template.model_dump(mode="json"))
                if parts[3] == "origin":
                    origin = engine.files.metadata / "origin.json"
                    return self.output(json.loads(origin.read_bytes()) if origin.is_file() else None)
                if parts[3] == "analysis":
                    settings = engine.files.parameters / "analysis-settings.json"
                    latest = engine.root / "analysis-latest.json"
                    report = None
                    if latest.exists():
                        reference = json.loads(latest.read_text(encoding="utf-8"))
                        report = json.loads((engine.root / reference["path"]).read_text(encoding="utf-8"))
                    failure = engine.root / "analysis-failure.json"
                    return self.output({"settings": json.loads(settings.read_text(encoding="utf-8")) if settings.exists()
                        else AnalysisSettings().model_dump(mode="json"), "report": report,
                        "failure": json.loads(failure.read_text(encoding="utf-8")) if failure.exists() else None})
                if parts[3] == "artifact":
                    relative = unquote(query["path"])
                    artifact = (engine.root / relative).resolve()
                    if not artifact.is_relative_to(engine.root.resolve()) or not artifact.is_file():
                        raise ValueError("Unknown run artifact.")
                    if artifact.name == "model-config.yaml" or artifact.suffix == ".yaml" and "source" in artifact.relative_to(engine.root.resolve()).parts:
                        raise ValueError("Private model configurations are not browser artifacts.")
                    if artifact.suffix not in {".json", ".jsonl", ".md", ".yaml", ".txt", ".log"}:
                        raise ValueError("Use the captured record packages to inspect this artifact.")
                    mime = "application/json; charset=utf-8" if artifact.suffix == ".json" else "text/plain; charset=utf-8"
                    return self.respond(200, artifact.read_bytes(), mime)
                if parts[3] == "record":
                    checkpoint = (engine.root / query["checkpoint"]).resolve()
                    if not checkpoint.is_relative_to(engine.root.resolve()) or checkpoint.name != "ghost.db":
                        raise ValueError("Choose a captured checkpoint in this run.")
                    store = MemoryStore.from_checkpoint(checkpoint, raw=True)
                    record = store.get_knoxel_by_id(int(query["id"]))
                    if record is None:
                        raise ValueError("This record was not captured in the checkpoint.")
                    return self.output(record.as_payload(include_embedding=False))
                if parts[3] == "feedback":
                    source = engine.root / "feedback.json"
                    return self.output(json.loads(source.read_text(encoding="utf-8")) if source.exists() else {})
            names = {"/": ("index.html", "text/html"), "/app.js": ("app.js", "text/javascript"),
                     "/workspace.js": ("workspace.js", "text/javascript"), "/workspace.css": ("workspace.css", "text/css"),
                     "/style.css": ("style.css", "text/css")}
            if path.path not in names:
                return self.output({"error": "Unknown path."}, 404)
            filename, mime = names[path.path]
            return self.respond(200, (STATIC / filename).read_bytes(), mime + "; charset=utf-8")

        def do_POST(self) -> None:
            if self.headers.get("Origin") not in {None, f"http://{self.headers.get('Host')}"}:
                return self.output({"error": "Cross-origin requests are rejected."}, 403)
            try:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                path = urlparse(self.path).path
                ghost = re.fullmatch(r"/ghosts/([A-Za-z0-9_-]+)/([A-Za-z0-9_-]+)(/.*)", path)
                if ghost:
                    inspector = application.inspector(ghost[1], ghost[2])
                    if ghost[3] == "/api/optimization/start":
                        restriction = application.optimization_start_restriction(ghost[1])
                        if restriction:
                            return self.output({"error": restriction}, 409)
                    response = inspector.post(ghost[3], raw)
                    return self.respond(response.status, response.body, response.content_type)
                readonly_queries = {"/api/templates/validate", "/api/present", "/api/record-links"}
                if application.config is None and path not in readonly_queries and path != "/api/shutdown":
                    return self.output({"error": "READ ONLY - NO MODEL CONFIGURED"}, 403)
                body = json.loads(raw)
                if not isinstance(body, dict):
                    raise ValueError("The request must be a JSON object.")
                self.post(urlparse(self.path).path, body)
            except (ValueError, KeyError, FileNotFoundError, FileExistsError) as error:
                self.output({"error": format_error(error)}, 400)
            except ConnectionError:
                pass
            except Exception as error:
                print(format_error(error, full=True), file=sys.stderr)
                self.output({"error": format_error(error)}, 500)

        def post(self, path: str, body: dict[str, JsonValue]) -> None:
            if path == "/api/templates/validate":
                return self.output(application.template(body).model_dump(mode="json"))
            if path == "/api/present":
                return self.output(present_packages({"packages": [body["package"]]}))
            if path == "/api/record-links":
                return self.output(record_links(body["record"]))
            if path.startswith("/api/captures/") and path.endswith("/feedback"):
                capture_id = identifier(path.split("/")[3])
                load_capture(capture_id, root=application.runs_root)
                application.feedback(application.runs_root / "reviews" / capture_id / "feedback.json", body)
                return self.output({"status": "saved"})
            if path == "/api/shutdown":
                threading.Thread(target=self.server.shutdown, name="simulation-server-stop", daemon=True).start()
                return self.output({"status": "draining"}, 202)
            if path in {"/api/plans", "/api/homes/canon", "/api/homes/fork"}:
                kind = "plan" if path == "/api/plans" else path.rsplit("/", 1)[1]
                return self.output({"job_id": application.job(kind, body)}, 202)
            if path == "/api/template-plans":
                return self.output({"job_id": application.job("template-plan", body)}, 202)
            if path == "/api/capture-runs":
                request = CaptureRequest.model_validate(body)
                return self.output({"job_id": application.start_capture(request, None)}, 202)
            if path == "/api/runs":
                if "template" in body:
                    template = application.template(body["template"])
                    if template.plan is None:
                        raise ValueError("Generate or supply a plan before creating a browser run.")
                    run_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-") + uuid4().hex[:8]
                    engine = create_run(template, application.run_root(run_id), application.required_config())
                    application.engines[run_id] = engine
                    return self.output({"run_id": run_id}, 201)
                request = BrowserRunRequest.model_validate(body)
                participants = [ParticipantSelection(id=item.id, home=str(application.home(item.home)),
                                                     minecraft_mcp_url=item.minecraft_mcp_url)
                                for item in request.participants]
                edges = [{"source": edge.source, "target": edge.target, "name": edge.name} for edge in request.edges]
                run_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-") + uuid4().hex[:8]
                engine = RunEngine.create(application.run_root(run_id), request.plan, participants, edges,
                                          application.required_config(), time_multiplier=request.time_multiplier,
                                          actor_pacing=request.actor_pacing)
                application.engines[run_id] = engine
                return self.output({"run_id": run_id}, 201)
            if path.startswith("/api/runs/"):
                parts = path.strip("/").split("/")
                engine = application.engine(parts[2])
                operation = parts[3]
                if operation == "continue":
                    continuation = ContinuationRequest.model_validate(body)
                    parent = ParentGhost(run_id=parts[2], participant=continuation.parent_participant)
                    return self.output({"job_id": application.start_capture(continuation, parent)}, 202)
                if operation in {"start", "resume"}:
                    engine.start()
                elif operation in {"pause", "stop"}:
                    engine.pause(stop=operation == "stop")
                elif operation == "restore":
                    engine.restore(int(body["attempt"]))
                elif operation == "feedback":
                    application.feedback(engine.root / "feedback.json", body)
                elif operation == "analysis-settings":
                    settings = AnalysisSettings.model_validate(body)
                    atomic_json(engine.files.parameters / "analysis-settings.json", settings.model_dump(mode="json"))
                elif operation == "analyze":
                    if engine.view()["status"] != "completed":
                        raise ValueError("Finish the simulation before analyzing its conversation.")
                    return self.output({"job_id": application.job("analysis", {"run_id": parts[2]})}, 202)
                else:
                    raise ValueError("Unknown run operation.")
                return self.output(engine.view(), 202)
            self.output({"error": "Unknown path."}, 404)
    return Handler


def main(argv: Sequence[str] | None = None) -> int:
    """Serve the local simulation browser and drain active runs on exit."""
    parser = argparse.ArgumentParser(description="PM simulation browser")
    parser.add_argument("--home", type=Path, help="Workspace containing characters/ and simulation/runs/.")
    parser.add_argument("--homes", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--data", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--openrouter-only", action="store_true",
                        help="require OpenRouter chat, evaluation, and embeddings without local startup scripts")
    parser.add_argument("--port", type=int, default=8095)
    args = parser.parse_args(argv)
    if args.openrouter_only:
        config = load_config(args.config)
        connections = [*config.chat.values(), config.embedding]
        for connection in connections:
            if connection.base_url != "https://openrouter.ai/api/v1" or connection.startup_script is not None:
                parser.error("--openrouter-only requires OpenRouter for every model and no startup scripts.")
            if not connection.resolve().api_key.get_secret_value():
                parser.error("--openrouter-only requires a credential for every model.")
        print("OpenRouter only: chat, evaluation, embeddings.", flush=True)
    OperatingSystem.install_child_cleanup()
    if args.home is not None and (args.homes is not None or args.data is not None):
        parser.error("--home selects both the character and the simulation directories.")
    container = args.home or Path(".runtime")
    homes_root = args.homes or (DEFAULT_HOMES if args.data else container / "characters")
    runs_root = args.data or container / "simulation"
    application = Simulation(homes_root, runs_root, args.config)
    if application.config is None:
        print("READ ONLY - NO MODEL CONFIGURED", flush=True)
    server = ThreadingHTTPServer(("0.0.0.0", args.port), handler(application))
    from simulation.current import log_web_address
    if application.config is not None:
        log_web_address(server.server_port, container)
    print(f"Simulation: http://127.0.0.1:{server.server_port}/", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        application.close()
        server.server_close()
    return 0
