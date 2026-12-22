"""Serve one character home, embedded in a simulation or directly through start_memory_debugger.py.

The browser uses the same relative routes under both mounts. Only an explicit POST
can run a model or change the home. The memory index opens lazily so loading the
shell and following an optimization run never require deserializing all knoxels.
"""

from __future__ import annotations

import asyncio
import json
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from uuid import UUID

from pydantic import BaseModel, JsonValue, TypeAdapter

from pm.llm.config import resolve_connection
from pm.llm.prompt_images import restore_prompt_images
from pm.tools.inspector.activity import (
    GhostActivity,
    InspectorAgent,
    InspectorCall,
    has_table,
)
from pm.tools.inspector.api import (
    InspectorApi,
    QueryParameters,
    query_integer,
    query_text,
)
from pm.tools.inspector.archived_calls import ArchivedWire
from pm.tools.inspector.assets import CONTENT_TYPES, STATIC_ROOT
from pm.tools.inspector.catalog import GhostCatalog, RecordPage
from pm.tools.inspector.chat import ChatQuery
from pm.tools.inspector.flow import cycle_flow
from pm.tools.inspector.model import MemoryIndex
from pm.tools.inspector.profile_spans import EvidencePage, ProfileQuery
from pm.tools.inspector.relations import NeighborhoodQuery, neighborhood
from pm.tools.timeline.studio import StudioQuery
from pm.utils.llm_validation import format_error
from simulation.ghost_optimization import GhostOptimization, OptimizationSettings
from simulation.ghost_reviews import GhostReviews, ReviewId, ReviewQuestion
from simulation.inspector_assistant import (
    AssistantCancel,
    AssistantRequest,
    InspectorAssistant,
)
from simulation.prompt_debugger import (
    CancellationResult,
    CancelRequest,
    DebuggerError,
    Experiment,
    ExperimentResult,
    Playground,
)
from simulation.reality_evidence import CallDetail, RealityEvidence, RealityTarget


@dataclass(frozen=True, slots=True)
class InspectorResponse:
    status: int
    content_type: str
    body: bytes

    @classmethod
    def document(cls, document: BaseModel, status: int = 200) -> InspectorResponse:
        return cls(status, "application/json; charset=utf-8", document.model_dump_json(by_alias=True).encode())  # pm-lint: allow PM007 -- debugger HTTP document

    @classmethod
    def value(cls, payload: JsonValue, status: int = 200) -> InspectorResponse:
        return cls(status, "application/json; charset=utf-8", json.dumps(payload, ensure_ascii=False, default=str).encode())  # pm-lint: allow PM007 -- debugger HTTP wire


class InspectorIdentity(BaseModel):
    home: str
    companion_name: str
    configured: bool
    database_bytes: int


class RunChoice(BaseModel):
    run_id: str


@dataclass(frozen=True, slots=True)
class MemoryRevision:
    last_commit: int
    last_record: int
    last_cycle: int


class GhostInspector:
    def __init__(self, home: Path, config: Path | None) -> None:
        self.home = home.resolve(strict=True)
        self.database = (self.home / "ghost.db").resolve(strict=True)
        self.config = config
        self.memory: InspectorApi | None = None
        self.memory_revision: MemoryRevision | None = None
        self.memory_lock = Lock()
        self.activity = GhostActivity(self.database)
        self.catalog = GhostCatalog(self.database)
        self.playground = Playground(self.database, config)
        self.optimization = GhostOptimization(self.home, config)
        self.reviews = GhostReviews(self.database)
        self.assistant = InspectorAssistant(self.database)

    def memory_api(self) -> InspectorApi:
        """Reuse the stored-record projection until a new commit, cycle or knoxel appears."""
        with self.memory_lock:
            with closing(self.activity.connect()) as db:
                position = db.execute("""SELECT (SELECT coalesce(max(rowid),0) FROM commits),
                    (SELECT coalesce(max(id),0) FROM knoxels), (SELECT coalesce(max(tick),0) FROM cycles)""").fetchone()
            revision = MemoryRevision(last_commit=position[0], last_record=position[1], last_cycle=position[2])
            if self.memory is None or self.memory_revision != revision:
                self.memory = InspectorApi(MemoryIndex.open_checkpoint(self.database, raw=True))
                self.memory_revision = revision
            return self.memory

    def release_read_views(self) -> None:
        """An inactive participant keeps its optimization controller and drops derived memory views."""
        with self.memory_lock:
            self.memory = None
            self.memory_revision = None
        self.catalog.close()
        self.activity.close_profile()
        self.activity.archive.clear()

    def get(self, path: str, query: QueryParameters) -> InspectorResponse:
        if not path.startswith("/api/"):
            name = "index.html" if path == "/" else path.removeprefix("/")
            # The mount serves flat public assets only, including on Windows.
            if Path(name).name != name or ":" in name or "\\" in name:
                return InspectorResponse.document(DebuggerError(error="Unknown asset"), 404)
            asset = STATIC_ROOT / name
            if asset.suffix not in CONTENT_TYPES or not asset.is_file():
                return InspectorResponse.document(DebuggerError(error="Unknown asset"), 404)
            return InspectorResponse(200, CONTENT_TYPES[asset.suffix], asset.read_bytes())
        if path == "/api/home":
            with closing(self.activity.connect()) as db:
                companion_name, = db.execute("SELECT state ->> '$.state.companion_name' FROM character WHERE id=1").fetchone()
            return InspectorResponse.document(InspectorIdentity(home=str(self.home), companion_name=companion_name, configured=self.config is not None,
                                                               database_bytes=self.database.stat().st_size))
        if path == "/api/overview":
            return InspectorResponse.document(self.activity.overview())
        if path == "/api/studio":
            return InspectorResponse.value(self.playground.read(StudioQuery.from_query(query)))
        if path == "/api/reality/history":
            if not query_text(query, "kind") and not query_text(query, "key"):
                return InspectorResponse.document(self.reviews.history())
            target = RealityTarget.model_validate({  # pm-lint: allow PM005 -- validate untrusted query fields at the HTTP boundary
                "kind": query_text(query, "kind"), "key": query_text(query, "key")})
            return InspectorResponse.document(self.reviews.history(target))
        if path == "/api/reality/session":
            return InspectorResponse.document(self.reviews.thread(UUID(query_text(query, "id"))))
        if path == "/api/optimization/status":
            return InspectorResponse.document(self.optimization.status(query_text(query, "run_id")))
        if path == "/api/optimization/recipe":
            content = self.optimization.recipe_yaml(query_text(query, "run_id"))
            return InspectorResponse(200, "text/yaml; charset=utf-8", content.encode())
        if path == "/api/agents":
            rows = self.activity.agents()
            return InspectorResponse(200, "application/json", TypeAdapter(list[InspectorAgent]).dump_json(rows))
        if path == "/api/calls":
            calls = self.activity.calls(query_text(query, "agent"),query_text(query, "focus"))
            return InspectorResponse(200, "application/json", TypeAdapter(list[InspectorCall]).dump_json(calls))
        if path == "/api/call":
            return InspectorResponse.document(self.call(query_text(query, "id")))
        if path == "/api/chat/page":
            page = ChatQuery(entity=query_text(query, "entity"), search=query_text(query, "text"),
                            before=query_integer(query, "before", 0), from_record=query_integer(query, "from", 0),
                            revision=query_text(query, "revision"))
            return InspectorResponse.document(self.catalog.chat_page(page))
        if path == "/api/knoxel-types":
            keys = query_text(query, "ids").split(",")
            if len(keys) > 160 or any(not key.isascii() or not key.isdecimal() or len(key) > 18 or int(key) < 1 for key in keys):
                return InspectorResponse.document(DebuggerError(error="Supply up to 160 positive record IDs."), 400)
            return InspectorResponse.document(self.catalog.knoxel_types([int(key) for key in keys]))
        if path == "/api/chat/evidence":
            try:
                evidence = self.catalog.chat_evidence(query_integer(query, "record", 0))
            except KeyError as error:
                return InspectorResponse.document(DebuggerError(error=format_error(error)), 404)
            return InspectorResponse.document(evidence)
        if path == "/api/chat":
            # Public dialogue follows the accepted branch. Records and Relations also
            # expose retained evidence from interrupted or superseded work.
            turns = self.catalog.chat(query_text(query, "entity") or None)
            return InspectorResponse(200, "application/json", json.dumps(turns, ensure_ascii=False).encode())  # pm-lint: allow PM007 -- public conversation at HTTP boundary
        if path == "/api/assistant/status":
            return InspectorResponse.document(self.assistant.status(UUID(query_text(query, "id"))))
        if path == "/api/flow":
            ticks = tuple(int(key) for key in query_text(query, "cycles").split(",") if key)
            selection = ProfileQuery(cycles=ticks)
            return InspectorResponse.document(cycle_flow(self.activity, selection.cycles, query_text(query, "span")))
        if path == "/api/profile":
            selected_ticks: list[int] = []
            for tick_text in query_text(query,"cycles").split(","):
                if tick_text:
                    selected_ticks.append(int(tick_text))
            selection = ProfileQuery(cycles=tuple(selected_ticks),unassigned=query_text(query,"unassigned")=="1",
                offset=query_integer(query,"offset",0),limit=query_integer(query,"limit",500),
                cycle_offset=query_integer(query,"cycle_offset",0),cycle_limit=query_integer(query,"cycle_limit",1000))
            return InspectorResponse.document(self.activity.profile(selection))
        if path == "/api/profile/span":
            page = EvidencePage(offset=query_integer(query,"record_offset",0),limit=query_integer(query,"record_limit",64))
            try:
                target = self.activity.span_detail(query_text(query,"id"),page)
            except KeyError as error:
                return InspectorResponse.document(DebuggerError(error=format_error(error)),404)
            return InspectorResponse.document(target)
        if path == "/api/clusters":
            clusters = self.catalog.clusters(query_text(query, "text"), query_text(query, "sort", "level"),
                query_text(query, "dir", "desc") == "desc", query_integer(query, "offset", 0),
                min(query_integer(query, "limit", 300), 500))
            return InspectorResponse.document(clusters)
        if path == "/api/tree":
            return InspectorResponse.document(self.catalog.tree())
        if path == "/api/records":
            page = self.catalog.records(query_text(query, "text"), query_text(query, "kind"), query_text(query, "subtype"),
                query_text(query, "sort", "record_id"), query_text(query, "dir", "desc") == "desc",
                query_integer(query, "offset", 0), min(query_integer(query, "limit", 100), 500))
            return InspectorResponse.document(page)
        memory = self.memory_api()
        if path == "/api/relations/search":
            ids = memory.index.matching(text=query_text(query, "text"))
            if query_text(query, "dir") == "asc":
                ids.reverse()
            offset = max(query_integer(query, "offset", 0), 0)
            limit = min(max(query_integer(query, "limit", 12), 1), 500)
            return InspectorResponse.document(RecordPage(total=len(ids), offset=offset,
                                                        items=memory.index.labels(ids[offset:offset + limit])))
        if path == "/api/relations/graph":
            graph = NeighborhoodQuery(record_id=query_integer(query, "record", 0), per_direction=query_integer(query, "limit", 32),
                records=tuple(int(key) for key in query_text(query, "records").split(",") if key),
                text=query_text(query, "text"), lineage=query_text(query, "lineage") == "1",
                excluded_fields=frozenset(filter(None, query_text(query, "exclude_fields").split(","))),
                excluded_kinds=frozenset(filter(None, query_text(query, "exclude_kinds").split(","))))
            return InspectorResponse.document(neighborhood(memory.index, graph))
        status, body = memory.get(path.removeprefix("/api"), query)
        return InspectorResponse(status, "application/json; charset=utf-8", json.dumps(body, ensure_ascii=False, default=str).encode())  # pm-lint: allow PM007 -- existing memory inspector wire boundary

    def call(self, key: str) -> CallDetail:
        archived = self.activity.archive.read().get(key)
        if archived is not None:
            wire = ArchivedWire.model_validate_json((archived.directory / (key + ".json")).read_bytes())
            return CallDetail(request=wire.payload, completion=wire.response)
        with closing(self.activity.connect()) as db:
            row = None
            if has_table(db, "model_call_instances"):
                row = db.execute("""SELECT p.request,i.response FROM model_call_instances i
                    LEFT JOIN prompts p ON p.hash=i.request_hash WHERE i.id=?""", (key,)).fetchone()
            if row is None:
                row = db.execute("SELECT request,completion FROM prompts WHERE hash=?", (key,)).fetchone()
            if row is None:
                raise KeyError(f"No recorded model call {key}")
            return CallDetail(request=restore_prompt_images(db, json.loads(row[0])) if row[0] else None,
                              completion=json.loads(row[1]) if row[1] else None)

    def review_evidence(self, target: RealityTarget) -> RealityEvidence:
        detail: CallDetail | None = None
        if target.kind == "call":
            with closing(self.activity.connect()) as db:
                compiled = has_table(db, "compiler_attempts") and db.execute(
                    "SELECT 1 FROM compiler_attempts WHERE attempt_id=?", (target.key,)).fetchone()
            if not compiled:
                detail = self.call(target.key)
        return RealityEvidence.open(self.database, target, detail)

    def post(self, path: str, body: bytes) -> InspectorResponse:
        if self.config is None:
            return InspectorResponse.document(DebuggerError(error="READ ONLY - NO MODEL CONFIGURED"), 403)
        if path == "/api/assistant/ask":
            if self.playground.config is None:
                raise ValueError("The inspector assistant needs a configured model.")
            question = AssistantRequest.model_validate_json(body)
            try:
                return InspectorResponse.document(self.assistant.ask(question, resolve_connection(self.playground.config)))
            except asyncio.CancelledError:
                return InspectorResponse.document(DebuggerError(error="Question cancelled."), 409)
        if path == "/api/assistant/cancel":
            return InspectorResponse.document(self.assistant.cancel(AssistantCancel.model_validate_json(body)))
        if path in ("/api/reality/start", "/api/reality/ask"):
            config = self.playground.config
            if config is None:
                raise ValueError("Reality check needs a configured model.")
            connection = resolve_connection(config)
            if path == "/api/reality/start":
                evidence = self.review_evidence(RealityTarget.model_validate_json(body))
                return InspectorResponse.document(self.reviews.start(evidence, connection))
            request = ReviewQuestion.model_validate_json(body)
            target = self.reviews.thread(request.session_id).target
            return InspectorResponse.document(self.reviews.ask(request, self.review_evidence(target), connection))
        if path == "/api/reality/close":
            review = ReviewId.model_validate_json(body)
            self.reviews.close(review.session_id)
            return InspectorResponse.document(review)
        if path == "/api/optimization/start":
            supplied = OptimizationSettings.model_validate_json(body)
            settings = OptimizationSettings.preset(supplied.evaluation)
            overrides = supplied.model_dump(exclude_unset=True)  # pm-lint: allow PM007 -- only explicit HTTP fields override the preset
            options = settings.model_copy(update=overrides)
            return InspectorResponse.document(self.optimization.start(options), 202)
        if path == "/api/optimization/cancel":
            return InspectorResponse.document(self.optimization.cancel(RunChoice.model_validate_json(body).run_id))
        if path == "/api/optimization/rollback":
            return InspectorResponse.document(self.optimization.rollback(RunChoice.model_validate_json(body).run_id))
        if path == "/api/optimization/adopt":
            return InspectorResponse.document(self.optimization.adopt(RunChoice.model_validate_json(body).run_id))
        if path == "/api/studio/experiment":
            build = self.playground.execute(Experiment.model_validate_json(body))
            return InspectorResponse.document(ExperimentResult(build=build))
        if path == "/api/studio/cancel":
            self.playground.cancel(CancelRequest.model_validate_json(body).operation_id)
            return InspectorResponse.document(CancellationResult(cancelled=True))
        return InspectorResponse.document(DebuggerError(error=f"Unknown action {path}"), 404)
