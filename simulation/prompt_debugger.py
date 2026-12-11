"""Preview and sample a captured triage prompt inside its character home."""

from __future__ import annotations

import asyncio
from pathlib import Path
from threading import Event, Lock
from typing import Literal
from uuid import UUID

from jsonschema import Draft202012Validator
from pydantic import BaseModel, ConfigDict, JsonValue

from pm.context_render.compiler import ResolvedSpec
from pm.context_render.compiler_history import StudyEvent, StudyHistory
from pm.context_render.compiler_trace import TraceStore
from pm.llm.activation import ModelActivation
from pm.llm.config import resolve_connection
from pm.llm.compiler_playground import PromptRecipe, preview_prompt
from pm.llm.prompt_compiler import CompilerRuntime
from pm.llm.session import ModelSession
from pm.llm.stage_model import LazyStageModel
from pm.llm.workflow_sessions import WorkflowModels
from pm.tools.timeline.studio import PromptInspector, StudioQuery
from pm.tools.timeline.studio_views import StudioStatus
from pm.llm.config import load_config
from workflows.input_triage.compiler import InputTriageCompiler, TRIAGE_SPEC
from workflows.input_triage.inspection import traced_triage_snapshot
from workflows.input_triage.schemas import InputClassification, InputTriageAnswer, InputTriageRequest


class Experiment(BaseModel):
    model_config = ConfigDict(extra="forbid")
    operation: Literal["preview", "sample"]
    build: str
    recipe: PromptRecipe
    operation_id: UUID


class EditorRecipe(BaseModel):
    recipe: PromptRecipe
    validator: JsonValue
    schema_name: str


class CancelRequest(BaseModel):
    operation_id: UUID


class ExperimentResult(BaseModel):
    build: str


class CancellationResult(BaseModel):
    cancelled: bool


class DebuggerError(BaseModel):
    error: str


class Playground:
    """Persist each explicit experiment with the captured input and the resulting prompt."""

    def __init__(self, path: Path, config: Path | None) -> None:
        self.source = path.resolve(strict=True)
        self.config = load_config(config) if config else None
        self.lock = Lock()
        self.cancellations: dict[UUID, Event] = {}  # pm-lint: allow PM004 -- cancellation handles indexed by operation ID
        self.activation = ModelActivation()

    def read(self, query: StudioQuery) -> JsonValue:
        database = self.source
        if query.op == "status":
            status = StudioStatus(database=database.name, source=str(self.source), scratch="",
                playground=self.config is not None, live=self.config is not None, bytes=database.stat().st_size)
            return status.model_dump(mode="json")  # pm-lint: allow PM007 -- debugger HTTP status
        if query.op in ("recipe", "chronological"):
            store = TraceStore(database, read_only=True)
            saved = store.load(query.build)
            request = InputTriageRequest.model_validate_json(store.read_input(query.build))
            spec = saved.plan.spec
            if query.op == "chronological":
                spec = ResolvedSpec.load(TRIAGE_SPEC.with_name("chronological-refined.yaml"))
            recipe = PromptRecipe(spec=spec, generation=saved.plan.binding.generation, seed=saved.plan.binding.seed)
            schema = InputClassification if request.entity_extraction_input is None else InputTriageAnswer
            editor = EditorRecipe(recipe=recipe, validator=schema.model_json_schema(), schema_name=schema.__name__)
            return editor.model_dump(mode="json", exclude_none=True, by_alias=True)  # pm-lint: allow PM007 -- editable HTTP wire recipe
        return PromptInspector(database).read(query)

    def cancel(self, operation_id: UUID) -> None:
        with self.lock:
            self.cancellations[operation_id].set()

    def execute(self, experiment: Experiment) -> str:
        if experiment.operation == "sample" and self.config is None:
            raise ValueError("Launch with --config to enable live model samples.")
        recipe = experiment.recipe
        wire_format = recipe.generation.response_format
        if wire_format and wire_format.json_schema:
            Draft202012Validator.check_schema(wire_format.json_schema.schema_body)
        database = self.source
        store = TraceStore(database)
        saved = store.load(experiment.build)
        while saved.built.parent_build_id:
            saved = store.load(saved.built.parent_build_id)
        if saved.plan.contract.prompt_id != "input_triage" or recipe.spec.prompt_id != "input_triage":
            raise ValueError("This playground runs input triage.")
        request = InputTriageRequest.model_validate_json(store.read_input(saved.built.build_id))
        history = StudyHistory(database, "playground-" + saved.snapshot.invocation_id)
        identifier = str(experiment.operation_id)
        completed = history.begin_experiment(identifier, experiment.model_dump_json(by_alias=True))  # pm-lint: allow PM007 -- store the exact experiment request for idempotent retry
        if completed:
            return completed
        lineage = StudyEvent(run_id=history.run_id, kind="request " + experiment.operation, title=identifier,
                             parent=saved.plan.spec.fingerprint(), candidate=recipe.spec.fingerprint(), build_id=experiment.build)
        cancellation = Event()
        with self.lock:
            if experiment.operation_id in self.cancellations:
                raise ValueError("This operation is already running.")
            self.cancellations[experiment.operation_id] = cancellation
        try:
            history.append(lineage, recipe.model_dump_json(by_alias=True))  # pm-lint: allow PM007 -- retain the edited recipe in the playground journal
            if experiment.operation == "preview":
                snapshot = traced_triage_snapshot(store, request, recipe.spec)
                built = preview_prompt(store, saved, recipe, snapshot)
                store.record_input(built.build_id, request)
                outcome = "preview ready"
            else:
                assert self.config is not None
                default = LazyStageModel(resolve_connection(self.config), self.activation)
                model = WorkflowModels(self.config, self.activation).compiler_model("input_triage", request.cycle.companion_name, default)
                runtime = CompilerRuntime(ModelSession(model, cancellation), database, embedding=self.config.embedding)
                result = InputTriageCompiler(runtime).classify(request, recipe.spec, fresh_sample=True, seed=recipe.seed,
                                                               experiment_generation=recipe.generation)
                built = result.prompt
                outcome = "retained after rejection" if result.rejection else "accepted sample"
            history.append(lineage.model_copy(update={"kind": outcome, "build_id": built.build_id,  # pm-lint: allow PM005 -- derive the experiment outcome event from its immutable lineage
                           "input_tokens": built.budget.estimated_tokens}), built.budget.model_dump_json())  # pm-lint: allow PM007 -- retain the measured input budget
            history.finish_experiment(identifier, built.build_id, None)
            return built.build_id
        except (Exception, asyncio.CancelledError) as error:
            diagnostic = f"{type(error).__name__}: {error}"
            history.finish_experiment(identifier, None, diagnostic)
            history.append(lineage.model_copy(update={"kind": "failed"}), diagnostic)  # pm-lint: allow PM005 -- retain immutable lineage on a failed experiment
            raise
        finally:
            with self.lock:
                del self.cancellations[experiment.operation_id]
