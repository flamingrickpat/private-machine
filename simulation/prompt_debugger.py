"""Preview and sample captured triage and needs prompts inside their character home."""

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
from pm.llm.compiler_playground import PromptRecipe, preview_prompt
from pm.llm.config import load_config, resolve_connection
from pm.llm.prompt_compiler import CompilerRuntime
from pm.llm.session import ModelSession
from pm.llm.stage_model import LazyStageModel
from pm.llm.workflow_sessions import WorkflowModels
from pm.tools.timeline.studio import PromptInspector, StudioQuery
from pm.tools.timeline.studio_views import StudioStatus
from workflows.input_triage.compiler import TRIAGE_SPEC, InputTriageCompiler
from workflows.input_triage.inspection import traced_triage_snapshot
from workflows.input_triage.schemas import (
    InputClassification,
    InputTriageAnswer,
    InputTriageRequest,
)
from workflows.main_cognition.needs_agent import (
    NEEDS_TASK,
    GroundedNeedsAnswer,
    assess_needs,
    needs_snapshot,
)
from workflows.main_cognition.needs_contract import NeedsPacket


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
        if query.op in ("recipe", "chronological", "needs_events"):
            store = TraceStore(database, read_only=True)
            saved = store.load(query.build)
            while saved.built.parent_build_id:
                saved = store.load(saved.built.parent_build_id)
            if query.op == "needs_events":
                if saved.plan.contract != NEEDS_TASK:
                    raise ValueError("This capture has no needs events.")
                packet = NeedsPacket.model_validate_json(store.read_input(saved.built.build_id))
                return packet.model_dump(mode="json", include={"events", "omitted"})  # pm-lint: allow PM007 -- frozen inspector projection
            spec = saved.plan.spec
            schema: type[BaseModel]
            if saved.plan.contract == NEEDS_TASK:
                if query.op == "chronological":
                    raise ValueError("The needs packet already preserves world-time order.")
                schema = GroundedNeedsAnswer
            elif saved.plan.contract.prompt_id == "input_triage":
                request = InputTriageRequest.model_validate_json(store.read_input(saved.built.build_id))
                if query.op == "chronological":
                    spec = ResolvedSpec.load(TRIAGE_SPEC.with_name("chronological-refined.yaml"))
                schema = InputClassification if request.entity_extraction_input is None else InputTriageAnswer
            else:
                raise ValueError("This agent has no editable playground.")
            recipe = PromptRecipe(spec=spec, generation=saved.plan.binding.generation, seed=saved.plan.binding.seed)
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
        if saved.plan.contract.prompt_id != recipe.spec.prompt_id:
            raise ValueError("The recipe belongs to a different agent.")
        request: InputTriageRequest | NeedsPacket
        packet = store.read_input(saved.built.build_id)
        if saved.plan.contract == NEEDS_TASK:
            request = NeedsPacket.model_validate_json(packet)
            needs_snapshot(request, captured=saved.snapshot)
            history = StudyHistory(database, "playground-needs-" + saved.snapshot.invocation_id)
        elif saved.plan.contract.prompt_id == "input_triage":
            request = InputTriageRequest.model_validate_json(packet)
            history = StudyHistory(database, "playground-" + saved.snapshot.invocation_id)
        else:
            raise ValueError("This agent has no editable playground.")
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
                snapshot = (saved.snapshot if isinstance(request, NeedsPacket)
                            else traced_triage_snapshot(store, request, recipe.spec))
                built = preview_prompt(store, saved, recipe, snapshot)
                store.record_input(built.build_id, request)
                outcome = "preview ready"
            else:
                assert self.config is not None
                default = LazyStageModel(resolve_connection(self.config), self.activation)
                if isinstance(request, NeedsPacket):
                    runtime = CompilerRuntime(ModelSession(default, cancellation), database, embedding=self.config.embedding)
                    reading = assess_needs(runtime, request, recipe.spec, captured=saved.snapshot, seed=recipe.seed,
                                           experiment_generation=recipe.generation)
                    if reading is None:
                        raise ValueError("The saved needs prompt has no eligible events.")
                    built = reading.prompt
                    outcome = "accepted sample"
                else:
                    workflow = WorkflowModels(self.config, self.activation)
                    model = workflow.compiler_model("input_triage", request.cycle.companion_name, default)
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
