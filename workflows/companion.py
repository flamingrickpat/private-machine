"""The companion assembly: which bus modules run, which workflows are managed, and their wiring.

This module owns the composition of one running companion. It knows nothing
about cognition itself; it decides which bus modules exist, which managed
workflows the supervisor may start, and which capabilities each module
receives. The pieces it assembles live in ``pm/`` (runtime mechanics) and in
the sibling ``workflows/`` packages (behavior).

Owned state, all local to ``build_app``:

- the ``MemoryStore`` (``ghost``) and its embedding service,
- the ``BusSystem`` and the ordered module list that subscribes to it,
- the ``ManagedRunSupervisor`` and its workflow specifications,
- the ``Steward`` gate and the consolidation owner for terminal runs.

Inputs: a persona seed or checkpoint, a runtime root, a cognition mode
(``real`` or ``dummy``), and the model configuration path. Output: one
``Application``; the caller owns execution, shutdown, and checkpoints.

Boundaries and side effects: real cognition loads the model configuration,
initialises embeddings, probes a configured Minecraft body, and records
lifecycle evidence. Dummy cognition builds fixed prototype modules and makes
no model call. Assembly order matters: modules are appended in the order the
bus should see them, and the overlay rebuild, run recovery, and parked-run
restoration happen only after every module exists.

Invariants:

- ``build_app`` raises on an unusable argument combination instead of
  substituting a quieter behavior.
- Every managed workflow name in the action catalogue comes from the
  supervisor, so configuration alone can add or remove steerable work.
- A module receives its collaborators before it subscribes to the bus.

Reading map: ``_managed_workflows`` (managed run specifications and body assignment),
``WorkflowCatalogue`` (the main-cognition action catalogue),
``_cognition_modules`` (the cognitive module set per cognition mode), then ``build_app``.
"""
from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable, Mapping
from datetime import datetime
from pathlib import Path
from threading import Event, Thread
from typing import TYPE_CHECKING, Any, NamedTuple, TypedDict

from pm import vclock
from pm.app.control import OperatorApplication
from pm.app.operator_config import default_config_path
from pm.bus.bus import BusSystem
from pm.bus.envelopes import Envelope, new_id
from pm.constants import Sampler
from pm.host.application import AdmittedCycle, Application, BusModule
from pm.llm.mcp_config import MinecraftConfig, ToolCallConfig
from pm.llm.workflow_sessions import WorkflowModels
from pm.memory.bash_view import MemoryBashTarget
from pm.memory.reconsolidation.coordination import ReconsolidationCoordinator
from pm.memory.store import MemoryStore
from pm.paths import REPO_ROOT
from pm.runs.supervisor import ManagedRunSupervisor
from pm.runs.workflow_module import PROJECT_ROOT, CognitiveWorkflow, WorkflowModule
from pm.runs.workflow_spec import WorkflowSpec
from workflows.cognitive_control.schemas import ControlConfig
from workflows.demo.host import (
    CheckSubprocess,
    DummyDialogue,
    DummyMainCogLoop,
    ScheduleSubprocesses,
    TaskTable,
    ToolPlusDialogue,
)
from workflows.dialogue_assistant.host import AssistantDialogue
from workflows.dialogue_story.host import StoryDialogue
from workflows.main_cognition.catalogue import WorkflowCatalogue
from workflows.main_cognition.host import InnerThoughtLoop, KnoxelPayload, MainCogLoop
from workflows.memory_consolidation.artifact_consolidation import Consolidator
from workflows.public_speech.user_input import UserInputProxy
from workflows.self_management.host import SelfManagement
from workflows.steward.gate import Steward
from workflows.steward.host import StewardModule

if TYPE_CHECKING:
    from pm.app.lifecycle_records import StartupEvidence
    from pm.introspection.capabilities import CapabilityOverlay
    from pm.llm.config import ModelConfig
    from pm.llm.stage_model import LazyStageModel
    from pm.memory.embeddings import EmbeddingService
    from workflows.cognitive_control.host import CognitiveControl
    from workflows.focus_management.host import FocusManagement
    from workflows.input_triage.host import InputTriage
    from workflows.interaction.host import Interaction
    from workflows.minecraft_body.mcp_client import MinecraftTransport
    from workflows.tool_call.catalogue import ToolCatalogue


BANNER = "DUMMY COGNITION \u2014 no LLM calls\n"


REAL_BANNER = "REAL COGNITION \u2014 model activates on first request\n"


DEFAULT_SEED = REPO_ROOT / "test_data" / "personas" / "spamuel" / "canon.yaml"


class CompanionApplication(OperatorApplication):
    """The assembled companion owns the supervisor used by task selection and dispatch."""

    supervisor: ManagedRunSupervisor
    memory_work: ReconsolidationCoordinator
    cognitive_control: CognitiveControl | None = None
    user_input: UserInputProxy

    main_cog: MainCogLoop | DummyMainCogLoop
    dialogue: StoryDialogue | DummyDialogue | None
    assistant: AssistantDialogue | None
    input_triage: InputTriage | None = None
    interaction: Interaction | None = None
    lifecycle_boot: StartupEvidence | None
    shutdown_triage_sources: frozenset[int] = frozenset()
    shutdown_main_cycle: AdmittedCycle | None = None
    shutdown_interaction_cycle: AdmittedCycle | None = None
    visual_worker: Thread | None = None
    visual_stop: Event

    def run(self) -> None:
        """One cancellable encoder per real ghost, independent of body leases."""
        if self.supervisor.ghost.embeddings is not None:
            self.visual_stop = Event()
            self.visual_worker = Thread(target=self.index_images, name="visual-memory")
            self.visual_worker.start()
        super().run()

    def index_images(self) -> None:
        """A missing vector delays search, never the publication of a camera reading."""
        ghost = self.supervisor.ghost
        try:
            service = ghost.embeddings
            if service is None:
                raise RuntimeError("Visual memory requires the ghost's encoder.")
            while not self.visual_stop.is_set():
                visual = ghost.embedding_index.visual
                if visual.available.wait(0.5):
                    asyncio.run(visual.encode_pending(service, self.visual_stop))
        except asyncio.CancelledError as error:
            if not self.visual_stop.is_set():
                self.on_error(error)
        except Exception as error:
            self.on_error(error)

    def resume_checkpoint_work(self) -> None:
        self.supervisor.resume_checkpoint_answers()

    def capture_shutdown_admissions(self) -> None:
        self.shutdown_main_cycle = self.main_cog.active_cycle
        if self.shutdown_main_cycle is not None:
            self.shutdown_triage_sources = frozenset(
                KnoxelPayload.model_validate(item.payload).knoxel_id
                for item in self.shutdown_main_cycle.envelopes if item.topic == "user.input"
            )
        if self.interaction is not None:
            self.shutdown_interaction_cycle = self.interaction.active_cycle
        self.memory_work.close_preparation()

    def shutdown_can_finish_cognition(self, pending_sources: set[int]) -> bool:
        with self.admission_lock:
            return self.main_cog.working and pending_sources.issubset(self.shutdown_triage_sources)

    def shutdown_batch(self, module: BusModule, batch: list[Envelope]) -> list[Envelope]:
        if module is self.input_triage and self.main_cog.working:
            return [item for item in batch if item.topic == "user.input"
                    and KnoxelPayload.model_validate(item.payload).knoxel_id in self.shutdown_triage_sources]
        if module is self.dialogue or module is self.assistant:
            requests: set[str] = set()
            if self.shutdown_main_cycle is not None:
                requests.update(self.shutdown_main_cycle.dispatch_ids)
            if self.shutdown_interaction_cycle is not None:
                requests.update(self.shutdown_interaction_cycle.dispatch_ids)
            return [item for item in batch if item.id in requests]
        if module is self.user_input:
            return [item for item in batch if item.topic == "dialogue.reply"]
        return []

    def background_work_idle(self) -> bool:
        return self.supervisor.idle()

    def active_worker_ids(self) -> list[str]:
        return self.supervisor.active_worker_ids()

    def cancel_workers(self) -> None:
        if self.visual_worker is not None:
            self.visual_stop.set()
        self.supervisor.stop()

    def finish_workers(self, *, graceful: bool) -> None:
        if self.visual_worker is not None:
            self.visual_stop.set()
        try:
            self.supervisor.shutdown(preserve_parked=graceful)
        finally:
            if self.visual_worker is not None:
                self.visual_worker.join()
        if graceful:
            for module in self.modules:
                if isinstance(module, WorkflowModule):
                    module.save_parked()

    def finish_shutdown_memory(self) -> None:
        from pm.app.lifecycle_records import record_shutdown

        if self.cognitive_control is not None:
            self.cognitive_control.finish_memory_work_on_shutdown()
        if self.lifecycle_boot is not None:
            assert self.ghost is not None
            record_shutdown(self.ghost, boot_id=self.lifecycle_boot["boot_id"])


def _managed_workflows(
    stage_model: LazyStageModel | None = None,
    embeddings: EmbeddingService | None = None,
    tool_call: ToolCallConfig | None = None,
    minecraft_endpoint: str | None = None,
    *,
    enable_minecraft: bool = True,
    shutdown: Event | None = None,
    minecraft_config: MinecraftConfig | None = None,
    memory_work: ReconsolidationCoordinator | None = None,
) -> dict[str, WorkflowSpec]:
    """Return the managed workflow specifications, keyed by workflow name.

    The mapping is keyed by the workflow name that the supervisor, the action
    catalogue, and the prompt descriptions all use; membership is dynamic, so
    it stays a real dict rather than a fixed record.

    ``tool_call`` and the private ``assistant`` workflow require at least one
    available general MCP server. Routing sees only the registered workflows.

    A body requires an explicit endpoint, a Minecraft configuration, or the
    named Minecraft suite. Keep that endpoint out of general tool sessions
    even when the caller disabled the body for this run.

    ``stage_model`` and ``embeddings`` are None in dummy cognition; the tool
    factories then report the missing model when a run actually needs one.
    """
    from workflows.memory_reconsolidation.host import ReconsolidationRuntimeOwner
    from workflows.minecraft_body.lease import body_key

    servers = tool_call.mcp_servers if tool_call is not None else ()
    named_bodies = [server for server in servers if server.name.casefold() == "minecraft"]
    endpoints: list[str] = []
    if minecraft_endpoint:
        endpoints.append(minecraft_endpoint)
    if minecraft_config is not None:
        endpoints.append(minecraft_config.mcp_url)
    endpoints.extend(server.url for server in named_bodies)
    body_keys = {body_key(endpoint) for endpoint in endpoints}
    if enable_minecraft and len(body_keys) > 1:
        raise ValueError("tool_call.minecraft and minecraft.mcp_url must name the same body.")

    memory_runtime = (ReconsolidationRuntimeOwner(memory_work, embeddings)
                      if memory_work is not None and embeddings is not None else None)

    base = PROJECT_ROOT / "workflows" / "local_task"
    optional: dict[str, WorkflowSpec] = {}
    general_servers = [server for server in servers if body_key(server.url) not in body_keys]
    if tool_call is not None and general_servers:
        from workflows.tool_call.host import WORKFLOW_NAME, build_workflow_spec
        available = tool_call.model_copy(update={"mcp_servers": general_servers})
        optional[WORKFLOW_NAME] = build_workflow_spec(available)
        optional["assistant"] = build_workflow_spec(available, private=True)
    result = {**optional,
        "local_task": WorkflowSpec(base / "local_task.workflow.md", namespace="local_task"),
        "local_task_question": WorkflowSpec(
            base / "local_task_question.workflow.md", namespace="local_task_question",
        ),
        "note_task": WorkflowSpec(
            PROJECT_ROOT / "workflows" / "note_task" / "note_task.workflow.md",
            namespace="note_task",
        ),
        # The character sorts through its memories ("sleeps on it"). The tool
        # runs pm.memory.reconsolidation on the live store; one run at a time.
        "memory_reconsolidation": WorkflowSpec(
            PROJECT_ROOT / "workflows" / "memory_reconsolidation" / "memory_reconsolidation.workflow.md",
            namespace="memory_reconsolidation",
            runtime_owner=memory_runtime,
            singleton=True,
        ),
    }
    if memory_runtime is None:
        result.pop("memory_reconsolidation")
    if not enable_minecraft or not endpoints:
        return result

    from dataclasses import replace

    from workflows.minecraft.host import (
        MinecraftContextOwner,
        ProjectMemoryOwner,
        build_minecraft_module_tools,
    )
    from workflows.minecraft_body.ownership import BodyOwnership

    body_runtime = build_minecraft_module_tools(stage_model, mcp_url=endpoints[0], configuration=minecraft_config)
    ownership = BodyOwnership(body_runtime.transport, shutdown)
    body_runtime = replace(body_runtime, ownership=ownership)
    body_suite = named_bodies[0] if named_bodies else next(
        (server for server in servers if body_key(server.url) in body_keys), None)
    if body_suite is not None:
        body_runtime.transport.headers = body_suite.resolved_headers()
    result["minecraft"] = WorkflowSpec(
        PROJECT_ROOT / "workflows" / "minecraft" / "minecraft.workflow.md",
        namespace="minecraft",
        direct_request="Carry out the accepted goal in Minecraft, including gathering, exploring, or building.",
        resumable=True,
        singleton=True, singleton_key="minecraft_body", routine_start=True,
        dispatch_context_owner=MinecraftContextOwner("minecraft"),
        runtime_owner=body_runtime, reservation=ownership,
    )
    result["minecraft_project"] = WorkflowSpec(
        PROJECT_ROOT / "workflows" / "minecraft_project" / "minecraft_project.workflow.md",
        namespace="minecraft_project",
        resumable=True,
        singleton=True, singleton_key="minecraft_body", routine_start=True,
        dispatch_context_owner=MinecraftContextOwner("minecraft_project"),
        runtime_owner=body_runtime, reservation=ownership,
        memory_config_owner=ProjectMemoryOwner(embeddings) if stage_model is not None else None,
    )
    return result




class DummyWorkflowPaths(TypedDict):
    """Keyword arguments that every dummy prototype module constructor shares.

    The prototype modules differ only in their loop details, so the assembly
    builds this one keyword set per workflow folder and unpacks it.
    """

    working_target: MemoryBashTarget
    workflow: Path
    tools_factory: None
    runtime_root: Path
    ghost: MemoryStore


class CognitionModules(NamedTuple):
    """The cognitive modules of one assembly, named by their role.

    Dummy cognition leaves the optional roles as None instead of substituting
    a stand-in module, so a caller that needs one fails visibly.
    """

    main_cog: CognitiveWorkflow
    dialogue: CognitiveWorkflow
    assistant: CognitiveWorkflow | None
    self_management: CognitiveWorkflow | None
    inner_thought: CognitiveWorkflow
    focus_management: FocusManagement | None


def _cognition_modules(
    cognition: str,
    *,
    ghost: MemoryStore,
    target: MemoryBashTarget,
    application: Application,
    consolidator: Consolidator,
    runtime_root: Path,
    workflow_paths: Callable[[str], DummyWorkflowPaths],
    stage_model: LazyStageModel | None,
    config_path: str,
    supervisor: ManagedRunSupervisor,
    codelet_definitions: str | None = None,
    thought_period: float = 30.0,
    embeddings: EmbeddingService | None = None,
    workflow_models: WorkflowModels | None = None,
    minecraft_transport: MinecraftTransport | None = None,
) -> CognitionModules:
    """Return the cognitive modules of one assembly, by role.

    The assistant reads its assigned body through the shared Minecraft transport.
    ``stage_model`` is None only in dummy cognition, which builds fixed
    prototype loops and no private thought planning.
    """
    if cognition == "real":
        from pm.llm.config import load_config
        from workflows.dialogue_assistant.host import AssistantMcpServices
        from workflows.inner_thought.host import PrivateThoughtLoop
        from workflows.main_cognition.host import MainCognitionOptions
        from workflows.self_management.host import build_self_management_tools

        if stage_model is None:
            from pm.llm.activation import ModelActivation
            from pm.llm.config import load_config, resolve_connection
            from pm.llm.stage_model import LazyStageModel

            config = load_config(config_path)
            stage_model = LazyStageModel(resolve_connection(config), ModelActivation(ghost.checkpoint), capture_options=config.renderer_capture)
        main_cog = MainCogLoop(
            "main_cog", application, None,
            working_target=target,
            workflow=PROJECT_ROOT / "workflows" / "main_cognition" / "main_cognition.workflow.md",
            runtime_root=runtime_root,
            stage_model=stage_model,
            ghost=ghost,
            consolidator=consolidator,
            options=MainCognitionOptions(
                workflow_catalogue=tuple(WorkflowCatalogue(supervisor, None).options()),
                embedding_config_path=config_path, ghost_backups=load_config(config_path).ghost_backups,
                codelet_definitions=codelet_definitions, workflow_models=workflow_models,
                codelet_embeddings=embeddings),
        )
        main_cog.embedding_service = embeddings
        story = StoryDialogue(
            "dialogue", application, None,
            working_target=target,
            workflow=PROJECT_ROOT / "workflows" / "dialogue_story" / "dialogue_story.workflow.md",
            tools_factory=None,
            runtime_root=runtime_root,
            stage_model=stage_model,
            ghost=ghost,
        )
        story.memory_work_reader = main_cog.memory_work_reader
        observer = None
        if minecraft_transport is not None:
            from workflows.minecraft_body.observation import MinecraftObservation
            observer = MinecraftObservation(minecraft_transport)
        assistant = AssistantDialogue(
            "speech_recovery", application, None,
            working_target=target,
            workflow=PROJECT_ROOT / "workflows" / "dialogue_assistant" / "dialogue_assistant.workflow.md",
            tools_factory=None,
            mcp_services=AssistantMcpServices(supervisor, observation=observer),
            runtime_root=runtime_root,
            stage_model=stage_model,
            ghost=ghost,
        )
        admission = getattr(stage_model, "admission", None)
        main_cog.inference_admission = admission
        story.inference_admission = admission
        assistant.inference_admission = admission
        self_management = SelfManagement(
            "self_management", application, None,
            working_target=target,
            workflow=PROJECT_ROOT / "workflows" / "self_management" / "self_management.workflow.md",
            tools_factory=build_self_management_tools(supervisor),
            runtime_root=runtime_root,
            stage_model=stage_model,
            ghost=ghost,
        )
        self_management.managed_workflows = frozenset(supervisor.workflows)
        # The private loop owns its timer in real mode. Its triggers decide
        # whether a tick produces a thought; an idle tick costs no model call.
        inner_thought = PrivateThoughtLoop(
            "inner_thought", application, thought_period,
            working_target=target,
            workflow=PROJECT_ROOT / "workflows" / "inner_thought" / "inner_thought.workflow.md",
            runtime_root=runtime_root,
            stage_model=stage_model,
            ghost=ghost,
            thought_delay=load_config(config_path).thought_delay,
        )
        inner_thought.inference_admission = admission
        # Deliberate mental work enters the private slot of the loop above.
        # This module admits the selected action and delivers its result; it
        # runs no model. Main appraisal still owns every accepted change.
        from workflows.focus_management.host import FocusManagement
        focus_management = FocusManagement("focus_management", application, 1.0, ghost=ghost)
        return CognitionModules(main_cog, story, assistant, self_management, inner_thought, focus_management)
    main_cog = DummyMainCogLoop(
        "main_cog", application, None,
        **workflow_paths("main_cognition"),
    )
    dialogue = DummyDialogue(
        "dialogue", application, None,
        **workflow_paths("dialogue"),
    )
    inner_thought = InnerThoughtLoop(
        "inner_thought", application, thought_period,
        **workflow_paths("inner_thought"),
    )
    return CognitionModules(main_cog, dialogue, None, None, inner_thought, None)


def build_app(
    seed_path: str | Path | None,
    runtime_root: str | Path,
    thought_period: float = 30.0,
    task_period: float = 0.1,
    clock: vclock.SystemClock | None = None,
    emit_reply: Callable[[str], None] = print,
    ghost: MemoryStore | None = None,
    checkpoint_path: str | Path | None = None,
    *,
    cognition: str = "dummy",
    stage_model: LazyStageModel | None = None,
    config_path: str | None = None,
    workflow_models: WorkflowModels | None = None,
    record_lifecycle: bool = True,
    world_poll_seconds: float | None = 120.0,
    world_quiet_seconds: float = 120.0,
    codelet_definitions: str | None = None,
    cognitive_control_config: ControlConfig | dict[str, Any] | None = None,
    tool_call: ToolCallConfig | None = None,
    enable_minecraft: bool = True,
    bus_observer: Callable[[Envelope, str], None] | None = None,
) -> CompanionApplication:
    """Construct an application without service activation.

    Real cognition shares its activation owner with lazy workflow classification.
    A custom stage model can supply ``workflow_models`` explicitly. The caller
    owns application execution, shutdown, and its separate checkpoint path.
    Real cognition samples body vitals during conversation as well as silence.
    Ordinary world changes use the separate poll and silence intervals.
    ``world_poll_seconds=None`` disables that source. Polling never chooses work.
    ``codelet_definitions`` names a codelet definitions file for real
    cognition; ``None`` uses ``workflows/main_cognition/codelets_literal.yaml``.
    ``cognitive_control_config`` supplies wait, focus, mental-session, and
    private-episode limits. A one-second scheduler checks waits without inference.
    ``None`` reads the ``cognitive_control`` section of the model configuration,
    and an empty section uses the operator defaults.
    ``tool_call`` gives the companion MCP tools. ``None`` reads the
    ``tool_call`` section of the model configuration in real cognition;
    dummy cognition has no tools.
    ``ghost``, ``checkpoint_path``, and ``seed_path`` select where the memory
    store comes from: an existing store, a checkpoint to load, or the persona
    seed. Supplying both a store and a checkpoint path raises ValueError.
    """
    if cognition not in {"real", "dummy"}:
        raise ValueError("cognition must be 'real' or 'dummy'.")
    if world_poll_seconds is not None and world_poll_seconds <= 0:
        raise ValueError("world_poll_seconds must be positive or None.")
    if world_quiet_seconds < 0:
        raise ValueError("world_quiet_seconds must not be negative.")
    if ghost is not None and checkpoint_path is not None:
        raise ValueError("Supply a Ghost or a checkpoint path, not both.")
    resolved_config = config_path or default_config_path()
    if cognition == "real" and stage_model is None:
        from pm.llm.activation import ModelActivation
        from pm.llm.config import load_config, resolve_connection
        from pm.llm.stage_model import LazyStageModel

        model_config = load_config(resolved_config)
        model_owner = ModelActivation(ghost.checkpoint if ghost is not None else checkpoint_path)
        stage_model = LazyStageModel(resolve_connection(model_config), model_owner, capture_options=model_config.renderer_capture)
        if workflow_models is None:
            workflow_models = WorkflowModels(model_config, model_owner)
        logging.getLogger(__name__).info("Chat admission config=%s endpoint=%s max_concurrent_requests=%d",
                                         Path(resolved_config).resolve(), stage_model.connection.base_url,
                                         stage_model.admission.max_concurrent_requests)

    if ghost is None:
        checkpoint = Path(checkpoint_path) if checkpoint_path is not None else None
        if checkpoint is not None:
            from pm.memory.checkpoint import check_legacy_character
            check_legacy_character(checkpoint)
        if checkpoint is not None and checkpoint.exists():
            ghost = MemoryStore.from_checkpoint(checkpoint)
        else:
            ghost = MemoryStore.load(Path(seed_path), checkpoint=checkpoint)
            if checkpoint is not None:
                ghost.save()
    # Image tags in prompts and embeddings resolve through this store. Alt
    # text comes from the same stage model as cognition. Without a model
    # (dummy cognition), no lookup is installed and tags stay unresolved.
    from pm.memory.media_alt import MediaLibrary
    from pm.records.media import install_media_lookup
    install_media_lookup(MediaLibrary(ghost, stage_model) if stage_model is not None else None)
    target = MemoryBashTarget(ghost, mode="read")
    bus = BusSystem()
    bus.observer = bus_observer
    app = CompanionApplication(bus, [], clock=clock)
    app.memory_work = ReconsolidationCoordinator(ghost, app.clock)
    tasks = TaskTable(app.clock.monotonic)

    on_error = app.on_error
    runtime_root = Path(runtime_root).resolve()
    user_input = UserInputProxy("user_input", app, ghost, emit_reply)
    app.bind_operator(ghost, user_input, runtime_root)

    consolidator = Consolidator(ghost, clock=app.clock)
    context_embeddings = None
    minecraft_config: MinecraftConfig | None = None
    probe_timeout_seconds: float | None = None
    if cognition == "real":
        from pm.llm.config import load_config
        from pm.memory.embeddings import EmbeddingService
        loaded = load_config(resolved_config)
        if loaded.profile_cognition:
            from pm.host.cognition_profiler import CognitionProfiler
            app.profiler = CognitionProfiler(runtime_root, ghost.checkpoint)
        context_embeddings = EmbeddingService(loaded.embedding)
        ghost.initialize_embeddings(context_embeddings, defer_images=True)
        if tool_call is None:
            tool_call = loaded.tool_call
        if cognitive_control_config is None:
            cognitive_control_config = loaded.cognitive_control
        probe_timeout_seconds = loaded.minecraft.probe_timeout_seconds if loaded.minecraft is not None else None
        minecraft_config = loaded.minecraft
    specs = _managed_workflows(stage_model, context_embeddings, tool_call,
                               enable_minecraft=enable_minecraft, shutdown=app.worker_stop, minecraft_config=minecraft_config,
                               memory_work=app.memory_work)
    body_transport = None
    if "minecraft" in specs:
        from workflows.minecraft.host import MinecraftRuntimeOwner
        body_runtime = specs["minecraft"].runtime_owner
        if not isinstance(body_runtime, MinecraftRuntimeOwner):
            raise TypeError("The Minecraft workflow requires a configured body owner.")
        body_transport = body_runtime.transport
    else:
        body_runtime = None
    minecraft_endpoint = body_transport.settings.endpoint if body_transport is not None and cognition == "real" else None
    if minecraft_endpoint and body_transport is not None:
        body_transport.probe(probe_timeout_seconds or body_transport.settings.request_timeout_seconds)
        body_transport.call("minecraft_observe", {"include_image": False})
    supervisor = ManagedRunSupervisor(
        ghost,
        profiler=app.profiler,
        admission_closed=app.draining,
        checkpoint=app.frozen,
        worker_stop=app.worker_stop,
        runtime_root=runtime_root,
        workflows=specs,
        clock=app.clock.monotonic,
        task_root=runtime_root / "managed_tasks",
        on_error=on_error,
        workflow_models=workflow_models,
        stage_model=stage_model,
    )

    def _on_terminal(receipt: dict[str, Any]) -> None:
        """Consolidate the artifacts of a run whose receipt reached a terminal state."""
        consolidator.consolidate(receipt["run_id"], receipt["artifact_path"])

    def _event_sink(event: dict[str, Any]) -> None:
        """Enrich one supervisor event and put it on the bus as telemetry.

        The supervisor owns the durable event record; this sink only adds the
        artifact path and the wall-clock time, then forwards a copy. A run
        without a readable receipt still emits its event, because losing
        telemetry must not change how the run finished.
        """
        if event.get("event") == "gameplay_progress":
            run = supervisor.status(event["run_id"])
            if run["workflow_name"] != "minecraft":
                consolidator.consolidate(event["run_id"], run["artifact_path"])
        try:
            run = supervisor.status(event["run_id"])
            parent = run.get("parent_correlation", "")
            event = {**event, "artifact_path": run.get("artifact_path", ""),
                     "workflow_name": run["workflow_name"],
                     "executed_at": vclock.utcnow().isoformat()}
        except Exception:
            parent = ""
        topic = "workflow.question" if event.get("event") == "waiting_for_input" else "workflow.event"
        bus.put(Envelope(
            id=new_id(), source="managed_run", kind="telemetry", topic=topic,
            correlation_id=parent, payload=dict(event),
        ))

    supervisor.on_terminal = _on_terminal
    supervisor.event_sink = _event_sink
    steward = Steward(supervisor, clock=app.clock.monotonic, body=body_runtime.ownership if body_runtime else None)

    def workflow_paths(name: str) -> DummyWorkflowPaths:
        """Return the constructor keywords of the dummy prototype workflow ``name``."""
        return {
            "working_target": target,
            "workflow": PROJECT_ROOT / "workflows" / "demo" / f"{name}.workflow.md",
            "tools_factory": None,
            "runtime_root": runtime_root,
            "ghost": ghost,
        }

    main_cog, dialogue, assistant, self_management, inner_thought, focus_management = _cognition_modules(
        cognition, ghost=ghost, target=target, application=app, consolidator=consolidator,
        runtime_root=runtime_root, workflow_paths=workflow_paths,
        stage_model=stage_model, config_path=resolved_config, supervisor=supervisor,
        codelet_definitions=codelet_definitions, thought_period=thought_period,
        embeddings=context_embeddings, workflow_models=workflow_models,
        minecraft_transport=body_transport if minecraft_endpoint else None,
    )
    if isinstance(self_management, SelfManagement):
        self_management.steward = steward
    scheduler = ScheduleSubprocesses(
        "scheduler", app, task_period,
        **workflow_paths("schedule"), tasks=tasks,
    )
    status = CheckSubprocess(
        "status", app, None,
        **workflow_paths("status"), tasks=tasks,
    )
    tool_dialogue = ToolPlusDialogue(
        "tool_dialogue", app, None,
        **workflow_paths("tool_dialogue"),
    )
    steward_module = None
    if cognition == "real":
        from workflows.steward.host import build_steward_module_tools

        steward_module = StewardModule(
            "steward", app, None,
            working_target=target,
            workflow=PROJECT_ROOT / "workflows" / "steward" / "steward.workflow.md",
            tools_factory=build_steward_module_tools(steward),
            runtime_root=runtime_root, ghost=ghost, stage_model=stage_model,
        )

    modules = [
        user_input, main_cog, dialogue, inner_thought,
        scheduler, status, tool_dialogue,
    ]
    control: CognitiveControl | None = None
    if cognition == "real":
        from workflows.cognitive_control.host import CognitiveControl

        assert isinstance(main_cog, MainCogLoop)
        control = CognitiveControl(
            "cognitive_control", app, 1.0, ghost=ghost,
            config=ControlConfig.model_validate(cognitive_control_config or {}),
            reconsolidation=app.memory_work,
        )
        control.workflow_catalogue = WorkflowCatalogue(supervisor, None)
        from workflows.entity_context.owner import EntityContextOwner

        entity_context_owner = EntityContextOwner(ghost)
        control.entity_context_owner = entity_context_owner
        control.inference_admission = main_cog.inference_admission
        control.cancel_private = inner_thought.yield_run
        def cancel_critical_private() -> None:
            """Prioritize reconsideration over private work that is calculating now.

            Deliberate mental work runs in the same private loop. Its episode
            is closed as displaced at the next private opportunity.
            """
            inner_thought.cancel_run()
        control.cancel_critical_private = cancel_critical_private
        control.enable_input_triage()
        user_input.cognitive_control = control
        dialogue.cognitive_control = control.publication_control()
        if assistant is not None:
            assistant.cognitive_control = control.publication_control()
        def cancel_public_drafts(epoch: int) -> None:
            """Cancel obsolete speech calculation without retracting accepted speech."""
            dialogue.defer_for_critical(epoch)
            if assistant is not None:
                assistant.defer_for_critical(epoch)
        control.cancel_public_drafts = cancel_public_drafts
        from workflows.input_triage.host import InputTriage
        from workflows.main_cognition.host import MainCognitionOptions

        if stage_model is None:
            raise RuntimeError("Early input triage requires the real configured stage model.")
        triage_model = stage_model
        if workflow_models is not None:
            triage_model = workflow_models.compiler_model("input_triage", ghost.ghost_config.companion_name, stage_model)
        input_triage = InputTriage(
            "input_triage", app, None,
            working_target=MemoryBashTarget(ghost, mode="read", recovery_only=True),
            workflow=PROJECT_ROOT / "workflows" / "input_triage" / "input_triage.workflow.md",
            tools_factory=None,
            runtime_root=runtime_root, ghost=ghost, stage_model=triage_model,
        )
        input_triage.cognitive_control = control
        input_triage.embedding_service = context_embeddings
        input_triage.workflow_catalogue = control.workflow_catalogue
        input_triage.entity_context_owner = entity_context_owner
        modules.insert(1, input_triage)
        app.input_triage = input_triage
        from workflows.interaction.host import Interaction
        from workflows.interaction.records import interaction_receipts

        interaction = Interaction(
            "interaction", app, None,
            working_target=MemoryBashTarget(ghost, mode="read", recovery_only=True),
            workflow=PROJECT_ROOT / "workflows" / "interaction" / "interaction.workflow.md",
            tools_factory=None,
            runtime_root=runtime_root, ghost=ghost, stage_model=stage_model,
        )
        interaction.embedding_service = context_embeddings
        interaction.cognitive_control = control
        control.interaction = interaction
        app.interaction = interaction
        control.main_cognition = main_cog
        interaction.main_cognition = main_cog
        main_cog.interaction_enabled = True
        modules.insert(2, interaction)
        main_cog.cognitive_control = control
        main_cog.entity_context_owner = entity_context_owner
        control.prioritize_critical = main_cog.prioritize_critical
        inner_thought.cognitive_control = control
        def release_private_results(envelopes: list[Envelope]) -> None:
            """Release unpublished private results after a discarded main cycle."""
            inner_thought.release_results(envelopes)
            if focus_management is not None:
                focus_management.release_results(envelopes)
        main_cog.release_private_results = release_private_results
        if focus_management is not None:
            focus_management.cognitive_control = control
            modules.append(focus_management)
            app.focus_management = focus_management
        modules.append(control)
        app.cognitive_control = control
        if world_poll_seconds is not None and minecraft_endpoint is not None:
            from workflows.minecraft_body.world_events import WorldEvents
            assert body_transport is not None
            world_events = WorldEvents(
                "world_events", app, world_poll_seconds,
                ghost=ghost, transport=body_transport,
                journal=runtime_root / "world-events.jsonl", quiet_seconds=world_quiet_seconds,
            )
            modules.append(world_events)
            app.world_events = world_events
        from workflows.minecraft_body.capabilities import CapabilitySnapshotOwner
        from workflows.public_speech.reply_recovery import (
            ReplyRecovery,
            ReplyRecoverySelection,
        )
        general_tools = supervisor.workflows["tool_call"].tool_call_config if "tool_call" in supervisor.workflows else None
        suites = tuple(server.name for server in general_tools.mcp_servers) if general_tools is not None else ()
        capability_owner = CapabilitySnapshotOwner(ghost, supervisor, app, minecraft_endpoint, suites, body_transport)
        input_triage.capability_owner = capability_owner
        inner_thought.capability_owner = capability_owner
        main_cog.capability_owner = capability_owner
        if general_tools is not None:
            # The tool list is discovered at route time and cached, so a
            # server that starts later becomes visible without a restart.
            from workflows.tool_call.catalogue import ToolCatalogue
            catalogue = ToolCatalogue(general_tools)
            main_cog.workflow_catalogue_owner = WorkflowCatalogue(supervisor, catalogue)
        else:
            main_cog.workflow_catalogue_owner = control.workflow_catalogue
        from workflows.main_cognition.retrieval_query import QueryRewriter
        main_cog.retrieval_query_provider = QueryRewriter(stage_model)
        dialogue.capability_owner = capability_owner
        assistant.capability_owner = capability_owner
        # Context planning for public replies shares one embedding service and
        # its disk cache. Construction makes no network request.
        dialogue.context_embeddings = context_embeddings
        assistant.context_embeddings = context_embeddings
        # Compute the input token budget from the model's serving context.
        if stage_model is not None:
            import asyncio as _aio
            from threading import Event as _Evt

            from pm.llm.workflow_sessions import serving_context as _serving
            _ctx, _ = _aio.run(_serving(stage_model.connection, app.shutdown_event))
            _budget = min(int(_ctx * stage_model.connection.context_input_fraction),
                          _ctx - (stage_model.connection.completion_token_limit or 0))
            dialogue.context_budget = _budget
            assistant.context_budget = _budget
        recovery = ReplyRecovery("reply_recovery", app, None, ghost=ghost, supervisor=supervisor)
        recovery.selection = ReplyRecoverySelection(ghost, control, main_cog)
        modules.append(recovery)
        app.reply_recovery = recovery
    if assistant is not None:
        modules.append(assistant)
    if self_management is not None:
        modules.append(self_management)
    if steward_module is not None:
        modules.append(steward_module)
    for module in modules:
        if isinstance(module, WorkflowModule):
            module.workflow_models = workflow_models
        bus.subscribe(module.module_id, module.accepts, module.deliver)
    app.modules = modules
    if app.profiler is not None:
        app.profiler.record_agents([module.module_id for module in modules], sorted(supervisor.workflows) if supervisor else [])

    app.user_input = user_input
    app.main_cog = main_cog
    app.dialogue = dialogue
    app.assistant = assistant
    app.self_management = self_management
    app.inner_thought = inner_thought
    app.scheduler = scheduler
    app.status = status
    app.tool_dialogue = tool_dialogue
    app.steward_module = steward_module
    app.bus = bus
    app.tasks = tasks
    app.supervisor = supervisor
    app.consolidator = consolidator
    app.steward = steward
    app.workflow_models = workflow_models

    # A18: give the private loop a source grant and a fresh capability overlay.
    # The dialogue modules read the cached public projection; the loop rebuilds
    # it each cycle, so a source or configuration change becomes visible.
    if cognition == "real":
        from workflows.introspection.inspection_owner import CapabilityInspectionOwner
        inspection_owner = CapabilityInspectionOwner(ghost,
            frozenset(module.module_id for module in modules), Path(resolved_config), app)
        inspection_owner.refresh()
        if inner_thought is not None:
            inner_thought.inspection_owner = inspection_owner

    # Durable lifecycle evidence. The boot event feeds the first main cycle so
    # the companion can appraise a real offline gap. Only real cognition runs
    # that cycle, so the dummy fixture records the event without a stimulus.
    from pm.app.lifecycle_records import record_startup
    boot = record_startup(ghost) if record_lifecycle else None
    app.lifecycle_boot = boot
    # Startup opens accepted memory. Executable inboxes, parked workers, and
    # undelivered replies from a previous process are deliberately not replayed.
    if cognition == "real" and boot is not None:
        bus.put(Envelope(
            id=new_id(), source="system", kind="data", topic="system.lifecycle",
            correlation_id="", payload={"knoxel_id": boot["knoxel_id"]},
        ))
    return app

