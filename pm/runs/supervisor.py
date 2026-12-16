"""One durable managed-run table and its start/status/update/terminate domain.

The table is stored in MemoryStore's ``managed_runs`` mapping so it survives
checkpoints and an interrupted process. The same domain functions serve the
SelfManagement Python steps, the Assistant MCP tools, and the steward. No
module owns a second copy.

A run receives an accepted receipt before its worker starts. A repeated start
with the same action ID returns the original receipt instead of launching a
second worker. Unavailable workflows produce an explicit failed receipt.
Termination sets a code-owned cancellation signal; it never edits files.
Artifacts are written to a real task folder and preserved after cancellation.

Each worker runs one real kernel invocation in its own thread and records only
observed outcomes: a completed run is reported when the kernel returned a
successful terminal report, and a lost service ends that one run. Rows are
read tolerantly through the mapping form of
:class:`~pm.runs.run_receipt.ManagedRunReceipt`, because a control file may
have been written by another process or an older build.
"""
from __future__ import annotations

from pm.llm.stage_model import LazyStageModel
from pm.llm.session import ModelSession
from pm.runs.role_runtime import PMWorkflowRuntime
from pm.runs.managed_boundary import ManagedRunBoundary
from pm.runs.visual_observation import VisualObservation
from contextlib import contextmanager, nullcontext
from pm.host.cognition_profiler import CognitionProfiler, SpanEvidence
from typing import Generator

from copy import deepcopy

import threading
from dataclasses import dataclass
import asyncio
from concurrent.futures import CancelledError as FutureCancelledError
from datetime import datetime, timezone
import uuid
from pathlib import Path
from typing import Any, Callable, Mapping, TypedDict

from pydantic import JsonValue, BaseModel, ConfigDict, TypeAdapter

from pm_workflows.runtime import WorkflowRuntime
from pm_workflows.working_target import WorkingEnvironment

from pm.runs.workflow_runner import PROJECT_ROOT, WorkflowRequest, WorkflowResult, WorkflowRunner, WorkflowStatus
from pm.host.folder_target import FolderEnvironment
from pm.llm.workflow_sessions import WorkflowModels
from pm.host.durable_files import ProcessLock, BodyBusy, atomic_json, read_json
from pm.runs.run_receipt import ACTIVE_STATES, ManagedRunError, ManagedRunReceipt, ManagedRunData
from pm.runs.workflow_spec import WorkflowSpec, scoped_children
from pm.runs.memory_context import ManagedMemoryContext
from pm.memory.agent_tools import MemoryToolConfig, guard_revisions
from pm.memory.read_scope import ReadScope, current as current_reads
from pm.memory.snapshot import GhostConflict
from pm.memory.store import MemoryStore


@dataclass(frozen=True, slots=True)
class RunTransitionChanges:
    question_id: str | None = None
    resume_phase: str | None = None
    parked_state: dict[str, JsonValue] | None = None
    evidence: list[str] | None = None
    request_ids: list[str] | None = None


class RunEventFields(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    reason: str | None = None
    detail: str | None = None
    singleton_key: str | None = None
    blocked_by_run_id: str | None = None
    owner_workflow: str | None = None
    owner_state: str | None = None
    receipt: ManagedRunData | None = None
    error: str | None = None
    question_id: str | None = None
    question: str | None = None
    summary: dict[str, JsonValue] | None = None
    revision: int | None = None


class ParkedRunPointer(TypedDict):
    """What a waiting run needs to resume in this process.

    The question identity comes from the kernel. The environment is the live
    working target of the suspended invocation, which Python role calls reuse
    after an answer arrives.
    """

    question_id: str | None
    resume_phase: str | None
    environment: WorkingEnvironment


class BoundaryInstructions(TypedDict):
    """The instruction revision that a running role holds at a safe boundary."""

    instruction: str
    revision: int


class ManagedRunSupervisor:
    """Own the managed-run table, workers, and code-owned cancellation."""

    def __init__(
        self,
        ghost: MemoryStore,
        *,
        runtime_root: Path,
        workflows: Mapping[str, WorkflowSpec],
        clock: Callable[[], float],
        environment_factory: Callable[[str], Any] | None = None,
        task_root: Path | None = None,
        base_dir: Path = PROJECT_ROOT,
        event_sink: Callable[[dict], None] | None = None,
        on_error: Callable[[BaseException], None] | None = None,
        on_terminal: Callable[[dict], None] | None = None,
        worker_tools: Callable[[str], Mapping[str, Callable]] | None = None,
        workflow_models: WorkflowModels | None = None,
        stage_model: LazyStageModel | None = None,
        profiler: CognitionProfiler | None = None,
        admission_closed: threading.Event | None = None,
        checkpoint: threading.Event | None = None,
        worker_stop: threading.Event | None = None,
    ) -> None:
        self.ghost = ghost
        self.runtime_root = Path(runtime_root)
        self.workflows = dict(workflows)
        self.clock = clock
        self.environment_factory = environment_factory
        self.task_root = Path(task_root) if task_root is not None else self.runtime_root / "managed"
        self.base_dir = Path(base_dir)
        self.event_sink = event_sink
        self.on_error = on_error
        self.on_terminal = on_terminal
        self.worker_tools = worker_tools
        self.workflow_models = workflow_models
        self.stage_model = stage_model
        self.profiler: CognitionProfiler | None = profiler
        self._lock = threading.RLock()
        self._stopping = worker_stop if worker_stop is not None else threading.Event()
        self._admission_closed = admission_closed if admission_closed is not None else threading.Event()
        self._checkpoint = checkpoint if checkpoint is not None else threading.Event()
        self._updates = threading.Condition(self._lock)
        self._cancels: dict[str, threading.Event] = {}
        self._threads: dict[str, threading.Thread] = {}
        self._retiring_threads: dict[threading.Thread, str] = {}
        self._pending: dict[str, ParkedRunPointer] = {}
        self._answers_on_thaw: set[str] = set()
        self._worker_locks: dict[str, ProcessLock] = {}
        for run_id, row in ghost.managed_runs.items():
            if row["state"] == "waiting_for_input" and row.get("resume_phase") and row["workflow_name"] in self.workflows:
                receipt = ManagedRunReceipt.from_dict(row)
                if receipt.parked_state:
                    from pm.runs.parked_state import restore_kernel, restore_tree
                    saved = receipt.parked_state
                    if saved["runtime_root"] != str(self.runtime_root.resolve()):
                        receipt.artifact_path = str((self.task_root / run_id).resolve())
                    restore_kernel(self._run_root(receipt), self.workflows[receipt.workflow_name].namespace or receipt.workflow_name,
                                   run_id, saved["kernel_state"])
                    artifact = Path(receipt.artifact_path)
                    restore_tree(artifact, saved["environment"], owner=artifact.parent)
                    if receipt.artifact_path != row["artifact_path"]:
                        receipt.parked_state = {**saved, "runtime_root": str(self.runtime_root.resolve())}
                        self._persist(receipt)
                reservation = self.workflows[receipt.workflow_name].reservation
                if reservation is not None:
                    reservation.reserve(run_id)
                    reservation.activate(run_id)
                self._pending[run_id] = {"question_id": receipt.question_id, "resume_phase": receipt.resume_phase,
                                         "environment": self._environment(receipt)}

    # ------------------------------------------------------------- table

    def receipts(self) -> dict[str, ManagedRunData]:  # pm-lint: allow PM004 -- receipts keyed by run ID
        """Return every stored row, read under the store lock one run at a time."""
        with self.ghost.lock:
            ids = list(self.ghost.managed_runs)
        return {run_id: self.status(run_id) for run_id in ids}  # pm-lint: allow PM005 -- run ID to typed receipt

    def idle(self) -> bool:
        """Return True when no managed worker can currently make progress."""
        # A parked kernel releases its thread. A resumed worker and a
        # retiring worker can briefly share an ID and both must drain.
        return not self.active_worker_ids()

    def admission_closed(self) -> bool:
        """A reversible checkpoint and a permanent shutdown both fence new work.

        Keep this read lock-free. Catalogue reads also occur under the store
        lock, which must never wait for the supervisor lock.
        """
        return self._checkpoint.is_set() or self._admission_closed.is_set()

    def wait_for_stop(self, cancel: threading.Event) -> None:
        """Release a worker that explicitly waits at a stop boundary."""
        while not cancel.wait(.1):
            if self.admission_closed():
                cancel.set()
                return

    def active_worker_ids(self) -> list[str]:
        """Include workers still releasing resources after a terminal receipt."""
        with self._lock:
            self._retiring_threads = {thread: run_id for thread, run_id in self._retiring_threads.items()
                                      if thread.is_alive()}
            running = {run_id for run_id, thread in self._threads.items() if thread.is_alive()}
            running.update(self._retiring_threads.values())
            return sorted(running)

    def get(self, run_id: str) -> dict:
        """Return one row, preferring a newer accepted receipt from another process."""
        with self._lock:
            return self._read_control(run_id)

    def _read_control(self, run_id: str) -> dict:
        """Read the newer accepted receipt under the supervisor mutex."""
        with self.ghost.lock:
            receipt = self.ghost.managed_runs.get(run_id)
            if receipt is None:
                raise ManagedRunError(f"No managed run {run_id!r}.")
            # Control edits must enter a Ghost batch. Nested event acknowledgments
            # and request IDs cannot mutate the accepted in-memory row first.
            receipt = deepcopy(receipt)
        parked = receipt.get("parked_state") or {}
        foreign_home = parked.get("runtime_root") and parked["runtime_root"] != str(self.runtime_root.resolve())
        # A fork must not read later controls from the source persona's files.
        if receipt.get("artifact_path") and not foreign_home:
            path = Path(receipt["artifact_path"]) / "control.json"
            if path.is_file():
                durable = read_json(path)
                if self._control_visible(durable) and durable.get("control_version", 0) > receipt.get("control_version", 0):
                    receipt = durable
        # The central store owns accepted run state. External controls use the
        # small control file. Reading a run never reloads the whole checkpoint.
        return receipt

    def _control_visible(self, receipt: Mapping[str, JsonValue]) -> bool:  # pm-lint: allow PM004 -- current and legacy control file fields
        """Reject control files from a causally excluded recorded branch.

        Legacy controls without a transaction ID keep their protocol. A
        transaction absent from this ghost can belong to a later disk branch.
        """
        commit_id = receipt.get("causal_commit_id")
        history = self.ghost.causal_history
        return not commit_id or history is None or commit_id in self.ghost._live_transactions

    def _find_by_action(self, action_id: str) -> dict | None:
        """Return the row of an accepted action identity, so a repeat starts nothing."""
        if not action_id:
            return None
        with self.ghost.lock:
            for receipt in self.ghost.managed_runs.values():
                if receipt.get("action_id") == action_id:
                    return self.get(receipt["run_id"])
        return None

    def _persist(self, receipt: ManagedRunReceipt) -> ManagedRunData:
        """Commit MemoryStore, then mirror control for other processes.

        The file mutex rejects a stale control write. A crash between commits
        leaves the accepted MemoryStore receipt as the restart source.
        """
        with self._lock:
            if receipt.artifact_path:
                path = Path(receipt.artifact_path) / "control.json"
                lock = ProcessLock(path.with_suffix(".lock")).acquire(wait=True)
            else:
                path, lock = None, None
            try:
                with self.ghost.lock:
                    previous = self.ghost.managed_runs.get(receipt.run_id)
                    known = previous is not None
                    # Keep the original action as causal authority. A new epoch
                    # or instruction can act again on a world that has moved on.
                    if (receipt.singleton_key and receipt.state in ACTIVE_STATES
                            and (previous is None or receipt.execution_epoch > previous["execution_epoch"]
                                 or receipt.revision > previous["revision"])):
                        receipt.admitted_through_id = max(self.ghost.all_knoxels, default=0)
                if known and self._read_control(receipt.run_id).get("control_version", 0) > receipt.control_version:
                    raise ManagedRunError("The accepted Ghost control receipt changed. Read it again before writing.")
                if path is not None and path.exists():
                    durable = read_json(path)
                    if self._control_visible(durable) and durable.get("control_version", 0) > receipt.control_version:
                        raise ManagedRunError("The managed control receipt changed. Read it again before writing.")
                receipt.control_version += 1
                result = self._commit_receipt(receipt)
                if path is not None:
                    atomic_json(path, result)
                return result
            finally:
                if lock is not None:
                    lock.close()

    def _commit_receipt(self, receipt: ManagedRunReceipt) -> ManagedRunData:
        """Persist each control revision and mark the action once per terminal outcome.

        Publishing and acknowledging the same outcome retain the preceding receipt
        as a causal input. They leave the action revision stable for concurrent
        readers. A resumed epoch can reach the same outcome again. Retry a memory
        conflict once without repeating external work or replacing a newer control.
        """
        with self._lock:
            if receipt.authority_record_id is None and receipt.action_id:
                from pm.records.memory_records import ActionSchemaRecord
                action = next((item for item in self.ghost.all_knoxels.values()
                               if isinstance(item, ActionSchemaRecord)
                               and item.metadata.get("action_id") == receipt.action_id), None)
                if action is not None:
                    receipt.authority_record_id = action.id
                    view = self.ghost.snapshot()
                    receipt.input_record_ids = list(view.revisions)
                    receipt.input_commit_ids = sorted(view.commit_ids)
            for _attempt in range(2):
                write_outcome = receipt.authority_record_id is not None and receipt.state in {"completed", "failed", "cancelled"}
                with self.ghost.lock:
                    previous = self.ghost.managed_runs.get(receipt.run_id)
                    if previous is not None and previous.get("control_version", 0) >= receipt.control_version:
                        raise ManagedRunError("The accepted Ghost control receipt changed. Read it again before writing.")
                    batch = self.ghost.begin_batch(f"managed-run:{receipt.run_id}:{uuid.uuid4().hex}")
                    if (write_outcome and previous is not None and previous["state"] == receipt.state
                            and previous.get("authority_record_id") == receipt.authority_record_id
                            and previous.get("execution_epoch", 1) == receipt.execution_epoch):
                        write_outcome = False
                        previous_commit = previous.get("causal_commit_id")
                        if previous_commit and self.ghost.causal_history is not None and self._control_visible(previous):
                            batch.depend_on_commits([previous_commit])
                receipt.causal_commit_id = batch.commit_id
                accepted = receipt.to_dict()
                batch.set_run_receipt(receipt.run_id, dict(accepted))  # pm-lint: allow PM005 -- serialize ManagedRunData into the memory journal
                if receipt.authority_record_id is not None:
                    batch.depend_on(receipt.input_record_ids, authority=receipt.authority_record_id,
                                    manifest={"kind": "managed_run", "run_id": receipt.run_id,  # pm-lint: allow PM005 -- causal journal manifest
                                              "artifact_path": receipt.artifact_path})
                    batch.depend_on_commits(receipt.input_commit_ids)
                    if write_outcome:
                        batch.set_lifecycle(receipt.authority_record_id, dispatch_status="admitted",
                                            execution_status=receipt.state, run_id=receipt.run_id)
                try:
                    self.ghost.commit(batch)
                    return accepted
                except GhostConflict:
                    if _attempt == 1:
                        raise
            raise ManagedRunError("The managed-run table did not accept the receipt.")

    def _transition(
        self,
        run_id: str,
        *,
        state: str,
        latest_event: str,
        changes: RunTransitionChanges = RunTransitionChanges(),
    ) -> ManagedRunData:
        """Move an active run to one state and persist the row before returning.

        A terminal row cannot be moved again, so a late worker update cannot
        rewrite an accepted outcome.
        """
        with self._lock:
            current = ManagedRunReceipt.from_dict(self.get(run_id))
            if current.state not in ACTIVE_STATES and state != current.state:
                return current.to_dict()
            current.state = state
            current.latest_event = latest_event
            current.updated_at = self.clock()
            if changes.question_id is not None:
                current.question_id = changes.question_id
            if changes.resume_phase is not None:
                current.resume_phase = changes.resume_phase
            if changes.parked_state is not None:
                current.parked_state = changes.parked_state
            if changes.evidence is not None:
                current.evidence = changes.evidence
            if changes.request_ids is not None:
                current.request_ids = changes.request_ids
            result = self._persist(current)
            import logging
            logging.getLogger(__name__).info("Managed run transition run=%s state=%s event=%s", run_id, state, latest_event)
            return result

    # ------------------------------------------------------------ start

    def _singleton_key(self, workflow_name: str) -> str:
        """Return the configured admission key, or an empty key for parallel work."""
        spec = self.workflows.get(workflow_name)
        return (spec.singleton_key or workflow_name) if spec is not None and spec.singleton else ""

    def _singleton_owner(self, workflow_name: str, *, exclude: str = "") -> dict | None:
        """Read the owner under the supervisor mutex, including worker cleanup.

        The accepted receipt reserves the slot before thread launch. Cancellation
        changes the receipt before cleanup ends, so the worker lock also counts.
        This admission policy belongs to one supervisor. External body leases
        retain their independent operating-system fence across processes.
        """
        key = self._singleton_key(workflow_name)
        if not key:
            return None
        for run_id, run in self.receipts().items():
            if run_id == exclude:
                continue
            owner_key = run.get("singleton_key") or self._singleton_key(run["workflow_name"])
            if owner_key == key and (run["state"] in ACTIVE_STATES or run_id in self._worker_locks):
                return run
        return None

    def start(
        self,
        *,
        action_id: str,
        workflow_name: str,
        parent_correlation: str = "",
        instructions: str = "",
        artifact_path: str = "",
        run_id: str | None = None,
        arguments: dict[str, JsonValue] | None = None,  # pm-lint: allow PM004 -- workflow arguments at the managed-run wire boundary
    ) -> ManagedRunData:
        """Persist the accepted identity, then launch one worker.

        A repeated action ID returns the original receipt. An unknown workflow
        produces an explicit failed receipt rather than a silent no-op.
        A busy singleton retains a failed request receipt and publishes its
        current owner to cognition. It launches no worker and cancels no owner.
        """
        with self._lock:
            existing = self._find_by_action(action_id)
            if existing is not None:
                return ManagedRunReceipt.from_dict(existing).to_dict()
            if self.admission_closed():
                raise ManagedRunError("PM is saving or shutting down and cannot start a new workflow.")
            if workflow_name not in self.workflows:
                receipt = ManagedRunReceipt(
                    run_id=run_id or uuid.uuid4().hex,
                    action_id=action_id,
                    workflow_name=workflow_name,
                    parent_correlation=parent_correlation,
                    state="failed",
                    latest_event=f"workflow {workflow_name!r} is not managed",
                    artifact_path=artifact_path,
                    instructions=instructions,
                    arguments=dict(arguments or {}),
                    created_at=self.clock(),
                    updated_at=self.clock(),
                )
                return self._persist(receipt)

            run_id = run_id or uuid.uuid4().hex
            singleton_key = self._singleton_key(workflow_name)
            owner = self._singleton_owner(workflow_name)
            resource = self.workflows[workflow_name].reservation
            physical_owner = resource.owner() if resource is not None else None
            occupied_by = owner["run_id"] if owner is not None else physical_owner
            if occupied_by:
                owner_workflow = owner["workflow_name"] if owner is not None else "Minecraft body"
                owner_state = owner["state"] if owner is not None else "busy"
                detail = (f"Workflow {workflow_name} is already in use by run {occupied_by} "
                          f"({owner_workflow}). This start did not launch a worker. "
                          "Choose whether to wait, update that run, or terminate it.")
                receipt = ManagedRunReceipt(run_id=run_id, action_id=action_id,
                    workflow_name=workflow_name, parent_correlation=parent_correlation,
                    state="failed", latest_event=detail, artifact_path="",
                    instructions=instructions, arguments=dict(arguments or {}),
                    created_at=self.clock(), updated_at=self.clock(),
                    singleton_key=singleton_key, blocked_by_run_id=occupied_by)
                self._persist(receipt)
                self._emit(run_id, "start_rejected", fields=RunEventFields(reason="singleton_busy", detail=detail, singleton_key=singleton_key, blocked_by_run_id=occupied_by, owner_workflow=owner_workflow, owner_state=owner_state))
                return self.status(run_id)
            if not artifact_path:
                artifact_path = str(self.task_root / run_id)
            receipt = ManagedRunReceipt(
                run_id=run_id,
                action_id=action_id,
                workflow_name=workflow_name,
                parent_correlation=parent_correlation,
                state="accepted",
                latest_event="accepted",
                artifact_path=artifact_path,
                instructions=instructions,
                arguments=dict(arguments or {}),
                created_at=self.clock(),
                updated_at=self.clock(),
                evidence=[artifact_path],
                singleton_key=singleton_key,
            )
            persisted = self._persist(receipt)
            self._launch(receipt, answering=False)
            return self.status(run_id) if self.workflows[workflow_name].reservation is not None else persisted

    def _launch(self, receipt: ManagedRunReceipt, *, answering: bool) -> None:
        """Hold the worker fence, then start one worker thread. A stopping app cancels."""
        if self._stopping.is_set():
            self._transition(receipt.run_id, state="cancelled", latest_event="application stopping")
            return
        if receipt.run_id not in self._worker_locks:
            try:
                self._worker_locks[receipt.run_id] = ProcessLock(Path(receipt.artifact_path) / "worker.lock").acquire()
            except BodyBusy as error:
                raise ManagedRunError("Another process owns this managed worker.") from error
        resource = self.workflows[receipt.workflow_name].reservation
        if resource is not None:
            try:
                resource.reserve(receipt.run_id)
            except BodyBusy as error:
                self._transition(receipt.run_id, state="failed", latest_event=str(error))
                pending_lock = self._worker_locks.pop(receipt.run_id, None)
                if pending_lock is not None:
                    pending_lock.close()
                self._emit(receipt.run_id, "start_rejected", fields=RunEventFields(reason="resource_busy", detail=str(error)))
                return
        # Install the worker's cancellation signal before the thread starts, so
        # a stop signal is never lost between launch and registration.
        self._cancels.setdefault(receipt.run_id, threading.Event())
        thread = threading.Thread(
            target=self._worker,
            args=(receipt, answering),
            name=f"managed-{receipt.run_id[:8]}",
            daemon=True,
        )
        with self._lock:
            previous = self._threads.get(receipt.run_id)
            if previous is not None and previous.is_alive():
                self._retiring_threads[previous] = receipt.run_id
            self._threads[receipt.run_id] = thread
            thread.start()

    # ----------------------------------------------------------- worker

    def _worker(self, receipt: ManagedRunReceipt, answering: bool) -> None:
        """Capture worker memory reads across the complete real invocation."""
        from pm.llm.prompt_log import invocation_scope
        with ReadScope(), invocation_scope(receipt.workflow_name, receipt.run_id):
            self._run_worker(receipt, answering)

    def _run_root(self, receipt: ManagedRunReceipt) -> Path:
        """Resolve the kernel root of one managed execution epoch."""
        return (self.runtime_root if receipt.execution_epoch == 1 else
                self.runtime_root / "recovery" / receipt.run_id / f"epoch-{receipt.execution_epoch:04d}")

    def _run_worker(self, receipt: ManagedRunReceipt, answering: bool) -> None:
        """Run one real invocation and record exactly the outcome that happened."""
        cancel = self._cancels[receipt.run_id]
        try:
            if not answering:
                with self._lock:
                    if cancel.is_set():
                        return
                    self._transition(receipt.run_id, state="running", latest_event="workflow started", changes=RunTransitionChanges(question_id=""))
                started_receipt = receipt.to_dict()
                started_receipt["events"] = []
                self._emit(receipt.run_id, "started", fields=RunEventFields(receipt=started_receipt))
            spec = self.workflows[receipt.workflow_name]
            if self._stopping.is_set():
                return
            if spec.reservation is not None:
                spec.reservation.activate(receipt.run_id)
            environment = self._environment(receipt)
            # A resumed kernel reads a new inbox. Capture at the same memory
            # boundary as a fresh launch, before writing that inbox.
            payload = self._request_payload(receipt, answering=answering)
            if spec.tools_factory is not None:
                tools = dict(spec.tools_factory(receipt.run_id, environment))
            elif self.worker_tools is not None:
                tools = dict(self.worker_tools(receipt.run_id))
            else:
                tools = {}
            managed_boundary = ManagedRunBoundary(self, receipt.run_id, receipt.execution_epoch, cancel)
            tools["managed_instructions"] = managed_boundary.instructions
            tools["managed_cancelled"] = managed_boundary.cancelled
            tools["managed_milestone"] = managed_boundary.milestone
            memory_context = (ManagedMemoryContext(self.ghost, cancel, current_reads(), spec.memory_config_owner)
                if spec.memory_config_owner is not None else None)
            runtime = PMWorkflowRuntime(
                environment=environment,
                stop_event=cancel,
                managed_boundary=managed_boundary,
                memory_store=self.ghost,
                memory_context=memory_context,
                tool_call_config=spec.tool_call_config,
                tools=tools,
                propagate_python_errors=True,
                model_session=ModelSession(self.stage_model, cancel) if self.stage_model is not None else None,
                agent_model=spec.agent_model,
                mcp_servers=spec.mcp_servers,
            )
            if spec.runtime_owner is not None:
                runtime = spec.runtime_owner.build_runtime(runtime, receipt.run_id)
            scoped_children(runtime, Path(receipt.artifact_path))
            runner = WorkflowRunner(
                spec.manifest,
                self._run_root(receipt),
                namespace=spec.namespace or receipt.workflow_name,
                base_dir=self.base_dir,
                models=self.workflow_models,
            )
            if answering:
                runner.write_answer(
                    receipt.run_id,
                    receipt.answer,
                    question_id=receipt.question_id,
                    resume_phase=receipt.resume_phase,
                )
            runtime.profiler = self.profiler
            scope = self.profiler.operation(receipt.workflow_name, receipt.run_id, SpanEvidence()) if self.profiler is not None else nullcontext(None)
            with scope as workflow_span:
                if workflow_span is not None:
                    runtime.workflow_span_id = workflow_span.span_id
                result = runner.invoke(WorkflowRequest(receipt.run_id, payload), runtime, resume=answering)
            current_reads().collecting = False
            self._finish(receipt.run_id, result, environment, receipt.revision)
        except BaseException as exc:
            from pm.llm.http_client import ModelRequestRejected, ProviderCompletionError
            from pm.memory.snapshot import GhostCancelled
            cancelled = (cancel.is_set() or self._stopping.is_set()) and isinstance(
                exc, (GhostCancelled, asyncio.CancelledError, FutureCancelledError))
            from pm.runs.errors import TaskServiceError
            service_failed = isinstance(exc, (TaskServiceError, BodyBusy, ModelRequestRejected, ProviderCompletionError))
            outcome = "failed" if service_failed else "interrupted"
            recording_failed = False
            try:
                current = self.get(receipt.run_id)
                if current["state"] in ACTIVE_STATES:
                    self._transition(
                        receipt.run_id, state=outcome,
                        latest_event=f"worker error: {type(exc).__name__}: {exc}"[-500:],
                    )
                    # The control receipt retains diagnostics. A logic defect
                    # must reach the operator without becoming a world event.
                    if cancelled or service_failed:
                        self._emit(receipt.run_id, outcome, fields=RunEventFields(error=str(exc), detail=str(exc), reason="resource_busy" if isinstance(exc, BodyBusy) else "worker_error"))
                else:
                    # Publication can fail after a terminal receipt commits.
                    # Keep that actual outcome and identify the delivery error.
                    self._emit(receipt.run_id, "publication_interrupted", fields=RunEventFields(error=str(exc)))
            except BaseException as recording_error:
                recording_failed = True
                exc.add_note(f"Recording the worker failure also failed: {type(recording_error).__name__}: {recording_error}")
            # Service loss or resource contention ends only this task. Keep the
            # fence intact and let cognition choose the next action. Logic faults
            # still reach the application's error handler.
            if recording_failed or (not cancelled and not service_failed):
                if self.on_error is None:
                    raise
                self.on_error(exc)
                return
            self._notify_terminal(receipt.run_id)
        finally:
            try:
                resource = self.workflows[receipt.workflow_name].reservation
                if resource is not None and self.get(receipt.run_id)["state"] != "waiting_for_input":
                    resource.finish(receipt.run_id, cancel.is_set() or self._stopping.is_set(), Path(receipt.artifact_path))
            finally:
                with self._lock:
                    # An answer can hand the worker fence to the next thread before this one exits.
                    if self._threads[receipt.run_id] is threading.current_thread():
                        lock = self._worker_locks.pop(receipt.run_id, None)
                        if lock is not None:
                            lock.close()

    # ----------------------------------------------------------- terminal

    def _notify_terminal(self, run_id: str) -> None:
        """Offer one terminal receipt to the optional consolidation hook."""
        if self.on_terminal is None or (self._stopping.is_set() and self._checkpoint.is_set()):
            return
        try:
            self.on_terminal(self.get(run_id))
        except Exception as error:
            # Keep the task outcome intact and expose the separate hook failure.
            if self.on_error is None:
                raise
            self.on_error(error)

    def recover_interrupted(self) -> None:
        """Offer each interrupted run to its workflow and then to the terminal hook.

        A checkpoint restart marks active runs ``interrupted``
        (``MemoryStore.from_checkpoint``); no worker finished them, so no
        terminal hook ran. A workflow with ``on_interrupted`` can retain its
        terminal report first. Nothing resumes, and no external effect
        repeats. The hook and consolidation are idempotent, so each restart
        can call this method again.
        """
        for run_id, receipt in self.receipts().items():
            spec = self.workflows[receipt["workflow_name"]] if receipt["workflow_name"] in self.workflows else None
            if receipt["state"] != "interrupted" or spec is None or spec.on_interrupted is None:
                continue
            spec.on_interrupted(receipt)
            self._notify_terminal(run_id)

    def _environment(self, receipt: ManagedRunReceipt) -> WorkingEnvironment:
        """Build the invocation-scoped working target of one receipt."""
        spec = self.workflows[receipt.workflow_name]
        if spec.environment_factory is not None:
            return spec.environment_factory(receipt.run_id)
        if self.environment_factory is not None:
            return self.environment_factory(receipt.run_id)
        return FolderEnvironment(Path(receipt.artifact_path), "bash")

    def _request_payload(self, receipt: ManagedRunReceipt, *, answering: bool) -> dict[str, JsonValue]:  # pm-lint: allow PM004 -- kernel request serialization
        """Compose the kernel request from the run identity and its declared context."""
        payload: dict[str, JsonValue] = {  # pm-lint: allow PM004 -- kernel request serialization
            **dict(receipt.arguments),
            "run_id": receipt.run_id,
            "instruction": receipt.instructions,
            "artifact_path": receipt.artifact_path,
            "answer": receipt.answer if answering else "",
        }
        if answering:
            payload.update(question_id=receipt.question_id, resume_phase=receipt.resume_phase)
        spec = self.workflows[receipt.workflow_name]
        if spec.dispatch_context_owner is not None:
            with self.ghost.lock:
                dispatch_context = spec.dispatch_context_owner.capture(self.ghost, receipt.arguments)
                payload.update(dispatch_context.model_dump(mode="json", by_alias=True))
        return payload  # pm-lint: allow PM005 -- kernel request serialization

    def _finish(self, run_id: str, result: WorkflowResult, environment: WorkingEnvironment, started_revision: int) -> None:
        """Record the terminal outcome of one kernel invocation.

        A cancelled, waiting, completed, and failed result each commit their own
        event and evidence. A workflow's own rejection becomes a failed run.
        """
        with self._lock:
            if result.status is WorkflowStatus.Cancelled or self.get(run_id)["state"] == "cancelled":
                outcome = "cancelled" if self.get(run_id)["state"] == "cancelled" else "interrupted"
                self._transition(run_id, state=outcome, latest_event=outcome, changes=RunTransitionChanges(evidence=self._artifact_evidence(run_id, environment)))
                self._emit(run_id, outcome)
                self._notify_terminal(run_id)
                return
            if result.status is WorkflowStatus.WaitingForInput:
                from pm.runs.parked_state import capture_kernel, capture_tree
                receipt = ManagedRunReceipt.from_dict(self.get(run_id))
                spec = self.workflows[receipt.workflow_name]
                saved = {"runtime_root": str(self.runtime_root.resolve()),
                         "kernel_state": capture_kernel(self._run_root(receipt), spec.namespace or receipt.workflow_name, run_id),
                         "environment": capture_tree(Path(receipt.artifact_path))}
                self._pending[run_id] = {
                    "question_id": result.question_id,
                    "resume_phase": result.resume_phase,
                    "environment": environment,
                }
                self._transition(run_id, state="waiting_for_input", latest_event=f"waiting for answer: {result.question}", changes=RunTransitionChanges(question_id=str(result.question_id or ""), resume_phase=str(result.resume_phase or ""), parked_state=TypeAdapter[dict[str, JsonValue]](dict[str, JsonValue]).validate_python(saved)))
                self._emit(run_id, "waiting_for_input", fields=RunEventFields(question_id=result.question_id, question=result.question))
                parked = ManagedRunReceipt.from_dict(self.get(run_id))
                if spec.resumable and parked.revision > max(parked.applied_revision, started_revision):
                    self._resume_with_answer(parked, parked.question_id, parked.instructions,
                                             automatic=True)
                return
            if result.status is WorkflowStatus.Completed:
                # The report summary travels with the terminal event, so a
                # private ToolCall result reaches cognition as words, not as
                # a bare state. The summary is the workflow's claim, not proof.
                summary = str(result.report["summary"]) if "summary" in result.report else ""
                if result.report.get("accepted") is False:
                    self._transition(run_id, state="failed", latest_event=str(result.report.get("rejection_reason") or "workflow rejected its result"), changes=RunTransitionChanges(evidence=self._artifact_evidence(run_id, environment)))
                    self._emit(run_id, "failed", fields=RunEventFields(detail=summary))
                    self._notify_terminal(run_id)
                    return
                self._transition(run_id, state="completed", latest_event="completed", changes=RunTransitionChanges(evidence=self._artifact_evidence(run_id, environment)))
                self._emit(run_id, "completed", fields=RunEventFields(detail=summary))
                self._notify_terminal(run_id)
                return
            self._transition(run_id, state="failed", latest_event=f"workflow failed: {result.kernel_summary}"[-500:], changes=RunTransitionChanges(evidence=self._artifact_evidence(run_id, environment)))
            self._emit(run_id, "failed", fields=RunEventFields(summary=result.kernel_summary))
            self._notify_terminal(run_id)

    def _artifact_evidence(self, run_id: str, environment: WorkingEnvironment) -> list[str]:
        """List real files produced by the run without reading their content."""
        paths: list[str] = []
        for directory in ("outbox", "scratch"):
            try:
                paths.extend(environment.list_files(directory))
            except Exception:
                continue
        return paths

    def _emit(self, run_id: str, event: str, fields: RunEventFields = RunEventFields()) -> None:
        """Commit an event before publication. Consumers acknowledge its identity."""
        with self._lock:
            # Keep the terminal receipt, without manufacturing a new stimulus
            # to replay when a stopped simulation resumes.
            if self._stopping.is_set() and self._checkpoint.is_set():
                return
            current = ManagedRunReceipt.from_dict(self.get(run_id))
            identity = f"{run_id}:{current.execution_epoch}:{len(current.events) + 1}"
            message: dict[str, JsonValue] = {
                "run_id": run_id, "event": event, "event_id": identity,
                "execution_epoch": current.execution_epoch, **fields.model_dump(mode="json", exclude_none=True)}
            current.events.append({"message": message, "published": False})
            self._persist(current)
        if self.event_sink is not None:
            self.event_sink(message)

    def acknowledge_event(self, run_id: str, event_id: str) -> None:
        """Mark a consumed event. A repeated acknowledgment changes no identity."""
        with self._lock:
            current = ManagedRunReceipt.from_dict(self.get(run_id))
            row = next((row for row in current.events if row["message"]["event_id"] == event_id), None)
            if row is not None and not row["published"]:
                row["published"] = True
                self._persist(current)

    def publish_observation(self, folder: Path, capture: VisualObservation) -> int | None:
        """Fence the short file-to-memory commit against cancellation and instruction changes."""
        with self.dispatch_authorization(capture.run_id, capture.execution_epoch, capture.instruction_revision) as active:
            if not active:
                return None
            run = ManagedRunReceipt.from_dict(self.status(capture.run_id))
            return capture.publish(self.ghost, run, folder)

    def milestone(self, run_id: str, epoch: int, key: str, summary: str, evidence: str, observed_at: datetime | None = None) -> None:
        """Publish one retained attempt boundary to cognition with stable identity.

        Repeated delivery keeps the original event. Stale workers cannot publish
        new progress. A milestone reports evidence, never verified completion.
        """
        with self._lock:
            if self._stopping.is_set() and self._checkpoint.is_set():
                return
            current = ManagedRunReceipt.from_dict(self.get(run_id))
            if current.execution_epoch != epoch or current.state != "running":
                raise ManagedRunError("This worker no longer owns progress publication.")
            if any(row["message"].get("milestone_key") == key for row in current.events):
                return
            identity = f"{run_id}:{epoch}:{len(current.events) + 1}"
            message: dict[str, JsonValue] = {
                "run_id": run_id, "event": "gameplay_progress", "event_id": identity,
                "execution_epoch": epoch, "observed_at": (observed_at or datetime.now(timezone.utc)).isoformat(), "milestone_key": key, "detail": summary, "evidence": evidence}
            current.events.append({"message": message, "published": False})
            self._persist(current)
        # The sink can commit Ghost memory. Keep that commit outside this lock
        # so another cognition thread can inspect the managed receipt.
        if self.event_sink is not None:
            self.event_sink(message)

    def replay_events(self) -> None:
        """Publish pending progress with the original event IDs, without a worker."""
        if self.event_sink is not None:
            for receipt in self.receipts().values():
                for row in receipt.get("events", []):
                    if not row["published"]:
                        self.event_sink(row["message"])

    # -------------------------------------------------------- operations

    def status(self, run_id: str) -> ManagedRunData:
        """Return the latest durable receipt of one run."""
        return ManagedRunReceipt.from_dict(self.get(run_id)).to_dict()

    @staticmethod
    def _amend_instructions(original: str, latest: str) -> str:
        """Keep the original goal and give a new direction priority over it."""
        if not latest.strip() or latest.strip() == original.strip():
            return original
        return f"{original}\nLatest player instruction (supersedes earlier directions where they conflict): {latest}"

    def update(self, run_id: str, instructions: str, *, request_id: str = "",
               expected_epoch: int | None = None, amend: bool = False) -> ManagedRunData:
        """Queue one instruction revision. Duplicate request IDs are idempotent."""
        with self._lock:
            current = ManagedRunReceipt.from_dict(self.get(run_id))
            if request_id and request_id in current.request_ids:
                return current.to_dict()
            if self.admission_closed():
                raise ManagedRunError("PM is saving or shutting down and cannot revise a workflow.")
            if expected_epoch is not None and current.execution_epoch != expected_epoch:
                raise ManagedRunError(f"Run {run_id} changed epoch before the instruction could be updated.")
            if current.state not in ACTIVE_STATES:
                raise ManagedRunError(
                    f"Run {run_id!r} is {current.state} and cannot accept an update."
                )
            if not current.updates_open:
                raise ManagedRunError(f"Run {run_id!r} passed its final instruction boundary.")
            if not instructions.strip():
                raise ManagedRunError("An update needs nonempty instruction text.")
            if current.state != "waiting_for_input" and instructions.strip() == current.instructions.strip():
                if request_id:
                    current.request_ids.append(request_id)
                    return self._persist(current)
                return current.to_dict()
            if amend:
                instructions = self._amend_instructions(current.instructions, instructions)
            current.instructions = instructions
            current.revision += 1
            current.latest_event = f"instruction revision {current.revision} queued"
            current.updated_at = self.clock()
            if request_id:
                current.request_ids.append(request_id)
            if current.state == "waiting_for_input" and self.workflows[current.workflow_name].resumable:
                return self._resume_with_answer(current, current.question_id, instructions)
            receipt = self._persist(current)
            self._updates.notify_all()
            self._emit(run_id, "updated", fields=RunEventFields(revision=current.revision))
            return receipt

    def instructions_at_boundary(self, run_id: str, *, wait: bool = False, close: bool = False,
                                 epoch: int | None = None, expected_revision: int | None = None) -> BoundaryInstructions:
        """Consume the latest revision on the worker thread, or wait for one.

        Closing the final boundary rejects subsequent updates. The receipt
        distinguishes a queued revision from a revision consumed by the role.
        """
        from pm_workflows.runtime import WorkflowTerminated

        with self._updates:
            if wait:
                while (not self._cancels[run_id].is_set()
                       and self.get(run_id)["state"] != "cancelled"
                       and self.get(run_id)["revision"] <= self.get(run_id)["applied_revision"]):
                    if self.admission_closed():
                        self._cancels[run_id].set()
                        break
                    self._updates.wait(0.1)
            if self._cancels[run_id].is_set():
                raise WorkflowTerminated()
            current = ManagedRunReceipt.from_dict(self.get(run_id))
            if current.state == "cancelled" or (epoch is not None and current.execution_epoch != epoch):
                self._cancels[run_id].set()
                raise WorkflowTerminated()
            close_revision = close and (expected_revision is None or expected_revision == current.revision)
            updates_open = current.updates_open and not close_revision
            if current.applied_revision == current.revision and current.updates_open == updates_open:
                # Checking an unchanged boundary must not rewrite the full
                # companion checkpoint before every Minecraft tool call.
                return {"instruction": current.instructions, "revision": current.revision}
            current.applied_revision = current.revision
            current.updates_open = updates_open
            current.latest_event = f"instruction revision {current.revision} consumed at boundary"
            current.updated_at = self.clock()
            self._persist(current)
            return {"instruction": current.instructions, "revision": current.revision}

    @contextmanager
    def dispatch_authorization(self, run_id: str, epoch: int, revision: int) -> Generator[bool, None, None]:
        with self._lock:
            root = Path(self.get(run_id)["artifact_path"])
            lock = ProcessLock(root / "control.lock").acquire(wait=True)
            try:
                current = self.status(run_id)
                if self._stopping.is_set() or current["state"] == "cancelled" or current["execution_epoch"] != epoch:
                    from pm_workflows.runtime import WorkflowTerminated
                    raise WorkflowTerminated()
                yield current["revision"] == revision
            finally:
                lock.close()

    def cancelled_at_boundary(self, run_id: str, epoch: int) -> bool:
        """Poll durable cancellation during a long external call.

        This read consumes no instruction revision. A control accepted by a
        different process still reaches the active worker's stop watcher.
        """
        if self._stopping.is_set():
            return True
        with self._lock:
            current = self.get(run_id)
            cancelled = current["state"] == "cancelled" or current.get("execution_epoch", 1) != epoch
            if cancelled:
                self._cancels[run_id].set()
            return cancelled

    def resume(self, run_id: str, *, request_id: str = "", instructions: str = "",
               expected_epoch: int | None = None) -> ManagedRunData:
        """Explicitly resume retained body intent with a new worker epoch.

        Cancelled, failed, and interrupted body runs retain their identity.
        No old kernel cursor or uncertain action is replayed. The workflow
        starts at its observation boundary with the existing task evidence.
        """
        with self._lock:
            current = ManagedRunReceipt.from_dict(self.get(run_id))
            if request_id and request_id in current.resume_requests:
                return current.to_dict()
            if self.admission_closed():
                raise ManagedRunError("PM is saving or shutting down and cannot resume a workflow.")
            if expected_epoch is not None and current.execution_epoch != expected_epoch:
                raise ManagedRunError(f"Run {run_id} changed epoch before this resume request.")
            spec = self.workflows.get(current.workflow_name)
            retained_dispatch = spec is not None and spec.dispatch_reservation is not None and spec.dispatch_reservation.owner() == run_id
            if spec is None or not (spec.resumable or retained_dispatch):
                raise ManagedRunError("Explicit recovery is available only for body workflows.")
            if current.state not in {"interrupted", "cancelled", "failed"}:
                raise ManagedRunError(f"Run {run_id!r} is {current.state} and cannot resume.")
            thread = self._threads.get(run_id)
            if thread is not None and thread.is_alive():
                raise ManagedRunError("The previous worker still needs external cleanup.")
            owner = self._singleton_owner(current.workflow_name, exclude=run_id)
            if owner is not None:
                detail = (f"Workflow {current.workflow_name} is already in use by run {owner['run_id']}. "
                          "Recovery did not launch a worker. Wait, update that run, or terminate it.")
                self._emit(run_id, "resume_rejected", fields=RunEventFields(reason="singleton_busy", detail=detail, blocked_by_run_id=owner["run_id"], singleton_key=self._singleton_key(current.workflow_name)))
                raise ManagedRunError(detail)
            try:
                lock = ProcessLock(Path(current.artifact_path) / "worker.lock").acquire()
            except BodyBusy as error:
                raise ManagedRunError("Another process owns this managed worker.") from error
            try:
                resource = spec.reservation or spec.dispatch_reservation
                if resource is not None:
                    try:
                        resource.authorize_resume(run_id)
                    except BodyBusy as error:
                        raise ManagedRunError(str(error)) from error
                # Commit the revision and the new epoch together. A follow-up
                # update could otherwise race the first physical action.
                revised = self._amend_instructions(current.instructions, instructions)
                if revised != current.instructions:
                    current.instructions = revised
                    current.revision += 1
                current.interrupted_from = current.state
                current.singleton_key = self._singleton_key(current.workflow_name)
                current.state, current.updates_open = "accepted", True
                current.execution_epoch += 1
                current.latest_event = "explicit resume accepted; fresh observation required"
                current.updated_at = self.clock()
                if request_id:
                    current.resume_requests.append(request_id)
                receipt = self._persist(current)
                self._cancels[run_id] = threading.Event()
                self._worker_locks[run_id] = lock
                self._launch(current, answering=False)
                return receipt
            except BaseException:
                lock.close()
                self._worker_locks.pop(run_id, None)
                raise

    def answer(self, run_id: str, question_id: str, answer: str) -> ManagedRunData:
        """Deliver a correlated answer and resume the suspended run."""
        with self._lock:
            current = ManagedRunReceipt.from_dict(self.get(run_id))
            return self._resume_with_answer(current, question_id, answer)

    def resume_checkpoint_answers(self) -> None:
        """Finish revisions accepted before freeze if this process thaws.

        A cold start deliberately never replays executable work. A question
        with no accepted revision is still waiting for a real player answer.
        """
        with self._lock:
            for run_id in tuple(self._answers_on_thaw):
                current = ManagedRunReceipt.from_dict(self.status(run_id))
                self._answers_on_thaw.discard(run_id)
                if current.state == "waiting_for_input" and current.revision > current.applied_revision:
                    self._resume_with_answer(current, current.question_id, current.instructions, automatic=True)

    def _resume_with_answer(self, current: ManagedRunReceipt, question_id: str, answer: str,
                            *, automatic: bool = False) -> ManagedRunData:
        """Commit the answer and any new instruction together while holding the supervisor lock."""
        if self.admission_closed():
            if automatic:
                if self._checkpoint.is_set():
                    self._answers_on_thaw.add(current.run_id)
                return current.to_dict()
            raise ManagedRunError("PM is saving or shutting down and cannot resume a parked workflow.")
        run_id = current.run_id
        pending = self._pending.get(run_id)
        if current.state != "waiting_for_input" or pending is None:
            raise ManagedRunError(f"Run {run_id!r} is not waiting for input.")
        if question_id and question_id != current.question_id:
            raise ManagedRunError(
                f"Question {question_id!r} does not match {current.question_id!r}."
            )
        if not answer.strip():
            raise ManagedRunError("An answer needs nonempty text.")
        current.answer = answer
        current.state = "running"
        current.latest_event = "answer received; resuming"
        current.updated_at = self.clock()
        receipt = self._persist(current)
        self._pending.pop(run_id)
        self._answers_on_thaw.discard(run_id)
        self._launch(current, answering=True)
        self._emit(run_id, "answered", fields=RunEventFields(question_id=current.question_id))
        return receipt

    def terminate(self, run_id: str, *, request_id: str = "", expected_epoch: int | None = None) -> ManagedRunData:
        """Cancel through the owned signal and retain a stable request ID.

        Replaying an acknowledged cancel must not cancel a later resumed epoch.
        Direct callers can omit the ID for a new, unconditional cancellation.
        """
        with self._lock:
            current = ManagedRunReceipt.from_dict(self.get(run_id))
            if request_id and request_id in current.request_ids:
                return current.to_dict()
            if expected_epoch is not None and current.execution_epoch != expected_epoch:
                raise ManagedRunError(f"Run {run_id} has changed epoch since the stop request.")
            if request_id:
                current.request_ids.append(request_id)
            if current.state not in ACTIVE_STATES:
                return self._persist(current) if request_id else current.to_dict()
            with self._lock:
                cancel = self._cancels.get(run_id)
            if cancel is not None:
                cancel.set()
            self._updates.notify_all()
            receipt = self._transition(run_id, state="cancelled", latest_event="terminated by request", changes=RunTransitionChanges(request_ids=current.request_ids))
            self._emit(run_id, "terminated")
            resource = self.workflows[current.workflow_name].reservation
            if resource is not None and current.state == "waiting_for_input" and run_id not in self._worker_locks:
                resource.finish(run_id, True, Path(current.artifact_path))
            return receipt

    def join(self, run_id: str, timeout: float | None = None) -> None:
        """Wait for one managed worker thread, or for at most ``timeout`` seconds."""
        with self._lock:
            thread = self._threads.get(run_id)
        if thread is not None:
            if timeout is None:
                from pm.host.diagnostics import join_thread
                join_thread(thread)
            else:
                thread.join(timeout)

    def join_all(self, timeout: float | None = None) -> None:
        """Wait for every managed worker that this process started."""
        with self._lock:
            retiring = list(self._retiring_threads)
            run_ids = list(self._threads)
        for run_id in run_ids:
            self.join(run_id, timeout)
        for thread in retiring:
            if timeout is None:
                join_thread(thread)
            else:
                thread.join(timeout)

    def stop(self) -> None:
        """Fence new workers and signal cancellation without waiting for I/O.

        The application can call this method from its error thread. Shutdown
        joins module threads first, then records waiting-run cancellation and
        joins managed workers through shutdown().
        """
        self._stopping.set()
        with self._lock:
            for cancel in self._cancels.values():
                cancel.set()
            self._updates.notify_all()

    def shutdown(self, *, preserve_parked: bool = False) -> None:
        """Interrupt active work and wait for cleanup before services stop.

        A process stop proves no clean workflow outcome. Explicit terminate
        remains the operation for cancellation. Graceful drain preserves parked
        runs. Repeated calls retain terminal outcomes and do not restart work.
        """
        self.stop()
        for run_id, receipt in self.receipts().items():
            if preserve_parked and receipt["state"] == "waiting_for_input":
                continue
            if receipt["state"] in ACTIVE_STATES:
                self._transition(run_id, state="interrupted", latest_event="application stopped before a terminal outcome")
        self.join_all()
        for run_id, row in self.receipts().items():
            spec = self.workflows.get(row["workflow_name"])
            if spec is not None and spec.reservation is not None:
                spec.reservation.finish(run_id, False, Path(row["artifact_path"]))

