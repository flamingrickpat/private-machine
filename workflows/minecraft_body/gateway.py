"""Expose live schemas through a leased, journaled Minecraft MCP gateway."""
from __future__ import annotations

from collections import deque
from datetime import datetime
import hashlib

from pm.utils.operating_system import OperatingSystem
import asyncio
import base64
import json
import math
import threading
import time

from pm import vclock
from pm.runs.role_runtime import PMWorkflowRuntime
from pm.host.cognition_profiler import SpanEvidence, SpanKind
from pm.host.folder_target import FolderEnvironment
from workflows.minecraft.runtime import MinecraftWorkflowRuntime
from pm.runs.managed_boundary import BoundaryInstructions, BoundaryReadSettings
from dataclasses import dataclass
from pathlib import Path
from pm_workflows.working_target import WorkingEnvironment

from fastmcp import FastMCP
from fastmcp.tools import Tool, ToolResult
from jsonschema.validators import validator_for
from mcp.types import ImageContent
from pydantic import BaseModel, ConfigDict, Field, JsonValue

from workflows.minecraft_body.lease import BodyEpoch, StaleEpoch
from workflows.minecraft_body.call_outcomes import GameplayEvidence
from workflows.minecraft_body.journal import read_actor_journal
from workflows.minecraft_body.episode_artifact import CaptureCall, ObservationReceipt


READ_TOOLS = frozenset({
    "minecraft_observe", "minecraft_count_inventory", "minecraft_inspect_block",
    "minecraft_find_block", "minecraft_find_interactables", "minecraft_raytrace", "minecraft_scan_horizon",
    "minecraft_recipe_search", "minecraft_info", "minecraft_list_capabilities",
    "minecraft_list_waypoints", "minecraft_relative", "minecraft_distance",
    "minecraft_status", "minecraft_screenshot", "minecraft_analyze_area", "minecraft_find_path",
    "minecraft_is_safe_to_dig", "minecraft_recall",
})


def uncertain_world_effects(history: list[dict]) -> list[dict]:
    """Select unresolved mutations from every retained actor, without replay.

    Keep exact dispatch operands and source identity in the opening context.
    Native furnace placements are historical candidates, not current contents.
    A later explicit collection with matching slot accounting reconciles that
    old batch. Inventory absence alone cannot establish lost container input.
    """
    entries = {(source["source"], row.get("seq"), row.get("event")): row
               for source in history for row in source["calls"]
               if row.get("event") in {"dispatch", "result", "uncertain"}}
    rows = sorted(((source, row) for (source, _, _), row in entries.items()), key=lambda entry: entry[1].get("time", 0))
    furnaces, pending = [], {}
    for source, row in rows:
        key = (source, row.get("seq"))
        if row["event"] == "dispatch" and row["tool"] not in READ_TOOLS:
            if (source, row["seq"], "result") not in entries:
                pending[key] = {"source": source, "seq": row["seq"], "tool": row["tool"],
                    "arguments": row["arguments"], "time": row.get("time"),
                    "candidate_furnaces": list(furnaces) if row["tool"] == "minecraft_smelt_item" else []}
        elif row["event"] == "result":
            data = row["result"]
            if row["tool"] == "minecraft_build" and row["ok"]:
                furnaces.extend({"source": source, "seq": row["seq"], "position": cell["position"]}
                                for cell in data.get("placed", []) if cell["block_name"] == "furnace")
            if row["tool"] == "minecraft_smelt_item" and data.get("recovered_output"):
                window, recovered = data.get("furnace_before") or {}, data["recovered_output"]
                slots = {slot["slot"]: slot for slot in window.get("slots", [])}
                raw, output = slots.get(0, {}), slots.get(2, {})
                for old_key, action in list(pending.items()):
                    if (action["tool"] == row["tool"] and action["arguments"].get("input") == data.get("input_item")
                            and window.get("position") in [cell["position"] for cell in action["candidate_furnaces"]]
                            and raw.get("item") == data.get("input_item") and output.get("item") == recovered.get("name")
                            and output.get("count") == recovered.get("count")
                            and raw.get("count", 0) + output.get("count", 0) == action["arguments"].get("input_count", 1)):
                        del pending[old_key]
    return sorted(pending.values(), key=lambda action: action.get("time") or 0, reverse=True)


def canonical_actor_tool(name: str, allowed: set[str] | frozenset[str]) -> str:
    """Bind a client's actor prefix to one admitted upstream tool.

    The private client exposes minecraft_actor_<upstream name>. Permits use
    the same upstream name as dispatch. Unknown names cannot mint a permit.
    """
    canonical = name.removeprefix("minecraft_actor_")
    if canonical not in allowed:
        raise ValueError(f"Unknown actor action {name!r}. Select an admitted Minecraft tool name.")
    return canonical


def argument_errors(schema: dict, arguments: dict) -> list[dict]:
    """Validate operands against the actual upstream JSON schema.

    Invalid operands have no external effects. The caller can correct them
    without replaying an uncertain action or entering service recovery.
    Schema defaults remain comparison facts; this function never inserts them.
    """
    validator = validator_for(schema)(schema)
    return [{"path": error.json_path, "message": error.message}
            for error in validator.iter_errors(arguments)]


class ActorBoundary(BoundaryInstructions):
    body_owner: str | None


class WorkerFrame(BaseModel):
    """A frame returned as an MCP image block in the worker's own tool loop."""

    model_config = ConfigDict(frozen=True, extra="forbid", ser_json_bytes="base64", val_json_bytes="base64")
    sequence: int = Field(gt=0)
    revision: int = Field(ge=0)
    media_type: str
    data: bytes = Field(min_length=1, repr=False)

    def image_block(self) -> ImageContent:
        return ImageContent(type="image", mimeType=self.media_type, data=base64.b64encode(self.data).decode("ascii"))


class SavedScreenshot(BaseModel):
    """Local reference in one actor tool receipt."""

    path: str
    media_type: str


class CameraDelivery(BaseModel):
    """Read only the screenshots named by this completed dispatch."""

    journal_sequence: int
    instruction_revision: int
    images: tuple[SavedScreenshot, ...]

    def read_frames(self, environment: WorkingEnvironment) -> tuple[WorkerFrame, ...]:
        if not isinstance(environment, FolderEnvironment):
            raise TypeError("The Minecraft worker requires its task folder to read screenshots.")
        frames: list[WorkerFrame] = []
        for image in self.images:
            environment.check_file_boundary(image.path, "screenshots")
            path = environment.root / environment.canonical_relative_path(image.path)
            frames.append(WorkerFrame(sequence=self.journal_sequence, revision=self.instruction_revision,
                                      media_type=image.media_type, data=path.read_bytes()))
        return tuple(frames)


class BodyGateway:
    """Serialize actions, retain receipts, and apply instructions before dispatch.

    Cleanup waits for a dispatched synchronous call. Cancellation cannot undo
    its world effects. A changed instruction rejects the already planned call.
    The model must read that revision before choosing another action.
    """

    def __init__(self, endpoint: str, owner: str, environment: WorkingEnvironment,
                 runtime: MinecraftWorkflowRuntime,
                 *, visual: bool = False) -> None:
        """Bind one leased gateway for one run's environment and tools.

        The transport closure keeps the claim, release, and fenced-call
        capabilities. ``visual`` enables the tools that return pixels.
        """
        self.endpoint, self.owner = endpoint, owner
        self.environment, self.runtime = environment, runtime
        self.transport = runtime.minecraft_transport
        self.visual = visual
        # Direct host observations and saved screenshots never enter this queue.
        # A report repair can inspect the most recent pair from this worker.
        self.worker_frames: deque[WorkerFrame] = deque(maxlen=2)
        self.tool_schemas = self.transport.tool_schema_wire()
        self._argument_schemas = {row["name"]: row["parameters"] for row in self.tool_schemas}
        self._tool_names = frozenset(row["name"] for row in self.tool_schemas) - {"minecraft_execute_typescript", "minecraft_suicide"}
        self._lock = threading.Lock()
        self._journal_lock = threading.RLock()
        self.admission_lock = threading.Lock()
        self.closed = False
        self.receipts: list[dict] = []
        self.token: BodyEpoch | None = None
        self.observed_epoch = False
        path = environment._path("scratch/actor-journal.jsonl")
        self.previous = read_actor_journal(path)
        self.gameplay = GameplayEvidence(self.tool_schemas)
        self.journal_source = str(path.resolve())
        for row in self.previous:
            self.gameplay.consume(row, self.journal_source)
        self.receipts = [row for row in self.previous if row.get("event") == "result"]
        self.sequence = max((row.get("seq", 0) for row in self.previous), default=0)
        current = runtime.instructions()
        self.instruction: str = current["instruction"]
        self.revision: int = current["revision"]
        # A same-execution restart can close the gap between a flushed journal
        # and a Ghost commit. Explicit resume requires new observations.
        if runtime.managed_boundary is not None and isinstance(environment, FolderEnvironment):
            for entry in self.previous:
                if (entry["event"] == "result" and entry.get("ok") and entry.get("observation")
                        and entry["revision"] == self.revision
                        and entry.get("execution_epoch", 1) == runtime.managed_boundary.epoch):
                    for capture in CaptureCall.model_validate(entry).observations():
                        runtime.managed_boundary.publish_observation(environment.root, capture)

    def camera_guidance(self) -> str:
        """Describe only the image channel offered to this worker."""
        if not self.visual:
            return ("This worker has text tools only. Use numeric observations and report their scope. "
                    "Leave visual details unknown. Do not request or open image files.")
        return ("Use minecraft_screenshot or minecraft_observe with include_image=true for visual questions. "
                "Inspect the attached picture. Frame IDs, nearby scans and successful tool calls alone cannot "
                "show appearance. Keep the requested viewpoint and distinguish what is visible from what is "
                "inferred or hidden. Compare motion only across separate images from the same angle. "
                "If the image is missing or unclear, say which detail you could not see. "
                "Use include_image=false for routine numeric checks. Do not search the filesystem for screenshots.")

    def boundary(self) -> ActorBoundary:
        """Return the current instruction and revision without a world call."""
        self.runtime.check_cancelled()
        current = self.runtime.instructions()
        self.instruction = current["instruction"]
        self.revision = current["revision"]
        return ActorBoundary(instruction=current["instruction"], revision=current["revision"],
                             body_owner=self.transport.leases.owner(self.endpoint))

    def call(self, name: str, arguments: dict[str, JsonValue], *, close: bool = False) -> dict[str, JsonValue]:  # pm-lint: allow PM004 -- external MCP arguments and reply
        """Reject overlapping actor plans and wait for a direct read boundary."""
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("Another actor call is still active.")
        try:
            with self.transport.leases.command(self.endpoint, self.runtime.stop_event):
                profiler = self.runtime.profiler
                if profiler is None:
                    return self._dispatch(name, arguments, close=close)
                sequence_before = self.sequence
                evidence = SpanEvidence(kind=SpanKind.Minecraft, parent=self.runtime.phase_span_id,
                                        instruction_revision=self.revision)
                with profiler.operation(name, self.owner, evidence) as span:
                    try:
                        result = self._dispatch(name, arguments, close=close)
                        span.evidence.tool_succeeded = result["ok"]
                        return result
                    finally:
                        if self.sequence > sequence_before:
                            span.evidence.journal_sequence = self.sequence
        finally:
            self._lock.release()

    def _dispatch(self, name: str, arguments: dict, *, close: bool = False) -> dict:
        """Dispatch one call and persist its original result before returning.

        Concurrent calls are rejected. A transport error preserves an uncertain
        outcome and cancels future work. No automatic action retry occurs.
        """
        self.runtime.check_cancelled()
        if self.closed:
            raise StaleEpoch("This MCP session has closed.")
        if name.startswith("minecraft_body_") or name in {"minecraft_connect", "minecraft_disconnect", "minecraft_execute_typescript", "minecraft_suicide"}:
            raise PermissionError("Body control belongs to the host.")
        if self.token is not None:
            self.transport.leases.validate(self.endpoint, self.token)
        elif self.transport.leases.owner(self.endpoint) == self.owner:
            reservation = self.transport.leases.reservation_for(self.endpoint, self.owner)
            self.token = reservation.token
            if self.token is None:
                self.token = self.transport.claim(reservation)
            self._append({"event": "epoch_acquired", "epoch": self.token.epoch,
                          "session": self.token.session, "owner": self.owner, "time": time.time()})
        current = self.runtime.instructions(BoundaryReadSettings(close=close))
        if current["revision"] != self.revision:
            self.instruction = current["instruction"]
            self.revision = current["revision"]
            self._append({"event": "instruction_changed", "tool": name, "arguments": arguments,
                          "revision": self.revision, "instruction": current["instruction"], "time": time.time()})
            return {"ok": False, "reason": "instruction_changed", **current,
                    "message": "No action was sent. Choose again from the new instruction."}
        errors = argument_errors(self._argument_schemas.get(name, {}), arguments)
        if errors:
            # Reject known contract errors before recording a dispatch. The
            # upstream service cannot have changed the world through this call.
            self._append({"event": "arguments_rejected", "tool": name, "arguments": arguments,
                          "errors": errors, "time": time.time(), "revision": self.revision,
                          "session": self.token.session if self.token else None})
            return {"ok": False, "reason": "invalid_arguments", "errors": errors,
                    "message": "No action was sent. Correct the operands using the live tool schema."}
        if name not in READ_TOOLS:
            if self.gameplay.resume_after_respawn and self.gameplay.life is not None:
                with self.transport.read_lock:
                    latest = self.transport.latest
                    life = self.gameplay.life
                    if (latest is None or latest.observation.death_count != life["death_count"]
                            or latest.observation.body_session != life["body_session"]):
                        return {"ok": False, "reason": "observe_current_life",
                                "message": "Observe the current position, inventory, and health before acting again."}
            if self.token is None:
                raise StaleEpoch("This session does not own the Minecraft body.")
            if not self.observed_epoch:
                raise StaleEpoch("A fresh observation must precede the first mutation in this epoch.")
        rejected = self.gameplay.guard(name, arguments)
        if rejected:
            self._append({"event": "gameplay_rejected", "tool": name, "arguments": arguments,
                          "reason": rejected["reason"], "time": time.time(), "revision": self.revision,
                          "session": self.token.session if self.token else None})
            return rejected
        self.runtime.check_cancelled()
        self.sequence += 1
        seq = self.sequence
        start = {"seq": seq, "event": "dispatch", "tool": name,
                 "arguments": arguments, "revision": self.revision, "time": time.time(),
                 "epoch": self.token.epoch if self.token else None,
                 "session": self.token.session if self.token else None}
        managed = self.runtime.managed_boundary if isinstance(self.runtime, PMWorkflowRuntime) else None
        if managed is not None:
            start["execution_epoch"] = managed.epoch
            with managed.authorize(self.revision) as authorized:
                if authorized:
                    self._append(start)
            if not authorized:
                current = managed.read()
                self.instruction = current["instruction"]
                self.revision = current["revision"]
                return {"ok": False, "reason": "instruction_changed", **current,
                        "message": "No action was sent. Choose again from the new instruction."}
        else:
            self._append(start)
        finished = threading.Event()
        watcher = None
        if name not in READ_TOOLS and self.token is not None:
            cancellation = CommandCancellation(self, finished)
            watcher = threading.Thread(target=cancellation.watch, name="body-cancel", daemon=True)
            watcher.start()
        try:
            if self.token is not None:
                result = self.transport.fenced_call(name, arguments, self.token)
            else:
                result = self.transport.call(name, arguments)
            world_time = vclock.utcnow()
        except Exception as error:
            self._append({**start, "event": "uncertain", "error": f"{type(error).__name__}: {error}"})
            self.runtime.stop_event.set()
            raise
        finally:
            finished.set()
            if watcher is not None:
                watcher.join()
        images: list[dict[str, str]] = []  # pm-lint: allow PM004 -- saved paths and media types in the actor journal
        digests: list[str] = []
        for index, frame in enumerate(result.get("images") or []):
            if not isinstance(self.environment, FolderEnvironment):
                raise TypeError("Saving camera observations requires the actor's task folder.")
            suffix = "png" if "png" in frame["media_type"] else "jpg"
            path = f"screenshots/call-{seq:05d}-{index}.{suffix}"
            raw = base64.b64decode(frame["base64"], validate=True)
            self.environment.write_binary(path, raw)
            images.append({"path": path, "media_type": frame["media_type"]})  # pm-lint: allow PM005 -- on-disk actor receipt
            digests.append(hashlib.sha256(raw).hexdigest())
        receipt = {**start, "event": "result", "time": time.time(),
                   "ok": result["ok"], "result": result["result"], "images": images}
        if managed is not None and images and result["ok"]:
            with self.transport.read_lock:
                latest = self.transport.latest
                body_session = latest.observation.body_session if latest is not None else ""
            observed = result["result"]
            observed_session = observed.get("body_session") if isinstance(observed, dict) else None
            if isinstance(observed_session, str):
                body_session = observed_session
            observation = ObservationReceipt(
                run_id=managed.run_id, execution_epoch=managed.epoch, body_session=body_session,
                received_at=datetime.fromisoformat(result["observed_at"]), world_time=world_time, digests=tuple(digests))
            receipt["observation"] = observation.model_dump(mode="json")  # pm-lint: allow PM007 -- durable actor journal
        self.receipts.append(receipt)
        self._append(receipt)
        if managed is not None and "observation" in receipt:
            if not isinstance(self.environment, FolderEnvironment):
                raise TypeError("Publishing visual observations requires a managed task folder.")
            if self.token is not None:
                self.transport.leases.validate(self.endpoint, self.token)
            for capture in CaptureCall.model_validate(receipt).observations():
                managed.publish_observation(self.environment.root, capture)
        if name == "minecraft_observe" and result["ok"]:
            self.observed_epoch = True
        return {**result, "images": images, "instruction_revision": self.revision,
                "journal_sequence": seq, "gameplay": {"outcome": next((row for row in reversed(self.gameplay.outcomes)
                    if row["source"] == self.journal_source and row["seq"] == seq), None),
                    "recovery": self.gameplay.recovery_guidance(),
                    "failed_recovery": self.gameplay.current_failed_recovery(),
                    "paused_methods": self.gameplay.paused_methods(name, arguments),
                    "decision_evidence": "scratch/decision-evidence.json",
                    "full_history": "scratch/gameplay-evidence.json"}}

    def _append(self, receipt: dict) -> None:
        """Serialize a complete journal append before exposing its result."""
        with self._journal_lock:
            self._write_receipt(receipt)
            self.gameplay.consume(receipt, self.journal_source)
            from pm.host.durable_files import atomic_json
            atomic_json(self.environment._path("scratch/gameplay-evidence.json"), self.gameplay.snapshot())
            atomic_json(self.environment._path("scratch/decision-evidence.json"), self.gameplay.decision_snapshot())

    def diagnose(self, diagnosis: str, evidence_sequences: list[int], next_tool: str,
                 next_arguments: dict[str, JsonValue],  # pm-lint: allow PM004 -- live MCP arguments by tool parameter
                 recovery_action: bool = False) -> dict[str, JsonValue]:  # pm-lint: allow PM004 -- diagnostic tool response
        """Bind fresh diagnostic evidence to one concrete next action.

        After the latest failure call minecraft_observe and copy its
        journal_sequence into evidence_sequences. A turn, jump, build or
        failed walk is an action and cannot supply a read sequence. Make
        any preparations first. After approval, immediately call next_tool
        with exactly next_arguments.

        This private tool sends no world command. Recovery actions require an
        explicit safety reason. The journal retains both failures and diagnosis.
        """
        with self._lock:
            self.runtime.check_cancelled()
            next_tool = canonical_actor_tool(next_tool, self._tool_names)
            record = self.gameplay.diagnosis(diagnosis, evidence_sequences, next_tool, next_arguments, recovery_action)
            self._append({**record, "time": time.time(), "revision": self.revision})
            return {"ok": True, "permitted_action": {"tool": next_tool, "arguments": next_arguments},
                    "recovery": self.gameplay.recovery_guidance(), "evidence": "scratch/gameplay-evidence.json"}

    def _write_receipt(self, receipt: dict) -> None:
        """Retain a torn append marker, then flush the next complete receipt."""
        path = self.environment._path("scratch/actor-journal.jsonl")
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and path.stat().st_size:
            with path.open("rb") as existing:
                existing.seek(-1, OperatingSystem.seek_from_end)
                torn = existing.read(1) != b"\n"
            if torn:
                tail = path.read_text(encoding="utf-8").splitlines()[-1]
                with path.open("a", encoding="utf-8") as stream:
                    stream.write("\n" + json.dumps({"event": "torn_tail", "text": tail}) + "\n")
                    stream.flush()
                    OperatingSystem.sync_file(stream.fileno())
        with path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(receipt, ensure_ascii=False) + "\n")
            stream.flush()
            OperatingSystem.sync_file(stream.fileno())

    def reconcile(self, sources: list[Path], *, history_sources: list[Path] | None = None,
                  uncertain_only: bool = False) -> dict:
        """Read uncertain target cells after the new epoch's body observation.

        Original dispatches and results remain separate evidence. A current
        cell can establish its state, but cannot establish who changed it.
        """
        from pm.host.durable_files import atomic_json
        retained = [{"source": "scratch/actor-journal.jsonl", "calls": self.previous}]
        for path in sources:
            retained.append({"source": str(path), "calls": read_actor_journal(path)})
        # Earlier actors share one history. Replay only evidence into this
        # projection, then apply the replacement actor's fresh observations.
        self.gameplay = GameplayEvidence(self.tool_schemas)
        history = [{"source": str(path), "calls": read_actor_journal(path)} for path in (history_sources or sources)]
        for source in history + [{"source": self.journal_source, "calls": read_actor_journal(
                self.environment._path("scratch/actor-journal.jsonl"))}]:
            for row in source["calls"]:
                self.gameplay.consume(row, source["source"])
        atomic_json(self.environment._path("scratch/gameplay-evidence.json"), self.gameplay.snapshot())
        pending, positions = [], {}
        for source in retained:
            rows = source["calls"]
            results = {row["seq"]: row for row in rows if row.get("event") == "result"}
            for row in rows:
                if row.get("event") != "dispatch" or row["tool"] in READ_TOOLS:
                    continue
                result = results.get(row["seq"])
                pending.append({"source": source["source"], "dispatch": row,
                                "result": result, "outcome": "recorded" if result else "uncertain"})
                if uncertain_only and result is not None:
                    continue
                for key in ("position", "target", "base", "chest"):
                    point = row.get("arguments", {}).get(key)
                    if isinstance(point, dict) and set(point) >= {"x", "y", "z"}:
                        # Camera and movement targets use continuous coordinates.
                        # Inspect their containing cells without changing history.
                        point = target_block_cell(point)
                        positions[json.dumps(point, sort_keys=True)] = point
        uncertain = uncertain_world_effects(history + retained)
        for action in uncertain:
            for furnace in action["candidate_furnaces"]:
                point = target_block_cell(furnace["position"])
                positions[json.dumps(point, sort_keys=True)] = point
        reads = [self.call("minecraft_inspect_block", {"position": point}) for point in positions.values()]
        if any(not observed_target(row, point) for row, point in zip(reads, positions.values())):
            raise RuntimeError("An interrupted action target could not be observed. Do not resume mutation.")
        receipt: dict[str, JsonValue] = {  # pm-lint: allow PM004 -- reconciliation wire record
            "schema": "pm.body-reconciliation.v1", "epoch": self.token.epoch if self.token else None,
            "instruction_revision": self.revision, "observation_seq": next(
                row["seq"] for row in reversed(self.receipts) if row["tool"] == "minecraft_observe"),
            "uncertain_world_effects": [*uncertain],
            "retained_actions": [*pending], "target_reads": [*reads], "automatic_mutation_replay": False,
            "time": time.time(),
        }
        atomic_json(self.environment._path(f"scratch/reconciliation-{receipt['epoch']}.json"), receipt)
        return receipt

    def wait_idle(self) -> None:
        """Wait for an external call before releasing its body lease."""
        with self._lock:
            if self.token is not None and self.runtime.body_lease.ownership is None:
                try:
                    self.transport.release(self.token)
                except Exception as error:
                    self._append({"event": "release_uncertain", "epoch": self.token.epoch,
                                  "error": f"{type(error).__name__}: {error}", "time": time.time()})

    def server(self, schemas: list[dict]) -> FastMCP:
        """Expose the upstream argument schemas and a private boundary tool."""
        self._tool_names = frozenset(row["name"] for row in schemas)
        server = FastMCP("minecraft_actor")
        for schema in schemas:
            server.add_tool(GatewayTool(name=schema["name"], description=schema["description"],
                                      parameters=schema["parameters"], gateway=self))
        if not isinstance(self, SessionBodyGateway):
            # Sustained actors get separate private context blocks on local responses.
            server.add_tool(Tool.from_function(self.boundary, name="actor_instructions", output_schema=None))
            server.add_tool(Tool.from_function(self.diagnose, name="actor_diagnose", output_schema=None))
        else:
            server.add_tool(Tool.from_function(self.diagnose, name="actor_diagnose"))  # pm-lint: allow PM003 -- FastMCP registers the bound method
        return server



@dataclass(frozen=True, slots=True)
class CommandCancellation:
    gateway: BodyGateway
    finished: threading.Event

    def watch(self) -> None:
        gateway = self.gateway
        token = gateway.token
        if token is None:
            raise RuntimeError("Command cancellation requires the dispatched body epoch.")
        while not self.finished.wait(0.05):
            boundary = gateway.runtime.managed_boundary
            if gateway.runtime.stop_event.is_set() or (boundary is not None and boundary.cancelled()):
                gateway._append({"event": "stop_dispatch", "epoch": token.epoch, "time": time.time()})
                try:
                    stopped = gateway.transport.fenced_call("minecraft_stop", {"scope": "both"}, token)
                    gateway._append({"event": "stop_result", "epoch": token.epoch, "result": stopped, "time": time.time()})
                except Exception as error:
                    gateway._append({"event": "stop_uncertain", "epoch": token.epoch,
                        "error": f"{type(error).__name__}: {error}", "time": time.time()})
                return

def target_block_cell(point: dict) -> dict[str, int]:
    """Map a world position to its containing integer block cell.

    Floor each axis, including negative coordinates. Retained action operands
    stay unchanged. Invalid or nonfinite coordinates fail before inspection.
    """
    return {axis: math.floor(point[axis]) for axis in ("x", "y", "z")}


def observed_target(receipt: dict, point: dict) -> bool:
    """Accept a typed block observation, including explicitly observed air.

    The live tool reports air as ok=false, reason=not_found. That result still
    proves the cell is empty. Connection and unloaded-cell failures do not.
    """
    result = receipt.get("result", {})
    return bool(receipt.get("ok") or (
        result.get("reason") == "not_found" and result.get("block_name") == "air"
        and result.get("position") == point))


class SessionBodyGateway(BodyGateway):
    """A configured assistant acquires the endpoint only when it dispatches a body tool."""

    def call(self, name: str, arguments: dict[str, JsonValue], *, close: bool = False) -> dict[str, JsonValue]:
        ownership = self.runtime.body_lease.ownership
        assert ownership is not None
        self.runtime.check_cancelled()
        from pm.host.durable_files import BodyBusy
        try:
            with self.admission_lock:
                if self.closed:
                    raise StaleEpoch("This MCP session has closed.")
                ownership.reserve(self.owner)
                ownership.activate(self.owner)
        except BodyBusy as error:
            return {"ok": False, "reason": "body_busy", "owner": ownership.owner(), "message": str(error), "images": []}
        self.observed_epoch = True
        return super().call(name, arguments, close=close)


    def close_admission(self) -> None:
        with self.admission_lock:
            self.closed = True
        with self._lock:
            # A command that already passed admission must have returned before release.
            pass


class GatewayTool(Tool):
    """Forward one upstream schema through its owning actor gateway."""

    model_config = ConfigDict(arbitrary_types_allowed=True)
    gateway: BodyGateway = Field(exclude=True)

    async def run(self, arguments: dict[str, JsonValue]) -> ToolResult:  # pm-lint: allow PM004 -- external MCP arguments by tool parameter
        """Await external cleanup even if the MCP caller disconnects."""
        task = asyncio.create_task(asyncio.to_thread(self.gateway.call, self.name, arguments))
        try:
            result = await asyncio.shield(task)
        except asyncio.CancelledError:
            await task
            raise
        content = {key: value for key, value in result.items() if key != "images"}
        # Only the MCP response can supply pixels to the worker. A saved path
        # or a direct host read is insufficient evidence of image delivery.
        blocks = [self.convert_result(content).content[0]]
        if self.gateway.visual and result.get("images"):
            delivery = CameraDelivery.model_validate(result)
            for image in delivery.read_frames(self.gateway.environment):
                blocks.append(image.image_block())
                self.gateway.worker_frames.append(image)
        if isinstance(self.gateway, SessionBodyGateway):
            wire = result.get("result", content)
            blocks[0] = self.convert_result(wire).content[0]
            return ToolResult(content=blocks, structured_content=wire)
        return ToolResult(content=blocks)

