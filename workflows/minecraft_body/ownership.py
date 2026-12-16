"""One endpoint reservation from admission through the final confirmed body read."""
from __future__ import annotations

import asyncio
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import datetime, timezone
import logging
from pathlib import Path
from threading import Event, RLock

from pydantic import BaseModel, JsonValue
from workflows.minecraft_body.journal import read_actor_journal
from workflows.minecraft_body.spatial import WorldPosition

from pm.host.durable_files import BodyBusy, atomic_json
from pm.runs.errors import TaskServiceError
from workflows.minecraft_body.lease import BodyEpoch, BodyReservation
from workflows.minecraft_body.mcp_client import BodyLeaseLost, MinecraftToolReply, MinecraftTransport
from workflows.minecraft_body.world_text import BodyReading, WorldObservation, StopObservation


@dataclass(slots=True)
class ReservedBody:
    body: BodyReservation
    scope: ExitStack
    observed: bool = False


class BodyCommandStatus(BaseModel):
    active_command: str | None
    cancellation_requested: bool


class JournalOperands(BaseModel):
    position: WorldPosition | None = None
    target: WorldPosition | None = None
    base: WorldPosition | None = None
    chest: WorldPosition | None = None


class PendingCommand(BaseModel):
    seq: int
    tool: str
    arguments: JournalOperands


class PausedTask(BaseModel):
    run_id: str
    epoch: int


class BodyOwnership:
    def __init__(self, transport: MinecraftTransport, shutdown: Event | None = None) -> None:
        self.transport = transport
        self.leases = transport.leases
        self.shutdown = shutdown if shutdown is not None else Event()
        self.endpoint = transport.settings.endpoint
        self.lock = RLock()
        self.reservation: ReservedBody | None = None
        self.resume_authorization: str | None = None
        self.paused: PausedTask | None = None

    def owner(self) -> str | None:
        active = self.leases.owner(self.endpoint)
        if active is not None:
            return active
        paused = self.paused
        return paused.run_id if paused is not None else None

    def paused_task(self) -> PausedTask | None:
        with self.lock:
            return self.paused

    def active_token(self, run_id: str) -> BodyEpoch | None:
        """Read the claim without waiting for an MCP request to finish."""
        slot = self.reservation
        if slot is not None and slot.body.owner == run_id:
            return slot.body.token
        return None

    def retain_for_resume(self, run_id: str, epoch: int, artifact: Path, execution_epoch: int) -> None:
        with self.lock:
            token = self.active_token(run_id)
            if token is None or token.epoch != epoch:
                raise BodyBusy("The body epoch changed before its stop could be admitted.")
            paused = PausedTask(run_id=run_id, epoch=epoch)
            atomic_json(artifact / f"body-stop-request-{execution_epoch}.json", paused.model_dump())
            self.paused = paused

    def relinquish(self, run_id: str) -> None:
        with self.lock:
            if self.paused is not None and self.paused.run_id == run_id:
                self.paused = None
                self.resume_authorization = None

    def authorize_resume(self, run_id: str) -> None:
        with self.lock:
            owner = self.owner()
            if owner and owner != run_id:
                raise BodyBusy(f"Minecraft body is busy with {owner}.")
            paused = self.paused_task()
            if paused is not None and paused.run_id == run_id:
                self.resume_authorization = run_id

    def reserve(self, run_id: str) -> None:
        with self.lock:
            if self.reservation is not None and self.reservation.body.owner == run_id:
                return
            current = self.owner()
            if current is not None and current != run_id:
                raise BodyBusy(f"Minecraft body is busy with {current}. Check status, wait or terminate that run.")
            if self.paused is not None and self.resume_authorization != run_id:
                raise BodyBusy(f"Minecraft is paused for {run_id}. Resume or terminate the retained task.")
            scope = ExitStack()
            body = scope.enter_context(self.leases.acquire(self.endpoint, run_id))
            self.reservation = ReservedBody(body, scope)

    def activate(self, run_id: str) -> None:
        with self.lock:
            slot = self.reservation
            if slot is None or slot.body.owner != run_id:
                raise BodyBusy(f"Minecraft body belongs to {self.owner()}.")
            if slot.observed:
                return
            with self.leases.command(self.endpoint):
                token = slot.body.token
                if token is None:
                    token = self.transport.claim(slot.body)
                observed = self.transport.fenced_call("minecraft_observe", {"include_image": False}, token)  # pm-lint: allow PM005 -- MCP tool arguments
                if not observed["ok"]:
                    raise TaskServiceError(f"Minecraft observation failed after claim: {observed['result']}")
            slot.observed = True
            self.relinquish(run_id)

    def finish(self, run_id: str, interrupted: bool, artifact: Path) -> None:
        with self.lock:
            slot = self.reservation
            if slot is None or slot.body.owner != run_id:
                return
            token = slot.body.token
            try:
                if token is None:
                    return
                try:
                    if interrupted and self.shutdown.is_set():
                        # The participant is exiting. Stop both action queues and
                        # release the lease without requesting a new world reading.
                        self.interrupt_command(run_id, token)
                    elif interrupted:
                        self.stop(run_id, token.epoch, artifact)
                except TaskServiceError:
                    logging.getLogger(__name__).exception("Minecraft stop unconfirmed for %s", run_id)
                finally:
                    try:
                        self.transport.release(token)
                    except TaskServiceError:
                        logging.getLogger(__name__).exception("Minecraft release unconfirmed for %s", run_id)
            finally:
                slot.scope.close()
                self.reservation = None

    def inspect_uncertain_effects(self, artifact: Path, lease: BodyEpoch) -> list[str]:
        from workflows.minecraft_body.gateway import READ_TOOLS
        from math import floor
        facts: list[str] = []
        for journal in artifact.rglob("actor-journal.jsonl"):
            rows = read_actor_journal(journal)
            finished = {row["seq"] for row in rows if row["event"] == "result"}
            for row in rows:
                if row["event"] != "dispatch" or row["seq"] in finished or row["tool"] in READ_TOOLS:
                    continue
                command = PendingCommand.model_validate(row)
                facts.append(f"{journal.relative_to(artifact)} #{command.seq} {command.tool}: original outcome uncertain")
                for point in (command.arguments.position, command.arguments.target, command.arguments.base, command.arguments.chest):
                    if point is None:
                        continue
                    cell: dict[str, JsonValue] = {"x": floor(point.x), "y": floor(point.y), "z": floor(point.z)}
                    read = self.read_for_reconciliation("minecraft_inspect_block", {"position": cell}, lease)
                    block = read["result"]
                    if not read["ok"] and not (isinstance(block, dict) and block.get("block_name") == "air"
                                               and block.get("reason") == "not_found"):
                        raise TaskServiceError(f"Cannot reconcile {command.tool} at {cell}: {block}")
                    facts.append(f"Cell {cell}: {block}")
        return facts

    def read_for_reconciliation(self, name: str, arguments: dict[str, JsonValue], lease: BodyEpoch) -> MinecraftToolReply:  # pm-lint: allow PM004 -- validated read-only MCP tool arguments
        if name not in {"minecraft_status", "minecraft_inspect_block", "minecraft_observe"}:
            raise ValueError(f"Reconciliation requires a read-only body operation: {name}")
        attempt = 0
        while True:
            attempt += 1
            try:
                reading = self.transport.fenced_call(name, arguments, lease)
                result = reading["result"]
                if reading["ok"] or not isinstance(result, dict) or result.get("reason") not in {"not_connected", "not_spawned"}:
                    return reading
                reason = str(result["reason"])
            except BodyLeaseLost:
                raise
            except TaskServiceError as error:
                if self.shutdown.is_set():
                    raise
                reason = str(error)
            logging.getLogger(__name__).warning("Minecraft %s read %d for %s: %s", name, attempt, lease.owner, reason)
            if self.shutdown.wait(min(8.0, float(attempt))):
                raise TaskServiceError(f"Shutdown interrupted the {name} read for {lease.owner}: {reason}")

    def interrupt_command(self, run_id: str, lease: BodyEpoch) -> None:
        try:
            stopped = self.transport.fenced_call("minecraft_stop", {"scope": "both"}, lease)
            if stopped["ok"]:
                return
            result = stopped["result"]
        except BodyLeaseLost:
            raise
        except TaskServiceError:
            logging.getLogger(__name__).warning("Stop delivery uncertain for %s. Checking the worker.", run_id)
        else:
            if not isinstance(result, dict) or result.get("reason") != "stop_pending":
                raise TaskServiceError(f"Minecraft stop unconfirmed for {run_id}: {result}")
        while True:
            status = self.read_for_reconciliation("minecraft_status", {}, lease)
            if not status["ok"]:
                raise TaskServiceError(f"Cannot reconcile the pending stop for {run_id}: {status['result']}")
            command = BodyCommandStatus.model_validate(status["result"])
            if command.active_command is None:
                return
            if not command.cancellation_requested:
                # The server confirmed an active command with no pending interrupt.
                try:
                    self.transport.fenced_call("minecraft_stop", {"scope": "both"}, lease)
                except BodyLeaseLost:
                    raise
                except TaskServiceError:
                    logging.getLogger(__name__).warning("Stop delivery uncertain for %s. Checking again.", run_id)
            logging.getLogger(__name__).info("Waiting for %s to stop for run %s", command.active_command, run_id)
            if self.shutdown.wait(0.25):
                raise TaskServiceError(f"Shutdown interrupted confirmation of {command.active_command} for {run_id}.")

    def stop(self, run_id: str, epoch: int, artifact: Path) -> StopObservation:
        path = artifact / f"body-stop-{epoch}.json"
        with self.lock:
            if path.is_file():
                return StopObservation.model_validate_json(path.read_bytes())
            token = self.active_token(run_id)
            if token is None or token.epoch != epoch:
                raise TaskServiceError(f"Body epoch {epoch} ended without confirmed stop evidence.")
            self.interrupt_command(run_id, token)
            with self.leases.command(self.endpoint):
                acknowledged = datetime.now(timezone.utc)
                reconciliation = self.inspect_uncertain_effects(artifact, token)
                final = self.read_for_reconciliation("minecraft_observe", {"include_image": False}, token)  # pm-lint: allow PM005 -- read-only MCP tool arguments
                if not final["ok"]:
                    raise TaskServiceError(f"Final Minecraft observation unavailable for {run_id}.")
                reading = BodyReading.capture(observed_at=datetime.fromisoformat(final["observed_at"]),
                                              observation=WorldObservation.model_validate(final["result"]))
                ground = asyncio.run(self.transport.inspect_ground(reading.observation, token))
            receipt = StopObservation(run_id=run_id, epoch=epoch, acknowledged_at=acknowledged, reading=reading,
                                      uncertain_effects=tuple(reconciliation), ground=ground)
            atomic_json(path, receipt.model_dump(mode="json"))
            return receipt
