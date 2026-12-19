"""Read current domain capabilities without moving the Minecraft character."""
from __future__ import annotations

from pm import vclock
from pm.memory.observations import CameraContinuity
from workflows.minecraft_body.lease import BODY_LEASES
from workflows.minecraft_body.mcp_client import MinecraftTransport
from workflows.minecraft_body.world_text import render_world_observation

import asyncio

from datetime import datetime
from typing import TYPE_CHECKING, Literal, cast
from dataclasses import dataclass
from pydantic import BaseModel, ConfigDict, Field
from pm.records.mental_state import StateEmotions
from pm.runs.run_receipt import ACTIVE_STATES, ManagedRunReceipt
from workflows.inner_thought.request_views import CapabilityInspection

import anyio
import httpx
from mcp.shared.exceptions import McpError

if TYPE_CHECKING:
    from collections.abc import Iterable
    from pm.memory.store import MemoryStore
    from pm.runs.supervisor import ManagedRunSupervisor
    from pm.host.application import Application


def _transport_failure(error: BaseException) -> bool:
    """Recognize client transport failures without hiding programming errors."""
    if isinstance(error, BaseExceptionGroup):
        group = cast(BaseExceptionGroup[BaseException], error)
        return all(_transport_failure(item) for item in group.exceptions)
    if isinstance(error, (OSError, TimeoutError, httpx.HTTPError, McpError,
                          anyio.ClosedResourceError, anyio.BrokenResourceError, anyio.EndOfStream)):
        return True
    # FastMCP wraps closed sessions and initialization timeouts in RuntimeError.
    return isinstance(error, RuntimeError) and error.__cause__ is not None and _transport_failure(error.__cause__)


class GameplayMilestoneEvidence(BaseModel):
    observed_at: datetime
    detail: str
    evidence: str
    execution_epoch: int


class ActiveMinecraftWork(BaseModel):
    run_id: str
    state: str
    instruction: str
    milestone: GameplayMilestoneEvidence | None = None

    @classmethod
    def from_receipt(cls, receipt: ManagedRunReceipt) -> ActiveMinecraftWork:
        result = cls(run_id=receipt.run_id, state=receipt.state, instruction=receipt.instructions)
        for event in reversed(receipt.events):
            message = event["message"]
            if message["event"] == "gameplay_progress" and message["execution_epoch"] == receipt.execution_epoch:
                result.milestone = GameplayMilestoneEvidence.model_validate(message)
                break
        return result


class MinecraftCapabilityState(BaseModel):
    model_config = ConfigDict(extra="forbid")
    status: Literal["unknown", "disconnected", "connected"] = "unknown"
    endpoint: str = ""
    username: str | None = None
    tools: tuple[str, ...] = ()
    visual_interpretation: bool = False
    observed_at: datetime | None = None
    error_type: str = ""
    observation_summary: str = ""
    play_observation: str = ""
    active_work: tuple[ActiveMinecraftWork, ...] = ()

    def progress_lines(self) -> list[str]:
        observation = self.play_observation or self.observation_summary
        lines = [observation] if observation else []
        for work in self.active_work:
            lines.append(f"Player request ({work.state}): {work.instruction}")
            if work.milestone is not None:
                lines.append(f"Recorded step at {work.milestone.observed_at.isoformat()}: {work.milestone.detail}")
        return lines


class CapabilityEvidenceLimit(BaseModel):
    model_config = ConfigDict(extra="forbid")
    records: int = 48
    record_characters: int = 1200
    omitted_ids: tuple[int, ...] = ()


class CapabilitySnapshot(BaseModel):
    camera: CameraContinuity | None = None
    runtime_orientation: str = ""
    model_config = ConfigDict(extra="forbid")
    text: bool = True
    persistent_memory: bool = True
    human_senses: tuple[str, ...] = ()
    human_body: bool = False
    configured: tuple[str, ...] = ()
    unavailable: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()
    managed_workflows: tuple[str, ...] = ()
    minecraft: MinecraftCapabilityState = Field(default_factory=MinecraftCapabilityState)
    implemented_emotions: tuple[str, ...] = ()
    self_model: CapabilityInspection = Field(default_factory=CapabilityInspection)
    emotion_state: StateEmotions | None = None
    evidence_limit: CapabilityEvidenceLimit = Field(default_factory=CapabilityEvidenceLimit)

    def public_authority(self) -> tuple[str, tuple[str, ...], str, str | int | None, int | None]:
        """Changes that retire a reply, independent of ordinary movement or new pictures."""
        camera = self.camera
        return (self.minecraft.status, tuple(self.minecraft.tools),
                camera.session if camera else "", camera.life if camera else None, camera.deaths if camera else None)

    def passive_body_summary(self) -> str:
        """A last dated measurement for thought, without active assignments or tool menus."""
        body = self.minecraft
        if body.status == "connected" and body.observation_summary:
            return f"Minecraft observation. {body.observation_summary}"
        if body.status == "disconnected":
            return "The Minecraft body is disconnected."
        return ""

    def body_abilities(self, name: str) -> list[str]:
        """Only describe an assigned body. Image evidence has its own record channel."""
        body = self.minecraft
        if not body.endpoint and body.status == "unknown" and not body.username:
            return []
        lines: list[str] = []
        if body.username is not None and not self.runtime_orientation:
            lines.append(f"- Your Minecraft username is {body.username}.")
        lines.append(f"- Minecraft connection right now: {body.status}.")
        if body.status == "connected":
            lines.append(f"- {name} can act inside Minecraft through connected game tools.")
            lines.append("- A connection alone does not establish an observation or completed action.")
        return lines

    def body_status(self, *, life_changed: bool) -> list[str]:
        """Keep game-specific advice with the provider that understands its measurements."""
        body = self.minecraft
        lines: list[str] = []
        if body.active_work:
            lines.extend(["Minecraft at the time of this reply", *body.progress_lines(),
                          ("Report only observed progress. Private thoughts can imagine a finished build "
                           "while the avatar is still scouting.")])
        elif body.status == "connected" and body.observation_summary:
            lines.extend(["Latest Minecraft observation", body.observation_summary,
                          "No Minecraft job is active. Use this dated reading for the current situation."])
        if life_changed:
            lines.append("Your character in Minecraft died after the scene in your earlier thoughts. "
                         "Give a brief update from the latest reading. The cause of death and the fate "
                         "of structures, creatures and dropped gear require separate observations.")
        return lines


class BodyConnection(BaseModel):
    username: str | None = None
    connected: bool = False
    spawned: bool = False
    reason: str | None = None


async def inspect_body(endpoint: str) -> MinecraftCapabilityState:
    from fastmcp import Client
    state = MinecraftCapabilityState(endpoint=endpoint, observed_at=vclock.now_aware())
    async with Client(endpoint) as client:
        state.tools = tuple(tool.name for tool in await client.list_tools())
        info = await client.call_tool("minecraft_info", {}, raise_on_error=False)
        connection = BodyConnection.model_validate(info.structured_content)
        state.username = connection.username
        if connection.reason == "not_connected" or not info.is_error:
            state.status = "connected" if connection.connected and connection.spawned else "disconnected"
        else:
            state.error_type = connection.reason or "tool_error"
    return state


def capability_snapshot(ghost: MemoryStore, workflow_names: Iterable[str],
                        endpoint: str | None = None) -> CapabilitySnapshot:
    minecraft = MinecraftCapabilityState()
    if endpoint:
        try:
            minecraft = asyncio.run(asyncio.wait_for(inspect_body(endpoint), timeout=8))
        except Exception as error:
            if not _transport_failure(error):
                raise
            minecraft = MinecraftCapabilityState(endpoint=endpoint, observed_at=vclock.now_aware(),
                                                 error_type=type(error).__name__)
    config = ghost.ghost_config
    return CapabilitySnapshot(configured=tuple(config.supported_capabilities),
        unavailable=tuple(str(item) for item in config.unsupported_capabilities),
        notes=tuple(str(item) for item in config.capability_notes),
        managed_workflows=tuple(sorted(workflow_names)), minecraft=minecraft,
        implemented_emotions=tuple(StateEmotions.model_fields))


@dataclass(frozen=True, slots=True)
class CapabilitySnapshotOwner:
    store: MemoryStore
    supervisor: ManagedRunSupervisor
    application: Application

    endpoint: str | None = None
    suites: tuple[str, ...] = ()

    transport: MinecraftTransport | None = None

    def suite_status(self, name: str) -> str:
        tools = self.supervisor.workflows.get("tool_call")
        if tools and name in tools.reserved_suites and self.endpoint:
            spec = self.supervisor.workflows.get("minecraft_project")
            if spec and spec.reservation:
                owner = spec.reservation.owner()
            else:
                leases = self.transport.leases if self.transport is not None else BODY_LEASES
                owner = leases.owner(self.endpoint)
            if owner:
                return f"{name} busy with {owner} (status, wait, yield or terminate)"
        return f"{name} available"

    def orientation(self, snapshot: CapabilitySnapshot, active: tuple[str, ...]) -> str:
        from pm.introspection.runtime_state import RuntimeSelfState, machine_identity
        body = None
        if self.endpoint:
            body = f"Minecraft avatar: {snapshot.minecraft.status}"
            if snapshot.minecraft.username is not None:
                body += f". Your Minecraft username is {snapshot.minecraft.username}"
            if snapshot.minecraft.observation_summary:
                body += ". " + snapshot.minecraft.observation_summary
        return RuntimeSelfState(machine_identity(), snapshot.configured,
            ("dialogue_story", "self_management", "focus_management", "theory_of_mind", *snapshot.managed_workflows),
            tuple(self.suite_status(name) for name in self.suites), body, active).render()

    def snapshot(self) -> CapabilitySnapshot:
        from workflows.introspection.inspection_owner import capability_inspection
        snapshot = capability_snapshot(self.store, self.supervisor.workflows)
        # A text-only launch can reopen a checkpoint from a body session.
        snapshot.camera = CameraContinuity(connected=False, session="")
        active: list[str] = []
        body_work: list[ActiveMinecraftWork] = []
        for row in self.store.read_run_receipts().values():
            if row["state"] in ACTIVE_STATES:
                # A checkpoint can retain work from a previously assigned body.
                if not self.endpoint and row["workflow_name"] in {"minecraft", "minecraft_project"}:
                    continue
                active.append(f"{row['workflow_name']} {row['run_id']} ({row['state']})")
                if self.endpoint and row["workflow_name"] in {"minecraft", "minecraft_project"}:
                    body_work.append(ActiveMinecraftWork.from_receipt(ManagedRunReceipt.from_dict(row)))
        if self.transport is not None and self.endpoint:
            with self.transport.read_lock:
                reading = self.transport.latest
                connected = self.transport.connected
                snapshot.camera = CameraContinuity(connected=connected is True,
                    session=reading.observation.body_session if reading else "",
                    life=reading.observation.player.life_id if reading else None,
                    deaths=reading.observation.death_count if reading else None,
                    changed_at=self.transport.view_changed_at)
                avatar = self.transport.avatar_identity
                play_observation = ""
                if reading is not None and body_work:
                    play_observation = (f"Observed at {reading.measurement_time.isoformat()}\n"
                                        + render_world_observation(reading.observation, include_area_counts=False))
                snapshot.minecraft = MinecraftCapabilityState(endpoint=self.endpoint, tools=self.transport.tools,
                    username=avatar.username if avatar is not None else None,
                    status="unknown" if connected is None else ("connected" if connected else "disconnected"),
                    observed_at=reading.measurement_time if reading else None,
                    observation_summary=reading.summary() if reading else "", play_observation=play_observation,
                    active_work=tuple(body_work))

        snapshot.runtime_orientation = self.orientation(snapshot, tuple(active))
        snapshot.self_model = capability_inspection(self.application.capability_overlay)
        return snapshot


__all__ = ["capability_snapshot", "CapabilitySnapshot", "CapabilitySnapshotOwner", "MinecraftCapabilityState", "CapabilityEvidenceLimit"]
