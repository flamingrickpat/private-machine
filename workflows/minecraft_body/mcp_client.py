"""Transport for a configured Minecraft MCP endpoint.

The companion shares one transport across body workflows, polling and dialogue.
It records the time of successful observations and invalidates cached body state
when the live server reports a change of life or a connection failure.
"""
from __future__ import annotations

from datetime import UTC, datetime
from threading import RLock
from workflows.minecraft_body.world_text import BodyReading, InspectedBlock, WorldObservation

import asyncio
import logging
from contextlib import asynccontextmanager
from collections.abc import AsyncGenerator
from typing import TypedDict
from workflows.minecraft_body.lease import BodyEpoch, BodyReservation, BODY_LEASES, BodyLeases
from fastmcp import Client
from fastmcp.client.transports import StreamableHttpTransport
from fastmcp.exceptions import ToolError
from mcp.types import ContentBlock, ImageContent
from pydantic import BaseModel, ConfigDict, Field, JsonValue, TypeAdapter
from workflows.minecraft_body.planning_prompt import MinecraftActionTool

import httpx
from pm.constants import MINECRAFT_REQUEST_SECONDS
from pm.runs.errors import TaskServiceError
from pm.llm.stage_model import LazyStageModel
from pm.llm.session import ModelSession

DEFAULT_MCP_URL = "http://127.0.0.1:6767/mcp"
MCP_REQUEST_TIMEOUT_SECONDS = MINECRAFT_REQUEST_SECONDS
#: A Minecraft body endpoint must offer this direct read tool. The server
#: exposes its body actions under their real names; ``minecraft_call`` is the
#: local wrapper, not a remote tool. Another MCP server on the same port does
#: not pass the startup check.
BODY_TOOL = "minecraft_observe"


class BodyLeaseLost(TaskServiceError):
    """The MCP server no longer recognizes the command's lease."""


@asynccontextmanager
async def _client(mcp_url: str, *, headers: dict[str, str] | None = None, timeout: float = MCP_REQUEST_TIMEOUT_SECONDS) -> AsyncGenerator[Client[StreamableHttpTransport], None]:
    """Translate transport failure without hiding cancellation or logic errors.

    FastMCP wraps connection errors in RuntimeError. Keep the upstream cause
    for diagnostics. A lost response cannot establish the command's outcome.
    """
    try:
        async with Client(StreamableHttpTransport(mcp_url, headers=headers), timeout=timeout) as client:
            yield client
    except (httpx.TransportError, TimeoutError) as error:
        raise TaskServiceError("Minecraft transport failed. The task outcome is unverified.") from error
    except RuntimeError as error:
        if not isinstance(error.__cause__, (httpx.TransportError, TimeoutError)):
            raise
        raise TaskServiceError("Minecraft connection failed. The task outcome is unverified.") from error



class MinecraftImageWire(TypedDict):
    media_type: str
    base64: str


class MinecraftToolReply(TypedDict):
    tool: str
    arguments: dict[str, JsonValue]
    ok: bool
    result: JsonValue
    images: list[MinecraftImageWire]
    observed_at: str


def _extract_images(content: list[ContentBlock]) -> list[MinecraftImageWire]:
    images: list[MinecraftImageWire] = []
    for block in content:
        if isinstance(block, ImageContent):
            images.append(MinecraftImageWire(media_type=block.mime_type, base64=block.data))
    return images


def probe_body(mcp_url: str, *, timeout_seconds: float = 5.0) -> list[str]:
    """Return the tool names of the Minecraft body at ``mcp_url``, or raise.

    The assembly calls this once at startup, before any module thread runs.
    The check runs the real MCP handshake and lists tools, so a port that
    answers with something else fails too. ``TaskServiceError`` names the
    endpoint and says what to do, so a wrong ``mcp_url`` is not mistaken for a
    model or task failure later in the session.
    """
    transport = MinecraftTransport(MinecraftTransportSettings(endpoint=mcp_url), None)
    return list(transport.probe(timeout_seconds))


class MinecraftTransportSettings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    endpoint: str = DEFAULT_MCP_URL
    request_timeout_seconds: int = MCP_REQUEST_TIMEOUT_SECONDS
    worker_images: bool = True


class BodyCallSettings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    epoch: BodyEpoch | None = None


class MinecraftAvatarIdentity(BaseModel):
    username: str = Field(min_length=1, description="Minecraft username assigned to this MCP body.")


class MinecraftTransport:
    def __init__(self, settings: MinecraftTransportSettings, model: LazyStageModel | None,
                 *, leases: BodyLeases = BODY_LEASES) -> None:
        self.settings = settings
        self.leases: BodyLeases = leases
        self.planner = MinecraftPlanner(model)
        self.headers: dict[str, str] = {}
        self.read_lock = RLock()
        self.latest: BodyReading | None = None
        self.view_changed_at: datetime | None = None
        self.connected: bool | None = None
        self.tools: tuple[str, ...] = ()
        self.avatar_identity: MinecraftAvatarIdentity | None = None


    async def call_async(self, name: str, arguments: dict[str, JsonValue], settings: BodyCallSettings = BodyCallSettings()) -> MinecraftToolReply:
        try:
            async with _client(self.settings.endpoint, headers=self.headers, timeout=self.settings.request_timeout_seconds) as client:
                dispatch_name = name
                dispatch_arguments = arguments
                token = settings.epoch
                if token is not None:
                    dispatch_name = "minecraft_body_call"
                    dispatch_arguments = {"owner": token.owner, "epoch": token.epoch, "session": token.session,
                        "tool": name, "arguments": arguments}
                try:
                    result = await client.call_tool(dispatch_name, dispatch_arguments)
                except ToolError as error:
                    if token is not None or name == "minecraft_body_release":
                        if str(error).endswith("Stale Minecraft body epoch."):
                            raise BodyLeaseLost(f"Minecraft rejected the lease during {name}: {error}") from error
                    raise
                # FastMCP can decode data into a generated result class. The
                # structured wire payload is the JSON object the body consumes.
                data = TypeAdapter[dict[str, JsonValue]](dict[str, JsonValue]).validate_python(
                    result.structured_content if result.structured_content is not None else result.data)
                observed_at = datetime.now(UTC)
                with self.read_lock:
                    prior = self.latest
                    if name.startswith(("minecraft_walk_", "minecraft_look_")) or name in {
                            "minecraft_respawn", "minecraft_rotate", "minecraft_disconnect", "minecraft_fine_control",
                            "minecraft_pillar_up", "minecraft_smelt_item", "minecraft_mine_vein", "minecraft_harvest_tree"}:
                        # Even an interrupted walk can change position.
                        self.view_changed_at = observed_at
                    if data.get("reason") in {"not_connected", "not_spawned"} or name == "minecraft_disconnect" and data["ok"]:
                        self.connected = False
                        self.latest = None
                    elif name != BODY_TOOL and self.latest is not None:
                        previous = self.latest.observation
                        if (data.get("death_count_after", previous.death_count) != previous.death_count
                                or data.get("body_session", previous.body_session) != previous.body_session
                                or data.get("died") is True or data.get("respawned") is True
                                or name == "minecraft_respawn" and data["ok"]):
                            self.latest = None
                    elif name == BODY_TOOL and data["ok"]:
                        self.latest = BodyReading.capture(observed_at=observed_at,
                                                          observation=WorldObservation.model_validate(data))
                        self.connected = True
                    if prior is not None and (self.latest is None
                            or prior.observation.camera != self.latest.observation.camera
                            or prior.observation.body_session != self.latest.observation.body_session
                            or prior.observation.player.life_id != self.latest.observation.player.life_id
                            or prior.observation.death_count != self.latest.observation.death_count):
                        self.view_changed_at = observed_at
                return {"tool": name, "arguments": arguments, "ok": not result.is_error and data["ok"] is True,
                    "result": data, "images": _extract_images(result.content), "observed_at": observed_at.isoformat()}
        except TaskServiceError:
            with self.read_lock:
                self.latest = None
                self.view_changed_at = datetime.now(UTC)
                self.connected = None
            raise

    async def inspect_ground(self, world: WorldObservation, epoch: BodyEpoch | None = None) -> InspectedBlock | None:
        """Resolve missing floor evidence under the caller's command lock. Never move or retry."""
        cell = world.cell_below()
        if "minecraft_inspect_block" not in self.tools or any(block.nearest == cell for block in world.nearby_blocks):
            return None
        try:
            arguments: dict[str, JsonValue] = {"position": {"x": cell.x, "y": cell.y, "z": cell.z}}  # pm-lint: allow PM004 -- MCP tool arguments
            # A stalled extra read must not hold an already measured stop
            # for the much longer movement or construction deadline.
            async with asyncio.timeout(3):
                result = await self.call_async("minecraft_inspect_block", arguments, BodyCallSettings(epoch=epoch))  # pm-lint: allow PM005 -- serialized MCP tool arguments
        except (TaskServiceError, ToolError, TimeoutError) as error:
            logging.getLogger(__name__).warning("Could not check the block below the observed feet: %s", error)
            return None
        if not result["ok"]:
            return None
        block = InspectedBlock.model_validate(result["result"])
        return block if block.position == cell else None

    def call(self, name: str, arguments: dict[str, JsonValue]) -> MinecraftToolReply:
        return asyncio.run(self.call_async(name, arguments))

    def fenced_call(self, name: str, arguments: dict[str, JsonValue], token: BodyEpoch) -> MinecraftToolReply:
        return asyncio.run(self.call_async(name, arguments, BodyCallSettings(epoch=token)))

    def claim(self, reservation: BodyReservation) -> BodyEpoch:
        """Ask the server to allocate an epoch after its active command finishes."""
        try:
            claim = self.call("minecraft_body_claim", {"owner": reservation.owner, "session": reservation.session})  # pm-lint: allow PM005 -- MCP tool arguments
        except ToolError as error:
            raise TaskServiceError(f"Minecraft body claim failed for {reservation.owner}: {error}") from error
        if not claim["ok"]:
            raise TaskServiceError(f"Minecraft body claim failed for {reservation.owner}: {claim['result']}")
        token = BodyEpoch.model_validate(claim["result"])
        if token.owner != reservation.owner or token.session != reservation.session:
            raise ValueError(f"Minecraft returned a claim for a different session: {token}")
        reservation.token = token
        return token

    def release(self, token: BodyEpoch) -> None:
        release = self.call("minecraft_body_release", {"owner": token.owner, "epoch": token.epoch, "session": token.session})  # pm-lint: allow PM005 -- MCP tool arguments
        if not release["ok"]:
            raise TaskServiceError(f"Minecraft release unconfirmed for {token.owner}: {release['result']}")

    def probe(self, timeout_seconds: float) -> tuple[str, ...]:
        try:
            return asyncio.run(self.probe_endpoint(timeout_seconds))
        except TaskServiceError as error:
            raise TaskServiceError(f"Could not probe Minecraft body at {self.settings.endpoint}: {error}") from error

    async def probe_endpoint(self, timeout_seconds: float) -> tuple[str, ...]:
        """Read the assigned player name and tools together on the startup MCP connection."""
        async with _client(self.settings.endpoint, headers=self.headers, timeout=timeout_seconds) as client:
            names = tuple(tool.name for tool in await client.list_tools())
            if BODY_TOOL not in names:
                raise TaskServiceError(f"{self.settings.endpoint} offers no {BODY_TOOL} tool.")
            avatar = None
            if "minecraft_info" in names:
                info = await client.call_tool("minecraft_info", {})
                avatar = MinecraftAvatarIdentity.model_validate(info.structured_content)
            with self.read_lock:
                self.avatar_identity = avatar
                self.tools = names
            return names

    async def list_tools_async(self, timeout_seconds: float | None = None) -> list[str]:
        timeout = self.settings.request_timeout_seconds if timeout_seconds is None else timeout_seconds
        async with _client(self.settings.endpoint, headers=self.headers, timeout=timeout) as client:
            return [tool.name for tool in await client.list_tools()]

    def list_tools(self) -> list[str]:
        return asyncio.run(self.list_tools_async())

    async def tool_schemas_async(self) -> tuple[MinecraftActionTool, ...]:
        # MCP advertises an open JSON Schema for each tool at this wire boundary.
        schema: TypeAdapter[dict[str, JsonValue]] = TypeAdapter(dict[str, JsonValue])  # pm-lint: allow PM004 -- MCP JSON Schema
        async with _client(self.settings.endpoint, headers=self.headers, timeout=self.settings.request_timeout_seconds) as client:
            return tuple(MinecraftActionTool(name=tool.name, description=tool.description,
                parameters=schema.validate_python(tool.input_schema))
                for tool in await client.list_tools() if not tool.name.startswith("minecraft_body_")
                and tool.name not in {"minecraft_connect", "minecraft_disconnect", "minecraft_execute_typescript", "minecraft_suicide"})

    def tool_schemas(self) -> tuple[MinecraftActionTool, ...]:
        return asyncio.run(self.tool_schemas_async())

    def tool_schema_wire(self) -> list[dict[str, JsonValue]]:
        return [tool.model_dump(mode="json") for tool in self.tool_schemas()]


class MinecraftPlanner:
    def __init__(self, model: LazyStageModel | None) -> None:
        self.model = model

    def choose_action(self, observation: str, allowed_tools: tuple[MinecraftActionTool, ...], goal: str) -> str:
        from workflows.minecraft_body.planning_prompt import MinecraftActionRenderInput, render_minecraft_action
        from pm.llm.generation import GenerationSettings
        if self.model is None:
            raise RuntimeError("Minecraft planning needs a configured model.")
        input = MinecraftActionRenderInput(goal, observation, allowed_tools)
        session = ModelSession(self.model)
        settings = session.render_settings()
        prompt = render_minecraft_action(input, settings)
        return session.complete(prompt.turns, settings=GenerationSettings(enable_thinking=False))


__all__ = ["DEFAULT_MCP_URL", "MinecraftTransport", "MinecraftTransportSettings", "probe_body"]
