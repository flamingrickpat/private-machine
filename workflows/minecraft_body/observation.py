"""Offer a read-only observation to speech when this companion has a Minecraft body.

The scoped MCP service owns the Minecraft wire format. It returns an ordinary
uncommitted episode, so speech receives the same tagged record as memory would.
Only an accepted utterance can commit the reading to the exchange's scope.
"""
from __future__ import annotations

import asyncio
import base64
import json
from dataclasses import dataclass
from typing import TYPE_CHECKING

from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from fastmcp.tools import ToolResult
from mcp.types import TextContent

from pm.constants import MINECRAFT_MCP_SERVER
from pm.host.durable_files import BodyBusy
from pm.records.base import Provenance
from pm.records.enums import SourceKind
from pm.records.media import MediaProvenance, attach_images, image_from_bytes
from pm.records.world_records import BodyEpisodeRecord
from workflows.dialogue_assistant.schemas import (
    AssistantFunctionCall,
    AssistantToolCall,
    ObservationFailure,
    ObservationMetadata,
    ToolDescriptor,
)
from workflows.main_cognition.schemas import ActionRequest
from workflows.minecraft_body.mcp_client import (
    BODY_TOOL,
    MinecraftToolReply,
    MinecraftTransport,
)
from workflows.minecraft_body.world_text import (
    ImageObservation,
    WorldObservation,
    render_world_observation,
)
from workflows.public_speech.body_status import idle_body_receipt

if TYPE_CHECKING:
    from pm.memory.store import MemoryStore


def observation_record(result: MinecraftToolReply, reading: str, *, include_image: bool) -> BodyEpisodeRecord:
    """Keep the server capture time separate from the record's simulated world time."""
    episode = BodyEpisodeRecord(body_id="body", content=reading, outcome="observed",
        provenance=Provenance(source_kind=SourceKind.Workflow, source_ref=BODY_TOOL), metadata={"kind": "episode"})
    if not include_image:
        return episode
    observation = ImageObservation.model_validate(result["result"])
    capture = observation.image
    if capture is None or len(result["images"]) != 1:
        episode.content += "\nThe camera did not supply an identified still. Only the measured readings are available."
        return episode
    block = result["images"][0]
    stamp = capture.captured_at.isoformat()
    episode.metadata["body_session"] = observation.body_session
    episode.evidence.update(frame_id=capture.frame_id, captured_at=stamp, received_at=result["observed_at"])
    image = image_from_bytes(base64.b64decode(block["base64"], validate=True), block["media_type"],
        provenance=MediaProvenance(source="tool", server=MINECRAFT_MCP_SERVER, tool=BODY_TOOL, created_at=stamp))
    direction = f", {observation.direction}" if observation.direction else ""
    caption = f"Minecraft still captured at {stamp} (server time){direction}. One still cannot establish motion."
    tag, = attach_images(episode.metadata, [image])
    episode.content = f"{reading}\n{caption} {tag}"
    return episode


@dataclass(frozen=True, slots=True)
class MinecraftObservation:
    transport: MinecraftTransport

    def descriptor(self) -> ToolDescriptor:
        return ToolDescriptor(name=BODY_TOOL, read_only=True,
            description="Read current Minecraft inventory, position, and vitals. Request include_image for a visual "
                        "question about the current view, or include_ground for a block check. Starts no task.",
            parameters={"type": "object", "properties": {"include_image": {"type": "boolean", "default": False},
                                                         "include_ground": {"type": "boolean", "default": False}}})

    def server(self) -> FastMCP:
        """FastMCP owns the scoped listener for one speech invocation."""
        body = FastMCP("assistant_body")
        body.tool(name=BODY_TOOL)(self.observe)
        return body

    def initial_read(self, request: ActionRequest, ghost: MemoryStore) -> AssistantToolCall | None:
        """An idle status request gets one reading. No further tools are needed to reply."""
        read = request.arguments.minecraft_read
        if not read:
            return None
        if request.action_origin == "task_reply":
            receipt = request.task_receipt
            if (receipt is None or receipt.status_source_id is None or len(request.stimuli) != 1
                    or request.stimuli[0].knoxel_id != receipt.status_source_id):
                raise ValueError("A direct body observation requires its own status exchange.")
            request.task_receipt = idle_body_receipt(ghost, receipt.status_source_id)
        # State includes surroundings. The forced read is the only chance to
        # look before speaking, while an inventory-only read needs no pixels.
        arguments = json.dumps({"include_image": read == "state", "include_ground": True})
        return AssistantToolCall(id="body-observation", function=AssistantFunctionCall(name=BODY_TOOL, arguments=arguments))

    async def observe(self, include_image: bool = False, include_ground: bool = False) -> ToolResult:
        """Measure under the body lease. Never move or start a worker task."""
        try:
            async with self.transport.leases.observation(self.transport.settings.endpoint, wait_seconds=1.5):
                async with asyncio.timeout(5):
                    result = await self.transport.call_async(BODY_TOOL, {"include_image": include_image})  # pm-lint: allow PM005 -- MCP tool arguments
                    if not result["ok"]:
                        raise ToolError("The live body did not return a reading.")
                    world = WorldObservation.model_validate(result["result"])
                    reading = (f"Fresh Minecraft observation at {result['observed_at']}\n"
                               + render_world_observation(world, include_area_counts=not include_ground))
                    if include_ground:
                        reading += "\n" + world.ground_description(await self.transport.inspect_ground(world))
        except BodyBusy:
            failure = ObservationFailure(observation_failure="busy")
        except TimeoutError:
            failure = ObservationFailure(observation_failure="timeout")
        else:
            metadata = ObservationMetadata(episode=observation_record(result, reading, include_image=include_image))
            return ToolResult(content=[TextContent(type="text", text=metadata.text)],
                              meta=metadata.model_dump(mode="json"))  # pm-lint: allow PM007 -- scoped MCP observation metadata
        return ToolResult(content=[TextContent(type="text", text=failure.text)], is_error=True,
                          meta=failure.model_dump(mode="json"))  # pm-lint: allow PM007 -- scoped MCP failure code
