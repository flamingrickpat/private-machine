"""Module-level tool factory for Assistant dialogue.

The application supplies one lazily-activated model, one managed-run
supervisor, and the scoped MemoryStore tools. The same management functions are
registered on the scoped MCP server supplied by ``mcp_services_factory``, so
the role can call them over MCP or directly with one implementation.
"""
from __future__ import annotations

import asyncio
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from fastmcp import FastMCP
from pm_workflows.working_target import WorkingEnvironment
from pydantic import JsonValue

from pm import vclock
from pm.bus.envelopes import Envelope
from pm.context_render.turns import Role
from pm.host.mcp_listeners import McpServerDescriptor
from pm.memory.bash_view import MemoryBashEnvironment
from pm.memory.store_tools import build_mcp
from pm.memory.write_batch import WriteBatch
from pm.runs.management_api import management_mcp
from workflows.dialogue_assistant.runtime import AssistantRuntime
from workflows.dialogue_assistant.schemas import (
    AssistantMessage,
    AssistantReport,
    AssistantRequest,
    McpEndpoint,
)
from workflows.dialogue_assistant.steps import (
    ToolExecutionError,
    load_prompts,
    unsupported_management_claims,
)
from workflows.dialogue_assistant.tools import reply_tools
from workflows.main_cognition.schemas import ActionRequest
from workflows.minecraft_body.mcp_client import MinecraftTransport
from workflows.minecraft_body.world_text import (
    WorldObservation,
    render_world_observation,
)
from workflows.public_speech.body_status import idle_body_receipt
from workflows.public_speech.public_context import (
    DialogueTurn,
    PromptNames,
    PublicContext,
    ability_lines,
    order_dialogue,
    time_lines,
)
from workflows.public_speech.public_dialogue import PublicDialogue
from workflows.public_speech.publication import retire_obsolete_minecraft_reply

if TYPE_CHECKING:
    from pm.runs.supervisor import ManagedRunSupervisor


def task_reply_history(context: PublicContext) -> list[DialogueTurn]:
    """Read the scoped public exchange already frozen for this task's publication.

    A status request can have no shards. An admission can carry shards from
    before the latest conversation. The situation already tracks revisions
    of the partner's recent public turns. Stop before the original request
    so a later acknowledgment or unrelated question cannot precede it.
    """
    guidance = context.situational_guidance
    if not context.stimulus_user_ids or guidance is None or guidance.partner is None:
        return []
    if guidance.partner.name != context.partner_name:
        # An unresolved agent must not inherit the default user's conversation.
        return []
    first_input = min(context.stimulus_user_ids)
    history = [
        DialogueTurn(
            speaker=source.source,
            text=source.text,
            knoxel_id=source.record_id,
            timestamp=source.occurred_at_utc.isoformat(),
        )
        for source in guidance.partner.recent_dialogue
        if source.record_id < first_input
        and source.text.strip()
        and source.source in {context.companion_name, context.partner_name}
    ]
    return order_dialogue(history)


@dataclass(frozen=True, slots=True)
class AssistantMcpServices:
    supervisor: ManagedRunSupervisor
    transport: MinecraftTransport | None

    async def observe_minecraft(self, include_image: bool = False, include_ground: bool = False) -> JsonValue:
        if self.transport is None:
            raise ToolExecutionError("No Minecraft body is configured for this character.")
        with self.transport.leases.command(self.transport.settings.endpoint, wait=not include_ground):
            try:
                async with asyncio.timeout(5 if include_ground else None):
                    result = await self.transport.call_async("minecraft_observe", {"include_image": False})  # pm-lint: allow PM005 -- MCP observation arguments
            except TimeoutError as error:
                raise ToolExecutionError("The live body read timed out. Current state is unconfirmed.") from error
            if not result["ok"]:
                raise ToolExecutionError(f"Minecraft observation failed: {result['result']}")
            if include_ground:
                world = WorldObservation.model_validate(result["result"])
                ground = await self.transport.inspect_ground(world)
                return (f"Fresh Minecraft observation at {result['observed_at']}\n"
                        + render_world_observation(world, include_area_counts=False) + "\n"
                        + world.ground_description(ground))
            return result["result"]

    def services(self, environment: WorkingEnvironment) -> dict[str, FastMCP]:
        if not isinstance(environment, MemoryBashEnvironment):
            raise TypeError("Assistant tools require the invocation's frozen memory environment.")
        body = FastMCP("assistant_body")
        body.tool(name="minecraft_observe")(self.observe_minecraft)
        return {"workflow_management": management_mcp(self.supervisor),
                "ghost": build_mcp(environment), "body": body}


class AssistantDialogue(PublicDialogue):
    """Real Assistant dialogue. Tool-capable session with a separate contract.

    It accepts typed actions targeting ``dialogue_assistant``. On an accepted
    reply it commits one public dialogue feature and publishes
    ``dialogue.reply``. A management claim without an executed tool receipt is
    rejected instead of committed.
    """

    DATA_TOPICS = frozenset({"action.request"})
    WORKFLOW_NAME = "dialogue_assistant"

    def create_runtime(self, environment: WorkingEnvironment, proposal_batch: WriteBatch | None,
                       descriptors: dict[str, McpServerDescriptor] | None) -> AssistantRuntime:
        base = super().create_runtime(environment, proposal_batch, None)
        endpoints = tuple(McpEndpoint(url=descriptor["url"], type=descriptor["type"])
                          for descriptor in descriptors.values()) if descriptors is not None else ()
        return AssistantRuntime(environment=base.environment, stop_event=base.stop_event, tools=base.tools,
            propagate_python_errors=base.propagate_python_errors, agent_model=base.agent_model,
            child_factory=base.child_factory, classification_models=base.classification_models,
            classification_session=base.classification_session, model_session=base.model_session,
            embedding_service=base.embedding_service, managed_boundary=base.managed_boundary,
            tool_call_config=base.tool_call_config, memory_store=base.memory_store,
            memory_context=base.memory_context, mcp_endpoints=endpoints)

    def accepts(self, envelope: Envelope) -> bool:
        if envelope.topic == "user.input" and envelope.kind == "data":
            return self._composing_reply
        if envelope.topic == "action.request" and envelope.kind == "data":
            return envelope.target in {None, self.module_id, self.WORKFLOW_NAME}
        return super().accepts(envelope)

    def deliver(self, envelope: Envelope) -> None:
        """Stop retries for obsolete game speech without interrupting any tool execution."""
        if self._composing_reply and envelope.topic in {"user.input", "action.request"}:
            assert self.ghost is not None
            with self.ghost.lock:
                context = self._public_context
                if (self._composing_reply and not self._reply_committed and context is not None
                        and context.action_origin == "task_reply" and context.stimulus_user_ids):
                    receipt = context.task_receipt
                    source = receipt.report_source_id if receipt is not None else None
                    reason = retire_obsolete_minecraft_reply(self.ghost, receipt, action_id=context.action_schema_id,
                        source_id=source or context.stimulus_user_ids[-1], control=self.cognitive_control)
                    if reason:
                        self._interrupted_task_reason = reason
                        self.run_stop.set()
        if envelope.topic != "user.input":
            super().deliver(envelope)

    def prepare_input(self, batch: list[Envelope]) -> dict[str, object]:
        """Build the typed Assistant request from the typed action request.

        A cycle supplies its own transcript. Task receipts use the frozen
        partner conversation up to the request being answered. A terminal
        receipt requests a report of existing work, with no tool grant.
        """
        assert self.ghost is not None
        action_request = ActionRequest.model_validate(batch[0].payload)
        action = (self.ghost.get_knoxel_by_id(action_request.knoxel_id)
                  if action_request.knoxel_id is not None else None)
        intent = str(action.content) if action is not None else action_request.content
        if action_request.arguments.minecraft_read and action_request.action_origin == "task_reply":
            receipt = action_request.task_receipt
            if (receipt is None or receipt.status_source_id is None or len(action_request.stimuli) != 1
                    or action_request.stimuli[0].knoxel_id != receipt.status_source_id):
                raise ValueError("A direct body observation requires its own status exchange.")
            action_request.task_receipt = idle_body_receipt(self.ghost, receipt.status_source_id)
        current_lines, planned, public = self.prepare_reply(action_request)
        current = "\n".join(item.text for item in current_lines)
        history = task_reply_history(public) if public.action_origin == "task_reply" else planned.dialogue
        task_receipt = action_request.task_receipt
        # Receipt replies render the accepted evidence. Re-reading a run can
        # return its entire event history and does not prove any further work.
        if action_request.arguments.minecraft_read:
            tools = [tool for tool in reply_tools(terminal_receipt=True) if tool.name == "minecraft_observe"]
        elif action_request.action_origin == "task_reply":
            tools = []
        else:
            tools = reply_tools(terminal_receipt=task_receipt is not None)
        names = PromptNames(self.ghost.get_companion_name(), public.partner_name)
        request = AssistantRequest(
            task_result_supplied=task_receipt is not None,
            companion_name=self.ghost.get_companion_name(),
            partner_name=public.partner_name,
            character_card=self.ghost.get_simple_character_story_block(),
            abilities="\n".join(ability_lines(public)),
            time="\n".join(time_lines(vclock.utcnow().isoformat(), history, load_prompts(), names)),
            feelings=public.feelings,
            prior_dialogue=self._prior_dialogue(current, history, public),
            current_user_message=current,
            memories=public.memories,
            workspace=public.workspace,
            tools=tools,
            tool_grant=[tool.name for tool in tools],
            selected_action=intent,
            public_context=public,
            minecraft_read=action_request.arguments.minecraft_read,
        )
        from pm.records.media import IMAGE_TAG, RecordImage
        texts = [request.current_user_message, request.workspace, request.selected_action]
        texts.extend(item.text for item in public.evidence)
        texts.extend(public.memories)
        if public.temporal_history is not None:
            texts.extend(item.content for item in public.temporal_history.items)
        texts.extend(public.goals)
        texts.extend(item.text for item in history)
        images: list[RecordImage] = []
        image_ids = sorted({match.group(1) for text in texts for match in IMAGE_TAG.finditer(text)})
        for image_id in image_ids:
            image = self.ghost.find_image(image_id)
            if image is None:
                raise ValueError(f"Prompt references missing image {image_id}.")
            images.append(image.model_copy(deep=True))
        request.images = tuple(images)
        return request.model_dump(mode="json")

    @staticmethod
    def _prior_dialogue(current: str, turns: Sequence[DialogueTurn],
                        public: PublicContext) -> list[AssistantMessage]:
        """Turn the speech of the transcript into user and assistant chat messages.

        A line of the partner becomes a user message. A line of the companion
        becomes an assistant message. Private thoughts stay out.
        """
        turns = [turn for turn in turns if turn.kind == "speech"]
        messages: list[AssistantMessage] = []
        for index, turn in enumerate(turns):
            is_last = index == len(turns) - 1
            # Task history already excludes current inputs by ID. An earlier
            # turn with the same words is still a distinct event.
            if (public.action_origin != "task_reply" and is_last
                    and turn.speaker == public.partner_name and turn.text == current):
                continue
            role = Role.Assistant if turn.speaker == public.companion_name else Role.User
            messages.append(AssistantMessage(role=role, content=turn.text))
        return messages

    def publish_output(self, report: dict[str, object], batch: list[Envelope]) -> None:
        parsed = AssistantReport.model_validate(report)
        assert self._public_context is not None
        unsupported = (unsupported_management_claims(parsed.final_text, parsed.tool_receipts)
                       if not bool(self._public_context.task_receipt) else [])
        if not parsed.accepted or unsupported:
            reason = parsed.rejection_reason or (
                "unsupported management claim: " + ", ".join(unsupported)
            )
            self.reject_reply(batch, reason)
            return
        review = parsed.speech_review
        self.accept_reply(parsed.final_text, batch,
                          tool_receipts=[item.model_dump(mode="json") for item in parsed.tool_receipts],
                          review_reason=parsed.review_reason,
                          review_judgment=review.judgment if review is not None else "")
