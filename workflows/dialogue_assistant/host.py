"""Module-level tool factory for Assistant dialogue.

The application supplies one lazily-activated model, one managed-run
supervisor, and the scoped MemoryStore tools. The same management functions are
registered on the scoped MCP server supplied by ``mcp_services_factory``, so
the role can call them over MCP or directly with one implementation.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from fastmcp import FastMCP
from pm_workflows.working_target import WorkingEnvironment

from pm.bus.envelopes import Envelope
from pm.context_render.turns import Role
from pm.host.mcp_listeners import McpServerDescriptor
from pm.memory.bash_view import MemoryBashEnvironment
from pm.memory.store_tools import build_mcp
from pm.memory.write_batch import WriteBatch
from pm.records.memory_records import Feature
from pm.runs.management_api import management_mcp
from workflows.dialogue_assistant.runtime import AssistantRuntime
from workflows.dialogue_assistant.schemas import (
    AssistantMessage,
    AssistantReport,
    AssistantRequest,
    AssistantToolCall,
    McpEndpoint,
    ToolDescriptor,
)
from workflows.dialogue_assistant.steps import (
    load_prompts,
    unsupported_management_claims,
)
from workflows.dialogue_assistant.tools import reply_tools
from workflows.main_cognition.schemas import ActionRequest
from workflows.public_speech.images import resolve_public_images
from workflows.public_speech.public_context import (
    DialogueTurn,
    PromptNames,
    PublicContext,
    order_dialogue,
    time_lines,
)
from workflows.public_speech.public_dialogue import PublicDialogue
from workflows.public_speech.publication import retire_obsolete_minecraft_reply

if TYPE_CHECKING:
    from pm.memory.store import MemoryStore
    from pm.runs.supervisor import ManagedRunSupervisor


def task_reply_history(context: PublicContext) -> list[DialogueTurn]:
    """Recover the request's scoped live transcript, including linked acknowledgments."""
    if context.shard_window is None:
        raise ValueError(f"Task reply at tick {context.state_tick} requires a live shard context window.")
    return [DialogueTurn(speaker=line.speaker, text=line.text, knoxel_id=line.record_id,
                         timestamp=line.timestamp.isoformat()) for line in context.shard_window.dialogue]


class ObservationProvider(Protocol):
    """Optional read-only service. Every successful read produces one uncommitted body episode."""

    def descriptor(self) -> ToolDescriptor: ...

    def server(self) -> FastMCP: ...

    def initial_read(self, request: ActionRequest, ghost: MemoryStore) -> AssistantToolCall | None: ...


@dataclass(frozen=True, slots=True)
class AssistantMcpServices:
    supervisor: ManagedRunSupervisor
    observation: ObservationProvider | None = None

    def services(self, environment: WorkingEnvironment) -> dict[str, FastMCP]:
        if not isinstance(environment, MemoryBashEnvironment):
            raise TypeError("Assistant tools require the invocation's frozen memory environment.")
        servers = {"workflow_management": management_mcp(self.supervisor), "ghost": build_mcp(environment)}
        if self.observation is not None:
            servers["observation"] = self.observation.server()
        return servers


class AssistantDialogue(PublicDialogue):
    """Real Assistant dialogue. Tool-capable session with a separate contract.

    It accepts typed actions targeting ``dialogue_assistant``. On an accepted
    reply it commits one public dialogue feature and publishes
    ``dialogue.reply``. A management claim without an executed tool receipt is
    rejected instead of committed.
    """

    DATA_TOPICS = frozenset({"action.request"})
    WORKFLOW_NAME = "dialogue_assistant"
    CONTEXT_PLAN = "assistant"

    def create_runtime(self, environment: WorkingEnvironment, proposal_batch: WriteBatch | None,
                       descriptors: dict[str, McpServerDescriptor] | None) -> AssistantRuntime:
        base = super().create_runtime(environment, proposal_batch, None)
        endpoints = tuple(McpEndpoint(url=descriptor["url"], type=descriptor["type"], provides_observations=name == "observation")
                          for name, descriptor in descriptors.items()) if descriptors is not None else ()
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

        Keep a previously answered task question beside its acknowledgment.
        A terminal receipt requests a report of existing work, with no tool grant.
        """
        assert self.ghost is not None
        action_request = ActionRequest.model_validate(batch[0].payload)
        action = (self.ghost.get_knoxel_by_id(action_request.knoxel_id)
                  if action_request.knoxel_id is not None else None)
        intent = str(action.content) if action is not None else action_request.content
        provider = self.mcp_services.observation if isinstance(self.mcp_services, AssistantMcpServices) else None
        initial = provider.initial_read(action_request, self.ghost) if provider is not None else None
        current_lines, planned, public = self.prepare_reply(action_request)
        if public.shard_window is None:
            raise ValueError(f"Assistant reply at main tick {action_request.gwt_tick} requires a live window.")
        history = task_reply_history(public) if public.action_origin == "task_reply" else planned.dialogue
        acknowledged = any(turn.knoxel_id in public.shard_window.request.dialogue_after_ids for turn in history)
        if acknowledged:
            # Put the original question where it occurred. Reminders are still
            # current input. A terminal report alone needs no new user turn.
            source_ids = {item.knoxel_id for item in action_request.stimuli}
            with self.ghost.lock:
                for item in current_lines:
                    if item.knoxel_id in source_ids:
                        source = self.ghost.get_knoxel_by_id(item.knoxel_id)
                        if not isinstance(source, Feature):
                            raise ValueError(f"Task question {item.knoxel_id} must identify a feature.")
                        history.append(DialogueTurn(speaker=public.partner_name, text=item.text, knoxel_id=source.id,
                                                    timestamp=source.timestamp_world_begin.isoformat()))
            history = order_dialogue(history)
            current_lines = [item for item in current_lines if item.knoxel_id not in source_ids]
        current = "\n".join(item.text for item in current_lines)
        current_timestamp: str | None = None
        if current_lines:
            with self.ghost.lock:
                latest = self.ghost.get_knoxel_by_id(current_lines[-1].knoxel_id)
                if not isinstance(latest, Feature):
                    raise ValueError("Current Assistant input must be an attributed dialogue feature.")
                current_timestamp = latest.timestamp_world_begin.isoformat()
        task_receipt = action_request.task_receipt
        # Receipt replies render the accepted evidence. Re-reading a run can
        # return its entire event history and does not prove any further work.
        tools: list[ToolDescriptor] = []
        if initial is None and action_request.action_origin != "task_reply":
            tools = reply_tools(terminal_receipt=task_receipt is not None)
        if provider is not None and (initial is not None or action_request.action_origin != "task_reply"):
            tools.insert(0, provider.descriptor())
        names = PromptNames(self.ghost.get_companion_name(), public.partner_name)
        request = AssistantRequest(
            task_result_supplied=task_receipt is not None,
            companion_name=self.ghost.get_companion_name(),
            partner_name=public.partner_name,
            character_card=self.ghost.get_simple_character_story_block(),
            abilities="\n".join(public.capabilities.body_abilities(public.companion_name)),
            time="\n".join(time_lines(public.writer_time().isoformat(), history, load_prompts(), names)),
            feelings=public.feelings,
            prior_dialogue=self._prior_dialogue(history, public),
            current_user_message=current, current_message_timestamp=current_timestamp, acknowledged_task=acknowledged,
            current_message_id=current_lines[0].knoxel_id if len(current_lines) == 1 else None,
            memories=public.memories,
            workspace=public.workspace,
            tools=tools,
            tool_grant=[tool.name for tool in tools],
            selected_action=intent,
            public_context=public,
            initial_observation=initial,
        )
        texts = [request.current_user_message, request.workspace, request.selected_action,
                 public.shard_window.render_thoughts(), public.shard_story]
        texts.extend(item.text for item in public.evidence)
        texts.extend(public.memories)
        if public.temporal_history is not None:
            texts.extend(item.content for item in public.temporal_history.items)
        texts.extend(public.goals)
        texts.extend(item.text for item in history)
        request.images = resolve_public_images(self.ghost, public, texts)
        return request.model_dump(mode="json")

    @staticmethod
    def _prior_dialogue(turns: Sequence[DialogueTurn],
                        public: PublicContext) -> list[AssistantMessage]:
        """Turn the speech of the transcript into user and assistant chat messages.

        A line of the partner becomes a user message. A line of the companion
        becomes an assistant message. Private thoughts stay out.
        """
        messages: list[AssistantMessage] = []
        for turn in turns:
            if turn.kind != "speech":
                continue
            if turn.speaker not in {public.companion_name, public.partner_name}:
                raise ValueError(f"Direct Assistant reply cannot adopt {turn.speaker}'s voice.")
            role = Role.Assistant if turn.speaker == public.companion_name else Role.User
            messages.append(AssistantMessage(role=role, content=turn.text, knoxel_id=turn.knoxel_id,
                                             timestamp=turn.timestamp))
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
        episode = next((item.observation for item in reversed(parsed.tool_receipts)
                        if item.succeeded and item.observation is not None), None)
        self.accept_reply(parsed.final_text, batch,
                          observation=episode,
                          tool_receipts=[item.model_dump(mode="json", exclude={"observation"}) for item in parsed.tool_receipts],
                          review_reason=parsed.review_reason,
                          possible_slip=review.possible_slip if review is not None else None,
                          review_judgment=review.judgment if review is not None else "")
