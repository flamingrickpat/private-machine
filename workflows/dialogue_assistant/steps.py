"""Assistant dialogue role.

This is a separate message contract from Story dialogue. A Python role keeps
the normal user, assistant, and tool-call structure, executes the granted
tools, appends their real results, and returns one final assistant utterance.
A denied tool never runs. A tool receipt is the only support for a claim that
a management operation happened.

One final utterance then passes an evidence review. A blocked draft returns
for correction within the configured validation budget. See ``review_and_revise``.

``build_messages`` and the tool-call parsing are pure and tested without a
kernel, model, or MemoryStore.
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from dataclasses import dataclass
from collections.abc import Sequence
from typing import Literal, TypedDict
from pm_workflows.python_role import RoleContext
from pydantic import TypeAdapter, JsonValue, ValidationError
from pm.utils.llm_validation import format_error
from pm.records.media import image_ids, image_tag, metadata_media
from pm.records.world_records import BodyEpisodeRecord
from pm.llm.completion import Completion
from pm.llm.session import ModelSession
from pm.llm.completion import AnswerAttemptsExhausted, SampleBudget
from pm.llm.generation import GenerationSettings, ToolSchema, ToolFunctionSchema
from pm.llm.role_model import role_model
from pm.context_render.turns import Turn, ToolCall, Role
from pm.context_render.prompt import RenderedPrompt
from pm.context_render.budget import SelectionReceipt

from workflows.dialogue_assistant.rendering import (AssistantPrompts, AssistantRenderInput, AssistantContinuationInput,
    select_assistant_prompt, render_assistant_continuation, assistant_transcript, assistant_image_priority)
from pm.utils import yaml_util
import httpx
from workflows.public_speech.public_context import DialogueTurn, memory_sections, task_lines, thought_direction
from workflows.public_speech.visual_guidance import picture_source, speech_vision
from workflows.public_speech.speech_text import (
    SpeechOutputError, strip_classifier_report, strip_narrator_setup, validate_public_speech,
)
from workflows.public_speech.speech_review import (
    SpeechReview, block_reason, is_blocked, review_public_draft, writer_images, writer_captions,
    select_spoken_text,
)

from workflows.dialogue_assistant.schemas import (
    AssistantMessage, AssistantToolCall, AssistantFunctionCall,
    AssistantReport,
    AssistantRequest,
    ObservationFailure,
    ObservationMetadata,
    ToolReceipt,
    McpEndpoint as McpEndpoint,
)

WORKFLOW_DIR = Path(__file__).resolve().parent

class ToolExecutionError(RuntimeError):
    """A remote tool reports failure after the request reaches its transport."""


def load_prompts(path: Path | None = None) -> AssistantPrompts:
    return TypeAdapter(AssistantPrompts).validate_python(yaml_util.safe_load((path or WORKFLOW_DIR / "prompts.yaml").read_text(encoding="utf-8")))


def _bullets(items: list[str]) -> str:
    return "\n".join(f"- {item.strip()}" for item in items if str(item).strip()) or "(none)"


def render_memories(request: AssistantRequest, prompts: AssistantPrompts) -> str:
    """Keep the original shards, private thoughts and current evidence together."""
    if request.public_context is None:
        return "## What comes back to you right now\n" + _bullets(request.memories)
    context = request.public_context
    shown = {message.knoxel_id for message in request.prior_dialogue if message.knoxel_id is not None}
    shown.update(context.stimulus_user_ids)
    if context.shard_story:
        shown.update(context.shard_story_ids)
    if context.shard_window is not None:
        shown.update(context.shard_window.source_ids)
    lanes = [section for section in prompts["memory_lanes"] if section["lane"] != "summaries"]
    blocks = memory_sections(context, lanes, exclude_ids=shown)
    if context.shard_story.strip():
        title = prompts["shards_title"].format(companion_name=request.companion_name,
                                               partner_name=request.partner_name)
        blocks.insert(0, title + "\n" + context.shard_story.strip())
    if context.shard_window is not None and context.shard_window.thoughts:
        blocks.append(context.shard_window.render_thoughts())
        blocks.append(thought_direction(context))
    return "\n\n".join(blocks) or "## What comes back to you right now\n(nothing in particular)"


def append_context(messages: list[AssistantMessage], name: Literal["get_history", "get_gwt_content"],
                   content: str) -> None:
    """Insert a completed prompt-only call without executing a tool or issuing a receipt."""
    call = AssistantToolCall(id=f"context_{name}", function=AssistantFunctionCall(name=name, arguments="{}"))
    messages.append(AssistantMessage(role=Role.Assistant, tool_calls=[call]))
    messages.append(AssistantMessage(role=Role.Tool, tool_call_id=call.id, name=name, content=content))


def build_messages(request: AssistantRequest, prompts: AssistantPrompts) -> list[AssistantMessage]:
    """Place summaries after the first user turn and current context after the conversation."""
    system = prompts["system_prompt"].format(
        companion_name=request.companion_name,
        partner_name=request.partner_name,
        abilities=request.abilities.strip() or "- Text conversation only.",
    ).strip()
    context = request.public_context
    receipt = context.task_receipt if context is not None else None
    admission = (receipt is not None and receipt.admission_only and not receipt.blocked_by_run_id
                 and not request.acknowledged_task and request.initial_observation is None)
    tasks = task_lines(context, shown_request=request.current_user_message) if context is not None else []
    tool_guidance = "Answer in ordinary speech from the supplied observations and task results."
    if request.tool_grant and request.max_tool_turns > 1 and request.initial_observation is None:
        tool_guidance = "Use a granted tool if the reply needs a fresh observation."
    gwt = prompts["gwt_template"].format(
        companion_name=request.companion_name,
        partner_name=request.partner_name,
        character_card=request.character_card.strip() or "(none)",
        time=request.time.strip() or "(unknown)",
        memories=render_memories(request, prompts),
        feelings=request.feelings.strip() or "calm, nothing strong",
        workspace=request.workspace.strip() or "(nothing in particular)",
        intent=request.selected_action.strip() or "answer in your own voice",
        tasks="\n".join(tasks) or "- No task result yet.",
        tool_guidance=tool_guidance,
        current_user_message=request.current_user_message,
    ).strip()
    if request.acknowledged_task:
        gwt += ("\n\nYou already responded to this request in the conversation above. "
                 "Give a follow-up with what you learned since that reply. "
                 "If the result changes what you said, correct yourself naturally. Do not start the task again.")
    if admission:
        gwt += ("\n\nPrivate direction. Give a quick acknowledgment in character before this task begins. "
                "One short line about what you'll try, naming the target if clear. Save observations, measurements, "
                "movement and results for later. If they also asked an independent question, answer it briefly "
                "from what you know.")

    history = ""
    if context is not None:
        lanes = [section for section in prompts["memory_lanes"] if section["lane"] == "summaries"]
        history = "\n\n".join(memory_sections(context, lanes, exclude_ids=context.shard_story_ids))
    dialogue = list(request.prior_dialogue)
    if request.current_user_message:
        dialogue.append(AssistantMessage(role=Role.User, content=request.current_user_message))
    messages = [AssistantMessage(role=Role.System, content=system)]
    history_added = False
    for message in dialogue:
        messages.append(message)
        if not history_added and message.role == Role.User:
            append_context(messages, "get_history", history or "No earlier summaries.")
            history_added = True
    append_context(messages, "get_gwt_content", gwt)
    return messages


def tool_schemas(request: AssistantRequest) -> tuple[ToolSchema, ...]:
    return tuple(ToolSchema(function=ToolFunctionSchema(name=tool.name, description=tool.description,
        parameters=tool.parameters)) for tool in request.tools)


def completion_turns(messages: Sequence[AssistantMessage]) -> list[Turn]:
    turns: list[Turn] = []
    for message in messages:
        calls = tuple(ToolCall(call.id, call.function.name, call.function.arguments) for call in message.tool_calls)
        turns.append(Turn(message.role, message.content, calls, message.tool_call_id, message.name, message.provider_state))
    return turns


def parse_completion(raw: Completion) -> AssistantMessage:
    turn = raw.turn
    calls = [AssistantToolCall(id=call.id, function=AssistantFunctionCall(name=call.name, arguments=call.arguments))
             for call in turn.tool_calls]
    return AssistantMessage(role=turn.role, content=turn.content.text, tool_calls=calls,
        tool_call_id=turn.tool_call_id, name=turn.name, provider_state=turn.provider_state)


# Management claims and the tool receipt that must support each one.
_MANAGEMENT_CLAIMS = {
    "started the task": "managed_start",
    "started a task": "managed_start",
    "started the run": "managed_start",
    "cancelled the run": "managed_terminate",
    "terminated the run": "managed_terminate",
    "stopped the task": "managed_terminate",
    "updated the instructions": "managed_update",
    "changed the instructions": "managed_update",
    "answered the question": "managed_answer",
}


def unsupported_management_claims(final_text: str, receipts: list[ToolReceipt]) -> list[str]:
    """Return management claims with no executed tool receipt behind them."""
    lowered = final_text.casefold()
    executed = {receipt.name for receipt in receipts if receipt.executed}
    unsupported: list[str] = []
    for phrase, tool in _MANAGEMENT_CLAIMS.items():
        if phrase in lowered and tool not in executed:
            unsupported.append(phrase)
    return unsupported


@dataclass(frozen=True, slots=True)
class ToolInvocation:
    name: str
    call_id: str
    arguments_json: str


@dataclass(frozen=True, slots=True)
class ToolExecutionBatch:
    receipts: tuple[ToolReceipt, ...]
    messages: tuple[AssistantMessage, ...]


@dataclass(frozen=True, slots=True)
class McpToolResult:
    text: str
    succeeded: bool
    observation: BodyEpisodeRecord | None = None


def render_mcp_result(value: JsonValue, indentation: int = 0) -> str:
    padding = "  " * indentation
    if isinstance(value, dict):
        fields: list[str] = []
        for name, content in value.items():
            label = name.replace("_", " ")
            if isinstance(content, (dict, list)):
                fields.append(f"{padding}{label}:\n{render_mcp_result(content, indentation + 1)}")
            else:
                fields.append(f"{padding}{label}: {render_mcp_result(content)}")
        return "\n".join(fields)
    if isinstance(value, list):
        return "\n".join(f"{padding}- {render_mcp_result(item, indentation + 1).lstrip()}" for item in value)
    if value is None:
        return "(none)"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


_TOOL_ARGUMENTS = TypeAdapter(dict[str, JsonValue])


async def _call_mcp(servers: Sequence[McpEndpoint], invocation: ToolInvocation) -> McpToolResult:
    from fastmcp import Client
    try:
        arguments = _TOOL_ARGUMENTS.validate_json(invocation.arguments_json)
    except ValidationError as error:
        raise ToolExecutionError(f"Tool {invocation.name!r} needs a JSON object of arguments.") from error
    for descriptor in servers:
        async with Client(descriptor.url) as client:
            tools = await client.list_tools()
            if not any(tool.name == invocation.name for tool in tools):
                continue
            # A denied action is evidence for the next utterance. Let the
            # receipt path handle MCP errors without repeating any prior tools.
            result = await client.call_tool(invocation.name, arguments, raise_on_error=False)
            if descriptor.provides_observations:
                # Never stringify a private MCP result, even on failure. Its
                # metadata holds an entire knoxel, including any original bytes.
                if result.is_error:
                    failure = ObservationFailure.model_validate(result.meta or {})
                    raise ToolExecutionError(failure.text)
                observation = ObservationMetadata.model_validate(result.meta)
                return McpToolResult(observation.text, True, observation.episode)
            if result.is_error:
                raise ToolExecutionError(f"Tool {invocation.name!r} raised: {result}")
            data = result.structured_content if result.structured_content is not None else result.data
            payload = TypeAdapter[JsonValue](JsonValue).validate_python(data)
            succeeded = not (isinstance(payload, dict) and payload.get("ok") is False)
            return McpToolResult(render_mcp_result(payload), succeeded)
    raise KeyError(invocation.name)


async def execute_tool_calls(message: AssistantMessage, request: AssistantRequest,
                             servers: Sequence[McpEndpoint]) -> ToolExecutionBatch:
    receipts: list[ToolReceipt] = []
    tool_messages: list[AssistantMessage] = []
    grant = set(request.tool_grant)
    for call in message.tool_calls:
        invocation = ToolInvocation(call.function.name, call.id, call.function.arguments)
        receipt = ToolReceipt(tool_call_id=invocation.call_id, name=invocation.name,
                              arguments_json=invocation.arguments_json, executed=False)
        try:
            if invocation.name not in grant:
                raise PermissionError(f"Tool {invocation.name!r} is not granted for this run.")
            if not servers:
                raise RuntimeError("Assistant tool execution requires its scoped MCP services.")
            result = await _call_mcp(servers, invocation)
            content = result.text
            receipt.observation = result.observation
            receipt.succeeded = result.succeeded
            receipt.transport = "mcp"
            receipt.executed = True
            receipt.result_text = content
        except (PermissionError, OSError, httpx.HTTPError, ToolExecutionError) as error:
            receipt.error = f"{type(error).__name__}: {error}"
            content = "Tool failed: " + receipt.error
        receipts.append(receipt)
        tool_messages.append(AssistantMessage(role=Role.Tool, content=content,
            tool_call_id=invocation.call_id, name=invocation.name))
    # Tool replies must stay together. Only subsequent user turns can
    # carry the attachments of these newly observed records.
    for receipt in receipts:
        if receipt.observation is None:
            continue
        ids = image_ids(receipt.observation.content)
        if not ids:
            continue
        attached = metadata_media(receipt.observation.metadata).images
        if not set(ids).issubset({image.id for image in attached}):
            raise ValueError("An observation must carry its own referenced images.")
        request.images = (*request.images, *attached)
        if request.public_context is not None:
            for image in attached:
                request.public_context.picture_sources[image.id] = picture_source(
                    receipt.observation, image, current_view=True)
        tags = " ".join(image_tag(key) for key in ids)
        tool_messages.append(AssistantMessage(role=Role.User, content=f"Observation from tool call {receipt.tool_call_id} {tags}"))
    return ToolExecutionBatch(tuple(receipts), tuple(tool_messages))


def final_public_speech(text: str, request: AssistantRequest) -> str:
    """Return one candidate utterance after the public-speech guards.

    Strip classifier headers and narrator framing before checking for tool
    protocol. An empty candidate raises ``SpeechOutputError``, so the host keeps the
    exchange pending instead of publishing an invented line.
    """
    speech = strip_classifier_report(strip_narrator_setup(text, request.partner_name))
    validate_public_speech(speech)
    if not speech:
        raise SpeechOutputError("The Assistant completion returned no public speech after its final text attempt.")
    if request.public_context and request.public_context.task_receipt:
        request.public_context.task_receipt.validate_stop_report(speech)
    return speech


def review_conversation(request: AssistantRequest) -> list[DialogueTurn]:
    """Give the reviewer the same spoken history and current request as generation.

    Tool results travel separately as receipts. Earlier task instructions stay
    attributed to their own turn instead of becoming current instructions.
    """
    turns = [DialogueTurn(speaker=request.partner_name if message.role == "user" else request.companion_name,
                          text=message.content, knoxel_id=message.knoxel_id, timestamp=message.timestamp)
             for message in request.prior_dialogue if message.role in {"user", "assistant"} and message.content.strip()]
    if request.current_user_message.strip():
        turns.append(DialogueTurn(speaker=request.partner_name, text=request.current_user_message,
                                  knoxel_id=request.current_message_id))
    return turns


def capture_assistant_continuation(session: ModelSession, input: AssistantContinuationInput) -> RenderedPrompt:
    settings = session.settings
    rendered = render_assistant_continuation(input, settings)
    return rendered


def review_and_revise(request: AssistantRequest, candidate: str, messages: list[AssistantMessage],
                      receipts: list[ToolReceipt], prompts: AssistantPrompts,
                      complete: ModelSession,
                      review_complete: ModelSession, budget: SampleBudget | None = None,
                      writer_turns: Sequence[Turn] = ()) -> tuple[str, SpeechReview | None, list[AssistantMessage]]:
    """Keep prior tool effects and give a fresh text generation only the serious director notes.

    The report trail retains rejected speech for inspection outside the writer prompt. Host
    checks for malformed public speech and unexecuted management operations also supply
    short directions. The no-tools retry uses the original transcript.
    """
    context = request.public_context
    conversation = review_conversation(request)
    receipt_payloads = tuple(item.evidence() for item in receipts)
    retained = tuple(messages)
    trail: list[AssistantMessage] = []
    text = candidate
    budget = budget if budget is not None else SampleBudget(complete.validation_attempts, used=1)
    attempts = 0
    while True:
        attempts += 1
        try:
            text = final_public_speech(text, request)
        except SpeechOutputError as error:
            reason = format_error(error)
            notes = (str(error), f"{request.companion_name} speaks directly to {request.partner_name} in character.")
        else:
            if context is None:
                return text, None, trail
            review = review_public_draft(review_complete, text, context, conversation=conversation, receipts=receipt_payloads,
                                         images=writer_images(writer_turns, request.images),
                                         captions=writer_captions(writer_turns, request.images))
            text = select_spoken_text(text, review)
            claims = [] if request.task_result_supplied else unsupported_management_claims(text, receipts)
            if is_blocked(review):
                reason = block_reason(review)
                notes = review.director_notes
            elif claims:
                reason = "unsupported management claim: " + ", ".join(claims)
                notes = ("Execution of the management action is unconfirmed.",)
            else:
                return text, review, trail
        print(f"[dialogue_assistant] Reply rejected (attempt {attempts}): {reason}", flush=True)
        if budget.exhausted:
            raise AnswerAttemptsExhausted(text, reason)
        direction = "Director's notes:\n" + "\n".join(notes)
        trail.append(AssistantMessage(role=Role.Assistant, content=text))
        trail.append(AssistantMessage(role=Role.User, content=direction))
        generation = prompts.get("generation", GenerationSettings()).for_request(fresh_sample=True)
        repair_input = AssistantContinuationInput(
            messages=retained, tools=(), images=request.images, generation=generation,
            director_notes=notes, priority_image_ids=assistant_image_priority(request, receipts),
            vision=speech_vision(request.public_context),
        )
        rendered = capture_assistant_continuation(complete, repair_input)
        writer_turns = rendered.turns
        raw = asyncio.run(complete.complete_tools_async(rendered.turns, tools=(), settings=generation, budget=budget))
        text = parse_completion(raw).content.strip()


class AssistantRoleResult(TypedDict):
    status: Literal["done"]
    summary: str


def run(context: RoleContext) -> AssistantRoleResult:
    """Kernel entry point for one Assistant reply."""
    from workflows.dialogue_assistant.runtime import assistant_runtime
    runtime = assistant_runtime(context.runtime)
    environment = runtime.environment
    request = AssistantRequest.model_validate(
        yaml_util.safe_load(environment.read_text("inbox/request.yaml"))
    )
    prompts = load_prompts()
    completion = role_model(context.runtime)
    generation = prompts.get("generation", GenerationSettings())
    settings = completion.render_settings(max_tokens=generation.output_allowance(completion.model.connection.completion_token_limit))
    request.current_user_message = completion.summarize_long_source(request.current_user_message,
        "current partner message", settings.input_ceiling // 3)
    schemas = tool_schemas(request)
    render_input = AssistantRenderInput(request, prompts, schemas)
    fitted = select_assistant_prompt(render_input, settings)
    request = fitted.request
    initial = fitted.rendered
    messages = assistant_transcript(initial)
    servers = runtime.mcp_endpoints

    receipts: list[ToolReceipt] = []
    # Retain completed tool effects before another completion can fail.
    environment.write_text("scratch/tool-receipts.json", "[]")
    final_text = ""
    if request.initial_observation is not None:
        # A body-state question needs one fresh observation, then speech.
        call = AssistantMessage(role=Role.Assistant, tool_calls=[request.initial_observation])
        messages.append(call)
        observed = asyncio.run(execute_tool_calls(call, request, servers))
        receipts.extend(observed.receipts)
        environment.write_text("scratch/tool-receipts.json", json.dumps([item.model_dump(mode="json") for item in receipts]))
        messages.extend(observed.messages)
        if len(observed.receipts) == 1 and observed.receipts[0].succeeded:
            # Private generation guidance stays out of review_conversation and tool evidence.
            messages.append(AssistantMessage(role=Role.User, content=prompts["after_state_observation"]))
        schemas = ()
    turns = request.max_tool_turns
    if turns < 1:
        raise ValueError("Assistant requires at least one generation turn.")
    payload: Sequence[Turn] = ()
    speech_budget = SampleBudget(completion.validation_attempts)
    for turn in range(turns):
        # On the last allowed turn, ban tools so the model must answer in text.
        allow_tools = schemas if turn < turns - 1 else ()
        continuation = AssistantContinuationInput(tuple(messages), allow_tools, request.images, generation,
            priority_image_ids=assistant_image_priority(request, receipts), vision=speech_vision(request.public_context))
        payload = capture_assistant_continuation(completion, continuation).turns
        raw = asyncio.run(completion.complete_tools_async(payload, tools=allow_tools,
            settings=prompts.get("generation", GenerationSettings()), budget=speech_budget))
        message = parse_completion(raw)
        if message.tool_calls and allow_tools:
            messages.append(message)
            additions = asyncio.run(execute_tool_calls(message, request, servers))
            speech_budget = SampleBudget(completion.validation_attempts)  # Tool results supply new evidence.
            messages.extend(additions.messages)
            receipts.extend(additions.receipts)
            environment.write_text("scratch/tool-receipts.json", json.dumps([item.model_dump(mode="json") for item in receipts]))
            continue
        final_text = message.content.strip()
        if final_text:
            break
    final_text, review, trail = review_and_revise(request, final_text, messages, receipts, prompts, completion, completion,
                                                 speech_budget, writer_turns=payload)
    messages.extend(trail)
    messages.append(AssistantMessage(role=Role.Assistant, content=final_text))
    report = AssistantReport(
        companion_name=request.companion_name,
        context_selection=SelectionReceipt(
            included=initial.selected_groups,
            omitted=tuple(f"{item.record_id}: {item.reason}" for item in initial.evidence if not item.included),
            estimated_tokens=initial.estimated_tokens, source_ids=initial.visible_source_ids, episode_ids=()),
        message_roles=[message.role for message in messages],
        messages=messages,
        final_text=final_text,
        tool_receipts=receipts,
        accepted=True,
        speech_review=review,
        review_reason=review.reason if review is not None else "",
    )
    environment.write_text(
        "scratch/report.yaml",
        yaml_util.safe_dump(report.model_dump(mode="json"), sort_keys=False, allow_unicode=True),
    )
    environment.move("scratch/report.yaml", "outbox/report.yaml")
    return {
        "status": "done",
        "summary": f"assistant reply with {len(receipts)} tool receipts",
    }


__all__ = [
    "build_messages",
    "execute_tool_calls",
    "final_public_speech",
    "load_prompts",
    "parse_completion",
    "render_memories",
    "review_and_revise",
    "review_conversation",
    "run",
    "tool_schemas",
    "unsupported_management_claims",
]
