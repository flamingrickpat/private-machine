from __future__ import annotations

from workflows.public_speech.public_context import rank_public_evidence, rank_memory_texts, plain_memory_text
from workflows.public_speech.writer_context import DIALOGUE_TOKENS, MEMORY_TOKENS, usable_memory, select_writer_context
from workflows.public_speech.writer_context import memory_terms, memory_limit

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import TypedDict, NotRequired

from pm.context_render.budget import StoryTokenEstimator, TokenEstimator, evidence_excerpt
from pm.context_render.correction import render_regeneration_feedback
from pm.llm.generation import GenerationSettings, ToolSchema
from pm.llm.protocol_context import reserve_protocol
from pm.context_render.images import ImageBudget, ImageGuidance
from pm.context_render.prompt import RenderSettings, RenderedPrompt, EvidenceDecision, require_rendered_prompt
from pm.context_render.turns import Text, Media, MediaKind, Role, Turn
from pm.records.media import RecordImage, image_ids
from workflows.dialogue_assistant.schemas import AssistantRequest, AssistantMessage, AssistantToolCall, AssistantFunctionCall, ToolReceipt
from workflows.public_speech.public_context import MemoryLaneTemplate
from workflows.public_speech.visual_guidance import SPEECH_VISION, speech_vision


class AssistantPrompts(TypedDict):
    system_prompt: str
    gwt_template: str
    after_state_observation: str
    shards_title: str
    memory_lanes: list[MemoryLaneTemplate]
    rejected_reply_recovery: str
    time_now: str
    time_since: str
    time_first: str
    generation: NotRequired[GenerationSettings]


@dataclass(frozen=True, slots=True)
class AssistantRenderInput:
    request: AssistantRequest
    prompts: AssistantPrompts
    tools: tuple[ToolSchema, ...] = ()


@dataclass(frozen=True, slots=True)
class AssistantContinuationInput:
    messages: tuple[AssistantMessage, ...]
    tools: tuple[ToolSchema, ...]
    images: tuple[RecordImage, ...] = ()
    generation: GenerationSettings = GenerationSettings()
    problem: str = ""
    rejected_answer: str = ""
    director_notes: tuple[str, ...] = ()
    priority_image_ids: tuple[str, ...] = ()
    vision: ImageGuidance = SPEECH_VISION


@dataclass(frozen=True, slots=True)
class AssistantPrompt:
    """The selected request is also the reviewer's exact conversation."""

    request: AssistantRequest
    rendered: RenderedPrompt


def assistant_image_priority(request: AssistantRequest, receipts: Sequence[ToolReceipt] = ()) -> tuple[str, ...]:
    """Keep incoming attachments, then live observations, then stored evidence."""
    priority = image_ids(request.current_user_message)
    for receipt in reversed(receipts):
        if receipt.observation is not None:
            priority.extend(reversed(image_ids(receipt.observation.content)))
    if request.public_context is not None:
        for item in reversed(request.public_context.observations):
            priority.extend(reversed(image_ids(item.text)))
    return tuple(priority)


def render_assistant_prompt(input: AssistantRenderInput, settings: RenderSettings) -> RenderedPrompt:
    """Render a captured packet without a live memory read."""
    return select_assistant_prompt(input, settings).rendered


def select_assistant_prompt(input: AssistantRenderInput, settings: RenderSettings) -> AssistantPrompt:
    """Fit recent speech and the selected act. Keep real tool exchanges indivisible."""
    request, prompts = input.request, input.prompts
    settings = assistant_protocol_settings(settings, input.tools, prompts.get("generation", GenerationSettings()))
    from workflows.dialogue_assistant.steps import build_messages, completion_turns
    estimator = StoryTokenEstimator(estimate_factor=settings.estimate_factor)
    context = request.public_context
    vision = speech_vision(context)
    images = ImageBudget(request.images, estimator, settings.input_ceiling, assistant_image_priority(request),
                         max_tool_images=2 + len(vision.required_ids), guidance=vision)
    selected = request.model_copy()
    selected.memories = []
    mandatory: set[int] = set(context.stimulus_user_ids) if context else set()
    if context is not None:
        selected.public_context = context.model_copy()
        selected.public_context.evidence = []
        selected.public_context.memories = []
        if context.shard_window is not None:
            mandatory.update(context.shard_window.request.dialogue_after_ids)
    messages = request.prior_dialogue
    start = len(messages)
    budget = DIALOGUE_TOKENS
    minimum = 2 if request.acknowledged_task else 1
    for index in reversed(range(len(messages))):
        message = messages[index]
        budget -= estimator.text_tokens(message.content) + 10
        if budget >= 0 or len(messages) - index <= minimum or message.knoxel_id in mandatory:
            start = index
    while start > 0 and start < len(messages) and messages[start].role == Role.Tool:
        start -= 1
    selected.prior_dialogue = messages[start:]
    turns = images.resolve(completion_turns(build_messages(selected, prompts)), fit_required=True)
    while estimator.estimate(turns) > settings.input_ceiling and len(selected.prior_dialogue) > minimum:
        if selected.prior_dialogue[0].knoxel_id in mandatory:
            break
        removed = selected.prior_dialogue.pop(0)
        if removed.tool_calls:
            while selected.prior_dialogue and selected.prior_dialogue[0].role == Role.Tool:
                selected.prior_dialogue.pop(0)
        turns = images.resolve(completion_turns(build_messages(selected, prompts)), fit_required=True)
    require_rendered_prompt("assistant dialogue", turns, settings)
    decisions: list[EvidenceDecision] = []
    seen = {message.knoxel_id for message in selected.prior_dialogue if message.knoxel_id is not None}
    for message in messages:
        if message.knoxel_id is not None:
            shown = message.knoxel_id in seen
            decisions.append(EvidenceDecision(message.knoxel_id, 1, shown,
                "chronological speech" if shown else "dialogue budget"))
    if request.current_message_id is not None:
        seen.add(request.current_message_id)
    remaining = MEMORY_TOKENS
    if context is not None:
        seen.update(context.stimulus_user_ids)
        seen.update(row.knoxel_id for row in context.observations)
        if context.minecraft_history:
            seen.update(row.record_id for row in context.minecraft_history.records)
        focus = select_writer_context(context, request.current_user_message, request.current_message_timestamp,
                                      request.current_message_id, request.selected_action)
        seen.update(focus.source_ids)
        if context.shard_window is not None:
            for thought in context.shard_window.thoughts:
                decisions.append(EvidenceDecision(thought.record_id, 1, thought.record_id in focus.source_ids,
                    "sharing decision" if thought.record_id in focus.source_ids else "private thought"))
        terms = memory_terms(request.current_user_message)
        optional_count = memory_limit(request.current_user_message)
        for item in rank_public_evidence(context.evidence):
            key = item.knoxel_id
            if key in seen:
                continue
            cost = estimator.text_tokens(item.text)
            included = False
            if (optional_count and not focus.facts and usable_memory(item) and cost <= remaining
                    and terms.intersection(memory_terms(plain_memory_text(item.text)))):
                trial = selected.model_copy()
                assert selected.public_context is not None
                trial.public_context = selected.public_context.model_copy()
                trial.public_context.evidence = [*selected.public_context.evidence, item]
                proposal = images.resolve(completion_turns(build_messages(trial, prompts)))
                if proposal != turns and estimator.estimate(proposal) <= settings.input_ceiling:
                    selected, turns = trial, proposal
                    remaining -= cost
                    optional_count -= 1
                    included = True
                    seen.add(key)
            decisions.append(EvidenceDecision(key, item.score, included, "relevant fact" if included else "outside reply focus"))
    else:
        for memory in rank_memory_texts(request.memories, request.current_user_message):
            cost = estimator.text_tokens(memory.text)
            if cost > remaining:
                continue
            trial = selected.model_copy()
            trial.memories = [*selected.memories, memory.text]
            proposal = images.resolve(completion_turns(build_messages(trial, prompts)))
            if estimator.estimate(proposal) <= settings.input_ceiling:
                selected, turns = trial, proposal
                remaining -= cost
    rendered = require_rendered_prompt("assistant dialogue", turns, settings, tuple(decisions),
                                       selected_groups=("selected speech purpose",))
    vision.verify(turns)
    # Review retains the frozen grant even when the writer only needs a small part.
    selected.public_context = context
    return AssistantPrompt(selected, replace(rendered, visible_source_ids=tuple(sorted(seen))))


def assistant_protocol_settings(settings: RenderSettings, tools: tuple[ToolSchema, ...], generation: GenerationSettings) -> RenderSettings:
    actual_generation = generation.for_request(tools=tools)
    output_tokens = actual_generation.output_allowance(settings.reserved_output_tokens)
    resolved = RenderSettings(context_window=settings.context_window, input_fraction=settings.input_fraction,
        reserved_output_tokens=output_tokens, protocol_tokens=settings.protocol_tokens,
        correction_tokens=settings.correction_tokens, estimate_factor=settings.estimate_factor)
    return reserve_protocol(resolved, actual_generation)


def render_assistant_continuation(input: AssistantContinuationInput, settings: RenderSettings) -> RenderedPrompt:
    from workflows.dialogue_assistant.steps import completion_turns
    effective_settings = assistant_protocol_settings(settings, input.tools, input.generation)
    correction: tuple[Turn, ...] = ()
    if input.director_notes:
        correction = (Turn(Role.User, "Director's notes:\n" + "\n".join(input.director_notes)),)
    elif input.problem:
        feedback = render_regeneration_feedback("assistant dialogue", input.problem, effective_settings)
        correction = (Turn(Role.User, feedback.text),)
    if correction:
        effective_settings = effective_settings.without_correction_reserve()
    estimator = TokenEstimator(estimate_factor=settings.estimate_factor)
    images = ImageBudget(input.images, estimator, effective_settings.input_ceiling, input.priority_image_ids,
                         max_tool_images=2 + len(input.vision.required_ids), guidance=input.vision)
    turns = images.resolve((*completion_turns(input.messages), *correction), fit_required=True)
    if estimator.estimate(turns) <= effective_settings.input_ceiling:
        input.vision.verify(turns)
        return require_rendered_prompt("assistant tool continuation", turns, effective_settings)
    # Fold completed call/result pairs into attributed observations. Signed provider
    # reasoning and tool arguments remain intact in the durable transcript.
    retained = effective_settings.input_ceiling
    while True:
        compact: list[Turn] = []
        for message in input.messages:
            if message.tool_call_id.startswith("context_get_") or any(
                call.id.startswith("context_get_") for call in message.tool_calls
            ):
                compact.extend(completion_turns([message]))
                continue
            if message.tool_calls:
                for call in message.tool_calls:
                    compact.append(Turn(Role.User, f"Previous tool request {call.id}: {call.function.name} "
                        + evidence_excerpt(call.function.arguments, retained)))
            elif message.role == Role.Tool:
                compact.append(Turn(Role.User, f"Recorded result of {message.name} ({message.tool_call_id}):\n"
                    + evidence_excerpt(message.content, retained)))
            else:
                # A cut through a private block can detach a withholding label.
                compact.append(Turn(message.role, message.content))
        turns = images.resolve((*compact, *correction), fit_required=True)
        if estimator.estimate(turns) <= effective_settings.input_ceiling or retained == 0:
            input.vision.verify(turns)
            return require_rendered_prompt("assistant tool continuation", turns, effective_settings,
                selected_groups=("completed tool transcript with bounded excerpts",))
        retained //= 2


def assistant_transcript(prompt: RenderedPrompt) -> list[AssistantMessage]:
    messages: list[AssistantMessage] = []
    for turn in prompt.turns:
        segments: list[str] = []
        for part in turn.content.parts:
            if isinstance(part, Text):
                segments.append(part.text)
            elif isinstance(part, Media) and part.kind is MediaKind.Image:
                segments.append(f"[image:{part.name}]")
            else:
                raise TypeError("Assistant transcript requires text or captured images.")
        calls = [AssistantToolCall(id=call.id, function=AssistantFunctionCall(name=call.name, arguments=call.arguments))
                 for call in turn.tool_calls]
        content = "".join(segments)
        if turn.role == Role.System:
            content = SPEECH_VISION.remove(content)
        messages.append(AssistantMessage(role=turn.role, content=content, tool_calls=calls,
            tool_call_id=turn.tool_call_id, name=turn.name, provider_state=turn.provider_state))
    return messages
