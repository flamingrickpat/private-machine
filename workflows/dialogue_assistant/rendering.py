from __future__ import annotations

from workflows.public_speech.public_context import fit_workspace_lines, rank_public_evidence, rank_memory_texts

from collections.abc import Sequence
from dataclasses import dataclass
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
    """Fit contiguous speech and recent thoughts before optional distant memories."""
    request, prompts = input.request, input.prompts
    settings = assistant_protocol_settings(settings, input.tools, prompts.get("generation", GenerationSettings()))
    from workflows.dialogue_assistant.steps import build_messages, completion_turns
    estimator = StoryTokenEstimator(estimate_factor=settings.estimate_factor)
    context = request.public_context
    vision = speech_vision(context)
    images = ImageBudget(request.images, estimator, settings.input_ceiling, assistant_image_priority(request),
                         max_tool_images=2 + len(vision.required_ids), guidance=vision)
    selected_context = context.model_copy() if context is not None else None
    if selected_context is not None:
        selected_context.evidence = []
        selected_context.memories = []
    selected = request.model_copy()
    selected.public_context = selected_context
    selected.memories = []
    selected.prior_dialogue = list(request.prior_dialogue)
    groups: list[str] = []
    turns = images.resolve(completion_turns(build_messages(selected, prompts)))
    window = context.shard_window if context is not None else None
    if estimator.estimate(turns) > settings.input_ceiling:
        if window is not None:
            native_ids = {line.record_id for line in window.dialogue}
            if context is not None:
                native_ids.update(context.stimulus_user_ids)
            selected.prior_dialogue = [message for message in request.prior_dialogue
                                       if message.knoxel_id is None or message.knoxel_id in native_ids]
        turns = images.resolve(completion_turns(build_messages(selected, prompts)))
    if estimator.estimate(turns) > settings.input_ceiling and selected_context is not None and context is not None:
        # Keep the character card, current work and feelings independent of
        # the much larger workspace. Fit whole attributed records by ID.
        selected_context.shard_story = ""
        selected_context.shard_story_ids = ()
        turns = images.resolve(completion_turns(build_messages(selected, prompts)))
        room = settings.input_ceiling - estimator.estimate(turns)
        while room > 0 and context.shard_lines:
            lines = fit_workspace_lines(context.shard_lines, room, estimator)
            if not lines:
                break
            selected_context.shard_story = "\n".join(line.text for line in lines)
            selected_context.shard_story_ids = tuple(line.record_id for line in lines)
            trial = images.resolve(completion_turns(build_messages(selected, prompts)))
            excess = estimator.estimate(trial) - settings.input_ceiling
            if excess <= 0:
                turns = trial
                break
            selected_context.shard_story = ""
            selected_context.shard_story_ids = ()
            room -= excess
        groups.append("compact Assistant workspace")
    if estimator.estimate(turns) > settings.input_ceiling and selected_context is not None:
        selected_context.capabilities = selected_context.capabilities.model_copy(deep=True)
        body = selected_context.capabilities.minecraft
        if body.play_observation and body.observation_summary:
            body.play_observation = ""
            groups.append("compact Minecraft observation")
        turns = images.resolve(completion_turns(build_messages(selected, prompts)), fit_required=True)
    # Keep both the original question and the already sent acknowledgment
    # for a delayed report. A captured tool call/result is indivisible.
    minimum = 2 if request.acknowledged_task else 1
    while estimator.estimate(turns) > settings.input_ceiling and len(selected.prior_dialogue) > minimum:
        removed = selected.prior_dialogue.pop(0)
        if removed.tool_calls:
            while selected.prior_dialogue and selected.prior_dialogue[0].role == Role.Tool:
                selected.prior_dialogue.pop(0)
        turns = images.resolve(completion_turns(build_messages(selected, prompts)), fit_required=True)
    retained = settings.input_ceiling
    pinned = tuple(selected.prior_dialogue)
    while estimator.estimate(turns) > settings.input_ceiling and retained:
        retained //= 2
        selected.character_card = evidence_excerpt(request.character_card, retained)
        selected.workspace = evidence_excerpt(request.workspace, retained)
        selected.selected_action = evidence_excerpt(request.selected_action, retained)
        selected.abilities = evidence_excerpt(request.abilities, retained)
        selected.prior_dialogue = []
        for message in pinned:
            excerpt = message.model_copy()
            excerpt.content = evidence_excerpt(message.content, retained)
            selected.prior_dialogue.append(excerpt)
        if selected_context is not None and context is not None:
            if context.task_receipt is not None:
                selected_context.task_receipt = context.task_receipt.prompt_excerpt(retained)
            if window is not None and window.thoughts:
                selected_context.shard_window = window.fitted(window.dialogue_budget, max(1, retained))
        turns = images.resolve(completion_turns(build_messages(selected, prompts)), fit_required=True)
    if retained != settings.input_ceiling:
        groups.append("marked Assistant excerpts")
    require_rendered_prompt("assistant dialogue", turns, settings)
    decisions: list[EvidenceDecision] = []
    seen = {message.knoxel_id for message in selected.prior_dialogue if message.knoxel_id is not None}
    for message in request.prior_dialogue:
        if message.knoxel_id is not None:
            included = message.knoxel_id in seen
            decisions.append(EvidenceDecision(message.knoxel_id, 1, included,
                "chronological speech" if included else "dialogue budget"))
    if selected_context is not None and context is not None:
        for key in context.stimulus_user_ids:
            if key not in seen:
                decisions.append(EvidenceDecision(key, 1, True, "current question"))
                seen.add(key)
        for key in context.shard_story_ids:
            visible = key in selected_context.shard_story_ids
            decisions.append(EvidenceDecision(key, 1, visible, "workspace background" if visible else "workspace budget"))
            seen.add(key)
        if window is not None and selected_context.shard_window is not None:
            thought_ids = {thought.record_id for thought in selected_context.shard_window.thoughts}
            for thought in window.thoughts:
                included = thought.record_id in thought_ids
                decisions.append(EvidenceDecision(thought.record_id, 1, included,
                    "private direction" if included else "thought budget"))
                seen.add(thought.record_id)
        lanes = {section["lane"] for section in prompts["memory_lanes"]}
        for item in rank_public_evidence(context.evidence):
            if item.knoxel_id in seen:
                continue
            seen.add(item.knoxel_id)
            if (item.lane or "focus") not in lanes:
                decisions.append(EvidenceDecision(item.knoxel_id, item.score, False, "outside Assistant memory lanes"))
                continue
            trial_context = selected_context.model_copy()
            trial_context.evidence = [*selected_context.evidence, item]
            trial = selected.model_copy()
            trial.public_context = trial_context
            trial_turns = images.resolve(completion_turns(build_messages(trial, prompts)))
            included = trial_turns != turns and estimator.estimate(trial_turns) <= settings.input_ceiling
            decisions.append(EvidenceDecision(item.knoxel_id, item.score, included,
                "memory lane" if included else "duplicate or memory budget"))
            if included:
                selected_context = trial_context
                selected, turns = trial, trial_turns
    else:
        for memory in rank_memory_texts(request.memories, request.current_user_message):
            trial = selected.model_copy()
            trial.memories = [*selected.memories, memory.text]
            trial_turns = images.resolve(completion_turns(build_messages(trial, prompts)))
            if estimator.estimate(trial_turns) <= settings.input_ceiling:
                selected, turns = trial, trial_turns
                groups.append(f"plain-memory:{memory.position}")
    rendered = require_rendered_prompt("assistant dialogue", turns, settings, tuple(decisions), selected_groups=tuple(groups))
    vision.verify(turns)
    return AssistantPrompt(selected, rendered)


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
