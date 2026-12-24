"""Prepare standalone Story and fit runtime Story prompts to their input ceiling.

The host freezes the complete authorized evidence. The speaker sees a recent
exchange, the winning purpose, permitted personal details and relevant facts.
The reviewer can consult the underlying evidence without inserting it into speech.
Runtime ownership is described in [the Story host overview][workflows.dialogue_story.host].
"""
from __future__ import annotations

from workflows.public_speech.images import resolve_public_images
from workflows.public_speech.public_context import order_dialogue, rank_public_evidence, rank_memory_texts, plain_memory_text

from pm import vclock

from dataclasses import dataclass, replace
from datetime import UTC, datetime
from threading import Event
from typing import TYPE_CHECKING

from pm.memory.embeddings import EmbeddingService
from pm.memory.retrieval import distinctive_terms
from workflows.dialogue_story.history_rendering import select_story_history, history_turns
from pm.memory.temporal_context import TemporalCoverageSelection

from pm.context_render.turns import Role
from pm.context_render.budget import PromptSelection, StoryTokenEstimator, RequiredContextTooLarge
from pm.context_render.images import ImageBudget
from pm.context_render.identity import capture_identity
from pm.context_render.window import ShardContextRequest, WindowIdentities
from workflows.public_speech.visual_guidance import speech_vision
from pm.records.media import image_ids
from pm.shard_constants import STORY_OBSERVATION_LIMIT, STORY_VISUAL_FRACTION
from pm.context_render.turns import Turn
from pm.context_render.prompt import RenderSettings, RenderedPrompt, EvidenceDecision, TemporalHistoryMeasurement, require_rendered_prompt

from workflows.dialogue_story.steps import story_artifact_lines, visible_background_ids
from workflows.public_speech.writer_context import DIALOGUE_TOKENS, MEMORY_TOKENS, usable_memory, memory_terms, memory_limit
from workflows.dialogue_story.schemas import StoryPrompts, StoryRequest, StorySituation

if TYPE_CHECKING:
    from pm.memory.store import MemoryStore


@dataclass(frozen=True, slots=True)
class StoryPrompt:
    """One fully rendered prompt and the exact evidence supplied to its reviewer."""

    request: StoryRequest
    selection: PromptSelection
    history: TemporalCoverageSelection | None = None
    history_measurement: TemporalHistoryMeasurement | None = None


@dataclass(frozen=True, slots=True)
class StoryRenderInput:
    request: StoryRequest
    prompts: StoryPrompts


def with_director_notes(original: RenderedPrompt, notes: tuple[str, ...], settings: RenderSettings) -> RenderedPrompt:
    """Append private direction to the frozen scene, consuming only correction headroom."""
    if not notes:
        return original
    final = original.turns[-1]
    if final.role is not Role.User:
        raise ValueError("Story regeneration requires a final private user turn.")
    direction = "\n\nDirector's notes\n" + "\n".join(notes)
    turns = (*original.turns[:-1], Turn(Role.User, final.content + direction))
    checked = require_rendered_prompt(original.operation, turns, settings.without_correction_reserve(),
                                      original.evidence, selected_groups=original.selected_groups)
    return replace(original, turns=turns, raw_text=checked.raw_text, estimated_tokens=checked.estimated_tokens,
                   input_ceiling=checked.input_ceiling)


def render_story(input: StoryRenderInput, settings: RenderSettings) -> RenderedPrompt:
    request = input.request.model_copy()
    request.input_budget_tokens = settings.input_ceiling
    planned = select_story_prompt(request, input.prompts, settings=settings)
    return render_story_selection(request, planned, settings)


def render_story_selection(request: StoryRequest, planned: StoryPrompt, settings: RenderSettings) -> RenderedPrompt:
    """Archive the same selected sources and spoken turns that go to the reviewer."""
    selected_ids = set(planned.selection.source_ids)
    evidence = request.public_context.evidence if request.public_context is not None else []
    decisions = tuple(EvidenceDecision(item.knoxel_id, item.score, item.knoxel_id in selected_ids,
                      "story lane selection" if item.knoxel_id in selected_ids else "budget or duplicate") for item in evidence)
    decisions += tuple(EvidenceDecision(turn.knoxel_id, 0.0, turn.knoxel_id in selected_ids,
                       "current exchange or earlier speech" if turn.knoxel_id in selected_ids else "dialogue budget")
                       for turn in request.prior_dialogue if turn.knoxel_id is not None)
    if request.public_context is not None and request.public_context.shard_window is not None:
        decisions += tuple(EvidenceDecision(thought.record_id, 1, thought.record_id in selected_ids,
                           "private direction" if thought.record_id in selected_ids else "thought budget")
                           for thought in request.public_context.shard_window.thoughts)
    if planned.history is not None:
        decisions += tuple(EvidenceDecision(item.record_id, item.relevance, item.record_id in selected_ids,
                                           "temporal selection" if item.record_id in selected_ids else "duplicate transcript text")
                           for item in planned.history.items)
        decisions += tuple(EvidenceDecision(record_id, 0.0, False, "outside selected recall")
                           for record_id in planned.history.omitted_feature_ids)
    public = planned.request.public_context
    historical_ids: tuple[int, ...] = ()
    if public is not None and public.minecraft_history is not None:
        historical_ids = tuple(row.record_id for row in public.minecraft_history.records)
        decisions += tuple(EvidenceDecision(key, 1.0, True, "dated Minecraft receipt") for key in historical_ids)
    rendered = require_rendered_prompt("story generation", planned.selection.turns, settings, decisions,
        selected_groups=planned.selection.included)
    return replace(rendered, temporal_history=planned.history, temporal_history_measurement=planned.history_measurement,
                   visible_source_ids=tuple(dict.fromkeys((*planned.selection.source_ids, *historical_ids))),
                   required_source_ids=tuple(dict.fromkeys((*planned.request.required_evidence_ids, *historical_ids))))


def select_story_prompt(
    request: StoryRequest,
    prompts: StoryPrompts,
    settings: RenderSettings | None = None,
) -> StoryPrompt:
    """Budget the exchange first. Spare capacity never expands into lifetime history."""
    ceiling = request.input_budget_tokens
    if ceiling is None:
        raise ValueError("Story rendering requires an explicit input ceiling.")
    estimator = StoryTokenEstimator(estimate_factor=settings.estimate_factor if settings is not None else 1.5)
    context = request.public_context
    priority = image_ids(request.current_user_message)
    allowance = 4096 if priority else int(ceiling * STORY_VISUAL_FRACTION)
    if context is not None:
        for item in context.observations:
            priority.extend(reversed(image_ids(item.text)))
    vision = speech_vision(context)
    images = ImageBudget(request.images, estimator, ceiling, tuple(priority),
                         max_tool_images=STORY_OBSERVATION_LIMIT,
                         max_visual_tokens=allowance, share_tool_allowance=True, guidance=vision)
    selected = request.model_copy()
    selected.memories = []
    selected.opening_reference_ids = ()
    selected.prior_dialogue = []
    if context is not None:
        selected.public_context = context.model_copy()
        selected.public_context.evidence = []
        selected.public_context.memories = []
    pinned = set(request.required_evidence_ids)
    available = {turn.knoxel_id for turn in request.prior_dialogue if turn.kind == "speech"}
    available.add(request.current_message_id)
    if context is not None:
        available.update(row.knoxel_id for row in (*context.evidence, *context.observations))
        if context.temporal_history is not None:
            available.update(row.record_id for row in context.temporal_history.items)
    if missing := pinned - available:
        raise ValueError(f"Story prompt is missing required record IDs {sorted(missing)}.")
    required_speech: set[int] = set(context.stimulus_user_ids) if context else set()
    if context is not None and context.shard_window is not None:
        required_speech.update(context.shard_window.request.excluded_ids)
    spoken = [turn for turn in request.prior_dialogue if turn.kind == "speech"
              and (request.current_message_id is None or turn.knoxel_id != request.current_message_id)]
    selected.prior_dialogue = [turn for turn in spoken if turn.knoxel_id in required_speech]
    included = ["selected speech purpose"]
    omitted: list[str] = []
    turns = history_turns(selected, prompts, images, fit_required=True)
    mandatory = estimator.estimate(turns)
    if mandatory > ceiling:
        raise RequiredContextTooLarge(f"Story current input and instructions use {mandatory} estimated tokens; ceiling {ceiling}.")
    remaining_dialogue = DIALOGUE_TOKENS
    for turn in reversed(spoken):
        if turn.knoxel_id in required_speech:
            continue
        cost = estimator.text_tokens(turn.text) + 10
        if remaining_dialogue < cost and turn.knoxel_id not in pinned:
            remaining_dialogue = 0
            omitted.append(f"dialogue:{turn.knoxel_id}")
            continue
        trial = selected.model_copy()
        trial.prior_dialogue = order_dialogue([turn, *selected.prior_dialogue])
        proposal = history_turns(trial, prompts, images)
        if estimator.estimate(proposal) > ceiling:
            remaining_dialogue = 0
            omitted.append(f"dialogue:{turn.knoxel_id}")
            continue
        remaining_dialogue -= cost
        selected, turns = trial, proposal

    remaining_memory = MEMORY_TOKENS
    optional_count = memory_limit(request.current_user_message)
    if context is not None:
        plan = context.action_plan
        focus = memory_terms(request.current_user_message)
        ranked = rank_public_evidence(context.evidence)
        facts = [row for row in ranked if row.knoxel_id in pinned]
        facts.extend(row for row in ranked if row.knoxel_id not in pinned)
        seen = {" ".join(turn.text.casefold().split()) for turn in selected.prior_dialogue}
        seen.add(" ".join(request.current_user_message.casefold().split()))
        for item in facts:
            key = item.knoxel_id
            explicit = key in pinned
            relevant = optional_count > 0 and bool(focus.intersection(memory_terms(plain_memory_text(item.text))))
            if (not explicit and (not usable_memory(item) or not relevant or (plan and plan.shareable_facts))
                    or item.memory_kind in {"internal_state", "speculation"}
                    or item.lane == "private_state" or item.evidence_role in {"internal_state", "interpretation"}):
                omitted.append(f"memory:{key}")
                continue
            assert selected.public_context is not None
            previous = selected.public_context.evidence
            if item in previous:
                continue
            sources = [row for row in context.evidence if row.knoxel_id in item.source_ids
                       and usable_memory(row) and row not in previous and row != item]
            cost = sum(estimator.text_tokens(row.text) for row in [*sources, item])
            text_key = " ".join(item.text.casefold().split())
            if text_key in seen or (not explicit and cost > remaining_memory):
                omitted.append(f"memory:{key}")
                continue
            trial = selected.model_copy()
            trial.public_context = selected.public_context.model_copy()
            trial.public_context.evidence = [*previous, *sources, item]
            proposal = history_turns(trial, prompts, images)
            if proposal == turns or estimator.estimate(proposal) > ceiling:
                omitted.append(f"memory:{key}")
                continue
            seen.add(text_key)
            remaining_memory -= cost
            if not explicit:
                optional_count -= 1
            selected, turns = trial, proposal
            included.append(f"memory:{key}")
    else:
        for memory in rank_memory_texts(request.memories, request.current_user_message):
            cost = estimator.text_tokens(memory.text)
            if cost > remaining_memory:
                omitted.append(f"plain-memory:{memory.position}")
                continue
            trial = selected.model_copy()
            trial.memories = [*selected.memories, memory.text]
            proposal = history_turns(trial, prompts, images)
            if estimator.estimate(proposal) <= ceiling:
                remaining_memory -= cost
                selected, turns = trial, proposal
                included.append(f"plain-memory:{memory.position}")

    history: TemporalCoverageSelection | None = None
    if context is not None and context.temporal_history is not None:
        if optional_count == 0 or (context.action_plan and context.action_plan.shareable_facts):
            remaining_memory = 0
        recall = select_story_history(selected, prompts, estimator, images, max(0, remaining_memory))
        selected, turns, history = recall.request, recall.turns, recall.coverage
    source_ids = visible_background_ids(selected)
    for turn in selected.prior_dialogue:
        if turn.knoxel_id is not None:
            source_ids.add(turn.knoxel_id)
            included.append(f"dialogue:{turn.knoxel_id}")
    source_ids.update(line.record_id for line in story_artifact_lines(selected, prompts))
    if selected.current_message_id is not None and selected.current_user_message:
        source_ids.add(selected.current_message_id)
    if selected.minecraft_death_record_id is not None:
        source_ids.add(selected.minecraft_death_record_id)
    if context is not None:
        if context.shard_window is not None:
            for thought in context.shard_window.thoughts:
                destination = included if thought.record_id in source_ids else omitted
                destination.append(f"private:{thought.record_id}")
        omitted.extend(f"workspace:{key}" for key in context.shard_story_ids if key not in source_ids)
    selected.required_evidence_ids = tuple(sorted(pinned & source_ids))
    if pinned - source_ids:
        included.append("story evidence pins relaxed")
        omitted.extend(f"required:{key}" for key in sorted(pinned - source_ids))
    selection = PromptSelection(tuple(turns), tuple(included), tuple(omitted), estimator.estimate(turns),
                                tuple(sorted(source_ids)), ())
    vision.verify(turns)
    # A topical recall is not a measurement of pressure on lifetime memory.
    return StoryPrompt(selected, selection, history)


async def plan_story_request(
    ghost: MemoryStore,
    embedding: EmbeddingService,
    situation: StorySituation,
    *,
    cancel: Event | None = None,
    settings: RenderSettings = RenderSettings(context_window=32000, input_fraction=0.85, reserved_output_tokens=8192),
) -> StoryRequest:
    """Build the typed Story request for one fixed situation.

    ``situation`` is the YAML mapping in ``situation.yaml``: a current user
    message and an optional workspace text. The ``story`` context plan selects
    the verbatim dialogue window and the memory lanes from the real seed,
    exactly as the application does. ``prior_dialogue`` in the situation is
    used only for a store without dialogue history.
    """
    companion = ghost.get_companion_name()
    user = ghost.get_user_name()
    prior = list(situation.prior_dialogue)
    current = situation.current_user_message

    from workflows.public_speech.public_context import build_public_context
    from workflows.minecraft_body.capabilities import capability_snapshot
    from pm.records.memory_records import Feature
    from pm.records.base import Provenance
    from pm.records.enums import FeatureType, InterlocusType, SourceKind
    from uuid import uuid4
    import asyncio
    # The fixed situation supplies a new user input. Keep that exact input as
    # evidence in this trial, rather than asking review to infer it from priors.
    changes = ghost.begin_batch("story-situation:" + uuid4().hex)
    source = changes.create(Feature(content=current, feature_type=FeatureType.Dialogue,
        interlocus=InterlocusType.Public, override_source=user,
        provenance=Provenance(source_kind=SourceKind.User, source_ref="story-situation:" + situation.name),
        metadata={"memory_kind": "utterance", "input_source": "standalone_situation"}))
    ghost.commit(changes)
    from workflows.public_speech.context_planning import FocusInput, plan_reply_context
    workspace = situation.workspace
    from workflows.dialogue_story.guidance import opening_reference_ids
    view = ghost.snapshot()
    observed_at = datetime.fromisoformat(situation.now) if situation.now else vclock.utcnow()
    if observed_at.tzinfo is not None:
        observed_at = observed_at.astimezone(UTC).replace(tzinfo=None)
    audience = ShardContextRequest(companion_name=companion, user_name=user, as_of_utc=observed_at,
                                   main_tick=None, scopes=(source.scope,))
    partner = WindowIdentities.from_view(view, audience).user_id
    card = ghost.get_simple_character_story_block()
    identity = capture_identity(view, audience=audience, character_card=card,
        partner_scopes={partner: (source.scope,)} if partner is not None else {})  # pm-lint: allow PM005 -- audience by entity ID
    planned = await plan_reply_context(view, "story", FocusInput(
        workspace=workspace, current_message=current, exclude_ids=[int(source.id)], current_ids=(int(source.id),)), embedding, cancel=cancel,
        total_tokens=settings.input_ceiling)
    capabilities = await asyncio.to_thread(capability_snapshot, ghost, [])
    from workflows.main_cognition.schemas import ActionRequest, Stimulus
    public = build_public_context(ghost, ActionRequest(
        content="Answer the current user message in the established voice.", workspace=workspace,
        partner_name=user, stimuli=[Stimulus(knoxel_id=source.id, text=current, source="user_input")]),
        capabilities=capabilities, planned=planned)
    prior = planned.dialogue or prior

    image_texts = [current, public.workspace, public.selected_action, *public.memories]
    image_texts.extend(turn.text for turn in prior)
    if public.temporal_history is not None:
        image_texts.extend(item.content for item in public.temporal_history.items)
    return StoryRequest(
        images=resolve_public_images(ghost, public, image_texts),
        companion_name=companion,
        partner_name=user,
        character_card_story=card,
        identity=identity,
        supported_capabilities=list(ghost.ghost_config.supported_capabilities),
        unsupported_capabilities=[str(item) for item in ghost.ghost_config.unsupported_capabilities],
        capability_notes=[str(item) for item in ghost.ghost_config.capability_notes],
        now=situation.now or observed_at.isoformat(),
        prior_dialogue=prior,
        current_user_message=current,
        current_message_id=int(source.id),
        current_message_speaker=user,
        current_message_timestamp=source.timestamp_world_begin.isoformat(),
        opening_reference_ids=opening_reference_ids(view, public.evidence, companion),
        input_budget_tokens=settings.input_ceiling,
        feelings=public.feelings,
        regulation=public.regulation,
        goals=list(public.goals),
        memories=public.memories,
        workspace=public.workspace,
        selected_action=public.selected_action,
        public_context=public,
    )


__all__ = ["StoryPrompt", "distinctive_terms", "plan_story_request", "select_story_prompt"]
