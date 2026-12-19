"""Prepare standalone Story and fit runtime Story prompts to their input ceiling.

The operator's situation supplies one accepted user input in the trial MemoryStore.
The ``story`` context plan reads vectors from the shared records. Capability discovery
runs outside the async loop. The renderer places spoken dialogue in assistant
turns. Earlier private thoughts and derived recollections provide evidence in
user turns, where they can guide speech.

``select_story_prompt`` also serves ordinary runtime replies. It preserves the
required Story layout while the shared selector admits optional retrieval by
score. When pinned history overflows, the same ranking considers it optional.
The returned context identifies the evidence that survived.
Runtime ownership is described in [the Story host overview][workflows.dialogue_story.host].
"""
from __future__ import annotations

from workflows.public_speech.images import resolve_public_images
from workflows.public_speech.public_context import DialogueTurn, fit_workspace_lines, order_dialogue, rank_public_evidence, rank_memory_texts

from pm import vclock

from dataclasses import dataclass, replace
from datetime import UTC, datetime
from threading import Event
from typing import TYPE_CHECKING

from pm.memory.embeddings import EmbeddingService
from pm.memory.retrieval import distinctive_terms
from workflows.dialogue_story.history_rendering import select_story_history, history_turns, history_request, visible_history_ids
from pm.memory.temporal_context import TemporalCoverageSelection

from pm.context_render.turns import Role
from pm.context_render.budget import evidence_excerpt, PromptSelection, StoryTokenEstimator, RequiredContextTooLarge
from pm.context_render.images import ImageBudget
from pm.context_render.identity import capture_identity
from pm.context_render.window import ShardContextRequest, WindowIdentities
from workflows.public_speech.visual_guidance import speech_vision
from pm.records.media import image_ids
from pm.shard_constants import STORY_OBSERVATION_LIMIT, STORY_VISUAL_FRACTION
from pm.context_render.turns import Turn
from pm.context_render.prompt import RenderSettings, RenderedPrompt, EvidenceDecision, TemporalHistoryMeasurement, require_rendered_prompt

from workflows.dialogue_story.steps import story_artifact_lines, visible_background_ids
from workflows.public_speech.story_rendering import after_guidance
from workflows.dialogue_story.schemas import StoryGuidance, StoryPrompts, StoryRequest, StorySituation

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
        decisions += tuple(EvidenceDecision(record_id, 0.0, False, "coarsest lifetime cover exceeds actual prompt headroom")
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
    if request.input_budget_tokens is None:
        raise ValueError("Story rendering requires an explicit input ceiling.")
    estimator = StoryTokenEstimator(estimate_factor=settings.estimate_factor if settings is not None else 1.5)
    context = request.public_context
    priority = image_ids(request.current_user_message)
    # Keep the normal shared allowance when the partner supplied pictures.
    # Automatic visual memories alone use a smaller part of the input.
    allowance = 4096 if priority else int(request.input_budget_tokens * STORY_VISUAL_FRACTION)
    if context is not None:
        for item in context.observations:
            priority.extend(reversed(image_ids(item.text)))
    images = ImageBudget(request.images, estimator, request.input_budget_tokens, tuple(priority),
                         max_tool_images=STORY_OBSERVATION_LIMIT,
                         max_visual_tokens=allowance, share_tool_allowance=True,
                         guidance=speech_vision(context))
    evidence = list(context.evidence) if context is not None else []
    requested_pins = set(request.required_evidence_ids)
    required_ids = set(requested_pins)
    if request.current_message_id is not None:
        required_ids.add(request.current_message_id)
    speech_history = [turn for turn in request.prior_dialogue if turn.kind == "speech"]
    window = context.shard_window if context is not None else None
    recent_ids: set[int] = {line.record_id for line in window.dialogue} if window is not None else set()
    required_dialogue = speech_history[-2:]
    if window is not None:
        required_dialogue = [turn for turn in speech_history if turn.knoxel_id in recent_ids
                             or turn.knoxel_id in window.request.excluded_ids]
    if request.guidance is not None:
        for turn in speech_history:
            if (turn.speaker == request.companion_name and turn.knoxel_id is not None
                    and after_guidance(turn.knoxel_id, request.guidance.through_record_id, request.guidance.later_ids)):
                if turn not in required_dialogue:
                    required_dialogue = [turn, *required_dialogue]
                break
    required_ids.update(turn.knoxel_id for turn in required_dialogue if turn.knoxel_id is not None)
    by_id = {item.knoxel_id: item for item in evidence}
    pending = sorted(required_ids)
    while pending:
        record_id = pending.pop()
        if record_id not in by_id:
            continue
        for source_id in by_id[record_id].source_ids:
            if source_id in by_id and source_id not in required_ids:
                required_ids.add(source_id)
                pending.append(source_id)
    selected_evidence = [item for item in evidence if item.knoxel_id in required_ids]
    selected_dialogue: list[DialogueTurn] = [turn for turn in request.prior_dialogue
                         if turn in required_dialogue or turn.knoxel_id in required_ids]
    selected_context = context.model_copy() if context is not None else None
    if selected_context is not None:
        selected_context.evidence = selected_evidence
        selected_context.memories = []
    selected = request.model_copy()
    selected.prior_dialogue = selected_dialogue
    selected.public_context = selected_context
    selected.memories = []
    if context is not None and context.temporal_history is not None:
        required_history = tuple(item for item in context.temporal_history.items if item.record_id in required_ids)
        selected = history_request(selected, required_history, visible_history_ids(selected, prompts))
        assert selected.public_context is not None
        selected_evidence = list(selected.public_context.evidence)
        selected_dialogue = list(selected.prior_dialogue)
    available_ids = visible_background_ids(selected)
    available_ids.update(row.knoxel_id for row in selected_evidence)
    available_ids.update(turn.knoxel_id for turn in selected_dialogue if turn.knoxel_id is not None)
    if request.current_message_id is not None:
        available_ids.add(request.current_message_id)
    missing = required_ids - available_ids
    if missing:
        raise ValueError(f"Story prompt is missing required record IDs {sorted(missing)}.")
    turns = history_turns(selected, prompts, images)
    mandatory_tokens = estimator.estimate(turns)
    included: list[str] = []
    omitted: list[str] = []
    if mandatory_tokens > request.input_budget_tokens and context is not None:
        # Keep the deciding frame at its original time. Its background
        # can shrink by complete labeled lines without losing the action.
        native = request.guidance.shard_lines if request.guidance is not None else context.shard_lines
        if native:
            selected = selected.model_copy()
            if request.guidance is not None:
                selected.guidance = request.guidance.with_workspace_lines(())
            elif selected.public_context is not None:
                selected.public_context = selected.public_context.model_copy()
                selected.public_context.shard_story = ""
                selected.public_context.shard_story_ids = ()
            turns = history_turns(selected, prompts, images)
            mandatory_tokens = estimator.estimate(turns)
            room = request.input_budget_tokens - mandatory_tokens
            while room > 0:
                lines = fit_workspace_lines(native, room, estimator)
                if not lines:
                    break
                fitted = selected.model_copy()
                if request.guidance is not None:
                    fitted.guidance = request.guidance.with_workspace_lines(lines)
                elif selected.public_context is not None:
                    fitted.public_context = selected.public_context.model_copy()
                    fitted.public_context.shard_story = "\n".join(line.text for line in lines)
                    fitted.public_context.shard_story_ids = tuple(line.record_id for line in lines)
                fitted_turns = history_turns(fitted, prompts, images)
                tokens = estimator.estimate(fitted_turns)
                if tokens <= request.input_budget_tokens:
                    selected, turns, mandatory_tokens = fitted, fitted_turns, tokens
                    break
                room -= tokens - request.input_budget_tokens
            included.append("compact Story workspace")
    compact_background = mandatory_tokens > request.input_budget_tokens
    if compact_background:
        selected = without_story_background(selected)
        turns = history_turns(selected, prompts, images)
        mandatory_tokens = estimator.estimate(turns)
    if window is not None:
        # Keep a contiguous suffix. The current question, newest history
        # and private direction stay ahead of optional memories.
        while mandatory_tokens > request.input_budget_tokens and len(selected_dialogue) > 1:
            oldest = selected_dialogue[0]
            if oldest.knoxel_id in window.request.excluded_ids:
                break
            selected_dialogue = selected_dialogue[1:]
            selected.prior_dialogue = selected_dialogue
            omitted.append(f"dialogue:{oldest.knoxel_id}")
            turns = history_turns(selected, prompts, images, fit_required=True)
            mandatory_tokens = estimator.estimate(turns)
    relax_pins = mandatory_tokens > request.input_budget_tokens
    if relax_pins:
        # Start from the current exchange. The same dialogue and evidence
        # loops consider all earlier records, including the former pins.
        required_ids.clear()
        if request.current_user_message and request.current_message_id is not None:
            required_ids.add(request.current_message_id)
        selected = request.model_copy()
        selected_dialogue = required_dialogue[-1:] if window is not None else []
        pinned_dialogue = tuple(selected_dialogue)
        selected_evidence = [item for item in evidence if item.knoxel_id in required_ids]
        selected.prior_dialogue = selected_dialogue
        selected.memories = []
        if context is not None:
            selected.public_context = context.model_copy()
            selected.public_context.evidence = selected_evidence
            selected.public_context.memories = []
        included.append("story evidence pins relaxed")
        selected = without_story_background(selected)
        turns = history_turns(selected, prompts, images, fit_required=True)
        mandatory_tokens = estimator.estimate(turns)
        retained_characters = request.input_budget_tokens
        while mandatory_tokens > request.input_budget_tokens and retained_characters:
            retained_characters //= 2
            selected.selected_action = evidence_excerpt(request.selected_action, retained_characters)
            if window is not None and selected.public_context is not None:
                if window.thoughts:
                    selected.public_context.shard_window = window.fitted(window.dialogue_budget, max(1, retained_characters))
                selected_dialogue = []
                for turn in pinned_dialogue:
                    excerpt = turn.model_copy()
                    excerpt.text = evidence_excerpt(turn.text, retained_characters)
                    selected_dialogue.append(excerpt)
                selected.prior_dialogue = selected_dialogue
            selected.supported_capabilities = []
            selected.unsupported_capabilities = []
            selected.capability_notes = []
            if selected.guidance is not None and request.guidance is not None:
                guidance = request.guidance
                selected.guidance = StoryGuidance(tick_id=guidance.tick_id, later_ids=guidance.later_ids,
                    through_record_id=guidance.through_record_id, observed_at_utc=guidance.observed_at_utc,
                    shard_story="", workspace="", feelings="", regulation=guidance.regulation, goals=(),
                    selected_action=evidence_excerpt(guidance.selected_action, retained_characters), sources=guidance.sources)
            if selected.public_context is not None and context is not None:
                capabilities = context.capabilities.model_copy()
                capabilities.configured = ()
                capabilities.unavailable = ()
                capabilities.notes = ()
                selected.public_context.capabilities = capabilities
                presentation = context.presentation.model_copy()
                if len(presentation.shareable_summary) > retained_characters:
                    presentation.shareable_summary = ""
                presentation.purpose = evidence_excerpt(presentation.purpose, retained_characters)
                selected.public_context.presentation = presentation
                if context.task_receipt is not None:
                    selected.public_context.task_receipt = context.task_receipt.prompt_excerpt(retained_characters)
            turns = history_turns(selected, prompts, images, fit_required=True)
            mandatory_tokens = estimator.estimate(turns)
        if mandatory_tokens > request.input_budget_tokens:
            raise RequiredContextTooLarge(
                f"Story current input and instructions use {mandatory_tokens} estimated tokens; "
                f"ceiling {request.input_budget_tokens}.")
    history: TemporalCoverageSelection | None = None
    history_measurement: TemporalHistoryMeasurement | None = None
    remaining = request.input_budget_tokens - mandatory_tokens
    dialogue_budget = int(remaining * 0.45)
    accepted_tokens = mandatory_tokens
    dialogue_cost = 0
    focus_terms = set(distinctive_terms(request.current_user_message))
    represented_terms: set[str] = set()
    for turn in selected_dialogue:
        represented_terms.update(focus_terms.intersection(distinctive_terms(turn.text)))
    for turn in reversed(speech_history):
        if turn in selected_dialogue or turn.knoxel_id in recent_ids:
            continue
        shared_terms = focus_terms.intersection(distinctive_terms(turn.text))
        new_terms = shared_terms - represented_terms
        pinned_turn = turn.knoxel_id in requested_pins
        if not new_terms and not pinned_turn:
            omitted.append(f"dialogue:{turn.knoxel_id}")
            continue
        trial_dialogue = order_dialogue([*selected_dialogue, turn])
        trial = selected.model_copy()
        trial.prior_dialogue = trial_dialogue
        trial_turns = history_turns(trial, prompts, images)
        trial_tokens = estimator.estimate(trial_turns)
        cost = trial_tokens - accepted_tokens
        if (dialogue_cost + cost > dialogue_budget and not pinned_turn) or trial_tokens > request.input_budget_tokens:
            omitted.append(f"dialogue:{turn.knoxel_id}")
            continue
        selected_dialogue = trial_dialogue
        represented_terms.update(new_terms)
        dialogue_cost += cost
        selected, turns = trial, trial_turns
        accepted_tokens = trial_tokens
    shares = {"history": 0.25, "facts": 0.10, "inner": 0.10, "narratives": 0.06, "rules": 0.04}
    lane_used = {lane: 0 for lane in shares}
    seen_texts = {" ".join(turn.text.casefold().split()) for turn in selected_dialogue}
    seen_texts.add(" ".join(request.current_user_message.casefold().split()))
    ranked_evidence = rank_public_evidence(evidence, prefer_recent=relax_pins)
    if relax_pins:
        ranked_evidence = [item for item in ranked_evidence if item.knoxel_id in requested_pins] + [
            item for item in ranked_evidence if item.knoxel_id not in requested_pins]
    for item in ranked_evidence:
        if any(row.knoxel_id == item.knoxel_id for row in selected_evidence):
            continue
        lane = item.lane if item.lane in shares else "inner"
        text_key = " ".join(item.text.casefold().split())
        if text_key in seen_texts:
            omitted.append(f"memory:{item.knoxel_id}")
            continue
        support_ids: set[int] = {item.knoxel_id}
        pending = [item.knoxel_id]
        while pending:
            record_id = pending.pop()
            for source_id in by_id[record_id].source_ids:
                if source_id in by_id and source_id not in support_ids:
                    support_ids.add(source_id)
                    pending.append(source_id)
        group = [row for row in evidence if row.knoxel_id in support_ids and row not in selected_evidence]
        trial_evidence = [*selected_evidence, *group]
        assert selected.public_context is not None
        trial_context = selected.public_context.model_copy()
        trial_context.evidence = trial_evidence
        trial = selected.model_copy()
        trial.public_context = trial_context
        trial_turns = history_turns(trial, prompts, images)
        trial_tokens = estimator.estimate(trial_turns)
        cost = trial_tokens - accepted_tokens
        lane_full = lane_used[lane] + cost > int(remaining * shares[lane])
        if (lane_full and item.knoxel_id not in requested_pins) or trial_tokens > request.input_budget_tokens:
            omitted.append(f"memory:{item.knoxel_id}")
            continue
        selected_evidence = trial_evidence
        selected, turns = trial, trial_turns
        accepted_tokens = trial_tokens
        lane_used[lane] += cost
        seen_texts.add(text_key)
    if context is None:
        for memory in rank_memory_texts(request.memories, request.current_user_message):
            trial = selected.model_copy()
            trial.memories = [*selected.memories, memory.text]
            trial_turns = history_turns(trial, prompts, images)
            if estimator.estimate(trial_turns) <= request.input_budget_tokens:
                selected, turns = trial, trial_turns
                included.append(f"plain-memory:{memory.position}")
            else:
                omitted.append(f"plain-memory:{memory.position}")
    if compact_background:
        trial = selected.model_copy()
        trial.guidance = request.guidance
        trial.workspace = request.workspace
        trial.feelings = request.feelings
        trial.goals = request.goals
        if trial.public_context is not None and context is not None:
            trial.public_context = trial.public_context.model_copy()
            trial.public_context.shard_story = context.shard_story
            trial.public_context.shard_story_ids = context.shard_story_ids
            trial.public_context.situational_guidance = context.situational_guidance
            trial.public_context.ontology = context.ontology
        trial_turns = history_turns(trial, prompts, images)
        if estimator.estimate(trial_turns) <= request.input_budget_tokens:
            selected, turns = trial, trial_turns
        else:
            omitted.append("expanded Story guidance")
    if selected.public_context is not None and selected.public_context.temporal_history is not None:
        lifetime = select_story_history(selected, prompts, estimator, images)
        history = lifetime.coverage
        history_measurement = TemporalHistoryMeasurement(mandatory_tokens, lifetime.minimum_rendered_tokens,
            lifetime.rendered_tokens, request.input_budget_tokens - lifetime.baseline_tokens, lifetime.refinement_attempts)
        selected, turns = lifetime.request, lifetime.turns
        selected_evidence = list(selected.public_context.evidence) if selected.public_context is not None else []
        selected_dialogue = list(selected.prior_dialogue)
    artifact_ids = {line.record_id for line in story_artifact_lines(selected, prompts)}
    source_ids = {turn.knoxel_id for turn in selected_dialogue if turn.knoxel_id is not None}
    opening_ids = set(selected.opening_reference_ids).intersection(item.knoxel_id for item in selected_evidence)
    source_ids.update(artifact_ids, opening_ids, visible_background_ids(selected))
    if selected.current_user_message and selected.current_message_id is not None:
        source_ids.add(selected.current_message_id)
    if selected.minecraft_death_record_id is not None:
        source_ids.add(selected.minecraft_death_record_id)
    selected.required_evidence_ids = tuple(sorted(requested_pins.intersection(source_ids)))
    omitted.extend(f"required:{key}" for key in sorted(requested_pins - source_ids))
    included.extend(f"memory:{item.knoxel_id}" for item in selected_evidence if item.knoxel_id in artifact_ids or item.knoxel_id in opening_ids)
    included.extend(f"dialogue:{turn.knoxel_id}" for turn in selected_dialogue if turn.knoxel_id is not None)
    if window is not None:
        included.extend(f"private:{thought.record_id}" for thought in window.thoughts if thought.record_id in source_ids)
        omitted.extend(f"private:{thought.record_id}" for thought in window.thoughts if thought.record_id not in source_ids)
    included_names = set(included)
    omitted = [name for name in omitted if name not in included_names]
    selection = PromptSelection(tuple(turns), tuple(included), tuple(omitted), estimator.estimate(turns),
                                tuple(sorted(source_ids)), ())
    speech_vision(context).verify(turns)
    return StoryPrompt(selected, selection, history, history_measurement)


def without_story_background(request: StoryRequest) -> StoryRequest:
    """Remove expanded background while keeping the current move and task facts."""
    selected = request.model_copy()
    selected.workspace = ""
    selected.feelings = ""
    selected.goals = []
    guidance = request.guidance
    if guidance is not None:
        selected.guidance = StoryGuidance(tick_id=guidance.tick_id, later_ids=guidance.later_ids,
            through_record_id=guidance.through_record_id, observed_at_utc=guidance.observed_at_utc,
            shard_story="", workspace="", feelings="", regulation=guidance.regulation, goals=(),
            selected_action=guidance.selected_action, sources=guidance.sources)
    if request.public_context is not None:
        selected.public_context = request.public_context.model_copy()
        selected.public_context.shard_story = ""
        selected.public_context.shard_story_ids = ()
        selected.public_context.situational_guidance = None
        selected.public_context.ontology = []
    return selected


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
