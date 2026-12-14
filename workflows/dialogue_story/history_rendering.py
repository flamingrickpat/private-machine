from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

from pm.context_render.budget import TokenEstimator
from pm.context_render.images import ImageBudget
from pm.context_render.turns import Role, Turn
from pm.memory.temporal_context import (TemporalCoverageProblem, TemporalHistoryInput, TemporalHistoryItem,
    TemporalCoverageSelection, TemporalSelectionSettings)
from pm.records.enums import FeatureType
from workflows.dialogue_story.schemas import StoryRequest, StoryPrompts
from workflows.public_speech.public_context import DialogueTurn, EvidenceItem, PublicContext, order_dialogue, plain_memory_text
from workflows.dialogue_story.media import split_story_attachments
from workflows.public_speech.story_rendering import dialogue_lines


@dataclass(frozen=True, slots=True)
class StoryHistorySelection:
    request: StoryRequest
    turns: tuple[Turn, ...]
    coverage: TemporalCoverageSelection
    baseline_tokens: int
    minimum_rendered_tokens: int
    rendered_tokens: int
    refinement_attempts: int


@dataclass(order=True, frozen=True, slots=True)
class ChronologicalHistoryUnit:
    started_at: datetime
    record_id: int
    item: TemporalHistoryItem = field(compare=False)


def historical_speakers(request: StoryRequest) -> set[str]:
    """Names available when an older capture does not retain per-record provenance."""
    names = {request.companion_name, request.partner_name}
    if request.current_message_speaker:
        names.add(request.current_message_speaker)
    names.update(turn.speaker for turn in request.prior_dialogue if turn.kind == "speech")
    return names


def historical_utterance(item: TemporalHistoryItem, known_speakers: set[str]) -> bool:
    if item.kind != "feature" or item.feature_type != FeatureType.Dialogue:
        return False
    if item.public_utterance is not None:
        return item.public_utterance
    # Earlier captures retained the name and evidence role, without the
    # original feature's visibility or provenance. Use the known cast only.
    return item.source in known_speakers and item.evidence_role in ("", "user_report", "companion_utterance")


def history_evidence(item: TemporalHistoryItem) -> EvidenceItem:
    private = item.feature_type in {FeatureType.Thought, FeatureType.InnerMonologue}
    if item.kind == "summary":
        kind = "interpretation"
    elif private:
        kind = "speculation"
    elif item.evidence_role == "internal_state":
        kind = "internal_state"
    elif item.public_utterance:
        kind = "utterance"
    elif item.feature_type == FeatureType.Dialogue:
        kind = "attributed_record"
    else:
        kind = "interpretation" if item.evidence_role == "interpretation" else "observation"
    moment = item.started_at.strftime("%d %b %Y %H:%M")
    if item.kind == "summary":
        ending = item.ended_at.strftime("%d %b %Y %H:%M")
        text = f"Recollection ({moment} to {ending}): {item.content}"
    elif item.public_utterance:
        text = f"{item.source} said: {item.content}"
    elif item.feature_type == FeatureType.Dialogue:
        text = f"Earlier dialogue record ({moment}): {item.content}"
    else:
        private_label = "private " if item.evidence_role in {"interpretation", "internal_state"} else ""
        feature_name = item.feature_type.value if item.feature_type is not None else "experience"
        text = f"Earlier {private_label}{feature_name} ({moment}): {item.content}"
    return EvidenceItem(knoxel_id=item.record_id, text=text, memory_kind=kind,
        source_ids=list(item.source_ids), timestamp=item.ended_at.isoformat(),
        evidence_role=item.evidence_role or ("derived" if item.kind == "summary" else "interpretation"), lane="history")


def history_review_context(context: PublicContext, items: tuple[TemporalHistoryItem, ...]) -> PublicContext:
    selected = context.model_copy()
    evidence = {item.knoxel_id: item for item in context.evidence}
    for item in items:
        evidence[item.record_id] = history_evidence(item)
    selected.evidence = list(evidence.values())
    selected.temporal_history = None
    selected.memories = []
    return selected


def visible_history_ids(request: StoryRequest, prompts: StoryPrompts) -> set[int]:
    """Identify records actually rendered in Story after duplicate artifact text is filtered."""
    from workflows.dialogue_story.steps import story_artifact_lines, visible_background_ids
    shown = visible_background_ids(request)
    shown.update(line.record_id for line in story_artifact_lines(request, prompts))
    if request.public_context is not None:
        shown.update(item.knoxel_id for item in request.public_context.evidence if item.knoxel_id in request.opening_reference_ids)
    shown.update(turn.knoxel_id for turn in request.prior_dialogue if turn.knoxel_id is not None)
    if request.current_message_id is not None and request.current_user_message:
        shown.add(request.current_message_id)
    return shown


def history_request(request: StoryRequest, items: tuple[TemporalHistoryItem, ...], represented: set[int]) -> StoryRequest:
    context = request.public_context
    if context is None:
        raise ValueError("Full temporal story history requires its public context.")
    selected = request.model_copy()
    selected_context = context.model_copy()
    dialogue = list(request.prior_dialogue)
    speakers = historical_speakers(request)
    evidence = {row.knoxel_id: row for row in context.evidence}
    for item in items:
        if item.record_id in represented:
            continue
        if historical_utterance(item, speakers):
            dialogue.append(DialogueTurn(speaker=item.source, text=item.content, knoxel_id=item.record_id,
                timestamp=item.started_at.isoformat()))
        else:
            evidence[item.record_id] = history_evidence(item)
    selected.prior_dialogue = order_dialogue(dialogue)
    selected_context.evidence = list(evidence.values())
    selected_context.memories = []
    selected.public_context = selected_context
    return selected


def history_turns(request: StoryRequest, prompts: StoryPrompts, images: ImageBudget,
                  *, fit_required: bool = False) -> tuple[Turn, ...]:
    from workflows.dialogue_story.steps import build_story_messages
    return images.resolve(tuple(build_story_messages(request, prompts)), fit_required=fit_required)


def select_story_history(request: StoryRequest, prompts: StoryPrompts,
                         estimator: TokenEstimator, images: ImageBudget) -> StoryHistorySelection:
    context = request.public_context
    if context is None or context.temporal_history is None or request.input_budget_tokens is None:
        raise ValueError("Story temporal selection requires its frozen lifetime catalog and actual input ceiling.")
    baseline_turns = history_turns(request, prompts, images, fit_required=True)
    baseline_tokens = estimator.estimate(baseline_turns)
    represented = visible_history_ids(request, prompts)
    priced: list[TemporalHistoryItem] = []
    speakers = historical_speakers(request)
    for item in context.temporal_history.items:
        if item.record_id in represented:
            cost = 0
        elif historical_utterance(item, speakers):
            split = split_story_attachments([DialogueTurn(speaker=item.source, text=item.content,
                knoxel_id=item.record_id, timestamp=item.started_at.isoformat())])
            lines = [Turn(Role.Assistant, f'{row.speaker} says: "{row.text}"') for row in dialogue_lines(split.speech)]
            lines.extend(Turn(Role.User, row.text) for row in split.artifacts)
            cost = estimator.estimate(images.resolve(lines)) - estimator.estimate(())
        else:
            entry = Turn(Role.User, "- " + plain_memory_text(history_evidence(item).text))
            cost = estimator.estimate(images.resolve((entry,))) - estimator.estimate(())
        priced.append(item.model_copy(update={"token_cost": cost}))  # pm-lint: allow PM005 -- preserve the frozen source when pricing
    problem = TemporalCoverageProblem(TemporalHistoryInput(items=tuple(priced)))
    minimum = problem.minimum_cover()
    minimum_request = history_request(request, minimum.items, represented)
    minimum_turns = history_turns(minimum_request, prompts, images)
    minimum_tokens = estimator.estimate(minimum_turns)
    # Preserve as much chronological coverage as the remaining prompt permits.
    # Spend the smaller raw-detail allowance only after the coarsest cover fits.
    detail_allowance = min(4096, request.input_budget_tokens // 4)
    history_ceiling = min(request.input_budget_tokens, minimum_tokens + detail_allowance)
    whole_life_fits = minimum_tokens <= request.input_budget_tokens
    token_budget = max(0, minimum.total_tokens + history_ceiling - minimum_tokens)
    attempts = 0
    while True:
        attempts += 1
        if whole_life_fits and token_budget <= minimum.total_tokens:
            coverage = minimum
            selected, turns, tokens = minimum_request, minimum_turns, minimum_tokens
        else:
            coverage = problem.select(TemporalSelectionSettings(max_tokens=token_budget,
                allow_coverage_omissions=not whole_life_fits))
            selected = history_request(request, coverage.items, represented)
            turns = history_turns(selected, prompts, images)
            tokens = estimator.estimate(turns)
        if tokens <= history_ceiling:
            break
        if token_budget == 0:
            omitted = tuple(item.record_id for item in minimum.items)
            coverage = problem.selection((), omitted)
            selected, turns, tokens = request, baseline_turns, baseline_tokens
            break
        token_budget = max(0, token_budget - (tokens - history_ceiling))
    if not whole_life_fits:
        coarse_by_id = {item.record_id: item for item in minimum.items}
        for record_id in reversed(coverage.omitted_record_ids):
            room = history_ceiling - tokens
            if room == 0:
                break
            unit = coarse_by_id[record_id]
            # Joining neighboring blocks can save a turn header and day marker.
            # Try a borderline unit when its text can fit. Rebuilding a full
            # prompt for every long omitted transcript stalls an older home.
            if unit.token_cost > room and estimator.text_tokens(unit.content) > room:
                continue
            trial_items = (*coverage.items, unit)
            ordered = sorted(ChronologicalHistoryUnit(item.started_at, item.record_id, item) for item in trial_items)
            trial_items = tuple(unit.item for unit in ordered)
            trial_request = history_request(request, trial_items, represented)
            trial_turns = history_turns(trial_request, prompts, images)
            trial_tokens = estimator.estimate(trial_turns)
            attempts += 1
            if trial_tokens <= history_ceiling:
                selected_ids = {item.record_id for item in trial_items}
                omitted_ids = tuple(item.record_id for item in minimum.items if item.record_id not in selected_ids)
                coverage = problem.selection(trial_items, omitted_ids)
                selected, turns, tokens = trial_request, trial_turns, trial_tokens
    coverage = problem.include_visible_records(coverage, represented)
    if whole_life_fits and coverage.omitted_feature_ids:
        raise ValueError("Story omitted lifetime history although its complete minimum cover fits.")
    return StoryHistorySelection(selected, turns, coverage, baseline_tokens, minimum_tokens, tokens, attempts)
