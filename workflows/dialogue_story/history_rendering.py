"""Fit the Story timeline and verify what its displayed memories quote from public speech."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime

from pm.context_render.budget import TokenEstimator
from pm.context_render.images import ImageBudget
from pm.context_render.prompt import RenderedPrompt
from pm.context_render.turns import Role, Turn
from pm.memory.retrieval import distinctive_terms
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


def quoted_passages(speech: str, memory: str) -> list[str]:
    """Keep contiguous whole sentences shared verbatim. Never join across an omitted clause."""
    passages: list[str] = []
    start: int | None = None
    for sentence in re.finditer(r"\S.*?(?:[.!?](?=\s|$)|(?=\n|$))", speech):
        if sentence.group() not in memory:
            start = None
            continue
        if start is not None and speech[start:sentence.end()] in memory:
            passages[-1] = speech[start:sentence.end()]
        else:
            start = sentence.start()
            passages.append(sentence.group())
    return passages


def recall_terms(text: str) -> set[str]:
    """Allow a possessive in a quoted memory to match the same noun in a draft."""
    return set(distinctive_terms(re.sub(r"['’]s\b", "", text.casefold())))


def review_with_recall(request: StoryRequest, rendered: RenderedPrompt, conversation: list[DialogueTurn],
                       draft: str) -> list[DialogueTurn]:
    """Give the reviewer up to two pertinent quotes without enlarging its dialogue budget.

    A derived memory is a lead only. The partner, direct source, public status,
    verbatim passage and writer visibility must all agree. Keep the question
    last and the quoted source's original time so later corrections still win.
    """
    context = request.public_context
    if context is None or context.temporal_history is None or rendered.temporal_history is None:
        return conversation
    if not conversation or not request.current_user_message or conversation[-1].speaker != request.partner_name:
        return conversation
    shown = set(rendered.visible_source_ids)
    sources = {item.record_id: item for item in context.temporal_history.items
               if item.kind == "feature" and item.feature_type == FeatureType.Dialogue
               and item.public_utterance and item.evidence_role == "user_report"
               and item.source == request.partner_name and item.record_id != request.current_message_id}
    statements = [recall_terms(part) for part in re.split(r"(?<=[.!?])\s+|\n+", draft)]
    matches: list[tuple[float, datetime, int, str]] = []
    for memory in rendered.temporal_history.items:
        if (memory.record_id not in shown or memory.feature_type != FeatureType.StateUpdate
                or memory.evidence_role != "derived" or memory.source != request.partner_name):
            continue
        for key in memory.source_ids:
            source = sources.get(key)
            if source is None or source.started_at > memory.started_at:
                continue
            for passage in quoted_passages(source.content, memory.content):
                terms = recall_terms(passage)
                if not terms or passage not in rendered.raw_text:
                    continue
                # Jaccard similarity per statement keeps a short answer competitive
                # when the rest of the draft talks about several other topics.
                relevance = max(len(terms & line) / len(terms | line) for line in statements)
                if relevance:
                    matches.append((relevance, source.started_at, key, passage))
    if not matches:
        return conversation
    excerpts: dict[int, DialogueTurn] = {}  # pm-lint: allow PM004 -- selected quote by original speech ID
    for _, moment, key, passage in sorted(matches, reverse=True):
        if key in excerpts:
            continue
        excerpts[key] = DialogueTurn(speaker=request.partner_name, text=passage, knoxel_id=key,
                                     timestamp=moment.isoformat(), recalled_excerpt=True)
        if len(excerpts) == 2:  # pm-lint: allow PM005 -- bound the number of prioritized source IDs
            break
    earlier: list[DialogueTurn] = []
    for turn in conversation[:-1]:
        if turn.knoxel_id is not None and turn.knoxel_id in excerpts:
            # A full spoken turn already fitted. Give it the same priority and retain its surrounding context.
            excerpts.pop(turn.knoxel_id)
            turn = turn.model_copy()
            turn.recalled_excerpt = True
        earlier.append(turn)
    return [*order_dialogue([*earlier, *excerpts.values()]), conversation[-1]]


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
