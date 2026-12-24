"""Fit the Story timeline and verify what its displayed memories quote from public speech."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime

from pm.context_render.budget import TokenEstimator
from pm.context_render.images import ImageBudget
from pm.context_render.prompt import RenderedPrompt
from pm.context_render.turns import Turn
from pm.memory.retrieval import distinctive_terms
from pm.memory.temporal_context import TemporalHistoryItem, TemporalCoverageSelection
from pm.records.enums import FeatureType
from workflows.dialogue_story.schemas import StoryRequest, StoryPrompts
from workflows.public_speech.public_context import DialogueTurn, EvidenceItem, PublicContext, order_dialogue


@dataclass(frozen=True, slots=True)
class StoryHistorySelection:
    request: StoryRequest
    turns: tuple[Turn, ...]
    coverage: TemporalCoverageSelection


@dataclass(order=True, frozen=True, slots=True)
class RankedRecall:
    """Priority among verified public passages for the present question."""
    negative_overlap: int
    negative_relevance: float
    negative_id: int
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


def select_story_history(request: StoryRequest, prompts: StoryPrompts, estimator: TokenEstimator,
                         images: ImageBudget, remaining_tokens: int) -> StoryHistorySelection:
    """Recall public speech on demand, leaving all private temporal features with cognition.

    A derived state update can point to an exact quote in a much longer public
    message. Only the matching public passage is eligible. The surrounding
    interpretation never becomes evidence for the writer.
    """
    context = request.public_context
    if context is None or context.temporal_history is None or request.input_budget_tokens is None:
        raise ValueError("Topical recall needs dated evidence and a writer budget.")
    history = context.temporal_history.items
    represented = visible_history_ids(request, prompts)
    focus = recall_terms(request.current_user_message)
    plan = context.action_plan
    requested = set(request.required_evidence_ids)
    if plan and not plan.shareable_facts:
        requested.update(plan.evidence_ids)
    question = request.current_user_message.casefold()
    retrospective = bool(re.search(
        r"\b(remember|recall|recap|previously|yesterday|earlier|last time|used to|told you|who wrote|what did)\b", question))
    candidates: list[RankedRecall] = []
    speakers = {request.partner_name, request.companion_name}
    public = {row.record_id: row for row in history if historical_utterance(row, speakers)
              and row.source in speakers}
    if remaining_tokens > 0 and (retrospective or requested):
        for row in history:
            if row.record_id in represented or not (retrospective or row.record_id in requested):
                continue
            passage = ""
            if row.record_id in public:
                if row.token_cost <= remaining_tokens:
                    passage = row.content
            elif (row.feature_type == FeatureType.StateUpdate and row.source == request.partner_name
                  and row.evidence_role == "derived"):
                for source_id in row.source_ids:
                    source = public.get(source_id)
                    if (source is None or not source.public_utterance or source.source != row.source
                            or source.started_at > row.started_at):
                        continue
                    for quote in quoted_passages(source.content, row.content):
                        if focus.intersection(recall_terms(quote)):
                            passage = quote
                            break
                    if passage:
                        break
            if not passage:
                continue
            overlap = len(focus.intersection(recall_terms(passage)))
            if overlap == 0 and row.record_id not in requested:
                continue
            selected = row.model_copy()
            if passage != row.content:
                selected = row.model_copy(update={"content": passage})  # pm-lint: allow PM005 -- exact public quotation
            candidates.append(RankedRecall(-overlap, -row.relevance, -row.record_id, selected))

    fitted = request
    turns = history_turns(request, prompts, images, fit_required=True)
    used = 0
    accepted: list[TemporalHistoryItem] = []
    for candidate in sorted(candidates):
        row = candidate.item
        if row.record_id in represented or represented.intersection(row.source_ids):
            continue
        cost = estimator.text_tokens(row.content)
        if used + cost > remaining_tokens:
            continue
        trial = history_request(fitted, (row,), represented)
        if row.record_id not in public:
            # Give an exact, attributed public passage its own dated evidence line.
            assert trial.public_context is not None
            quote = trial.public_context.evidence[-1]
            quote.lane = "facts"
            quote.text = f"Earlier words from {row.source}: {row.content}"
        proposal = history_turns(trial, prompts, images)
        if proposal == turns or estimator.estimate(proposal) > request.input_budget_tokens:
            continue
        represented.add(row.record_id)
        represented.update(row.source_ids)
        accepted.append(row)
        fitted, turns = trial, proposal
        used += cost
        if len(accepted) >= 2:
            break

    selected_ids = {row.record_id for row in accepted}
    omitted = tuple(row.record_id for row in history if row.kind == "feature" and row.record_id not in represented)
    coverage = TemporalCoverageSelection(tuple(accepted), used, used, 0, tuple(sorted(selected_ids)), omitted)
    return StoryHistorySelection(fitted, turns, coverage)
