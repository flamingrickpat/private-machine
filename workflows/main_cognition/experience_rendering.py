from __future__ import annotations

from dataclasses import dataclass, replace

from pm.context_render.budget import TokenEstimator
from pm.context_render.prompt import EvidenceDecision, RenderedPrompt, RenderSettings, require_rendered_prompt
from pm.context_render.story import RecordView, story_line
from pm.context_render.turns import Role, Turn, format_content
from pm.memory.retrieval import distinctive_terms
from workflows.main_cognition.prompt_values import ExperienceTemplateValues
from workflows.main_cognition.rendering import CognitionStoryInput, cognition_story_turns, render_cognition_guidance, fit_story_frame


@dataclass(frozen=True, slots=True)
class ExperienceRenderInput:
    story: CognitionStoryInput
    instruction_template: str
    seed: str
    entered_ids: tuple[int, ...]
    records: dict[int, RecordView]
    priorities: dict[int, float]


@dataclass(order=True, frozen=True, slots=True)
class ExperienceEvidenceRank:
    negative_priority: float
    record_id: int


@dataclass(frozen=True, slots=True)
class ExperienceSelection:
    entered_ids: frozenset[int]
    story_ids: frozenset[int]


def experience_turns(input: ExperienceRenderInput, selection: ExperienceSelection) -> tuple[Turn, ...]:
    entered = "\n".join(story_line(input.records[record_id], with_id=True)
                        for record_id in sorted(selection.entered_ids)) or "(nothing newly selected)"
    instruction = format_content(input.instruction_template, ExperienceTemplateValues(entered=entered)).text
    frame = replace(input.story, operation="subjective experience", instruction=instruction)
    turns = cognition_story_turns(frame, selection.story_ids)
    if input.seed:
        turns = (*turns, Turn(Role.Assistant, input.seed))
    return turns


def render_experience(input: ExperienceRenderInput, settings: RenderSettings) -> RenderedPrompt:
    story = input.story
    if story.situations:
        story = replace(story, guidance=render_cognition_guidance(list(story.situations), settings,
                        represented_ids=story.represented_ids()), situations=())
        input = replace(input, story=story)
    required: set[int] = set()
    optional: set[int] = set()
    for shard in story.shards:
        if shard.key.kind == "entity":
            required.update(shard.tail_ids[-2:])
        optional.update(shard.item_ids)
        optional.update(shard.tail_ids)
    shared: set[int] = set(story.window.source_ids) if story.window is not None else set()
    required.difference_update(story.new_ids | shared)
    optional.difference_update(shared)
    selected = ExperienceSelection(frozenset(), frozenset(required))
    estimator = TokenEstimator(estimate_factor=settings.estimate_factor)
    turns = experience_turns(input, selected)
    relax_pins = bool(required) and estimator.estimate(turns) > settings.input_ceiling
    if relax_pins:
        required.clear()
        selected = ExperienceSelection(frozenset(), frozenset())
        turns = experience_turns(input, selected)
    if estimator.estimate(turns) > settings.input_ceiling:
        frame = replace(story, instruction=format_content(input.instruction_template, ExperienceTemplateValues(
            entered="(nothing newly selected)")).text)
        input = replace(input, story=fit_story_frame(frame, settings))
        turns = experience_turns(input, selected)
    baseline = require_rendered_prompt("subjective experience", turns, settings)
    entered_ceiling = baseline.estimated_tokens + (settings.input_ceiling - baseline.estimated_tokens) * 2 // 3
    decisions = [EvidenceDecision(record_id, input.priorities[record_id], True, "mandatory current experience")
                 for record_id in sorted(required | set(story.new_ids))]
    for record_id in sorted(shared):
        included = input.story.window is not None and record_id in input.story.window.source_ids
        decisions.append(EvidenceDecision(record_id, 7, included,
            "recent shard context" if included else "shortened to fit the model"))
    seen = required | set(story.new_ids) | shared
    ranks = sorted(ExperienceEvidenceRank(-input.priorities[record_id], record_id) for record_id in input.entered_ids)
    for rank in ranks:
        record_id = rank.record_id
        if record_id in seen:
            continue
        trial = ExperienceSelection(selected.entered_ids | {record_id}, selected.story_ids - {record_id})
        included = estimator.estimate(experience_turns(input, trial)) <= entered_ceiling
        if included:
            selected = trial
            seen.add(record_id)
        decisions.append(EvidenceDecision(record_id, -rank.negative_priority, included,
            "newly conscious salience" if included else "new awareness allocation"))
    focus_terms = set(distinctive_terms(story.new_events + " " + story.feeling))
    ranks = sorted(ExperienceEvidenceRank(-input.priorities[record_id], record_id) for record_id in optional)
    for rank in ranks:
        record_id = rank.record_id
        if record_id in required or record_id in selected.entered_ids or record_id in story.new_ids:
            continue
        record = input.records[record_id]
        if record_id in seen:
            continue
        if not focus_terms.intersection(distinctive_terms(record.content)):
            decisions.append(EvidenceDecision(record_id, -rank.negative_priority, False, "unrelated to current event or feeling"))
            continue
        trial = ExperienceSelection(selected.entered_ids, selected.story_ids | {record_id})
        included = estimator.estimate(experience_turns(input, trial)) <= settings.input_ceiling
        if included:
            selected = trial
            seen.add(record_id)
        decisions.append(EvidenceDecision(record_id, -rank.negative_priority, included,
            "current experience relevance" if included else "experience context allocation"))
    groups = ("workspace evidence pins relaxed",) if relax_pins else ()
    return require_rendered_prompt("subjective experience", experience_turns(input, selected), settings,
        tuple(decisions), selected_groups=(*groups, *(str(record_id) for record_id in sorted(selected.entered_ids))))
