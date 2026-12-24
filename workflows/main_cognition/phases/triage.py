"""Triage phase: rate each stimulus and each stimulus group.

The story-frame fitter bounds the evidence before the cycle event compiler
offers E event labels and H history labels. The model classifies each
stimulus by relevance, urgency, and input kind, and sets the codelet budget
of the cycle. This decides how much effort the rest of the cycle spends.
The phase then gives each stimulus group the highest category of its
stimuli. The category sets the group's option count. Every group can
choose an action, including deliberate silence. The phase never writes memory.

Triage must stay fast, so its prompt never plans for more than
:data:`TRIAGE_CONTEXT_WINDOW_TOKENS` of serving context, even when the
configured model window is larger. :func:`fit_messages` keeps the story
frame, the new events, and the newest dialogue lines of each partner.
Other shown workspace records and retrieved evidence compete by
:class:`TriageContextTier` through the shared selector in
:mod:`pm.context_render.budget`: accepted entity context first, then the
latest dialogue, the strongest narratives, the latest thoughts, other
workspace records, and retrieved evidence last. If the base prompt exceeds
its budget, a compact prompt keeps the original new stimuli and the phase
instructions. Early input triage (:mod:`workflows.input_triage.steps`) uses
the same fitting.
"""
from __future__ import annotations

from workflows.main_cognition.phases.event_selection import classify_events
from workflows.main_cognition.phases.selection_input import CycleDecisionInput, EVENT_TRIAGE, cycle_compiler
from workflows.main_cognition.prompt_values import TriageTemplateValues

from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Literal

from pm_workflows.python_role import RoleContext

from pm.constants import CODELET_BUDGET_DEFAULT, CODELET_BUDGET_MAX
from pm.context_render.budget import evidence_excerpt, ContextBudget, ContextGroup, PromptSelection, RequiredContextTooLarge
from pm.context_render.images import ImageCatalog, resolve_media
from pm.context_render.story import fill_story_names
from pm.context_render.turns import Content, Role, Turn, format_content
from pm.llm.structured import JsonOutputError, extract_json
from pm.llm.role_model import role_model
from pm.context_render.prompt import RenderSettings,  require_rendered_prompt
from pm.records.workspace import WorkspaceShard

from workflows.main_cognition.cycle_work import CycleWork
from workflows.main_cognition.prompt_config import PhasePrompts
from workflows.main_cognition.phases.intake import group_key, group_stimuli
from workflows.main_cognition.phases.model import grounding_turn, phase_prompts
from workflows.main_cognition.schemas import TriageCheck, TRIAGE_CATEGORIES, TriageResult, TriageItem
from workflows.main_cognition.story_prefix import StoryPrefix, shard_label, shown_shards, story_entities

#: Triage categories from the least to the most important.
CATEGORIES = TRIAGE_CATEGORIES

# Leave output room for one full classification and its constraints per input.
TRIAGE_STIMULI_PER_BATCH = 12

#: Largest serving context, in tokens, that one triage prompt may plan for.
#: The configured input fraction of this window is the triage input ceiling.
#: A smaller configured model window wins.
TRIAGE_CONTEXT_WINDOW_TOKENS = 32_768

#: Newest dialogue lines of each partner tail that every triage prompt keeps.
TRIAGE_REQUIRED_DIALOGUE_LINES = 4

#: Narratives with the highest activation that rank above the latest thoughts.
#: The other narratives compete as ordinary workspace records.
TRIAGE_LEADING_NARRATIVES = 3


class TriageContextTier(IntEnum):
    """Importance class of one optional triage record. A higher tier enters the prompt first.

    Inside one tier, newer tail lines and higher activation or retrieval
    scores enter first.
    """

    RetrievedEvidence = 0
    WorkspaceRecord = 1
    LatestThought = 2
    LeadingNarrative = 3
    LatestDialogue = 4
    EntityContext = 5


@dataclass(frozen=True, slots=True)
class TriageCandidate:
    """One optional record of the triage prompt and where the prompt shows it."""

    record_id: int
    place: Literal["workspace", "evidence"]
    tier: TriageContextTier


@dataclass(frozen=True, slots=True)
class TriageContext:
    """The selectable context of one triage prompt.

    ``required_ids`` are workspace records that every triage prompt shows.
    ``candidates`` maps each optional context group name to its record.
    """

    required_ids: frozenset[int]
    candidates: dict[str, TriageCandidate]
    groups: tuple[ContextGroup, ...]


@dataclass(frozen=True, slots=True)
class TriagePrompt:
    """One fitted triage prompt and the selection that produced it."""

    turns: list[Turn]
    selection: PromptSelection
    input_ceiling: int

    retained_stimulus_characters: int | None = None

    def shown_stimulus_texts(self, work: CycleWork) -> dict[int, str]:  # pm-lint: allow PM004 -- rendered stimulus text by source ID
        shown: dict[int, str] = {}  # pm-lint: allow PM004 -- rendered stimulus text by source ID
        for stimulus in work.request.stimuli:
            text = work.prompt_summaries.get(stimulus.knoxel_id, stimulus.text)
            if self.retained_stimulus_characters is not None:
                text = evidence_excerpt(text, self.retained_stimulus_characters)
            shown[stimulus.knoxel_id] = text
        return shown  # pm-lint: allow PM005 -- rendered stimulus text by source ID

    def summary(self) -> str:
        """Describe the fitting for the phase receipt."""
        optional_shown = len(self.selection.included) - 1  # Without the required group.
        return (f"{optional_shown} optional records shown, {len(self.selection.omitted)} omitted, "
                f"estimated {self.selection.estimated_tokens} of {self.input_ceiling} input tokens")


def render_stimuli(work: CycleWork, retained_characters: int | None = None) -> str:
    """Render each stimulus with its id, source, kind, text, and the story part of its group."""
    lines: list[str] = []
    for stimulus in work.request.stimuli:
        part = shard_label(group_key(stimulus, work.request), work.request)
        text = work.prompt_summaries.get(stimulus.knoxel_id, stimulus.text)
        if retained_characters is not None:
            text = evidence_excerpt(text, retained_characters)
        lines.append(f"- id={stimulus.knoxel_id} source={stimulus.source} "
                     f"kind={stimulus.kind} text={text!r} part={part}")
    return "\n".join(lines) or "(none)"


def build_messages(work: CycleWork, prompts: PhasePrompts, prefix: StoryPrefix) -> list[Turn]:
    """Return the shared story prefix and then the triage instruction as the last turn."""
    user = triage_instruction(work, prefix.fill(prompts.user_template), include_background=True)
    return prefix.ask(user)


def triage_instruction(work: CycleWork, template: str, *, include_background: bool,
                       retained_characters: int | None = None) -> str:
    """Render the same classification rules for the full and compact prompts."""
    feelings = work.state_summary if include_background else ""
    goals = "; ".join(work.request.active_goals) if include_background else ""
    return format_content(template, TriageTemplateValues(
        state_summary=feelings or "(no feeling recorded yet)",
        active_goals=goals or "(nothing in particular)",
        stimuli=render_stimuli(work, retained_characters),
        budget_max=str(CODELET_BUDGET_MAX),
        budget_default=str(CODELET_BUDGET_DEFAULT))).text


def rate_groups(work: CycleWork) -> None:
    """Copy the triage categories onto the stimulus groups of the state.

    A group gets the highest category of its stimuli. A group without a
    rated stimulus keeps an empty category and the ordinary option count.
    """
    for group in work.state.stimulus_groups:
        categories = [item.category for item in work.triage.items if item.knoxel_id in group.stimulus_ids]
        if not categories:
            continue
        ranks = [CATEGORIES.index(name) for name in categories]
        group.category = CATEGORIES[max(ranks)]
        group.insignificant = max(ranks) == 0


def triage_budget(context: RoleContext) -> ContextBudget:
    """Return the triage input budget: min(32k, serving context) times the configured input fraction."""
    session = role_model(context.runtime)
    settings = session.render_settings()
    window = min(TRIAGE_CONTEXT_WINDOW_TOKENS, settings.context_window)
    fraction = min(settings.input_fraction, settings.input_ceiling / window)
    return ContextBudget(context_window=window, input_fraction=fraction)


def _tier_salience(tier: TriageContextTier, position: int, count: int) -> float:
    """Return the salience of the record at ``position`` of ``count`` ascending records of one tier.

    The value stays below the next tier, so every record of a higher tier
    enters the prompt first.
    """
    return tier + 0.9 * (position + 1) / count


@dataclass(frozen=True, slots=True)
class TriageOffer:
    tier: TriageContextTier
    salience: float


def _offer(offers: dict[int, TriageOffer], record_id: int,
           tier: TriageContextTier, salience: float) -> None:
    """Keep the strongest offer of a record that the story shows in more than one place."""
    if record_id in offers and offers[record_id].salience >= salience:
        return
    offers[record_id] = TriageOffer(tier=tier, salience=salience)


def _shard_offers(work: CycleWork, shard: WorkspaceShard, required_ids: set[int],
                  offers: dict[int, TriageOffer], *, pin_dialogue: bool) -> None:
    """Rank the tail and the items of one shown shard for the triage prompt."""
    # ``tail_ids`` is oldest first, so a later position is a newer line.
    tail_ids = list(dict.fromkeys(shard.tail_ids))
    if shard.key.kind == "entity":
        tail_tier = TriageContextTier.LatestDialogue
        if pin_dialogue:
            required_ids.update(tail_ids[-TRIAGE_REQUIRED_DIALOGUE_LINES:])
    else:
        tail_tier = TriageContextTier.LatestThought
    for position, record_id in enumerate(tail_ids):
        _offer(offers, record_id, tail_tier, _tier_salience(tail_tier, position, len(tail_ids)))

    items_by_activation = sorted(shard.items, key=lambda item: item.activation_at_entry)
    strongest_narratives = [item.record_id for item in reversed(items_by_activation)
                            if work.records[item.record_id].record_class == "Narrative"]
    leading_narratives = set(strongest_narratives[:TRIAGE_LEADING_NARRATIVES])
    for position, item in enumerate(items_by_activation):
        if item.required_by == "entity_context":
            tier = TriageContextTier.EntityContext
        elif item.record_id in leading_narratives:
            tier = TriageContextTier.LeadingNarrative
        else:
            tier = TriageContextTier.WorkspaceRecord
        _offer(offers, item.record_id, tier, _tier_salience(tier, position, len(items_by_activation)))


def triage_context(work: CycleWork, *, pin_dialogue: bool = True) -> TriageContext:
    """Return the required records and the ranked optional groups of one triage prompt.

    The new events are always part of the prompt and need no group. The
    newest dialogue lines of each partner shard are required. Every other
    shown workspace record and every retrieved evidence row is optional.
    """
    required_ids: set[int] = set()
    if work.request.shard_window is not None:
        required_ids.update(work.request.shard_window.source_ids)
    offers: dict[int, TriageOffer] = {}
    for shard in shown_shards(work):
        _shard_offers(work, shard, required_ids, offers, pin_dialogue=pin_dialogue)

    candidates: dict[str, TriageCandidate] = {}
    groups = [ContextGroup(name="required triage context", content=Content(""), salience=0, required=True,
                           source_ids=tuple(sorted(required_ids)))]
    for record_id, offer in offers.items():
        if record_id in required_ids:
            continue
        name = f"{offer.tier.name}:{record_id}"
        candidates[name] = TriageCandidate(record_id=record_id, place="workspace", tier=offer.tier)
        groups.append(ContextGroup(name=name, content=Content(""), salience=offer.salience, source_ids=(record_id,)))

    return TriageContext(required_ids=frozenset(required_ids), candidates=candidates, groups=tuple(groups))


def selected_work(work: CycleWork, workspace_ids: set[int], evidence_ids: set[int]) -> CycleWork:
    """Return a shallow view of ``work`` whose shards and evidence hold only the selected records.

    The view exists only to render the prompt. The phase classifies with,
    and returns, the complete ``work``. Shards that the story does not show
    are emptied too; no prompt reads them.
    """
    def trimmed(shard: WorkspaceShard) -> WorkspaceShard:
        items = [item for item in shard.items if item.record_id in workspace_ids]
        tail_ids = [record_id for record_id in shard.tail_ids if record_id in workspace_ids]
        selected = shard.model_copy()
        selected.items = items
        selected.tail_ids = tail_ids
        return selected

    workspace = work.state.workspace
    entity_shards = {key: trimmed(shard) for key, shard in workspace.entity_shards.items()}
    workflow_shards = {key: trimmed(shard) for key, shard in workspace.workflow_shards.items()}
    selected_workspace = workspace.model_copy()
    selected_workspace.self_shard = trimmed(workspace.self_shard)
    selected_workspace.entity_shards = entity_shards
    selected_workspace.workflow_shards = workflow_shards
    request = work.request
    public = request.public_context
    if public is not None:
        evidence = [row for row in public.evidence if row.knoxel_id in evidence_ids]
        # With evidence, grounding shows no memory list. Omitted evidence must not bring it back.
        memories = [] if public.evidence else public.memories
        selected_public = public.model_copy()
        selected_public.evidence = evidence
        selected_public.memories = memories
        request = request.model_copy()
        request.public_context = selected_public
    state = work.state.model_copy()
    state.workspace = selected_workspace
    selected_work = work.model_copy()
    selected_work.request = request
    selected_work.state = state
    return selected_work


def omission_notice(omitted: Sequence[str]) -> str:
    """Tell the model, in story words, that triage left out less important records."""
    if not omitted:
        return ""
    return (f"\n\n(For a quick judgment, {len(omitted)} older or less important story records were left out. "
            "Judge from what is shown.)")


def fit_messages(context: RoleContext, work: CycleWork, *, appended: Sequence[Turn] = ()) -> TriagePrompt:
    """Return the complete grounded triage prompt within the triage input budget.

    The prompt is the story prefix, the private grounding turn, the triage
    instruction, and then ``appended`` (early triage adds its entity
    extraction turn). If necessary, the compact prompt keeps the exact new
    stimuli and classification rules. If it still exceeds the ceiling, raise
    ``RequiredContextTooLarge``. The selection receipt is
    written to ``scratch/triage-context-selection.json``.
    """
    assert context.runtime is not None, "Triage requires an active workflow runtime."
    session = role_model(context.runtime)
    settings = session.render_settings()
    input = TriageRenderInput(work, phase_prompts("triage"), phase_prompts("story"), tuple(appended))
    prompt = render_triage(input, settings)
    context.runtime.environment.write_text("scratch/triage-context-selection.json",
                                           prompt.selection.receipt().model_dump_json(indent=2))
    return prompt


@dataclass(frozen=True, slots=True)
class TriageRenderInput:
    work: CycleWork
    prompts: PhasePrompts
    story_prompts: PhasePrompts
    appended: tuple[Turn, ...]


@dataclass(frozen=True, slots=True, order=True)
class RankedTriageGroup:
    negative_salience: float
    name: str
    group: ContextGroup = field(compare=False)


def render_triage(input: TriageRenderInput, settings: RenderSettings) -> TriagePrompt:
    window = min(TRIAGE_CONTEXT_WINDOW_TOKENS, settings.context_window)
    fraction = min(settings.input_fraction, settings.input_ceiling / window)
    budget = ContextBudget(context_window=window, input_fraction=fraction, estimate_factor=settings.estimate_factor)
    return fit_prompt(input.work, budget, prompts=input.prompts, story_prompts=input.story_prompts,
                      appended=input.appended)


def citation_guide(ids: set[int]) -> Turn:
    eligible = sorted(ids)
    example = eligible[:1]
    return Turn(Role.User, f"Eligible integer knoxel IDs for evidence_ids: {eligible}. "
                f'One valid citation is "evidence_ids": {example}. '
                "Use [] when no evidence applies. Hashes, claim IDs and commit IDs cannot be cited here.")


def assemble_triage(work: CycleWork, selectable: TriageContext, chosen: Sequence[ContextGroup],
                    prompts: PhasePrompts, story_prompts: PhasePrompts, settings: RenderSettings,
                    appended: Sequence[Turn]) -> list[Turn]:
    workspace_ids = set(selectable.required_ids)
    evidence_ids: set[int] = set()
    for group in chosen:
        if group.required:
            continue
        candidate = selectable.candidates[group.name]
        if candidate.place == "workspace":
            workspace_ids.add(candidate.record_id)
        else:
            evidence_ids.add(candidate.record_id)
    shown = selected_work(work, workspace_ids, evidence_ids)
    prefix = StoryPrefix(shown, story_prompts, settings=settings, select_context=False)
    turns = build_messages(shown, prompts, prefix)
    grounding = grounding_turn(shown, emotion=True)
    if grounding is not None:
        turns.insert(len(prefix.turns), grounding)
    eligible = {record_id for group in chosen for record_id in group.source_ids}
    eligible.update(item.knoxel_id for item in work.request.stimuli)
    if work.request.latest_body_observation_id is not None:
        eligible.add(work.request.latest_body_observation_id)
    return [*turns, *appended, citation_guide(eligible)]


def fit_prompt(work: CycleWork, budget: ContextBudget, *, prompts: PhasePrompts, story_prompts: PhasePrompts,
               appended: Sequence[Turn] = ()) -> TriagePrompt:
    settings = RenderSettings(context_window=budget.context_window, input_fraction=budget.input_fraction,
                              reserved_output_tokens=1, correction_tokens=0, estimate_factor=budget.estimate_factor)
    for pin_dialogue in (True, False):
        try:
            return fit_triage_evidence(work, budget, settings, prompts, story_prompts, appended,
                                       pin_dialogue=pin_dialogue)
        except RequiredContextTooLarge:
            continue
    companion = work.request.companion_name
    partners = story_entities(work)
    system = fill_story_names(story_prompts.system_prompt, companion, partners).strip()
    template = fill_story_names(prompts.user_template, companion, partners)
    longest = max((len(item.text) for item in work.request.stimuli), default=0)
    retained = longest
    while True:
        instruction = triage_instruction(work, template, include_background=False, retained_characters=retained)
        current_ids = {item.knoxel_id for item in work.request.stimuli}
        window_capture = work.request.shard_window
        if window_capture is not None:
            current_ids.update(window_capture.source_ids)
            instruction = window_capture.render() + "\n\n" + instruction
        compact = resolve_media((Turn(Role.System, system), citation_guide(current_ids),
                                 Turn(Role.User, instruction), *appended),
                                ImageCatalog(work.request.images))
        if budget.estimate(compact) <= settings.input_ceiling or retained == 0:
            break
        retained //= 2
    fitted = require_rendered_prompt("compact triage", compact, settings)
    omitted = ["story and workspace context" if window_capture is None else "story and optional workspace evidence"]
    if retained < longest:
        omitted.append(f"stimulus excerpts retain up to {retained} characters per source")
    sources = tuple(sorted(current_ids))
    selection = PromptSelection(fitted.turns, ("current stimuli",), tuple(omitted),
                                fitted.estimated_tokens, sources, ())
    return TriagePrompt(turns=list(fitted.turns), selection=selection, input_ceiling=budget.input_ceiling,
                        retained_stimulus_characters=retained)


def fit_triage_evidence(work: CycleWork, budget: ContextBudget, settings: RenderSettings,
                        prompts: PhasePrompts, story_prompts: PhasePrompts, appended: Sequence[Turn], *,
                        pin_dialogue: bool) -> TriagePrompt:
    selectable = triage_context(work, pin_dialogue=pin_dialogue)
    chosen = [group for group in selectable.groups if group.required]
    optional = sorted(RankedTriageGroup(-group.salience, group.name, group)
                      for group in selectable.groups if not group.required)
    turns = assemble_triage(work, selectable, chosen, prompts, story_prompts, settings, appended)
    require_rendered_prompt("triage", tuple(turns), settings)
    omitted: list[str] = [] if pin_dialogue else ["triage dialogue pins relaxed"]
    for ranked in optional:
        trial = [*chosen, ranked.group]
        try:
            trial_turns = assemble_triage(work, selectable, trial, prompts, story_prompts, settings, appended)
        except RequiredContextTooLarge:
            omitted.append(ranked.name)
            continue
        if budget.estimate(trial_turns) <= budget.input_ceiling:
            chosen = trial
            turns = trial_turns
        else:
            omitted.append(ranked.name)
    visible = {record_id for group in chosen for record_id in group.source_ids}
    if work.request.latest_body_observation_id is not None:
        visible.add(work.request.latest_body_observation_id)
    visible.update(item.knoxel_id for item in work.request.stimuli)
    source_ids = tuple(sorted(visible))
    selection = PromptSelection(tuple(turns), tuple(group.name for group in chosen), tuple(omitted),
                                budget.estimate(turns), source_ids, ())
    return TriagePrompt(turns=turns, selection=selection, input_ceiling=budget.input_ceiling)


def retained_triage(samples: tuple[str, ...], check: TriageCheck) -> TriageResult:
    """Keep attributable categories when optional extraction or tool fields failed."""
    categories: dict[int, list[str]] = {key: [] for key in check.stimulus_ids}  # pm-lint: allow PM004 -- votes per stimulus record ID
    for sample in samples:
        try:
            rows = extract_json(sample).get("items")
        except JsonOutputError:
            continue
        if not isinstance(rows, list):
            continue
        seen: set[int] = set()
        for row in rows:
            if not isinstance(row, dict):
                continue
            key, category = row.get("knoxel_id"), row.get("category")
            if type(key) is not int or key not in categories or key in seen:
                continue
            if isinstance(category, str) and category in TRIAGE_CATEGORIES:
                categories[key].append(category)
                seen.add(key)
    items: list[TriageItem] = []
    for key, votes in categories.items():
        category = max(reversed(votes), key=votes.count) if votes else "Moderate"
        items.append(TriageItem(knoxel_id=key, category=category, body_operation=None,
            reasoning="Classification budget exhausted. Continue with the original input and no direct tool dispatch."))
    return TriageResult(items=items)


def run(context: RoleContext, work: CycleWork) -> CycleWork:
    """Reuse accepted input triage and classify only the remaining stimuli."""
    early = work.request.early_triage
    classified_ids: set[int] = {item.knoxel_id for item in early.items} if early is not None else set()
    remaining = [item for item in work.request.stimuli if item.knoxel_id not in classified_ids]
    if not remaining and early is None:
        raise ValueError("Triage requires stimuli or an accepted early assessment.")
    items: list[TriageItem] = list(early.items) if early is not None else []
    codelet_budget = early.codelet_budget if early is not None else 1
    for start in range(0, len(remaining), TRIAGE_STIMULI_PER_BATCH):
        pending = work.model_copy(deep=True)
        pending.request.stimuli = remaining[start:start + TRIAGE_STIMULI_PER_BATCH]
        pending.state.stimulus_groups = group_stimuli(pending.request)
        prompt = fit_messages(context, pending)
        work.receipt("triage-context", prompt.summary())
        request = CycleDecisionInput.from_cycle(pending, recall=False, shown_events=prompt.shown_stimulus_texts(pending),
            history_ids=set(prompt.selection.source_ids))
        assessment = classify_events(cycle_compiler(context, EVENT_TRIAGE.prompt_id), request)
        work.receipt("triage-build", assessment.build_id)
        if assessment.exhaustion:
            work.receipt("triage-validation", assessment.exhaustion)
        batch_result = assessment.result
        items.extend(batch_result.items)
        codelet_budget = max(codelet_budget, batch_result.codelet_budget)
    result = TriageResult(items=items, codelet_budget=codelet_budget)
    work.triage = result
    rate_groups(work)
    option_counts = [group.option_count for group in work.state.stimulus_groups]
    work.receipt("triage", f"triaged {len(result.items)} stimuli, codelet budget {result.codelet_budget}, "
                           f"options per group {option_counts}")
    return work


__all__ = ["CATEGORIES", "TRIAGE_CONTEXT_WINDOW_TOKENS", "TriageContextTier", "TriagePrompt", "build_messages",
           "fit_messages", "fit_prompt", "rate_groups", "render_stimuli", "run", "triage_budget", "triage_context"]
