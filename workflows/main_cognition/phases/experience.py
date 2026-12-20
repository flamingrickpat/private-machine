"""Subjective experience for the whole moment and each significant partner group.

The story renderer selects evidence within each group's visibility boundary.
The first pass continues a felt seed. The second reports that private experience
in literal third person. Only its text enters the workspace. Both replies and
the turns that produced them remain in the compiler trace.
"""
from __future__ import annotations

from pathlib import Path

if __name__ == "__main__" and not __package__:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from pm.constants import Sampler
from pm.context_render.compiler.contracts import CompilerRecord
from pm.context_render.compiler import BuildSnapshot, Candidate, ResolvedSpec, TaskContract
from pm.llm.generation import GenerationSettings
from pm.llm.prompt_compiler import CompilerRuntime, PassOutputs
from workflows.main_cognition.experience_rendering import ExperienceRenderInput, render_experience

from pm.llm.role_model import role_model
from collections.abc import Sequence

from pm_workflows.python_role import RoleContext
from pydantic import BaseModel, ConfigDict, Field

from pm import shard_constants
from pm.context_render.turns import Turn
from pm.records.base import persisted_type_name
from pm.records.enums import FeatureType
from pm.records.memory_records import Feature
from pm.records.mental_state import FullMentalState, StateCognition, StateEmotions, StateNeeds
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from pm.llm.concurrency import wait_model_futures
from pm.records.workspace import SELF_SHARD, ShardKey

from workflows.main_cognition.csm_view import record_tokens, render_story
from workflows.main_cognition.cycle_work import CycleWork, provisional_tick
from workflows.main_cognition.needs_contract import OBSERVED, NeedAxis, NeedsReview, Pressure
from pm.runs.role_io import load_yaml
from workflows.main_cognition.phases.model import PROMPTS_DIR
from workflows.inference_settings import DECISION_WORKERS
from workflows.main_cognition.schemas import ExperienceResult, GroupExperience, RecordView
from workflows.main_cognition.story_prefix import StoryPrefix, shard_label
from workflows.main_cognition.workspace_selection import select_tail

#: A tier is ``(threshold, word)``. The first tier whose threshold the intensity reaches gives the word.
Tier = tuple[float, str]


class SeedSide(BaseModel):
    """One side of a cognitive axis: the sentence template and its intensity tiers."""

    model_config = ConfigDict(extra="forbid")

    template: str = ""
    tiers: list[Tier] = Field(default_factory=list[Tier])


class CognitionSeed(BaseModel):
    """The seed phrases of one ``StateCognition`` axis.

    ``high`` reads the axis value. ``low`` reads ``low_origin - value``.
    A side that is None gives no phrase.
    """

    model_config = ConfigDict(extra="forbid")

    axis: str = ""
    low_origin: float = 0.0
    high: SeedSide | None = None
    low: SeedSide | None = None


class SeedTable(BaseModel):
    """The seed phrase table of ``experience.yaml``. See the comments in that file."""

    model_config = ConfigDict(extra="forbid")

    cognition: list[CognitionSeed] = Field(default_factory=list[CognitionSeed])
    emotion_threshold: float = 0.4
    emotions: list[str] = Field(default_factory=list[str])
    emotion_tiers: list[Tier] = Field(default_factory=list[Tier])
    emotion_template: str = ""
    emotion_adverbs: dict[str, str] = Field(default_factory=dict[str, str])  # pm-lint: allow PM004 -- wording by intensity
    fear_template: str = ""
    need_names: dict[NeedAxis, str] = Field(default_factory=dict[NeedAxis, str])  # pm-lint: allow PM004 -- name by axis
    need_onset: dict[NeedAxis, str] = Field(default_factory=dict[NeedAxis, str])  # pm-lint: allow PM004 -- phrase by axis
    need_tiers: list[Tier] = Field(default_factory=list[Tier])
    need_template: str = ""


class ExperiencePasses(PassOutputs):
    """Private prose followed by the note that the workspace receives."""

    experience: str
    compact: str


EXPERIENCE_SPEC = PROMPTS_DIR / "experience_passes.yaml"
EXPERIENCE_TASK = TaskContract(
    prompt_id="subjective_experience", contract_version="1",
    required_sources=("story",), optional_sources=(), citation_fields=(),
    step_outputs=ExperiencePasses.identities(),
)


class ExperienceInput(CompilerRecord):
    """The selected story for one group, sufficient to replay without a memory store."""

    invocation_id: str
    ghost_id: str
    tick: int
    group: ShardKey
    turns: tuple[Turn, ...]

    def snapshot(self) -> BuildSnapshot:
        """Keep the original roles, images and order of the already fitted story."""
        rows = tuple(Candidate(key=f"turn-{index}", source="story", turn=turn, required=True)
                     for index, turn in enumerate(self.turns))
        return BuildSnapshot(invocation_id=self.invocation_id, phase="experience",
                             scope=f"{self.group.kind}:{self.group.ref}", state_revision=self.tick,
                             candidates=rows)


class ExperiencePrompts(BaseModel):
    """The prompt file of the experience phase."""

    model_config = ConfigDict(extra="forbid")

    user_template: str = ""
    seed_tail: str = ""
    focus_phrase: str = ""
    seed_phrases: SeedTable = Field(default_factory=SeedTable)


def load_experience_prompts() -> ExperiencePrompts:
    """Read and validate ``phases/prompts/experience.yaml``. An invalid file raises."""
    return load_yaml(PROMPTS_DIR / "experience.yaml", ExperiencePrompts)


def tier_word(value: float, tiers: list[Tier]) -> str | None:
    """Return the word of the first tier that ``value`` reaches, or None."""
    return next((word for threshold, word in tiers if value >= threshold), None)


def feeling_phrase(state: StateEmotions, table: SeedTable, delta: Sequence[float]) -> str:
    """Rank current feelings by magnitude and the rise in this appraisal.

    A new onset can double salience at most. Intensity wording always uses
    the actual level. Stable partner traits live in the relationship context.
    """
    positions = StateEmotions.get_vector_positions()
    levels = state.to_vector()
    winner = ""
    score = table.emotion_threshold
    for name in table.emotions:
        index = positions[name]
        level = levels[index]
        onset = max(0.0, delta[index]) if delta else 0.0
        salience = level + min(level, onset)
        if salience > score:
            winner, score = name, salience
    if not winner:
        return ""
    intensity = tier_word(levels[positions[winner]], table.emotion_tiers) or "a"
    if winner == "fear":
        return table.fear_template.format(word=intensity.capitalize())
    return table.emotion_template.format(name=winner, adverb=table.emotion_adverbs[intensity])


def want_phrase(state: StateNeeds, table: SeedTable, review: NeedsReview | None,
                group_ids: frozenset[int] | None) -> str:
    """Give an established shortage or one newly felt want a first-person voice.

    A small fresh change need not cross a deprivation threshold. The change
    must have moved the state, and its causes must belong to this group.
    No reason text or attribution crosses from the private needs review.
    """
    if group_ids is None:
        levels = state.to_vector()
        positions = StateNeeds.get_vector_positions()
        pressure, axis = max((state.closeness_need if axis == NeedAxis.CLOSENESS_NEED
                              else 1.0 - levels[positions[axis]], axis) for axis in OBSERVED)
        word = tier_word(pressure, table.need_tiers)
        if word:
            return table.need_template.format(word=word, name=table.need_names[axis])
    if review is None or review.answer is None:
        return ""
    rises = [(abs(review.applied[change.axis]), change.axis) for change in review.answer.changes
             if change.pressure == Pressure.RISES and review.applied.get(change.axis)
             and (group_ids is None or group_ids.issuperset(change.evidence_ids))]
    return table.need_onset[max(rises)[1]] if rises else ""


def seed_phrases(state: FullMentalState, table: SeedTable, *, delta: Sequence[float] = (),
                 review: NeedsReview | None = None, group_ids: frozenset[int] | None = None,
                 evidence_ids: Sequence[int] = ()) -> list[str]:
    """Open with felt experience only where the current group supports it."""
    phrases: list[str] = []
    cognition = state.state_cognition.to_vector()
    positions = StateCognition.get_vector_positions()
    for seed in table.cognition if group_ids is None else ():
        value = cognition[positions[seed.axis]]
        for side, intensity in ((seed.high, value), (seed.low, seed.low_origin - value)):
            word = tier_word(intensity, side.tiers) if side is not None else None
            if word is not None and side is not None:
                phrases.append(side.template.format(word=word))
                break

    if group_ids is None or (evidence_ids and group_ids.issuperset(evidence_ids)):
        feeling = feeling_phrase(state.state_emotions, table, delta)
        if feeling:
            phrases.append(feeling)
    want = want_phrase(state.state_needs, table, review, group_ids)
    if want:
        phrases.append(want)
    return phrases


def seed_text(phrases: list[str], prompts: ExperiencePrompts) -> str:
    """Return the assistant prefill: the phrases and the seed tail, or empty text without phrases."""
    return f"{' '.join(phrases)}{prompts.seed_tail}" if phrases else ""


def focus_phrase(work: CycleWork, prompts: ExperiencePrompts, group: ShardKey | None = None) -> str:
    """Return the focus phrase for the newest message of an entity group, or empty text.

    The old code added it for a user message. The port drops its reply
    instruction ("make a concise, relevant reply"), because the experience
    does not plan the reply. With ``group``, only that group counts.
    """
    groups = [item for item in work.state.stimulus_groups
              if item.key.kind == "entity" and (group is None or item.key == group)]
    if not groups:
        return ""
    last = groups[-1]
    text = next(item.text for item in work.request.stimuli if item.knoxel_id == last.stimulus_ids[-1])
    return prompts.focus_phrase.format(entity_name=shard_label(last.key, work.request), message=text)


def render_entered(work: CycleWork, group: ShardKey | None = None) -> str:
    """Return the story lines of the items that entered a shard in this cycle, in world-time order.

    With ``group``, only the self shard and the shard of that group count.
    """
    entered = [item.record_id for change in work.attention.changes
               if group is None or change.key in (SELF_SHARD, group) for item in change.entered]
    return render_story(work.records, entered, with_id=False) or "(nothing new)"


def build_messages(work: CycleWork, prompts: ExperiencePrompts, prefix: StoryPrefix, seed: str,
                   group: ShardKey | None = None) -> list[Turn]:
    """Return the story prefix, the instruction, and the seed as an open assistant turn."""
    entered = tuple(dict.fromkeys(item.record_id for change in work.attention.changes
        if group is None or change.key in (SELF_SHARD, group) for item in change.entered))
    priorities = {record_id: item.activation for record_id, item in work.state.csm.items.items()}
    for shard_ratings in work.attention.ratings:
        for rating in shard_ratings.ratings:
            if not rating.won:
                continue
            structure = next(item for item in work.structures.structures if item.record_id == rating.structure_id)
            for record_id in structure.record_ids:
                priorities[record_id] = max(priorities.get(record_id, 0.0), rating.score)
    relevant_ids = set(prefix.render_input.records) | set(entered)
    records = {record_id: work.records[record_id] for record_id in relevant_ids}
    priorities = {record_id: priorities.get(record_id, 0.0) for record_id in relevant_ids}
    instruction = prefix.fill(prompts.user_template)
    focus = focus_phrase(work, prompts, group)
    if focus:
        instruction += "\nCurrent focus (private context): " + focus.strip().replace("{", "{{").replace("}", "}}")
    input = ExperienceRenderInput(prefix.render_input, instruction, seed,
                                  entered, records, priorities)  # pm-lint: allow PM005 -- evidence and salience indexed by record ID
    rendered = render_experience(input, prefix.settings)
    return list(rendered.turns)


def continuation(raw: str, seed: str) -> str:
    """Return the model text after the seed, ready to append to the seed.

    A model that echoes the seed gets it cut off. The provider strips the
    leading space of a continuation, so a word that follows the seed
    directly gets one space in front.
    """
    stripped = seed.strip()
    text = raw[len(stripped):] if stripped and raw.startswith(stripped) else raw
    if seed and text and not seed[-1].isspace() and not text[0].isspace() and text[0] not in ".,;:!?'\"":
        return f" {text}"
    return text


def enter_self_tail(work: CycleWork, record_id: int) -> None:
    """Append the experience record to the self shard tail and to the self shard change.

    The tail keeps its token budget, so the oldest tail records can leave.
    """
    shard = work.state.workspace.self_shard
    exclude = {item.knoxel_id for item in work.request.stimuli}
    stream_ids = [*shard.tail_ids, record_id]
    token_costs = {key: record_tokens(work.records, key) for key in stream_ids}
    shard.tail_ids = select_tail(stream_ids, token_costs, shard_constants.WORKSPACE_TAIL_TOKENS, exclude)  # pm-lint: allow PM005 -- token costs by record ID
    change = next(change for change in work.attention.changes if change.key == SELF_SHARD)
    change.tail_ids = list(shard.tail_ids)


def record_experience(work: CycleWork, text: str) -> int:
    """Add a pending ``SubjectiveExperience`` view to the cycle records and return its id."""
    request = work.request
    record_id = work.allocate_pending_id()
    work.records[record_id] = RecordView(
        record_id=record_id, kind=persisted_type_name(Feature),
        source=f"{request.companion_name} ({FeatureType.SubjectiveExperience.value})", content=text,
        timestamp=request.cycle_time, record_class="Feature", feature_type=FeatureType.SubjectiveExperience.value)
    return record_id


def experience_groups(work: CycleWork) -> list[ShardKey]:
    """Return the groups that get an experience of their own: none, or every significant group when there are several."""
    keys = [group.key for group in work.state.stimulus_groups if not group.insignificant]
    return keys if len(keys) > 1 else []


def experience_continuation(context: RoleContext, request: ExperienceInput,
                            recipe: ResolvedSpec | None = None) -> ExperiencePasses:
    """Inspect both answers here. An explicit recipe runs as an isolated optimizer candidate."""
    session = role_model(context.runtime)
    trace = session.model.owner.database or context.kernel_data / "experience.sqlite"
    runtime = CompilerRuntime(session, trace)
    generation = GenerationSettings(temperature=Sampler.TempInstruct, enable_thinking=False, max_tokens=1024)
    binding = runtime.bind(EXPERIENCE_TASK.prompt_id, ExperiencePasses, generation)
    if recipe is None:
        plan = runtime.pin(EXPERIENCE_TASK, ResolvedSpec.load(EXPERIENCE_SPEC), binding, request.ghost_id)
    else:
        plan = runtime.candidate_plan(EXPERIENCE_TASK, recipe, binding)
    prompt = runtime.build(plan, request.snapshot())
    runtime.record_input(prompt, request)
    answers = runtime.complete(prompt, ExperiencePasses, request, include_failed_output=True)
    return answers


def run(context: RoleContext, work: CycleWork) -> CycleWork:
    prompts = load_experience_prompts()
    seed = seed_text(seed_phrases(work.state.mental_state, prompts.seed_phrases,
                                 delta=work.affect.delta_vec, review=work.needs_review), prompts)
    session = role_model(context.runtime)
    limits = session.render_settings()
    # Leave space for the first answer and follow-up when the story fills the window.
    settings = limits.model_copy(update={"correction_tokens": limits.correction_tokens + 2048})  # pm-lint: allow PM005 -- immutable render settings
    prefix = StoryPrefix(work, settings=settings)
    ghost_id = work.request.ghost_id
    request = ExperienceInput(invocation_id=context.run_id, ghost_id=ghost_id, tick=provisional_tick(work),
                              group=SELF_SHARD, turns=tuple(build_messages(work, prompts, prefix, seed)))
    answers = experience_continuation(context, request)
    text = answers.compact.strip()
    record_id = record_experience(work, text)
    enter_self_tail(work, record_id)
    work.experience = ExperienceResult(text=text, original_text=answers.experience, seed=seed, record_id=record_id)

    keys = experience_groups(work)
    # The group entries exist before the calls, so the prefix of each group
    # hides the whole-moment experience (``hidden_for``). The group text then
    # does not repeat the content of the other groups.
    for group in work.state.stimulus_groups:
        if group.key in keys:
            phrases = seed_phrases(work.state.mental_state, prompts.seed_phrases, delta=work.affect.delta_vec,
                                   review=work.needs_review, group_ids=frozenset(group.stimulus_ids),
                                   evidence_ids=work.appraisal.evidence_ids)
            work.experience.groups.append(GroupExperience(key=group.key, seed=seed_text(phrases, prompts)))
    requests: list[ExperienceInput] = []
    for item in work.experience.groups:
        prefix = StoryPrefix(work, group=item.key, settings=settings)
        turns = build_messages(work, prompts, prefix, item.seed, item.key)
        requests.append(ExperienceInput(invocation_id=context.run_id, ghost_id=ghost_id, tick=request.tick,
                                        group=item.key, turns=tuple(turns)))
    if session.model.connection.disable_threading:
        results = [experience_continuation(context, group_request) for group_request in requests]
    else:
        with ThreadPoolExecutor(max_workers=DECISION_WORKERS) as executor:
            futures = [executor.submit(copy_context().run, experience_continuation, context, group_request)  # pm-lint: allow PM003 -- executor starts the model worker
                       for group_request in requests]
            results = wait_model_futures(futures, session.cancel)
    for item, result in zip(work.experience.groups, results, strict=True):
        item.original_text = result.experience
        item.text = result.compact.strip()
        item.record_id = record_experience(work, item.text)
        enter_self_tail(work, item.record_id)
    work.receipt("experience", f"experience of {len(text)} characters, {len(seed)} seed characters; "
                               f"{len(keys)} group experiences")
    return work


__all__ = [
    "CognitionSeed",
    "ExperienceInput",
    "ExperiencePasses",
    "ExperiencePrompts",
    "experience_continuation",
    "SeedSide",
    "SeedTable",
    "build_messages",
    "continuation",
    "enter_self_tail",
    "experience_groups",
    "focus_phrase",
    "load_experience_prompts",
    "record_experience",
    "render_entered",
    "run",
    "seed_phrases",
    "seed_text",
    "tier_word",
]


if __name__ == "__main__":
    from pm import dummy_data
    from workflows.main_cognition import dummy_data as cognition_data

    from argparse import ArgumentParser

    parser = ArgumentParser(description="Run subjective experience in an isolated debug session.")
    parser.add_argument("--ghost", type=Path, help="Unpacked Spamuel home, ghost.db or compiler trace")
    args = parser.parse_args()
    debug_context = dummy_data.context("experience")
    print(f"Debug trace: {debug_context.kernel_data}", flush=True)
    if args.ghost is None:
        print(run(debug_context, cognition_data.work()).experience)
    else:
        replay = cognition_data.latest_experience(args.ghost)
        print(f"Replaying tick {replay.tick}, invocation {replay.invocation_id}", flush=True)
        print(experience_continuation(debug_context, replay))
