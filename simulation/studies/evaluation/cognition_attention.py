"""Replay a binding through real attention ratings and workspace selection.

Only a no-focus cycle can recover the CSM used by attention. Rebuild the
codelet sequence when a structure contains members pruned at carryover.
Never reuse the ratings or workspace. First reproduce every original shard prompt byte for byte
at the message boundary. Then replace only the bound drafts, retaining the
independently built topical coalitions, and obtain fresh advisory ratings.
"""

from __future__ import annotations

from pathlib import Path

from pm.constants import Sampler
from pm.context_render.compiler_trace import TraceStore
from pm.context_render.prompt import RenderSettings, RendererCaptureSettings
from pm.llm.completion import AnswerAttemptsExhausted
from pm.llm.generation import GenerationSettings
from pm.llm.prompt_encoding import OpenAIChatEncoder
from pm.llm.structured import complete_json
from simulation.studies.contracts import Trial
from workflows.main_cognition.cycle_work import CycleWork
from workflows.main_cognition.phases import attention as phase
from workflows.main_cognition.phases.model import phase_prompts
from workflows.main_cognition.phases.structure_binder import BINDER, BinderAnswer, BinderInput, resolve_bindings
from workflows.main_cognition.phases.structures import COALITION
from workflows.main_cognition.response_checks import CheckedStructureRatings, StructureRatingCheck
from workflows.main_cognition.schemas import ShardRatings, StructureDraft
from workflows.main_cognition.story_prefix import StoryPrefix, shard_label, shown_shards

from .cognition_percept import replay_sequence
from .cognition_state import CycleAnchor, MissingBoundary, message_digest, recorded_messages
from .contracts import Observation


def shard_jobs(work: CycleWork, settings: RenderSettings, output: Path) -> list[phase.ShardJob]:
    prefix = StoryPrefix(work, settings=settings)
    prompts = phase_prompts("attention")
    return [
        phase.shard_job(work, prefix, prompts, shard, work.structures.structures, RendererCaptureSettings(output))
        for shard in shown_shards(work)
    ]


def archived_drafts(anchor: CycleAnchor, request: BinderInput) -> list[StructureDraft]:
    """Recover pending IDs and confirm the exact views before offering any alternatives."""
    work = anchor.work
    if work.request.focus_proposals or work.request.active_focus is not None:
        raise MissingBoundary("An active focus could have altered the committed CSM.")
    if [row.id for row in anchor.structures] != anchor.committed.structure_ids:
        raise MissingBoundary("The archived structure order is incomplete.")
    members = {key for row in anchor.structures for key in row.internal_knoxel_ids}
    if members - anchor.committed.csm.items.keys():
        sequence = replay_sequence(anchor)
        anchor.rekey_structures(sequence.pending)
    else:
        anchor.restore_pending_ids()
    if work.state.csm.items.keys() - work.records.keys():
        raise MissingBoundary("The committed CSM includes record views missing from the frozen cycle.")
    view_ids = [member.record_id for member in request.members]
    if set(view_ids) - work.state.csm.items.keys() or BinderInput.from_cycle(work, view_ids) != request:
        raise MissingBoundary("The restored binder members differ from the captured input.")
    drafts: list[StructureDraft] = []
    for row in anchor.structures:
        meta = row.primitive_metadata
        if meta.builder not in (COALITION, BINDER) or set(row.internal_knoxel_ids) - work.state.csm.items.keys():
            raise MissingBoundary("An archived coalition or its members are unavailable.")
        drafts.append(
            StructureDraft(
                builder=meta.builder,
                kind=meta.kind,
                record_id=work.allocate_pending_id(),
                theme=meta.theme,
                reason=meta.reason,
                record_ids=row.internal_knoxel_ids,
                relations=row.relations,
                target_shard=row.target_shard,
                salience=row.affect.incentive_salience,
                valence=row.affect.affective_valence,
            )
        )
    if not any(draft.builder == COALITION for draft in drafts):
        raise MissingBoundary("No original competing coalition.")
    return drafts


def verify_attention(trial: Trial, request: BinderInput) -> CycleWork:
    """Prove that intake, remapping and the historical fit recover the actual attention calls."""
    anchor = CycleAnchor.read(trial.source.database, request.invocation)
    work = anchor.work
    work.structures.structures = archived_drafts(anchor, request)
    store = TraceStore(trial.source.database, read_only=True)
    limits = store.load(trial.case.key).plan.binding.render_settings
    # Attention uses the plain session renderer. The binder alone reserves JSON protocol tokens.
    settings = limits.model_copy(update={"protocol_tokens": 0})  # pm-lint: allow PM005 -- immutable renderer budget for the plain session
    seen = recorded_messages(trial.source.database, request.invocation, "Shown member sources:")
    jobs = shard_jobs(work, settings, trial.output)
    encoder = OpenAIChatEncoder()
    if not jobs or any(message_digest(encoder.encode(job.prompt.turns)["messages"]) not in seen for job in jobs):
        raise MissingBoundary("Could not reproduce every original attention prompt with the archived evidence.")
    coalitions = [draft for draft in work.structures.structures if draft.builder == COALITION]
    work.structures.structures = coalitions
    work.last_pending_id = coalitions[-1].record_id
    return work


def attention(trial: Trial, request: BinderInput, answer: BinderAnswer) -> Observation:
    work = verify_attention(trial, request)
    groups = resolve_bindings(request, answer)
    for group in groups:
        group.record_id = work.allocate_pending_id()
    structures = work.structures.structures
    structures.extend(groups)
    work.state.structure_ids = [row.record_id for row in structures]
    session = trial.runtime().session
    client = session.model.ensure_client(cancel=trial.stop).client
    client.study_budget = trial.budget
    jobs = shard_jobs(work, session.render_settings(), trial.output)
    ratings: list[ShardRatings] = []
    lines = [f"{len(groups)} binder drafts competing with {len(structures) - len(groups)} topical coalitions."]
    bound = {group.record_id: group for group in groups}
    omitted: list[str] = []
    for job in jobs:
        name = shard_label(job.key, work.request)
        try:
            scores = complete_json(
                session,
                job.prompt.turns,
                CheckedStructureRatings,
                validation_context=StructureRatingCheck(labels=job.labels),
                cancel=trial.stop,
                settings=GenerationSettings(
                    temperature=Sampler.TempInstruct,
                    enable_thinking=False,
                    fresh_sample=True,
                    study_seed=trial.seed,
                ),
            )
        except AnswerAttemptsExhausted:
            omitted.append(name)
            continue
        result = phase.scored(work, job, scores, structures)
        ratings.append(result)
        lines.append(
            f"{name}: {len(job.labels)} shown, {len(bound.keys() - set(job.structure_ids))} binder drafts omitted."
        )
        for rated in result.ratings:
            group = bound.get(rated.structure_id)
            if group is not None:
                lines.append(
                    f"{rated.label} {group.theme}: score {rated.score}, won={rated.won}, members {group.record_ids}."
                )
    if not ratings:
        return Observation.missing("Attention", "All shard ratings exhausted their validation attempts.")
    changes = phase.select(work, ratings, {})  # pm-lint: allow PM005 -- verified no-focus cycle has no per-record bonuses
    for change in changes:
        acquired = [item.record_id for item in change.entered if item.structure_id in bound]
        lines.append(
            f"{shard_label(change.key, work.request)}: entered via binder {acquired}, "
            f"total entries {len(change.entered)}, departed {len(change.left)}."
        )
    limitation = "Before entity reservations, attentional learning or a commit."
    if omitted:
        limitation += f" Exhausted advisory ratings for {', '.join(omitted)}."
    return Observation(
        endpoint="Attention ratings and workspace selection",
        evidence="\n".join(lines),
        measured=True,
        limitation=limitation,
    )
