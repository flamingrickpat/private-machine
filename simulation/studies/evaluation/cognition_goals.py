"""Measure the direct memory slot of a real goals prompt.

This conditional replay holds the *later* workspace and experience fixed.
It never infers which codelets, attention winners or goals a different
retrieval would have caused. The unchanged fitted request must appear in
the original model journal for this exact invocation.
"""

from __future__ import annotations

from pm.context_render.budget import TokenEstimator
from pm.context_render.compiler_trace import TraceStore
from pm.llm.prompt_encoding import OpenAIChatEncoder
from simulation.studies.contracts import Trial
from workflows.main_cognition.cycle_work import provisional_tick
from workflows.main_cognition.entity_shards import reserve_entity_context
from workflows.main_cognition.phases import experience, goals
from workflows.main_cognition.phases.model import phase_prompts
from workflows.main_cognition.phases.selection_input import CycleDecisionInput
from workflows.main_cognition.story_prefix import StoryPrefix, shown_shards

from .cognition_state import CycleAnchor, MissingBoundary, message_digest, recorded_messages


def refit_goals(trial: Trial, request: CycleDecisionInput, anchor: CycleAnchor, labels: list[str]) -> str:
    """Hold all non-recall evidence fixed and report the fitted memory block and token pressure."""
    work = anchor.work
    candidates = {row.knoxel_id: row for row in request.memories}
    if anchor.selected_ids is None or any(key not in candidates for key in anchor.selected_ids):
        raise MissingBoundary("The original selection is unavailable.")
    if not anchor.experiences or work.request.interval_review is None:
        raise MissingBoundary("An experience or interval review is absent.")
    prompts = phase_prompts("goals")
    if work.affect.regulation not in prompts.regulation_words:
        raise MissingBoundary("The regulation mode was not recorded.")
    marker = "\nJudgment: "
    end = f"\nFeeling: {work.affect.felt}\nAppraisal: "
    if request.frame.count(marker) != 1 or request.frame.count(end) != 1:
        raise MissingBoundary("The original appraisal cannot be isolated.")
    work.appraisal.feeling = request.frame.split(marker, 1)[1].split(end, 1)[0]
    # The host assigns durable IDs at commit, after rendering. Restore the
    # provisional identities so time ties in story ordering resolve identically.
    mapping = anchor.restore_pending_ids()
    for structure in anchor.structures:
        mapping[structure.id] = work.allocate_pending_id()
    for record in anchor.experiences:
        mapping[record.id] = experience.record_experience(work, record.content)
    workspace = anchor.committed.workspace.model_copy(deep=True)
    workspace.rekey(mapping)
    work.state.workspace = workspace
    # Commit can advance an entity receipt after goals. Reapply the same
    # reservation from the admitted request that attention used pre-commit.
    reserve_entity_context(workspace, work.records, work.request.situational_guidance, tick=provisional_tick(work))
    required = {key for shard in shown_shards(work) for key in [*shard.item_ids(), *shard.tail_ids]}
    if required - work.records.keys():
        raise MissingBoundary("The original workspace includes records absent from the capture.")
    store = TraceStore(trial.source.database, read_only=True)
    captured = store.load(trial.case.key).plan.binding.render_settings
    limits = captured.model_copy(update={"protocol_tokens": 0})  # pm-lint: allow PM005 -- plain goals renderer reserves no JSON tokens
    prefix = StoryPrefix(work, settings=limits)
    work.context.memories = [candidates[key].text for key in anchor.selected_ids]
    original = goals.build_messages(work, prompts, prefix)
    seen = recorded_messages(trial.source.database, request.invocation, "Memories that came back:")
    if message_digest(OpenAIChatEncoder().encode(original)["messages"]) not in seen:
        raise MissingBoundary("The original fitted goals prompt could not be reproduced.")
    work.context.memories = [row.text for row in work.selected_memories]
    proposed = goals.build_messages(work, prompts, prefix)
    block = goals.render_goals(work.context.memories)
    if f"Memories that came back: {block}\n" not in proposed[-1].content.text:
        raise MissingBoundary("Unable to confirm the complete selected text in the fitted memory block.")
    estimator = TokenEstimator(estimate_factor=limits.estimate_factor)
    before = estimator.estimate(original)
    after = estimator.estimate(proposed)
    return (
        "Conditional goals fit, holding the original later workspace and experience fixed. "
        f"The fitted memory slot shows {', '.join(labels) or 'no memories'}. "
        f"Estimated prompt tokens {after} of {limits.input_ceiling}, originally {before}."
    )
