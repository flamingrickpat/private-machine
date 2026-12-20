"""Appraise phase: check expectations, judge how the stimuli land, and update the mental state.

The expectation and ordinary appraisal calls share the story prefix. The
needs specialist reads a separate timeline from the same frozen request.

1. Expectation check (port of ``_appraise_stimulus_check_expectation``).
   The open expectations that the new stimuli can affect are rated for
   directness and fulfillment (:mod:`workflows.main_cognition.expectations`).
   Their valence impacts become the ``expectation_error`` of the appraisal,
   and their fear impacts join its fear delta. The commit stores the new
   fulfillment and status of each checked expectation.
2. Appraisal. The model reads the triage ratings and expectation outcomes.
   Each rating points to its event in the story, even when an early rating
   arrived before the rest of the batch.

3. Needs. Judge newly eligible experiences against accepted reviews and
   ongoing situations. Validate their authority separately, then merge
   signed changes before computing the single appraisal sample.

Then the phase computes the affect of the cycle (D27):

1. The base state is the raw latent state: the field defaults plus the sum
   of the deltas of the causal features. Its relationship sums the deltas
   of the partner entity only.
2. :func:`~workflows.main_cognition.affect.appraise_state` derives the
   appraisal state and its delta from the appraisal axes, with the partner
   of the primary stimulus group as relationship entity.
3. The new appraisal sample joins the history. The EMA readout over the
   whole history, up to the cycle time, becomes ``CycleState.mental_state``.
   So the time since the last feature lets earlier feelings fade.

:func:`~pm.records.mental_state.reference_half_life_seconds` sets the EMA
half-life. The commit
stores the appraisal state and the delta on the appraisal ``Feature``, so
the next cycle reads the same sample from the store. The phase never writes
memory.
"""
from __future__ import annotations

from pm.context_render.compiler import ResolvedSpec
from pm.llm.prompt_compiler import RenderedInput
from workflows.main_cognition.phases.compact import compact_notes
from workflows.main_cognition.phases.selection_input import cycle_compiler

import logging
from datetime import datetime

from pm_workflows.python_role import RoleContext

from pm.context_render.budget import RequiredContextTooLarge
from pm.context_render.story import TimedStoryRecord
from pm.context_render.turns import Turn, format_content
from pm.llm.completion import AnswerAttemptsExhausted
from pm.llm.role_model import role_model
from pm.records.enums import FeatureType
from pm.records.mental_state import (
    FullMentalState,
    MentalStateSample,
    StateNeeds,
    alpha_clamp_delta,
    alpha_limit_state_step,
    compute_mental_state,
    compute_relationship_state,
    derive_expression,
    reference_half_life_seconds,
    sparse_delta,
)
from workflows.main_cognition import expectations
from workflows.main_cognition.affect import (
    appraise_state,
    describe_mental_state,
    regulation_mode,
)
from workflows.main_cognition.csm_view import Embedder
from workflows.main_cognition.cycle_work import CycleWork, primary_group
from workflows.main_cognition.interval_review import render_interval_review
from workflows.main_cognition.needs_agent import appraise_needs
from workflows.main_cognition.needs_contract import (
    NeedCredit,
    NeedsAnswer,
    NeedsPacket,
    NeedsReview,
    validate_answer,
)
from workflows.main_cognition.needs_evidence import build_packet
from workflows.main_cognition.needs_math import limit_needs
from workflows.main_cognition.phases.appraisal_repair import appraise
from workflows.main_cognition.phases.model import PROMPTS_DIR, phase_prompts
from workflows.main_cognition.prompt_config import PhasePrompts
from workflows.main_cognition.prompt_values import AppraisalTemplateValues
from workflows.main_cognition.schemas import (
    AppraisalAffect,
    AppraisalResult,
    ExpectationOutcome,
)
from workflows.main_cognition.story_prefix import StoryPrefix


def new_event_references(work: CycleWork, prefix: StoryPrefix) -> dict[int, str]:  # pm-lint: allow PM004 -- visible story position by source ID
    """Number the prefix's new events in the same world-time order as render_story."""
    story = prefix.render_input
    ordered: list[TimedStoryRecord] = []
    for position, event in enumerate(work.request.stimuli):
        if event.knoxel_id in story.new_ids:
            record = story.records[event.knoxel_id]
            ordered.append(TimedStoryRecord(record.timestamp or datetime.max, position, record))
    references: dict[int, str] = {}  # pm-lint: allow PM004 -- visible story position by source ID
    for number, item in enumerate(sorted(ordered), 1):
        record = item.view
        speaker = record.display_source or record.source or record.kind
        references[record.record_id] = f"new event {number} ({speaker})"
    return references  # pm-lint: allow PM005 -- visible story position by source ID


def render_triage(work: CycleWork, prefix: StoryPrefix | None = None) -> str:
    """Keep the text for standalone evaluations and captures predating the shared window."""
    stimuli = {item.knoxel_id: work.prompt_summaries.get(item.knoxel_id, item.text) for item in work.request.stimuli}
    references = new_event_references(work, prefix) if prefix is not None and prefix.render_input.window is not None else None
    lines: list[str] = []
    for item in work.triage.items:
        event = references[item.knoxel_id] if references is not None else f"text={stimuli.get(item.knoxel_id, '')!r}"
        lines.append(
            f"- id={item.knoxel_id} category={item.category} "
            f"input_kind={item.input_kind} "
            f"urgency={item.urgency} relevance={item.relevance} "
            f"{event} "
            f"reasoning={item.reasoning!r}"
        )
    return "\n".join(lines) or "(none)"


def build_messages(work: CycleWork, prompts: PhasePrompts, prefix: StoryPrefix) -> list[Turn]:
    """Return the shared story prefix and then the appraisal instruction as the last turn."""
    request = work.request
    review = request.interval_review
    if review is None:
        raise ValueError("The appraise phase requires the cycle's interval review.")
    user = format_content(prefix.fill(prompts.user_template), AppraisalTemplateValues(
        interval_review=render_interval_review(review, companion_name=request.companion_name),
        state_summary=work.state_summary or "(no feeling recorded yet)",
        active_goals="; ".join(request.active_goals) or "(nothing in particular)",
        triage=render_triage(work, prefix),
        expectations=expectations.render_outcomes(work.expectations)))
    instruction = user.text
    if request.public_context is not None:
        instruction += "\nPrior accepted feeling: " + request.public_context.feelings
    return prefix.ask(instruction)


def merge_expectations(result: AppraisalResult, outcomes: list[ExpectationOutcome]) -> AppraisalResult:
    """Return the appraisal with the measured effect of the expectation outcomes.

    Without outcomes the model's own ``expectation_error`` stays. With
    outcomes, the summed valence impact replaces it, and the summed fear
    impact adds to the fear delta. The values stay within their bounds.
    """
    if not outcomes:
        return result
    error, fear = expectations.effect(outcomes)
    deltas = dict(result.emotion_delta)
    deltas["fear"] = max(-1.0, min(1.0, (deltas["fear"] if "fear" in deltas else 0.0) + fear))
    merged = result.model_copy()
    merged.expectation_error = error
    merged.emotion_delta = deltas
    return merged


def partner_entity(work: CycleWork) -> int | None:
    """Return the entity of the primary stimulus group, or None for a self or workflow group."""
    group = primary_group(work)
    if group is None or group.key.kind != "entity":
        return None
    return int(group.key.ref)


def before_appraisal(work: CycleWork) -> FullMentalState:
    """Reconstruct the readout at the original request time, including elapsed time."""
    request = work.request
    half_life = reference_half_life_seconds()
    current = compute_mental_state(request.state_history, now=request.cycle_time,
                                   half_life_s=half_life, personality=request.personality)
    entity = partner_entity(work)
    if entity is not None:
        current.state_relationship = compute_relationship_state(
            request.state_history, entity, now=request.cycle_time, half_life_s=half_life)
    return current


def update_affect(work: CycleWork, appraisal: AppraisalResult, *,
                  prestate: FullMentalState | None = None) -> AppraisalAffect:
    """Compute the appraisal affect and set the EMA mental state of the cycle.

    This follows the old ``ghost_codelets`` design. With ``H`` the causal
    feature history, ``e`` the partner entity, and ``t`` the cycle time:

    1. ``current = EMA(H, t)``: the readout of the state before this
       appraisal, with the relationship toward ``e`` from ``EMA(H_e, t)``.
    2. ``appraisal_state, delta = appraise_state(current, answer, e)``. The
       delta is the step from the current readout to the appraised state.
    3. ``state = EMA(H + [(t, delta)], t)``, again with the relationship of
       ``e``. The expression readouts follow from ``state``.

    ``EMA`` is :func:`~pm.records.mental_state.compute_mental_state`. Its raw
    level is the running sum of all deltas. That sum has no meaning by itself
    and can grow without limit. The EMA baseline follows the level, and only
    the deviation of the level from the baseline is read out. So a repeated
    appraisal moves the readout toward its target, and habituation brings it
    back toward the baseline over time.

    The function changes ``work.state.mental_state`` and returns the data
    that the appraisal ``Feature`` stores.
    """
    request = work.request
    half_life = reference_half_life_seconds()
    now = request.cycle_time
    history = request.state_history
    entity = partner_entity(work)

    current = before_appraisal(work) if prestate is None else prestate
    # Recalling or reinterpreting a partner does not supply another observation.
    # Only cited dialogue in this cycle's newly claimed inputs can update the
    # relationship. Codelet interpretations have their own mood-only path.
    cited_ids = set(appraisal.evidence_ids)
    observed_ids = set(request.observed_stimulus_ids)
    relationship_evidence = False
    for stimulus in request.stimuli:
        if (entity is not None and stimulus.entity_id == entity
                and stimulus.knoxel_id in cited_ids
                and stimulus.knoxel_id in observed_ids
                and stimulus.knoxel_id not in request.appraised_partner_input_ids
                and work.records[stimulus.knoxel_id].feature_type == FeatureType.Dialogue.value):
            relationship_evidence = True
            break
    # A private realization or one of our own moves can affect us without
    # being evidence about a partner. A citation to older context cannot
    # re-trigger a brief feeling on the strength of the old feeling alone.
    event_ids = {stimulus.knoxel_id for stimulus in request.stimuli}
    if request.interval_review is not None:
        for item in request.interval_review.moves:
            event_ids.add(item.move.action.record_id)
            if item.move.utterance is not None:
                event_ids.add(item.move.utterance.record_id)
    appraisal_state, delta = appraise_state(current, appraisal, entity_id=entity,
                                           relationship_evidence=relationship_evidence,
                                           event_evidence=not cited_ids.isdisjoint(event_ids))
    # !!! ALPHA RUN ONLY: TEMPORARY FAILSAFE. FIX PROPERLY LATER. !!!
    # One stimulus moves one axis by a third at most. The commit stores the
    # clamped delta, so the next cycle reads the same sample.
    delta = alpha_clamp_delta(delta)

    sample = MentalStateSample(timestamp=now, entity_ids=[entity] if entity is not None else [],
                               delta=sparse_delta(delta))
    updated = [*history, sample]
    state = compute_mental_state(updated, now=now, half_life_s=half_life, personality=request.personality)
    if entity is not None:
        state.state_relationship = compute_relationship_state(updated, entity, now=now, half_life_s=half_life)
    # !!! ALPHA RUN ONLY: TEMPORARY FAILSAFE. FIX PROPERLY LATER. !!!
    # Each axis moves a third at most from the state of the last cycle. In
    # the A19F review run one stimulus moved valence from +0.78 to -1.0.
    if request.previous_state is not None:
        alpha_limit_state_step(request.previous_state.mental_state, state)
    derive_expression(state)
    work.state.mental_state = state
    partner_name = request.user_name if entity is not None and entity == request.user_entity_id else ""
    return AppraisalAffect(
        appraisal_state=appraisal_state, delta_vec=delta, entity_id=entity,
        regulation=regulation_mode(appraisal_state, state),
        felt=describe_mental_state(state, name=request.companion_name, partner_name=partner_name),
    )


def apply_needs(work: CycleWork, ordinary: AppraisalResult, packet: NeedsPacket,
                answer: NeedsAnswer | None, *, prestate: FullMentalState | None = None,
                over_budget: bool = False) -> AppraisalResult:
    """Merge a specialist result once. None denotes failure, never an empty vote.

    The private citations are separate from ordinary relationship evidence.
    Record considered causes even on a quiet vote or a saturated axis. Until
    the host accepts this cycle, the receipt is only a proposal.
    """
    request = work.request
    current = before_appraisal(work) if prestate is None else prestate
    if (packet.invocation_id != request.run_id or packet.cycle_time != request.cycle_time
            or packet.prior != current.state_needs):
        raise ValueError("Needs appraisal does not belong to this frozen request and prestate.")
    if work.needs_review is not None:
        raise ValueError("This main appraisal already has a needs review.")
    if answer is not None and over_budget:
        raise ValueError("A failed prompt cannot produce a needs judgment.")
    events = {event.record_id: event for event in packet.events if event.eligible}
    credits: list[NeedCredit] = []
    merged = ordinary.model_copy()
    merged.need_delta = {}
    if answer is not None:
        validate_answer(packet, answer)
        merged.need_delta = limit_needs(answer, request.state_history, request.cycle_time)
        for change in answer.changes:
            for key in change.evidence_ids:
                credits.extend(NeedCredit(root=root, axis=change.axis) for root in events[key].roots)
    work.appraisal = merged
    work.affect = update_affect(work, merged, prestate=current)
    positions = StateNeeds.get_vector_positions()
    applied = {axis: work.affect.delta_vec[positions[axis]] for axis in merged.need_delta}
    considered = sorted({root for item in events.values() for root in item.roots})
    # A previous review can explain the new one. Its original evidence
    # may span several frames even when the StateUpdate itself is local.
    scopes = [grant.scope for grant in (*packet.granted, *packet.context)]
    for previous in packet.recent:
        scopes.extend(previous.scopes)
    work.needs_review = NeedsReview(
        status=("over_budget" if over_budget else "exhausted" if answer is None
                else "judged" if events else "no_candidates"),
        time=request.cycle_time, before=packet.prior, after=work.state.mental_state.state_needs,
        considered=considered if answer is not None else [], credits=credits, answer=answer,
        applied=applied, gaps=packet.gaps,  # pm-lint: allow PM005 -- applied amounts keyed by axis
        scopes=tuple(dict.fromkeys(scopes)))
    work.state_summary = work.affect.felt
    return merged


def run(context: RoleContext, work: CycleWork) -> CycleWork:
    prompts = phase_prompts("appraise")
    prefix = StoryPrefix(work, settings=role_model(context.runtime).render_settings(),
            capture_settings=role_model(context.runtime).capture_settings("main-cognition"))
    relevant = expectations.relevant_expectations(work, Embedder(context, work.records))
    work.expectations = expectations.check(context, work, prefix, prompts, relevant)
    messages = build_messages(work, prompts, prefix)
    result = appraise(role_model(context.runtime), messages)
    if result.feeling.strip() or result.reasoning.strip():
        result.original_text = result.feeling or "appraisal"
        if result.reasoning:
            result.original_text += f": {result.reasoning}"
        recipe = ResolvedSpec.load(PROMPTS_DIR / "appraisal_compact.yaml")
        runtime = cycle_compiler(context, recipe.prompt_id)
        request = RenderedInput(invocation_id=context.run_id, phase="appraise", scope="self", turns=tuple(messages))
        drafts = [text for text in (result.feeling, result.reasoning) if text.strip()]
        notes = compact_notes(runtime, request, recipe, drafts, work.request.ghost_id)
        if result.feeling.strip():
            result.feeling = notes[0]
        if result.reasoning.strip():
            result.reasoning = notes[-1]
    result = merge_expectations(result, work.expectations)
    current = before_appraisal(work)
    packet = build_packet(work, current.state_needs)
    over_budget = False
    try:
        answer = appraise_needs(context, packet)
    except AnswerAttemptsExhausted as error:
        logging.getLogger(__name__).warning("Needs appraisal exhausted for %s: %s", packet.invocation_id, error)
        answer = None
    except RequiredContextTooLarge as error:
        logging.getLogger(__name__).error("Needs timeline too large for %s: %s", packet.invocation_id, error)
        answer = None
        over_budget = True
    apply_needs(work, result, packet, answer, prestate=current, over_budget=over_budget)
    assert work.needs_review is not None
    work.receipt("appraise", f"checked {len(work.expectations)} expectations; appraised "
                             f"{len(result.evidence_ids)} evidence ids; needs {work.needs_review.status}, "
                             f"{len(work.appraisal.need_delta)} changes; feeling: {result.feeling}")
    return work


__all__ = ["apply_needs", "before_appraisal", "build_messages", "merge_expectations", "new_event_references", "partner_entity",
           "render_triage", "run", "update_affect"]
