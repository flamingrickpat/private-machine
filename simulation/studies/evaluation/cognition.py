"""Run one accepted main-cognition answer through its next real consumer.

The proposal journal owns the fitted grant. The causal database owns the
cycle. Only a matching input can bridge them. Missing archived state is
reported separately from validation errors and from deliberate quiet.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel

from pm.context_render.budget import RequiredContextTooLarge
from pm.context_render.compiler_trace import TraceStore
from simulation.studies.contracts import Product, Trial
from simulation.studies.targets import StudyAgent
from workflows.main_cognition.csm_view import MissingRetrievalVectors, enter_retrieval
from workflows.main_cognition.cycle_work import provisional_tick
from workflows.main_cognition.expectations import csm_expectation_ids
from workflows.main_cognition.percept_conversion import (
    PerceptAnswer,
    PerceptChoices,
    PerceptRequest,
    resolve_variant,
)
from workflows.main_cognition.phases.codelets import appraise_variant
from workflows.main_cognition.phases.memory_selection import RecallAnswer, RecallGrant
from workflows.main_cognition.phases.selection_input import CycleDecisionInput
from workflows.main_cognition.phases.structure_binder import BinderAnswer, BinderInput, MemberGrant

from .cognition_state import CycleAnchor, MissingBoundary
from .cognition_goals import refit_goals
from .cognition_percept import integrate_candidate
from .contracts import Observation


def percept_choices(request: PerceptRequest, displayed: set[str]) -> PerceptChoices:
    eligible = {f"M{i}": row.record_id for i, row in enumerate(request.evidence, 1) if f"M{i}" in displayed}
    return PerceptChoices(
        recommendation=request.recommendation,
        kinds=request.kinds,
        targets=tuple(request.targets),
        evidence_ids=eligible,  # pm-lint: allow PM005 -- displayed M labels to granted knoxel IDs
    )


def validate(
    agent: StudyAgent, journal: Path, build_id: str, raw: str
) -> BinderAnswer | PerceptAnswer | RecallAnswer:
    """Apply the answer schema with precisely the labels visible to this proposal."""
    store = TraceStore(journal, read_only=True)
    capture = store.load(build_id)
    if capture.plan.contract.prompt_id != agent.value:
        raise ValueError(f"{build_id} does not belong to {agent.value}.")
    labels = set(capture.built.presentation.displayed_keys)
    frozen = store.read_input(build_id)
    if agent == StudyAgent.Binder:
        binder = BinderInput.model_validate_json(frozen)
        members = frozenset(row.label for row in binder.members if row.label in labels)
        return BinderAnswer.model_validate_json(raw, context=MemberGrant(labels=members))
    if agent == StudyAgent.Memory:
        recall = CycleDecisionInput.model_validate_json(frozen)
        return RecallAnswer.model_validate_json(raw, context=RecallGrant.from_display(recall, labels))
    if agent == StudyAgent.Percept:
        request = PerceptRequest.model_validate_json(frozen)
        return PerceptAnswer.model_validate_json(raw, context=percept_choices(request, labels))
    raise ValueError(f"Unknown cognition task {agent}.")


class RecallChoices(BaseModel):
    """Only these labels enter the CSM. Older recorded beliefs obeyed a different validator."""

    memory_labels: list[str]


def memory(trial: Trial, request: CycleDecisionInput, raw: str, displayed: set[str]) -> Observation:
    """Measure which records are still represented after activation, merging and pruning."""
    anchor = CycleAnchor.read(trial.source.database, request.invocation)
    work = anchor.work
    if (
        tuple(work.request.memory_candidates) != request.memories
        or request.tick != provisional_tick(work)
        or [(event.record_id, event.original) for event in request.events]
        != [(stimulus.knoxel_id, stimulus.text) for stimulus in work.request.stimuli]
    ):
        raise MissingBoundary("The archived recall pool, tick or stimuli differ from the committed cycle.")
    grant = RecallGrant.from_display(request, displayed)
    chosen = RecallChoices.model_validate_json(raw).memory_labels
    if len(chosen) != len(set(chosen)) or not set(chosen).issubset(grant.memories):
        raise ValueError("The selection uses duplicate or undisplayed memory labels.")
    work.selected_memories = [grant.memories[label] for label in chosen]
    work.context.candidate_ids = [row.knoxel_id for row in work.selected_memories]
    expected = csm_expectation_ids(work)
    removed = enter_retrieval(work, None, expected)
    items = work.state.csm.items
    representatives = {key: item for item in items.values() for key in [item.record_id, *item.merged_ids]}
    selected = set(work.context.candidate_ids)
    lines = [f"After retrieval: {len(items)} CSM records, {len(removed)} pruned."]
    for index, row in enumerate(request.memories, 1):
        key = row.knoxel_id
        item = representatives.get(key)
        status = "selected" if key in selected else "other candidate"
        if item is None:
            result = "absent after pruning"
        else:
            location = "retained" if key == item.record_id else f"merged into record {item.record_id}"
            result = f"{location}, activation {item.activation:.4f}"
        lines.append(f"M{index} (record {key}, {status}): {result}")
    try:
        fit = refit_goals(trial, request, anchor, chosen)
    except (MissingBoundary, RequiredContextTooLarge) as error:
        return Observation(
            endpoint="Retrieval after CSM merge and prune",
            measured=True,
            evidence="\n".join(lines),
            limitation=f"Stopped before codelet scheduling. Conditional goals fit unavailable. {error}",
        )
    return Observation(
        endpoint="Retrieval and conditional goals prompt fit",
        measured=True,
        evidence="\n".join([*lines, fit]),
        limitation="Codelet scheduling and attention were held fixed. No goals or beliefs were generated or written.",
    )


def percept(trial: Trial, request: PerceptRequest, answer: PerceptAnswer, displayed: set[str]) -> Observation:
    """Verify the original appraisal before measuring the candidate on the same mental state."""
    anchor = CycleAnchor.read(trial.source.database, request.invocation_id)
    work = anchor.work
    if request.tick != provisional_tick(work) or request.companion != work.request.companion_name:
        raise MissingBoundary("The percept tick or companion differs from the accepted cycle.")
    original = TraceStore(trial.source.database, read_only=True)
    accepted = [a.parsed for a in original.chain_attempts(trial.case.key) if a.status == "accepted" and a.parsed]
    if len(accepted) != 1:
        raise MissingBoundary("No unique original conversion to verify the appraisal.")
    labels = set(original.load(trial.case.key).built.presentation.displayed_keys)
    choices = percept_choices(request, labels)
    previous = PerceptAnswer.model_validate_json(accepted[0], context=choices)
    historical = resolve_variant(request, choices, previous)
    records = [row for row in anchor.percepts if row.codelet_name == request.mechanism]
    if historical is not None:
        appraise_variant(work, historical)
        if len(records) != 1 + len(historical.percepts) or records[0].content != request.recommendation:
            raise MissingBoundary("Committed percept group does not match the original recommendation.")
        for row, cue in zip(records[1:], historical.percepts, strict=True):
            if (
                row.content != cue.text
                or row.metadata.percept_type != cue.percept_type
                or row.metadata.csm_activation != cue.activation
                or row.mental_state_delta_vec != cue.delta_vec
                or row.mental_state_appraisal_vec != cue.appraisal_vec
            ):
                raise MissingBoundary("Archived appraisal, activation or percept identity failed verification.")
    elif records:
        raise MissingBoundary("Unexpected committed percept for a quiet conversion.")
    variant = resolve_variant(request, percept_choices(request, displayed), answer)
    lines: list[str] = []
    if variant is None:
        lines.append("Quiet. No percept, recommendation, mini-appraisal or endorsement to insert.")
    else:
        activation = appraise_variant(work, variant)
        lines.append(f"Target {answer.target}. Proposed endorsements {variant.about_ids}.")
        for cue in variant.percepts:
            magnitude = sum(abs(value) for value in cue.delta_vec)
            lines.append(
                f"{cue.percept_type}: {cue.text}\nInitial activation {cue.activation:.4f}, "
                f"sum of absolute appraisal changes {magnitude:.4f}."
            )
        lines.append(
            f"Recommendation activation {activation:.4f}, mean valence {variant.valence:.4f}, "
            f"mean salience {variant.salience:.4f}."
        )
    try:
        integrated = integrate_candidate(trial, anchor, request.mechanism, historical, variant)
    except (MissingBoundary, MissingRetrievalVectors) as error:
        return Observation(
            endpoint="Codelet mini-appraisal",
            measured=True,
            evidence="\n".join(lines),
            limitation=f"Stopped before CSM integration. {error}",
        )
    return Observation(
        endpoint="Percept integration into the CSM",
        measured=True,
        evidence="\n".join([*lines, integrated]),
        limitation="Only this codelet changed. No attention winner or lasting mental change observed.",
    )


def consume(agent: StudyAgent, trial: Trial, product: Product, raw: str, journal: Path) -> Observation:
    """Measure a proposal or a validated control on the same frozen consumer input."""
    if agent not in (StudyAgent.Binder, StudyAgent.Memory, StudyAgent.Percept):
        raise ValueError(f"Unsupported cognition task {agent}.")
    if not product.valid or not product.build_id or not raw:
        return Observation.missing(agent.value, "No usable generation to consume.")
    source = TraceStore(trial.source.database, read_only=True)
    if source.load(trial.case.key).plan.contract.prompt_id != agent.value:
        raise ValueError("Source build belongs to a different task.")
    original = source.read_input(trial.case.key)
    proposal = TraceStore(journal, read_only=True)
    frozen = proposal.read_input(product.build_id)
    displayed = set(proposal.load(product.build_id).built.presentation.displayed_keys)
    try:
        if agent == StudyAgent.Memory:
            recall = CycleDecisionInput.model_validate_json(frozen)
            archived = CycleDecisionInput.model_validate_json(original)
            # The replay can change ranking but cannot replace evidence.
            archived.prefer_workflow_evidence = recall.prefer_workflow_evidence
            if archived != recall:
                raise ValueError("Causal recall input differs from the proposal's source pool.")
            if proposal.load(product.build_id).plan.contract.prompt_id != agent.value:
                raise ValueError("Expected a recall proposal.")
            if recall.prefer_workflow_evidence:
                validate(agent, journal, product.build_id, raw)
            return memory(trial, recall, raw, displayed)
        answer = validate(agent, journal, product.build_id, raw)
        if isinstance(answer, RecallAnswer):
            raise TypeError("Unexpected recall answer.")
        if isinstance(answer, PerceptAnswer):
            request = PerceptRequest.model_validate_json(frozen)
            if request != PerceptRequest.model_validate_json(original):
                raise ValueError("The percept input changed between the causal and proposal builds.")
            return percept(trial, request, answer, displayed)
        from .cognition_attention import attention

        binder = BinderInput.model_validate_json(frozen)
        if binder != BinderInput.model_validate_json(original):
            raise ValueError("The binder input changed between the causal and proposal builds.")
        return attention(trial, binder, answer)
    except (MissingBoundary, MissingRetrievalVectors) as error:
        return Observation.missing(agent.value, str(error))
