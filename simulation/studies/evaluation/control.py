"""Measure the immediate consumers of early routing, cycle ratings and move inhibition.

Only the original scoped input and that sample's fitted grants can authorize
a response. No control is published, staged in the source or sent to a worker.
The main-cycle and interaction branches of move review live in control_move.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from pm.context_render.compiler_trace import TraceStore
from simulation.studies.contracts import Product, Trial
from simulation.studies.evaluation.cognition_state import CycleAnchor, MissingBoundary
from simulation.studies.evaluation.contracts import Observation
from simulation.studies.triage import describe
from simulation.studies.targets import StudyAgent
from workflows.input_triage.compiler import accepted_entity_proposals
from workflows.input_triage.references import TriageReferences
from workflows.input_triage.schemas import (
    EarlyTriageAssessment,
    InputClassification,
    InputTriageAnswer,
    InputTriageRequest,
)
from workflows.input_triage.workflow_requests import select_control
from workflows.main_cognition.cycle_work import provisional_tick
from workflows.main_cognition.phases import appraise, triage
from workflows.main_cognition.phases.event_selection import EventGrant, EventRatings
from workflows.main_cognition.phases.move_review import MoveAnswer, MoveCase
from workflows.main_cognition.phases.selection_input import CycleDecisionInput
from workflows.main_cognition.schemas import TriageResult


@dataclass(frozen=True, slots=True)
class Early:
    request: InputTriageRequest
    assessment: EarlyTriageAssessment
    omitted: tuple[str, ...]

    def controls(self) -> Observation:
        critical = [row.knoxel_id for row in self.assessment.result.items if row.category == "Critical"]
        lines = [describe(self.assessment), f"New sources requiring reconsideration {critical}."]
        enabled = {workflow.name for workflow in self.request.direct_workflows}
        for item in self.assessment.result.items:
            control = select_control(item, self.request.body_target, enabled, allow_start=not critical)
            if control is None:
                lines.append(f"Input {item.knoxel_id} has no eligible direct request in this batch.")
            else:
                lines.append(
                    f"Input {item.knoxel_id} offers {control.workflow} | operation {control.arguments.operation} "
                    f"| constraints {control.arguments.constraints} | body run {control.arguments.run_id}."
                )
        lines.extend(f"Omitted claim {reason}" for reason in self.omitted)
        return Observation(
            endpoint="Triage reference resolution, claim hydration and direct control selection",
            evidence="\n".join(lines),
            measured=True,
            limitation=(
                "Conditional on no other pending or Critical sources. Exchange currency, live grant acceptance, "
                "claim persistence and dispatch are unobserved."
            ),
        )


@dataclass(frozen=True, slots=True)
class CycleRatings:
    request: CycleDecisionInput
    ratings: TriageResult

    def groups(self, database: Path) -> Observation:
        """Apply the group's real maximum and the cycle-wide codelet budget in an isolated work object."""
        anchor = CycleAnchor.read(database, self.request.invocation)
        work = anchor.work
        early = work.request.early_triage
        initial = list(early.items) if early else []
        assessed = {item.knoxel_id for item in initial}
        pending = [row for row in work.request.stimuli if row.knoxel_id not in assessed]
        if provisional_tick(work) != self.request.tick:
            raise MissingBoundary("The captured event batch and accepted cycle have different provisional ticks.")
        if len(pending) > triage.TRIAGE_STIMULI_PER_BATCH:
            raise MissingBoundary("A sibling event batch is needed to reproduce this cycle's maxima.")
        if [item.knoxel_id for item in pending] != [row.record_id for row in self.request.events]:
            raise MissingBoundary("The early classifications and remaining events differ from the accepted cycle.")
        for stimulus, event in zip(pending, self.request.events, strict=True):
            if stimulus.text != event.original:
                raise MissingBoundary(f"Event {event.record_id} differs from its cycle input.")
            work.prompt_summaries[event.record_id] = event.displayed
        budget = max(early.codelet_budget if early else 1, self.ratings.codelet_budget)
        work.triage = TriageResult(items=[*initial, *self.ratings.items], codelet_budget=budget)
        triage.rate_groups(work)
        lines = [f"Cycle codelet budget {budget}.", appraise.render_triage(work)]
        reserved = work.request.reserved_selection_sources()
        for group in work.state.stimulus_groups:
            eligible = [key for key in group.stimulus_ids if key not in reserved and not group.insignificant]
            lines.append(
                f"Group {group.key.kind}/{group.key.ref} | events {group.stimulus_ids} | "
                f"category {group.category} | eligible for a decision {eligible}."
            )
        return Observation(
            endpoint="Group ratings and appraisal input",
            measured=True,
            evidence="\n".join(lines),
            limitation="No appraisal, later decision, publication hold or dispatch was executed.",
        )


@dataclass(frozen=True, slots=True)
class Move:
    request: MoveCase
    answer: MoveAnswer


def resolve(
    agent: StudyAgent, trial: Trial, product: Product, raw: str, journal: Path
) -> Early | CycleRatings | Move:
    """Parse a model response or hidden control against the recorded display, before any follow-up calls."""
    source = TraceStore(trial.source.database.resolve(), read_only=True)
    store = TraceStore(journal.resolve(), read_only=True)
    saved = store.load(product.build_id)
    if (
        saved.plan.contract.prompt_id != agent.value
        or source.load(trial.case.key).plan.contract != saved.plan.contract
    ):
        raise ValueError(f"{agent.value} requires matching captured and replay contracts.")
    previous = source.read_input(trial.case.key)
    offered = store.read_input(product.build_id)
    displayed = set(saved.built.presentation.displayed_keys)
    if agent == StudyAgent.Triage:
        request = InputTriageRequest.model_validate_json(offered)
        if request != InputTriageRequest.model_validate_json(previous):
            raise ValueError("The original triage request differs from the replay.")
        references = TriageReferences.from_prompt(request, saved.built)
        check = references.validation(request)
        extraction = request.entity_extraction_input
        proposals = None
        if extraction is None:
            decision = InputClassification.model_validate_json(raw, strict=True, context=check)
        else:
            answer = InputTriageAnswer.model_validate_json(raw, strict=True, context=check)
            proposals = accepted_entity_proposals(
                extraction, answer.entity_extraction, references, check.malformed_claims
            )
            decision = answer
        assessment = EarlyTriageAssessment(
            source_ids=[s.knoxel_id for s in request.cycle.stimuli],
            source_fingerprints=request.source_fingerprints,
            guidance_tick=request.guidance_tick,
            evidence=request.evidence,
            body_target=request.body_target,
            entity_proposals=proposals,
            result=references.resolve_items(decision),
        )
        return Early(request, assessment, tuple(check.malformed_claims))
    if agent == StudyAgent.Event:
        events = CycleDecisionInput.model_validate_json(offered)
        if events != CycleDecisionInput.model_validate_json(previous):
            raise ValueError("The captured event and replay inputs differ.")
        batch = {f"E{i}": event.record_id for i, event in enumerate(events.events, 1)}
        if not batch or not batch.keys() <= displayed:
            raise ValueError("Every event must be displayed for cycle triage.")
        citations = batch.copy()
        for index, row in enumerate(events.history, 1):
            label = f"H{index}"
            if label in displayed:
                citations[label] = row.record_id
        grant = EventGrant(events=batch, citations=citations)  # pm-lint: allow PM005 -- displayed E and H labels to authorized record IDs
        response = EventRatings.model_validate_json(raw, context=grant, strict=True)
        return CycleRatings(
            events,
            TriageResult(
                items=[item.resolve(grant) for item in response.items], codelet_budget=response.codelet_budget
            ),
        )
    if agent == StudyAgent.Move:
        move = MoveCase.model_validate_json(offered)
        if move != MoveCase.model_validate_json(previous):
            raise ValueError("Move proposal or original evidence changed.")
        visible = tuple(row for row in move.evidence if row.key in displayed)
        fitted = move.model_copy(update={"evidence": visible})  # pm-lint: allow PM005 -- captured grant
        return Move(fitted, MoveAnswer.model_validate_json(raw, context=fitted, strict=True))
    raise ValueError(f"Unknown control target {agent}")


def validate(agent: StudyAgent, trial: Trial, product: Product, raw: str, journal: Path) -> None:
    result = resolve(agent, trial, product, raw, journal)
    if isinstance(result, Early) and result.omitted:
        raise ValueError("Control relies on an optional claim rejected by the host.")


def consume(agent: StudyAgent, trial: Trial, product: Product, raw: str, journal: Path) -> Observation:
    if not product.valid or not product.build_id or not raw:
        return Observation.missing(agent.value, "No accepted answer for this control decision.")
    try:
        result = resolve(agent, trial, product, raw, journal)
        if isinstance(result, Early):
            return result.controls()
        if isinstance(result, CycleRatings):
            return result.groups(trial.source.database)
        from simulation.studies.evaluation.control_move import selection

        return selection(trial, product, journal, result.answer.decision(result.request))
    except MissingBoundary as error:
        return Observation.missing(agent.value, str(error))
