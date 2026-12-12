"""Check immediate handoffs to the terminal, goal and vignette consumers."""

from __future__ import annotations

from contextlib import closing
from hashlib import sha256
from pathlib import Path
import sqlite3

from pm.context_render.compiler_trace import TraceStore
from simulation.studies.contracts import Product, Trial
from simulation.studies.targets import StudyAgent as Agent
from workflows.main_cognition.percept_conversion import PerceptRequest, convert_recommendation
from workflows.main_cognition.phases.codelets import appraise_variant
from workflows.main_cognition.vignette import VignetteAnswer, VignetteChoices, VignetteRequest
from workflows.minecraft.goal_handoff import GoalHandoffRequest
from workflows.minecraft_project.acceptance import GoalDecision, GoalEvidence, GoalOutcome
from workflows.tool_call.terminal_report import TerminalAssessment, TerminalReportCase, reconcile_report
from .cognition_state import CycleAnchor, MissingBoundary
from .contracts import Observation


def checked_input(agent: Agent, trial: Trial, product: Product, journal: Path) -> str:
    """Bind the downstream observation to the exact original evidence and task."""
    replay = TraceStore(journal, read_only=True)
    capture = replay.load(product.build_id)
    if capture.plan.contract.prompt_id != agent.value:
        raise ValueError("The fitted decision belongs to another study.")
    offered = replay.read_input(product.build_id)
    if trial.case.packet is not None:
        packet = trial.case.packet.read_bytes()
        if agent != Agent.Terminal or sha256(packet).hexdigest() != trial.case.key:
            raise ValueError("The terminal evidence packet changed after selection.")
        if TerminalReportCase.model_validate_json(packet) != TerminalReportCase.model_validate_json(offered):
            raise ValueError("The fitted terminal report differs from the frozen packet.")
    else:
        source = TraceStore(trial.source.database, read_only=True)
        original = source.load(trial.case.key)
        if original.plan.contract != capture.plan.contract or original.snapshot != capture.snapshot:
            raise ValueError("The fitted decision differs from the original authorized snapshot.")
        previous = source.read_input(trial.case.key)
        if agent == Agent.Terminal:
            same = TerminalReportCase.model_validate_json(previous) == TerminalReportCase.model_validate_json(offered)
        elif agent == Agent.Handoff:
            same = GoalHandoffRequest.model_validate_json(previous) == GoalHandoffRequest.model_validate_json(offered)
        elif agent == Agent.Vignette:
            same = VignetteRequest.model_validate_json(previous) == VignetteRequest.model_validate_json(offered)
        else:
            raise ValueError(f"Unknown focused consumer {agent}.")
        if not same:
            raise ValueError("The replay changed the original evidence.")
    return offered


def reading(
    trial: Trial, product: Product, raw: str, journal: Path
) -> tuple[VignetteRequest, VignetteAnswer, VignetteChoices]:
    record = TraceStore(journal, read_only=True)
    request = VignetteRequest.model_validate_json(checked_input(Agent.Vignette, trial, product, journal))
    shown = set(record.load(product.build_id).built.presentation.displayed_keys)
    speech = {f"S{i}": row.record_id for i, row in enumerate(request.speech, 1)}
    if not speech or not speech.keys() <= shown:
        raise ValueError("The fitted vignette lost a required current partner utterance.")
    background = {f"B{i}": row.record_id for i, row in enumerate(request.background, 1) if f"B{i}" in shown}
    permitted = VignetteChoices(speech_ids=speech, background_ids=background)  # pm-lint: allow PM005 -- exact displayed S and B labels to source IDs
    return request, VignetteAnswer.model_validate_json(raw, context=permitted), permitted


def validate(agent: Agent, trial: Trial, product: Product, raw: str, journal: Path) -> None:
    if agent == Agent.Terminal:
        checked_input(agent, trial, product, journal)
        TerminalAssessment.model_validate_json(raw)
    elif agent == Agent.Handoff:
        checked_input(agent, trial, product, journal)
        GoalDecision.model_validate_json(raw)
    elif agent == Agent.Vignette:
        reading(trial, product, raw, journal)
    else:
        raise ValueError(agent)


def consume(agent: Agent, trial: Trial, product: Product, raw: str, journal: Path) -> Observation:
    if not product.valid or not product.build_id or not raw:
        return Observation.missing(agent.value, "No usable answer for this consumer.")
    if agent == Agent.Terminal:
        data = checked_input(agent, trial, product, journal)
        terminal = TerminalReportCase.model_validate_json(data)
        answer = TerminalAssessment.model_validate_json(raw).outcome_record()
        report = reconcile_report(terminal, answer, product.build_id)
        return Observation(
            endpoint="Inspected terminal disposition",
            measured=True,
            evidence=f"{report.inspected_outcome()} at instruction revision {terminal.revision}. "
            f"Missing claimed files {report.missing_claimed_files()}. {report.assessment.summary}",
            limitation="Focused formatter probe. No actual terminal workflow, final revision change or dispatch.",
        )
    if agent == Agent.Handoff:
        original = GoalHandoffRequest.model_validate_json(checked_input(agent, trial, product, journal))
        candidate = GoalDecision.model_validate_json(raw)
        outcome = GoalOutcome(
            status=candidate.status,
            summary=candidate.summary,
            blocker=candidate.blocker,
            conditions=candidate.conditions,
            revision=original.revision,
        )
        check = trial.source.packets / (trial.case.key + ".checks.json")
        if candidate.status == "blocked":
            return Observation(
                endpoint="Worker blocked branch",
                measured=True,
                evidence="Independent reads not requested. No completion. " + outcome.blocker,
            )
        if not check.is_file():
            return Observation.missing(
                "Independent goal verification", "No independent verification receipt for this body revision."
            )
        verified = GoalEvidence.model_validate_json(check.read_bytes())
        if (
            verified.goal != original.goal
            or verified.revision != original.revision
            or verified.outcome.revision != original.revision
            or verified.outcome.conditions != outcome.conditions
        ):
            return Observation.missing(
                "Independent goal verification", "Different requested conditions or revision."
            )
        evidence = GoalEvidence(
            goal=verified.goal, revision=verified.revision, reads=verified.reads, outcome=outcome
        )
        return Observation(
            endpoint="Recorded verification",
            measured=True,
            evidence=f"Verified {evidence.verified()}. Checks {evidence.checks()}",
        )
    if agent != Agent.Vignette:
        raise ValueError(f"Unknown focused consumer {agent}.")
    request, interpretation, choices = reading(trial, product, raw, journal)
    if interpretation.decision == "quiet":
        return Observation(
            endpoint="Vignette routing", measured=True, evidence="Quiet. No conversion was requested."
        )
    with closing(sqlite3.connect(trial.source.database.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        frames = db.execute(
            """SELECT DISTINCT r.body FROM compiler_builds b JOIN compiler_inputs i USING(build_id)
             JOIN compiler_build_overviews o USING(build_id)
             JOIN compiler_blobs r ON r.digest=i.digest
             JOIN compiler_blobs s ON s.digest=b.digest
             JOIN compiler_blobs p ON p.digest=json_extract(s.body,'$.plan')
             WHERE b.prompt_id=? AND o.parent_build_id IS NULL
             AND json_extract(p.body,'$.binding.offline_experiment')=0
             AND json_extract(r.body,'$.invocation_id')=? AND json_extract(r.body,'$.mechanism')='ToMVignetteSimulator'""",
            (Agent.Percept.value, request.invocation_id),
        ).fetchall()
    if len(frames) != 1:
        return Observation.missing("Percept conversion", "No unique matching conversion frame.")
    frame = PerceptRequest.model_validate_json(frames[0][0])
    if (frame.ghost_id, frame.tick, frame.companion) != (request.ghost_id, request.tick, request.companion):
        return Observation.missing("Percept conversion", "The conversion belongs to another cycle or character.")
    mapping = choices.speech_ids | choices.background_ids
    refs = tuple(dict.fromkeys(mapping[k] for k in interpretation.sources))
    pool = {row.record_id: row for row in frame.evidence}
    for row in (*request.speech, *request.background):
        if row.record_id in refs:
            pool.setdefault(row.record_id, row)
    updated = PerceptRequest(invocation_id=frame.invocation_id, ghost_id=frame.ghost_id, tick=frame.tick,
        companion=frame.companion, mechanism=frame.mechanism, kinds=frame.kinds, targets=frame.targets,
        agent_evidence_ids=refs, evidence=tuple(pool.values()),
        recommendation=f"{request.companion}'s private reading: {interpretation.possibility} Possible next move: {interpretation.move}")
    conversion = convert_recommendation(trial.runtime(), updated, seed=trial.seed)
    variant = conversion.variant
    evidence = conversion.answer.model_dump_json()  # pm-lint: allow PM007 -- preserve the exact typed percept answer for audit
    limitation = ""
    if variant:
        try:
            anchor = CycleAnchor.read(trial.source.database, request.invocation_id)
            activation = appraise_variant(anchor.work, variant)
            evidence += f"\nRecommendation activation {activation}."
        except MissingBoundary as error:
            limitation = str(error)
    return Observation(
        endpoint="Vignette to percept conversion", measured=True, evidence=evidence, limitation=limitation
    )
