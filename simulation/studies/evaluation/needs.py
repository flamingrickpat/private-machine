"""Measure the immediate needs sample without committing the candidate or exposing later experiences.

The causal invocation supplies its frozen request and the ordinary appraisal
axes held equal for both candidates. The original needs proposal and the
committed mental state are never inputs to this calculation. No citation in
a specialist answer grants a relationship observation.
"""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

from pm.context_render.compiler_trace import TraceStore
from pm.records.mental_state import StateNeeds
from simulation.studies.contracts import Product, Trial
from simulation.studies.evaluation.cognition_state import MissingBoundary
from simulation.studies.evaluation.contracts import Observation
from workflows.main_cognition.cycle_work import CycleRequest
from workflows.main_cognition.needs_agent import (
    NEEDS_TASK,
    GroundedNeedsAnswer,
    needs_snapshot,
)
from workflows.main_cognition.needs_contract import NeedsAnswer, NeedsPacket
from workflows.main_cognition.needs_evidence import build_packet
from workflows.main_cognition.phases import appraise, intake
from workflows.main_cognition.schemas import AppraisalResult


def checked_packet(trial: Trial, product: Product, journal: Path) -> NeedsPacket:
    """Bind the candidate and mutation checks to the exact original displayed evidence."""
    source = TraceStore(trial.source.database, read_only=True)
    replay = TraceStore(journal, read_only=True)
    original = source.load(trial.case.key)
    fitted = replay.load(product.build_id)
    if original.plan.contract != NEEDS_TASK or fitted.plan.contract != NEEDS_TASK:
        raise ValueError("Both builds must use the needs appraisal contract.")
    packet = NeedsPacket.model_validate_json(replay.read_input(product.build_id))
    if packet != NeedsPacket.model_validate_json(source.read_input(trial.case.key)):
        raise ValueError("The candidate changed the original needs evidence.")
    if fitted.snapshot != needs_snapshot(packet, captured=original.snapshot):
        raise ValueError("The candidate changed the needs projection.")
    if not set(NEEDS_TASK.required_sources).issubset(fitted.built.presentation.displayed_keys):
        raise ValueError("The replay lost a mandatory part of the needs packet.")
    return packet


def validate(trial: Trial, product: Product, raw: str, journal: Path) -> None:
    """Apply production validation to the judge's hidden sensitivity controls."""
    packet = checked_packet(trial, product, journal)
    GroundedNeedsAnswer.model_validate_json(raw, strict=True, context=packet)


def inputs(database: Path, invocation: str) -> tuple[CycleRequest, AppraisalResult]:
    """Recover only this accepted invocation's prestate and independent ordinary judgments."""
    with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        if not db.execute("SELECT 1 FROM sqlite_master WHERE name='commits'").fetchone():
            raise MissingBoundary("The capture contains compiler evidence only.")
        rows = db.execute(
            """SELECT json_extract(c.causal, '$.manifest.request'),
                      json_object('appraisal', json_extract(k.payload, '$.data.metadata.appraisal'),
                                  'emotion_delta', json_extract(k.payload, '$.data.metadata.emotion_delta'),
                                  'expectation_error', json_extract(k.payload, '$.data.metadata.expectation_error'))
                 FROM commits c
                 JOIN cycles ON cycles.tick=json_extract(c.causal, '$.tick_id')
                 JOIN json_each(c.causal, '$.created_ids') AS created
                 JOIN knoxels k ON k.id=created.value
                WHERE c.id=? AND json_extract(c.causal,'$.main')=1
                  AND json_extract(c.causal,'$.manifest.kind')='main_cognition'
                  AND json_extract(c.causal,'$.manifest.invocation_id')=?
                  AND json_extract(k.payload, '$.data.metadata.origin')='appraisal'""",
            (invocation, invocation),
        ).fetchall()
    if len(rows) != 1:
        raise MissingBoundary("The build lacks a unique accepted main appraisal.")
    request = CycleRequest.model_validate_json(rows[0][0])
    if request.run_id != invocation:
        raise ValueError("The needs build belongs to another main cycle.")
    return request, AppraisalResult.model_validate_json(rows[0][1])


def contribution(database: Path, packet: NeedsPacket, answer: NeedsAnswer) -> Observation:
    """Rebuild the packet, then measure the bounded sample and the separate EMA readout."""
    request, ordinary = inputs(database, packet.invocation_id)
    work = intake.start(request)
    prior = appraise.before_appraisal(work)
    if build_packet(work, prior.state_needs) != packet:
        raise MissingBoundary("The accepted input cannot reproduce the specialist's frozen timeline.")
    appraise.apply_needs(work, ordinary, packet, answer, prestate=prior)
    review = work.needs_review
    if review is None or review.status != "judged":
        raise ValueError("A validated candidate needs a measured appraisal receipt.")
    before = review.before.to_vector()
    after = review.after.to_vector()
    lines = ["Applied sample after gain and limits. Readout includes normalization and existing history.",
             "Higher supply means less pressure. Only closeness_need stores higher pressure."]
    for name, position in StateNeeds.get_vector_positions().items():
        sample = review.applied.get(name, 0.0)
        lines.append(f"{name} sample {sample:+.5f}, readout {before[position]:.5f} to {after[position]:.5f}")
    return Observation(
        endpoint="Needs contribution to the immediate mental state",
        measured=True,
        evidence="\n".join(lines),
        limitation="Isolated appraisal. No relationship credit, later decisions, behavior or durable writes.",
    )


def consume(trial: Trial, product: Product, raw: str, journal: Path) -> Observation:
    """Recompute the consequence of an accepted product on its own archived invocation."""
    packet = checked_packet(trial, product, journal)
    answer = GroundedNeedsAnswer.model_validate_json(raw, strict=True, context=packet)
    return contribution(trial.source.database, packet, answer)
