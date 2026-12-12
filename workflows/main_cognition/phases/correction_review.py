"""One bounded second reading of proposed entity retractions.

The selection phase supplies the fitted grant. This phase can remove targets
but cannot introduce a claim, source, subject or quote. It runs before staging
in both live cognition and isolated recall studies.
"""
from __future__ import annotations

from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, model_validator

from pm.context_render.budget import RequiredContextTooLarge
from pm.context_render.compiler import BuildSnapshot, Candidate, ResolvedSpec, TaskContract
from pm.context_render.turns import Role, Turn
from pm.llm.completion import AnswerAttemptsExhausted
from pm.llm.generation import GenerationSettings, ResponseFormat
from pm.llm.prompt_compiler import CompilerRuntime
from workflows.main_cognition.phases.selection_input import CycleDecisionInput, RECIPES
from workflows.main_cognition.schemas import BeliefUpdate, ContextResult

REVIEW = TaskContract(prompt_id="cycle_correction_review", contract_version="1",
    required_sources=("evidence",), optional_sources=(), citation_fields=())
MAX_PAIRS = 8


class CorrectionPair(BaseModel):
    """Only content from the displayed C and attributed E is eligible."""

    label: str
    subject: str
    speaker: str
    prior: str
    quote: str


class CorrectionEvidence(BaseModel):
    pairs: list[CorrectionPair] = Field(max_length=MAX_PAIRS)

    def snapshot(self, request: CycleDecisionInput) -> BuildSnapshot:
        body = self.model_dump_json()  # pm-lint: allow PM007 -- delimit untrusted report and prior claim as evidence
        return BuildSnapshot(invocation_id=request.invocation, phase=REVIEW.prompt_id,
            state_revision=request.tick, scope=f"ghost:{request.ghost}", query="",
            candidates=(Candidate(key="evidence", source="evidence", required=True, turn=Turn(Role.User, body)),))


class Verdict(BaseModel):
    model_config = ConfigDict(extra="forbid")
    label: str
    verdict: Literal["replace", "unrelated", "uncertain"]
    prior_excerpt: str
    replacement_excerpt: str
    # A provider may annotate a decision. Only the exact cited excerpts and
    # displayed label can authorize it.
    reason: str | None = Field(default=None, max_length=1024)
    reasoning: str | None = Field(default=None, max_length=1024)


class CorrectionAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    decisions: list[Verdict] = Field(max_length=MAX_PAIRS)

    @model_validator(mode="after")
    def check_evidence(self, info: ValidationInfo) -> Self:
        packet = info.context
        if not isinstance(packet, CorrectionEvidence):
            raise TypeError("Correction review requires the proposed pairs.")
        remaining = {pair.label: pair for pair in packet.pairs}
        for decision in self.decisions:
            pair = remaining.pop(decision.label, None)
            if pair is None:
                raise ValueError("Use each displayed pair label at most once.")
            if decision.verdict == "replace" and (
                    not decision.prior_excerpt.strip() or decision.prior_excerpt not in pair.prior
                    or not decision.replacement_excerpt.strip() or decision.replacement_excerpt not in pair.quote):
                raise ValueError("Support replacement with exact passages from both sides of this pair.")
        return self


def apply_verdicts(result: ContextResult, answer: CorrectionAnswer | None, build_id: str | None) -> None:
    """An omitted, invalid or over-budget comparison is an abstention."""
    decisions = {item.label: item for item in answer.decisions} if answer is not None else {}
    for index, check in enumerate(result.correction_checks, 1):
        decision = decisions.get(f"P{index}")
        check.verdict = decision.verdict if decision is not None else "uncertain"
        check.review_build_id = build_id
    retained: list[BeliefUpdate] = []
    position = 0
    for update in result.belief_updates:
        if not update.correction:
            retained.append(update)
            continue
        targets: list[str] = []
        for target in update.correction_target_ids:
            check = result.correction_checks[position]
            position += 1
            if check.verdict == "replace":
                targets.append(target)
        if targets:
            retained.append(update.model_copy(update={"correction_target_ids": targets}))  # pm-lint: allow PM005 -- only remove unsupported targets
    result.belief_updates = retained


def review_corrections(runtime: CompilerRuntime, request: CycleDecisionInput, result: ContextResult,
                       *, isolated: bool, seed: int | None) -> ContextResult:
    if not result.correction_checks:
        return result
    claims = {claim.claim_id: claim for claim in request.claims}
    pairs: list[CorrectionPair] = []
    for index, check in enumerate(result.correction_checks[:MAX_PAIRS], 1):
        prior = claims[check.target_id]
        speaker = request.entities.get(check.speaker_entity_id, "partner") if check.speaker_entity_id else "partner"
        pairs.append(CorrectionPair(label=f"P{index}", speaker=speaker,
            subject=request.entities.get(check.subject_entity_id, str(check.subject_entity_id)),
            prior=prior.statement or prior.description, quote=check.quote))
    packet = CorrectionEvidence(pairs=pairs)
    # Preserve the selector's own accepted attempt and share its study budget.
    checker = CompilerRuntime(runtime.primary_session, runtime.store.path, embedding=runtime.embedding)
    checker.study_budget = runtime.study_budget
    binding = checker.bind(REVIEW.prompt_id, CorrectionAnswer,
        GenerationSettings(response_format=ResponseFormat(type="json_object")), seed=seed)
    spec = ResolvedSpec.load(RECIPES / "correction_review.yaml")
    plan = checker.candidate_plan(REVIEW, spec, binding) if isolated else checker.pin(REVIEW, spec, binding, request.ghost)
    try:
        built = checker.build(plan, packet.snapshot(request))
    except RequiredContextTooLarge:
        apply_verdicts(result, None, None)
        return result
    checker.record_input(built, packet)
    try:
        answer = checker.complete(built, CorrectionAnswer, packet, max_attempts=2)
    except AnswerAttemptsExhausted:
        answer = None
    apply_verdicts(result, answer, built.build_id)
    return result
