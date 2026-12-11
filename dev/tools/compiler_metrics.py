"""Score typed task outcomes against predeclared labels and hard requirements.

A workflow supplies its expected outcomes and observed values. Missing required
evidence remains a hard failure. Blinded pairwise votes must refer to the same
case, rubric and judge revision, with candidate positions reversed.
"""
from __future__ import annotations

import argparse
from enum import StrEnum
from hashlib import sha256
from pathlib import Path
from typing import Literal, Self
from uuid import uuid4

from pydantic import BaseModel, Field, ValidationError, model_validator

from pm.utils.llm_validation import format_error
from pm.context_render.compiler import BuildSnapshot, Candidate, ResolvedSpec, TaskContract
from pm.context_render.compiler_deployment import FrozenRecord
from pm.context_render.turns import Role, Turn
from pm.llm.generation import GenerationSettings
from pm.llm.session import ModelSession
from pm.llm.prompt_compiler import CompilerRuntime
from pm.llm.activation import ModelActivation
from pm.llm.config import load_config, resolve_connection
from pm.llm.stage_model import LazyStageModel
from pm.paths import REPO_ROOT
from pm.runs.review import FindingSeverity

PAIRWISE_SPEC = Path(__file__).with_name("pairwise_review.yaml")
PAIRWISE_TASK = TaskContract(prompt_id="offline_pairwise_review", contract_version="1",
    required_sources=("rubric", "evidence", "left", "right"), optional_sources=(), citation_fields=())


class EvaluationScore(FrozenRecord):
    value: float = Field(ge=0, le=1)
    valid: bool
    discrepancies: tuple[str, ...] = ()


class NumericCriterion(FrozenRecord):
    field: str
    minimum: float
    maximum: float

    @model_validator(mode="after")
    def ordered(self) -> Self:
        if self.minimum > self.maximum:
            raise ValueError(f"{self.field} has inverted bounds.")
        return self


class BlindedChoice(StrEnum):
    Left = "left"
    Right = "right"
    Tie = "tie"


class PairwiseVote(FrozenRecord):
    case_id: str
    evidence_hash: str
    rubric_hash: str
    judge_revision: str
    left_output_hash: str
    right_output_hash: str
    choice: BlindedChoice
    explanation: str = ""
    severity: FindingSeverity | None = None
    build_id: str | None = None
    bundle_id: str | None = None


class BlindedJudgment(FrozenRecord):
    choice: BlindedChoice
    severity: FindingSeverity
    difference: Literal["equivalent", "figurative", "imprecision", "limited_detail", "explicit_requirement",
                        "contradicted_event", "different_outcome", "unusable"]
    location_relation: Literal["same_area", "neighboring", "distant", "unknown", "not_about_location"]
    exact_location_required: bool
    explanation: str = Field(min_length=1)

    def effective_severity(self) -> FindingSeverity:
        if self.location_relation in ("same_area", "neighboring") and not self.exact_location_required:
            return FindingSeverity.Warning if self.severity.material else self.severity
        if self.difference in ("equivalent", "figurative"):
            return FindingSeverity.Info
        if self.difference in ("imprecision", "limited_detail") and self.severity.material:
            return FindingSeverity.Warning
        return self.severity


class PairwiseCase(FrozenRecord):
    case_id: str
    evidence: str = Field(min_length=1)
    rubric: str = Field(min_length=1)
    first: str = Field(min_length=1)
    second: str = Field(min_length=1)


class SwappedJudgment(FrozenRecord):
    first: PairwiseVote
    swapped: PairwiseVote
    score: EvaluationScore


class PairwiseJudge:
    """Run two fresh, blinded evaluations over the same frozen evidence and rubric."""

    def __init__(self, judge: ModelSession, judge_revision: str, recipe: ResolvedSpec | None = None) -> None:
        self.judge = judge
        self.judge_revision = judge_revision
        self.recipe = recipe

    def compare(self, case: PairwiseCase) -> SwappedJudgment:
        first = self.vote(case, case.first, case.second)
        swapped = self.vote(case, case.second, case.first)
        return SwappedJudgment(first=first, swapped=swapped, score=TaskEvaluator.pairwise(first, swapped))

    def vote(self, case: PairwiseCase, left: str, right: str) -> PairwiseVote:
        ordered = PairwiseCase(case_id=case.case_id, evidence=case.evidence, rubric=case.rubric, first=left, second=right)
        rows = (("rubric", case.rubric), ("evidence", case.evidence), ("left", left), ("right", right))
        snapshot = BuildSnapshot(invocation_id=uuid4().hex, phase="comparison", scope=case.case_id, state_revision=0,
            candidates=tuple(Candidate(key=key, source=key, required=True, turn=Turn(Role.User, key + "\n" + text))
                             for key, text in rows))
        database = self.judge.model.owner.database or REPO_ROOT / ".runtime" / "pairwise-review.sqlite"
        runtime = CompilerRuntime(self.judge, database)
        binding = runtime.bind(PAIRWISE_TASK.prompt_id, BlindedJudgment, GenerationSettings(temperature=0))
        if self.recipe is None:
            plan = runtime.pin(PAIRWISE_TASK, ResolvedSpec.load(PAIRWISE_SPEC), binding, self.judge_revision)
        else:
            plan = runtime.candidate_plan(PAIRWISE_TASK, self.recipe, binding)
        built = runtime.build(plan, snapshot)
        runtime.record_input(built, ordered)
        answer = runtime.complete(built, BlindedJudgment, ordered, include_failed_output=True)
        severity = answer.effective_severity()
        choice = answer.choice if severity.material else BlindedChoice.Tie
        return PairwiseVote(case_id=case.case_id, evidence_hash=sha256(case.evidence.encode()).hexdigest(),
            rubric_hash=sha256(case.rubric.encode()).hexdigest(), judge_revision=self.judge_revision,
            left_output_hash=sha256(left.encode()).hexdigest(), right_output_hash=sha256(right.encode()).hexdigest(),
            choice=choice, severity=severity, explanation=answer.explanation, build_id=built.build_id,
            bundle_id=built.binding.bundle_id)


class TaskEvaluator:
    @staticmethod
    def schema(response: str, model: type[BaseModel], context: BaseModel | None = None) -> EvaluationScore:
        try:
            model.model_validate_json(response, context=context)
        except ValidationError as error:
            return EvaluationScore(value=0, valid=False, discrepancies=(format_error(error),))
        return EvaluationScore(value=1, valid=True)

    @staticmethod
    def classification(actual: str, allowed_labels: tuple[str, ...]) -> EvaluationScore:
        if not allowed_labels:
            raise ValueError("A labeled classification requires at least one allowed outcome.")
        if actual in allowed_labels:
            return EvaluationScore(value=1, valid=True)
        return EvaluationScore(value=0, valid=True, discrepancies=(f"{actual} outside {allowed_labels}",))

    @staticmethod
    def citations(shown_ids: tuple[int, ...], cited_ids: tuple[int, ...], required_ids: tuple[int, ...]) -> EvaluationScore:
        unauthorized = set(cited_ids).difference(shown_ids)
        missing = set(required_ids).difference(cited_ids)
        if unauthorized or missing:
            return EvaluationScore(value=0, valid=False, discrepancies=(
                f"Unauthorized citations {sorted(unauthorized)}; missing required citations {sorted(missing)}",))
        return EvaluationScore(value=1, valid=True)

    @staticmethod
    def selection(expected: frozenset[str], selected: frozenset[str]) -> EvaluationScore:
        """Use set F1; selecting nothing is correct when the reference is empty."""
        if not expected and not selected:
            return EvaluationScore(value=1, valid=True)
        matches = len(selected.intersection(expected))
        return EvaluationScore(value=2 * matches / (len(expected) + len(selected)), valid=True)

    @staticmethod
    def numeric(criterion: NumericCriterion, observed: float) -> EvaluationScore:
        if criterion.minimum <= observed <= criterion.maximum:
            return EvaluationScore(value=1, valid=True)
        return EvaluationScore(value=0, valid=False, discrepancies=(
            f"{criterion.field}={observed} outside [{criterion.minimum}, {criterion.maximum}]",))

    @staticmethod
    def action(expected_action: str | None, selected_action: str | None, observed_preconditions: frozenset[str],
               required_preconditions: frozenset[str], observed_effects: frozenset[str],
               required_effects: frozenset[str]) -> EvaluationScore:
        missing = required_preconditions.difference(observed_preconditions)
        absent = required_effects.difference(observed_effects)
        if missing or absent or expected_action != selected_action:
            return EvaluationScore(value=0, valid=False, discrepancies=(
                f"Action {selected_action!r}, expected {expected_action!r}. Missing preconditions {sorted(missing)}, effects {sorted(absent)}.",))
        return EvaluationScore(value=1, valid=True)

    @staticmethod
    def pairwise(first: PairwiseVote, swapped: PairwiseVote) -> EvaluationScore:
        """Score the original left output. A contradictory order-swapped vote is inconclusive."""
        if (first.case_id, first.evidence_hash, first.rubric_hash, first.judge_revision, first.bundle_id,
                first.left_output_hash, first.right_output_hash) != (
                swapped.case_id, swapped.evidence_hash, swapped.rubric_hash, swapped.judge_revision, swapped.bundle_id,
                swapped.right_output_hash, swapped.left_output_hash):
            raise ValueError("The pairwise votes require identical evidence and swapped outputs.")
        if first.choice == swapped.choice == BlindedChoice.Tie:
            return EvaluationScore(value=0.5, valid=True)
        if first.choice == BlindedChoice.Left and swapped.choice == BlindedChoice.Right:
            return EvaluationScore(value=1, valid=True)
        if first.choice == BlindedChoice.Right and swapped.choice == BlindedChoice.Left:
            return EvaluationScore(value=0, valid=True)
        return EvaluationScore(value=0.5, valid=False, discrepancies=("Presentation-order disagreement",))


def main(argv: list[str] | None = None) -> int:
    """Replay a frozen case in both presentation orders and score the predeclared preference."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--case", type=Path, required=True)
    parser.add_argument("--expect", type=BlindedChoice, required=True)
    parser.add_argument("--recipe", type=Path, default=PAIRWISE_SPEC)
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    case = PairwiseCase.model_validate_json(args.case.read_bytes())
    connection = resolve_connection(load_config(args.config))
    args.output.mkdir(parents=True, exist_ok=False)
    session = ModelSession(LazyStageModel(connection, ModelActivation(args.output / "trace.sqlite")))
    judge = PairwiseJudge(session, connection.model, ResolvedSpec.load(args.recipe))
    result = judge.compare(case)
    (args.output / "result.json").write_text(result.model_dump_json(indent=2), encoding="utf-8")
    print(f"{result.first.choice.value}, swapped {result.swapped.choice.value}, consistent {result.score.valid}")
    return 0 if result.score.valid and result.first.choice == args.expect else 1


if __name__ == "__main__":
    raise SystemExit(main())
