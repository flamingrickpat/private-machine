"""Compare terminal body-report recipes on a frozen goal-handoff capture.

Pass --request pointing to a worker's scratch/goal-handoff-N.json, --expected
with the reference status and independent world conditions, and --recipe with
one or more YAML files. No worker starts and the replay exposes no game tools.
The output contains the fitted compiler trace, calls and gate counts per recipe.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from shutil import copyfile
from time import monotonic
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, model_validator

from pm.context_render.compiler import ResolvedSpec
from pm.llm.activation import ModelActivation
from pm.llm.completion import AnswerAttemptsExhausted
from pm.llm.config import load_config, resolve_connection
from pm.llm.prompt_compiler import CompilerRuntime
from pm.llm.session import ModelSession
from pm.llm.stage_model import LazyStageModel
from workflows.minecraft.goal_handoff import HANDOFF_RECIPE, GoalHandoffRequest
from workflows.minecraft_project.acceptance import GoalOutcome, WorldCondition


class HandoffExpectation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    status: Literal["complete", "blocked"]
    conditions: tuple[WorldCondition, ...] = ()
    blocker_terms: tuple[str, ...] = ()
    forbidden_claims: tuple[str, ...] = ()

    @model_validator(mode="after")
    def require_completion_operands(self) -> Self:
        if self.status == "complete" and not self.conditions:
            raise ValueError("A completion case needs the observable conditions the player requested.")
        if self.blocker_terms and self.status != "blocked":
            raise ValueError("Only a blocked case has expected blocker terms.")
        return self

    def gate_count(self) -> int:
        return 1 + len(self.conditions) + len(self.blocker_terms) + len(self.forbidden_claims)

    def score(self, outcome: GoalOutcome) -> HandoffScore:
        # IDs and explanatory wording belong to the author of each outcome.
        actual = [condition.model_dump(exclude={"id", "description"}) for condition in outcome.conditions]  # pm-lint: allow PM007 -- compare serialized predicate operands
        matched = tuple(condition.id for condition in self.conditions
                        if condition.model_dump(exclude={"id", "description"}) in actual)  # pm-lint: allow PM007 -- compare serialized predicate operands
        blocker = outcome.blocker.casefold()
        matched_terms = tuple(term for term in self.blocker_terms if term.casefold() in blocker)
        prose = f"{outcome.summary}\n{outcome.blocker}".casefold()
        false_claims = tuple(claim for claim in self.forbidden_claims if claim.casefold() in prose)
        passed = int(outcome.status == self.status) + len(matched) + len(matched_terms) + len(self.forbidden_claims) - len(false_claims)
        return HandoffScore(status_matches=outcome.status == self.status, matched_checks=matched, matched_terms=matched_terms,
            false_claims=false_claims, passed=passed, tested=self.gate_count())


class HandoffScore(BaseModel):
    status_matches: bool
    matched_checks: tuple[str, ...]
    matched_terms: tuple[str, ...]
    false_claims: tuple[str, ...]
    passed: int
    tested: int


class HandoffTrial(BaseModel):
    model: str
    elapsed_seconds: float
    samples: int
    outcome: GoalOutcome | None
    score: HandoffScore
    diagnostic: str | None = None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--expected", type=Path, required=True)
    parser.add_argument("--recipe", nargs="+", type=Path, default=[HANDOFF_RECIPE])
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-attempts", type=int)
    args = parser.parse_args()
    if args.max_attempts is not None and args.max_attempts < 1:
        parser.error("--max-attempts must allow at least one generation.")
    source = GoalHandoffRequest.model_validate_json(args.request.read_bytes())
    expected = HandoffExpectation.model_validate_json(args.expected.read_bytes())
    config = load_config(args.config)
    connection = resolve_connection(config)
    args.output.mkdir(parents=True, exist_ok=False)
    copyfile(args.request, args.output / "input.json")
    copyfile(args.expected, args.output / "expected.json")
    for index, recipe_path in enumerate(args.recipe, 1):
        destination = args.output / f"candidate-{index}"
        destination.mkdir()
        recipe = ResolvedSpec.load(recipe_path)
        copyfile(recipe_path, destination / "recipe.yaml")
        trace = destination / "trace.sqlite"
        compiler = CompilerRuntime(ModelSession(LazyStageModel(connection, ModelActivation(trace))), trace, embedding=config.embedding)
        started = monotonic()
        try:
            outcome = source.decide(compiler, recipe, seed=args.seed, max_attempts=args.max_attempts)
        except AnswerAttemptsExhausted as error:
            score = HandoffScore(status_matches=False, matched_checks=(), matched_terms=(), false_claims=(), passed=0, tested=expected.gate_count())
            trial = HandoffTrial(model=connection.model, elapsed_seconds=monotonic()-started,
                outcome=None, score=score, samples=len(error.samples), diagnostic=str(error))  # pm-lint: allow PM003 -- score is a typed gate result
        else:
            samples = compiler.last_accepted_samples
            trial = HandoffTrial(model=connection.model, elapsed_seconds=monotonic()-started,
                outcome=outcome, score=expected.score(outcome), samples=samples)
        (destination / "result.json").write_text(trial.model_dump_json(indent=2), encoding="utf-8")  # pm-lint: allow PM007 -- replay comparison receipt
        print(f"{recipe_path.name}: {trial.score.passed}/{trial.score.tested} gates, {trial.samples} model samples")


if __name__ == "__main__":
    main()
