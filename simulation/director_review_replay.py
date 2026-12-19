"""Compare simulation reviewer recipes on a captured review-cases/.../case.json.

Supply the expected rewrite decision, and for a stage the newly evidenced fact
IDs and expected completion. A failed or unreadable judgment cannot score.
Each candidate uses the production renderer, response checks and host policy.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from time import monotonic

from pydantic import BaseModel

from pm.host.durable_files import atomic_json
from simulation.agents import Agents
from simulation.director_review import ReviewCase, ReviewResult, ReviewTask, StageAnswer


class ReviewExpectation(BaseModel):
    actionable: bool
    stage_complete: bool | None = None
    supported_facts: tuple[str, ...] = ()


class CandidateScore(BaseModel):
    recipe: Path
    result: ReviewResult
    matched: bool
    elapsed_seconds: float


class ReviewComparison(BaseModel):
    case: Path
    expected: ReviewExpectation
    candidates: list[CandidateScore]


def compare(case_path: Path, recipes: list[Path], expectation: ReviewExpectation,
            config: Path, output: Path, seed: int) -> ReviewComparison:
    case = ReviewCase.model_validate_json(case_path.read_bytes())
    if (case.task is ReviewTask.Stage) != (expectation.stage_complete is not None):
        raise ValueError("Provide stage completion only for a stage case.")
    output.mkdir(parents=True, exist_ok=False)
    report = ReviewComparison(case=case_path, expected=expectation, candidates=[])
    for index, recipe in enumerate(recipes, 1):
        agents = Agents(str(config), output / f"candidate-{index}")
        started = monotonic()
        result = agents.reviewers.evaluate(case, candidate=recipe, seed=seed)
        answer = result.answer
        matches = answer is not None and bool(result.director_notes) == expectation.actionable
        if isinstance(answer, StageAnswer):
            facts = {row.fact_id for row in answer.supported}
            matches = matches and answer.step_complete == expectation.stage_complete and facts == set(expectation.supported_facts)
        report.candidates.append(CandidateScore(recipe=recipe, result=result, matched=matches,
                                                elapsed_seconds=monotonic() - started))
        atomic_json(output / "comparison.json", report.model_dump(mode="json"))  # pm-lint: allow PM007 -- replay file
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, required=True)
    parser.add_argument("--recipes", type=Path, nargs="+", required=True)
    parser.add_argument("--expected", choices=["allow", "actionable"], required=True)
    parser.add_argument("--stage", choices=["complete", "pending"])
    parser.add_argument("--supported-facts", nargs="*", default=[])
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    stage_complete = None if args.stage is None else args.stage == "complete"
    expectation = ReviewExpectation(actionable=args.expected == "actionable", stage_complete=stage_complete,
                                    supported_facts=tuple(args.supported_facts))
    result = compare(args.case, args.recipes, expectation, args.config, args.output, args.seed)
    print(args.output / "comparison.json")
    return 0 if all(row.matched for row in result.candidates) else 1


if __name__ == "__main__":
    raise SystemExit(main())
