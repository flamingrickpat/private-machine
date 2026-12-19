"""Replay a captured section-review-cases/.../case.json against candidate judge recipes.

Use --expected-range LOW HIGH for a rated section or --insufficient for an
unsupported criterion. The model sees only the frozen evidence and criterion.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from pydantic import BaseModel

from pm.context_render.compiler import ResolvedSpec
from pm.host.durable_files import atomic_json
from pm.llm.config import LlmPreset
from simulation.agents import Agents, SimulationAgentSettings
from simulation.analysis import RatingInput, SectionRating, rate_section


class CandidateRating(BaseModel):
    recipe: Path
    result: SectionRating
    matched: bool


class SectionComparison(BaseModel):
    case: Path
    expected_range: tuple[int, int] | None
    candidates: list[CandidateRating]


def compare(case_path: Path, recipes: list[Path], expected_range: tuple[int, int] | None,
            config: Path, output: Path, seed: int) -> SectionComparison:
    case = RatingInput.model_validate_json(case_path.read_bytes())
    if expected_range is not None and not 1 <= expected_range[0] <= expected_range[1] <= 5:
        raise ValueError("Supply an inclusive rating range between 1 and 5.")
    output.mkdir(parents=True, exist_ok=False)
    report = SectionComparison(case=case_path, expected_range=expected_range, candidates=[])
    for index, recipe in enumerate(recipes, 1):
        agents = Agents(str(config), output / f"candidate-{index}",
                        settings=SimulationAgentSettings(preset=LlmPreset.UnitTestEvaluator))
        result = rate_section(agents.session, case, ResolvedSpec.load(recipe), seed=seed, candidate=True)
        if expected_range is None:
            matched = result.status == "insufficient_evidence"
        else:
            matched = result.score is not None and expected_range[0] <= result.score <= expected_range[1]
        report.candidates.append(CandidateRating(recipe=recipe, result=result, matched=matched))
        atomic_json(output / "comparison.json", report.model_dump(mode="json"))  # pm-lint: allow PM007 -- replay file
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, required=True)
    parser.add_argument("--recipes", type=Path, nargs="+", required=True)
    expectation = parser.add_mutually_exclusive_group(required=True)
    expectation.add_argument("--expected-range", type=int, nargs=2)
    expectation.add_argument("--insufficient", action="store_true")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=41)
    args = parser.parse_args()
    expected = None if args.insufficient else (args.expected_range[0], args.expected_range[1])
    report = compare(args.case, args.recipes, expected, args.config, args.output, args.seed)
    print(args.output / "comparison.json")
    return int(any(not row.matched for row in report.candidates))


if __name__ == "__main__":
    raise SystemExit(main())
