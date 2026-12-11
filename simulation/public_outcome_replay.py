"""Calibrate public-outcome judge recipes on a frozen anonymous case without regenerating dialogue.

--expect accepts a JSON array of {aspect,minimum,maximum} human rating ranges.
The comparison reports each criterion separately alongside the exact judge build.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from threading import Event
from typing import Self

from pydantic import BaseModel, Field, TypeAdapter, model_validator

from pm.context_render.compiler import ResolvedSpec
from pm.host.durable_files import atomic_json
from pm.llm.activation import ModelActivation
from pm.llm.config import load_config, resolve_connection
from pm.llm.session import ModelSession
from pm.llm.stage_model import LazyStageModel
from simulation.experience_scoring import Judgment, OutcomeCase, assess_outcome


class RatingRange(BaseModel):
    aspect: str
    minimum: int = Field(ge=0, le=4)
    maximum: int = Field(ge=0, le=4)

    @model_validator(mode="after")
    def ordered(self) -> Self:
        if self.minimum > self.maximum:
            raise ValueError(f"{self.aspect} needs an ordered rating range.")
        return self


class CalibratedJudge(BaseModel):
    recipe: Path
    judgment: Judgment
    missed_aspects: tuple[str, ...]


class OutcomeComparison(BaseModel):
    case: Path
    reviewer_model: str
    expected: tuple[RatingRange, ...]
    candidates: list[CalibratedJudge]


def compare(case_path: Path, expected: tuple[RatingRange, ...], recipes: list[Path], config: Path,
            reviewer: str, output: Path, seed: int) -> OutcomeComparison:
    case = OutcomeCase.model_validate_json(case_path.read_bytes())
    ranges = {row.aspect: row for row in expected}
    if set(ranges) != {aspect.id for aspect in case.aspects} or len(ranges) != len(expected):
        raise ValueError("Provide one human rating range for every aspect in this case.")
    settings = load_config(config)
    endpoint = settings.compiler_endpoints.get(reviewer)
    connection = endpoint.resolve() if endpoint else resolve_connection(settings, preset=reviewer)
    output.mkdir(parents=True, exist_ok=False)
    report = OutcomeComparison(case=case_path, reviewer_model=connection.model, expected=expected, candidates=[])
    for index, recipe in enumerate(recipes, 1):
        folder = output / f"candidate-{index}"
        folder.mkdir()
        session = ModelSession(LazyStageModel(connection, ModelActivation(folder / "reviewer.db")), Event())
        judgment = assess_outcome(session, case, ResolvedSpec.load(recipe), seed=seed, candidate=True)
        missed = tuple(row.aspect for row in judgment.ratings
                       if not ranges[row.aspect].minimum <= row.rating <= ranges[row.aspect].maximum)
        report.candidates.append(CalibratedJudge(recipe=recipe, judgment=judgment, missed_aspects=missed))
        atomic_json(output / "comparison.json", report.model_dump(mode="json"))  # pm-lint: allow PM007 -- replay file
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, required=True)
    parser.add_argument("--expect", type=Path, required=True)
    parser.add_argument("--recipes", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--reviewer", default="UnitTestEvaluator")
    parser.add_argument("--seed", type=int, default=41)
    args = parser.parse_args()
    expected = TypeAdapter(tuple[RatingRange, ...]).validate_json(args.expect.read_bytes())
    report = compare(args.case, expected, args.recipes, args.config, args.reviewer, args.output, args.seed)
    print(args.output / "comparison.json")
    return int(any(row.missed_aspects for row in report.candidates))


if __name__ == "__main__":
    raise SystemExit(main())
