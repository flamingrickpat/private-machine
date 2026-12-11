"""Replay a captured actor-cases/.../case.json with one or more writer recipes."""
from __future__ import annotations

import argparse
from pathlib import Path
from time import monotonic

from pydantic import BaseModel

from pm.host.durable_files import atomic_json
from simulation.actor_writer import ActorWriterRecipe
from simulation.agents import Agents, ActorWritingCase, ActorWritingResult, SimulationAgentSettings


class ActorCandidate(BaseModel):
    recipe: Path
    result: ActorWritingResult
    checks_passed: int | None
    elapsed_seconds_including_review: float


class ActorComparison(BaseModel):
    case: Path
    candidates: list[ActorCandidate]


def compare_actor_recipes(case_path: Path, recipes: list[Path], config: Path, output: Path) -> ActorComparison:
    case = ActorWritingCase.model_validate_json(case_path.read_bytes())
    output.mkdir(parents=True, exist_ok=False)
    comparison = ActorComparison(case=case_path, candidates=[])
    for index, recipe_path in enumerate(recipes, 1):
        recipe = ActorWriterRecipe.load(recipe_path)
        agents = Agents(str(config), output / f"candidate-{index}",
                        settings=SimulationAgentSettings(actor_writer_recipe=recipe))
        started = monotonic()
        result = agents.evaluate_actor_draft(case)
        seconds = monotonic() - started
        review = result.review
        checks = (review.voice_faithful, review.identity_correct, review.natural_dialogue, review.scenario_consistent)
        comparison.candidates.append(ActorCandidate(recipe=recipe_path, result=result, checks_passed=sum(checks) if review.scored else None,
                                                    elapsed_seconds_including_review=seconds))
        atomic_json(output / "comparison.json", comparison.model_dump(mode="json"))  # pm-lint: allow PM007 -- replay comparison file
    return comparison


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, required=True)
    parser.add_argument("--recipes", type=Path, nargs="+", required=True)
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    compare_actor_recipes(args.case, args.recipes, args.config, args.output)
    print(args.output / "comparison.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
