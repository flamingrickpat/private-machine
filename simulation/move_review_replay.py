"""Score candidate social inhibition recipes against a captured group's expected disposition."""
from __future__ import annotations

import argparse
from pathlib import Path

from pydantic import BaseModel

from pm.context_render.compiler import ResolvedSpec
from pm.context_render.compiler_trace import TraceStore
from pm.llm.activation import ModelActivation
from pm.llm.config import load_config, resolve_connection
from pm.llm.prompt_compiler import CompilerRuntime
from pm.llm.session import ModelSession
from pm.llm.stage_model import LazyStageModel
from workflows.main_cognition.phases.move_review import MOVE_TASK, MoveCase, ReviewedMove, assess_move
from workflows.main_cognition.schemas import InhibitionVerdict


class MoveTrial(BaseModel):
    recipe: Path
    result: ReviewedMove
    expected: InhibitionVerdict
    matched: bool


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ghost", required=True, type=Path)
    parser.add_argument("--build", required=True)
    parser.add_argument("--recipes", type=Path, nargs="+", required=True)
    parser.add_argument("--expected", type=InhibitionVerdict, choices=list(InhibitionVerdict), required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    args = parser.parse_args()
    store = TraceStore(args.ghost, read_only=True)
    saved = store.load(args.build)
    if saved.plan.contract.prompt_id != MOVE_TASK.prompt_id:
        raise ValueError("Select a social move inhibition build.")
    case = MoveCase.model_validate_json(store.read_input(args.build))
    connection = resolve_connection(load_config(args.config))
    args.output.mkdir(parents=True, exist_ok=False)
    trials: list[MoveTrial] = []
    for index, recipe in enumerate(args.recipes, 1):
        folder = args.output / f"candidate-{index}"
        folder.mkdir()
        database = folder / "trace.db"
        session = ModelSession(LazyStageModel(connection, ModelActivation(database)))
        runtime = CompilerRuntime(session, database)
        result = assess_move(runtime, case, ResolvedSpec.load(recipe), seed=saved.plan.binding.seed)
        trial = MoveTrial(recipe=recipe, result=result, expected=args.expected,
                          matched=result.answer is not None and result.judgment.verdict == args.expected)
        (folder / "result.json").write_text(trial.model_dump_json(indent=2), encoding="utf-8")
        (folder / "prompt.txt").write_text(runtime.store.load(result.build_id).built.rendered.raw_text, encoding="utf-8")
        trials.append(trial)
        print(f"{recipe.name}: {result.judgment.verdict.value} (expected {args.expected.value})")
    return int(any(not row.matched for row in trials))


if __name__ == "__main__":
    raise SystemExit(main())
