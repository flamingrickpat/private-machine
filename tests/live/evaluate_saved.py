"""Re-run the W7 conversation evaluator over saved transcripts.

    python -m tests.live.evaluate_saved .runtime/w7/conversations/<run>

Use --checkpoint DB --build-id ID --output FOLDER for one frozen case; an
optional --recipe supplies a candidate without editing the saved grades.
Generation is never re-run. The batch command reads the saved exchange artifacts, scores
each trajectory and each reply, and rewrites ``evaluations.json`` and
``summary.json`` in place.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from pm.llm.activation import ModelActivation
from pm.app.operator_config import default_config_path
from pm.context_render.compiler import ResolvedSpec
from pm.context_render.compiler_trace import TraceStore
from pm.llm.config import LlmPreset, load_config, resolve_connection
from pm.llm.prompt_compiler import CompilerRuntime
from pm.llm.session import ModelSession
from pm.llm.stage_model import LazyStageModel
from tests.live import conversation as conv
from tests.live.conversation_review import ConversationGradeRequest, W7_TASK, W7Score, grade_saved


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score a saved W7 conversation run.")
    parser.add_argument("run_root", type=Path, nargs="?")
    parser.add_argument("--scenarios", default="", help="Comma-separated subset.")
    parser.add_argument("--config", default=default_config_path())
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--build-id")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--recipe", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--expected-scale", type=int, choices=(-1, 0, 1))
    parser.add_argument("--max-attempts", type=int)
    parser.add_argument(
        "--trajectory-only", action="store_true",
        help="Re-score only the whole-trajectory judgment; keep saved reply scores.",
    )
    args = parser.parse_args(argv)

    config = load_config(args.config)
    if args.build_id is not None:
        if args.run_root or args.scenarios or args.trajectory_only or args.checkpoint is None or args.output is None:
            parser.error("A single replay requires --checkpoint, --build-id and --output without a batch.")
        if not args.checkpoint.is_file() or (args.max_attempts is not None and args.max_attempts < 1):
            parser.error("Choose an existing checkpoint and a positive sample budget.")
        store = TraceStore(args.checkpoint)
        if store.load(args.build_id).plan.contract.prompt_id != W7_TASK.prompt_id:
            parser.error("Select a w7_conversation_review capture.")
        frozen = ConversationGradeRequest.model_validate_json(store.read_input(args.build_id))
        recipe = ResolvedSpec.load(args.recipe) if args.recipe is not None else None
        args.output.mkdir(parents=True, exist_ok=False)
        database = args.output / "trace.sqlite"
        connection = resolve_connection(config, preset=LlmPreset.UnitTestEvaluator)
        session = ModelSession(LazyStageModel(connection, ModelActivation(database), live_test=True))
        result = grade_saved(CompilerRuntime(session, database, embedding=config.embedding), frozen, recipe,
                             seed=args.seed, max_attempts=args.max_attempts)
        (args.output / "result.json").write_text(result.model_dump_json(indent=2), encoding="utf-8")
        print(result.model_dump_json(indent=2))
        return 0 if isinstance(result, W7Score) and args.expected_scale in (None, result.scale) else 1
    if not args.run_root or args.checkpoint or args.output or args.recipe or args.max_attempts or args.expected_scale is not None:
        parser.error("Supply a saved W7 run for a batch, or --build-id for an isolated replay.")
    selected = [name for name in args.scenarios.split(",") if name] or None
    summary = conv.run_evaluation(
        args.run_root, config=config, owner=ModelActivation(), selected=selected,
        trajectory_only=args.trajectory_only,
    )
    print(summary.model_dump_json(indent=2, exclude_unset=True))
    return 0 if summary.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
