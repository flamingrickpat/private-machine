"""Run standalone Story dialogue without module threads.

    python -m workflows.dialogue_story.run accept
    python -m workflows.dialogue_story.run trials --trials 10
    python -m workflows.dialogue_story.run show
    python -m workflows.dialogue_story.run grade --story-request REQUEST --report REPORT --output FOLDER

``accept`` runs the fixed situation once, with the one agentic review, and
commits an accepted reply to a MemoryStore checkpoint. ``trials`` runs N independent
generations from the same initial MemoryStore state, then activates the evaluator
over the saved artifacts and reports the quality gate. ``show`` prints the
writer's fitted messages without generating dialogue.
"""
from __future__ import annotations

from pm.app.operator_config import default_config_path
from pm import vclock

import argparse
import asyncio
import time
from pathlib import Path
from threading import Event
from pm.context_render.prompt import RenderSettings
from pydantic import BaseModel
from uuid import uuid4

from pm.memory.embeddings import EmbeddingService
from pm.memory.store import MemoryStore
from pm.llm.activation import ChatClient, ModelActivation
from pm.llm.config import LlmPreset, load_config, resolve_connection
from pm.context_render.compiler import ResolvedSpec
from pm.context_render.compiler_trace import TraceStore
from pm.llm.prompt_compiler import CompilerRuntime
from pm.llm.session import ModelSession
from pm.llm.stage_model import LazyStageModel
from workflows.dialogue_story import standalone as engine
from workflows.dialogue_story.context import plan_story_request
from workflows.dialogue_story.quality import QUALITY_SPEC, QUALITY_TASK, StoryGradeRequest, evaluate_candidate
from workflows.dialogue_story.schemas import StoryQualityScore, StoryReport, StoryRequest, StorySituation
from workflows.dialogue_story.steps import build_story_messages, load_prompts

DEFAULT_SEED = engine.PROJECT_ROOT / "test_data" / "personas" / "spamuel" / "canon.yaml"
DEFAULT_SITUATION = engine.PROJECT_ROOT / "test_data" / "situations" / "story_dialogue" / "situation.yaml"
REQUIRED_GOOD = 7


class TrialEvaluation(BaseModel):
    trial: int
    accepted: bool
    score: StoryQualityScore
    build_id: str | None = None


class TrialSummary(BaseModel):
    trials: int
    good: int
    borderline: int
    poor: int
    required_good: int
    passed: bool
    accepted: int
    evaluator_model: str
    evaluator_shares_backend: bool
    rubric_version: str


def _run_root(runtime_root: Path) -> Path:
    stamp = vclock.now_aware().strftime("%Y%m%dT%H%M%SZ")
    return Path(runtime_root) / "w4" / f"{stamp}-{uuid4().hex[:8]}"


def _plan_request(ghost: MemoryStore, embedding: EmbeddingService,
                  situation: StorySituation, settings: RenderSettings) -> StoryRequest:
    """Plan one Story request synchronously for a command-line run."""
    return asyncio.run(plan_story_request(ghost, embedding, situation, settings=settings))


def command_show(args: argparse.Namespace) -> int:
    """Print the exact Story messages without any model call."""
    ghost = MemoryStore.from_yaml(args.seed)
    config = load_config(default_config_path())
    embedding = EmbeddingService(config.embedding, live_test=True)
    session = engine.build_story_session(ChatClient(resolve_connection(config), ModelActivation(), live_test=True), Event())
    request = _plan_request(ghost, embedding, engine.load_situation(args.situation), session.render_settings())
    prompts = load_prompts()
    for index, message in enumerate(build_story_messages(request, prompts), start=1):
        print(f"===== message {index}: {message.role.value} =====")
        print(message.content.text)
        print()
    return 0


def command_accept(args: argparse.Namespace) -> int:
    """Generate, evaluate, and commit one accepted Story reply."""
    config = load_config(default_config_path())
    run_root = _run_root(args.runtime_root)
    owner = ModelActivation(run_root / "ghost.db")
    default = resolve_connection(config)
    asyncio.run(owner.activate(default, live_test=args.live_test))
    client = ChatClient(default, owner, live_test=args.live_test)
    embedding = EmbeddingService(config.embedding, live_test=args.live_test)

    ghost = MemoryStore.from_yaml(args.seed, checkpoint=run_root / "ghost.db")
    situation = engine.load_situation(args.situation)
    request = _plan_request(ghost, embedding, situation, engine.build_story_session(client, Event()).render_settings())
    run_id = f"w4-accept-{uuid4().hex[:8]}"
    result, report = engine.generate_story(
        ghost, engine.make_environment(ghost), client, request,
        run_root, run_id,
    )
    engine.save_json(run_root / "accept" / "report.json", report.model_dump(mode="json"))
    engine.save_json(run_root / "accept" / "kernel-summary.json", result.kernel_summary)

    commit = None
    if report.accepted:
        commit = engine.commit_accepted_dialogue(
            ghost, report.candidate, request.companion_name, run_id,
        )
        engine.save_json(run_root / "accept" / "ghost-commit.json", commit)

    print(f"run root: {run_root}")
    print(f"accepted: {report.accepted}")
    print(f"candidate: {report.candidate!r}")
    if commit is not None:
        print(f"committed knoxel {commit.knoxel_id} under checkpoint {run_root / 'ghost.db'}")
    if not report.accepted:
        return 2
    return 0


def command_trials(args: argparse.Namespace) -> int:
    """Generate several independent candidates and retain each evaluated report."""
    config = load_config(default_config_path())
    run_root = _run_root(args.runtime_root)
    owner = ModelActivation(run_root / "ghost.db")
    default = resolve_connection(config)
    asyncio.run(owner.activate(default, live_test=args.live_test))
    client = ChatClient(default, owner, live_test=args.live_test)
    embedding = EmbeddingService(config.embedding, live_test=args.live_test)

    ghost = MemoryStore.from_yaml(args.seed)
    situation = engine.load_situation(args.situation)
    request = _plan_request(ghost, embedding, situation, engine.build_story_session(client, Event()).render_settings())
    environment = engine.make_environment(ghost)

    reports: list[StoryReport] = []
    for trial in range(args.trials):
        run_id = f"w4-trial-{trial:02d}-{uuid4().hex[:6]}"
        result, report = engine.generate_story(
            ghost, environment, client, request, run_root, run_id,
        )
        reports.append(report)
        engine.save_json(
            run_root / "trials" / f"trial-{trial:02d}" / "report.json",
            report.model_dump(mode="json"),
        )
        engine.save_json(
            run_root / "trials" / f"trial-{trial:02d}" / "kernel-summary.json",
            result.kernel_summary,
        )
        print(f"trial {trial}: accepted={report.accepted} candidate={report.candidate!r}")

    # Generation is finished for the batch. Only now activate the evaluator.
    evaluator_connection = resolve_connection(config, preset=LlmPreset.UnitTestEvaluator)
    asyncio.run(owner.activate(evaluator_connection, live_test=args.live_test))
    evaluator = ModelSession(LazyStageModel(evaluator_connection, owner, live_test=args.live_test))

    evaluations: list[TrialEvaluation] = []
    for trial, report in enumerate(reports):
        grade_input = StoryGradeRequest.capture(request, report.candidate)
        runtime = CompilerRuntime(evaluator, run_root / "ghost.db", embedding=config.embedding)
        graded = evaluate_candidate(runtime, grade_input)
        entry = TrialEvaluation(trial=trial, accepted=report.accepted, score=graded.score, build_id=graded.build_id)
        evaluations.append(entry)
        engine.save_json(run_root / "trials" / f"trial-{trial:02d}" / "evaluation.json", entry)

    good = sum(1 for entry in evaluations if entry.score.scale == 1)
    summary = TrialSummary(trials=args.trials, good=good,
        borderline=sum(1 for entry in evaluations if entry.score.scale == 0),
        poor=sum(1 for entry in evaluations if entry.score.scale == -1),
        required_good=REQUIRED_GOOD, passed=good >= REQUIRED_GOOD,
        accepted=sum(1 for report in reports if report.accepted), evaluator_model=evaluator_connection.model,
        evaluator_shares_backend=config.evaluator_shares_backend(), rubric_version=QUALITY_TASK.contract_version)
    engine.save_json(run_root / "evaluations.json", tuple(evaluations))
    engine.save_json(run_root / "summary.json", summary)
    print(f"run root: {run_root}")
    print(f"quality gate: {summary.passed} ({good}/{args.trials} good, rubric {summary.rubric_version})")
    return 0 if summary.passed else 3


def command_grade(args: argparse.Namespace) -> int:
    """Replay one captured grade or grade a saved Story pair, without generating a new trial."""
    if args.build_id is not None:
        if args.checkpoint is None or not args.checkpoint.is_file() or args.report is not None:
            raise ValueError("--build-id requires the existing --checkpoint holding the grade.")
        store = TraceStore(args.checkpoint)
        if store.load(args.build_id).plan.contract.prompt_id != QUALITY_TASK.prompt_id:
            raise ValueError("Select a story_trial_quality build.")
        frozen = StoryGradeRequest.model_validate_json(store.read_input(args.build_id))
    else:
        if args.report is None or args.checkpoint is not None:
            raise ValueError("--story-request requires its saved --report.")
        story = StoryRequest.model_validate_json(args.story_request.read_bytes())
        report = StoryReport.model_validate_json(args.report.read_bytes())
        if report.companion_name != story.companion_name:
            raise ValueError("The saved request and report belong to different characters.")
        frozen = StoryGradeRequest.capture(story, report.candidate)
    if args.max_attempts is not None and args.max_attempts < 1:
        raise ValueError("--max-attempts must permit at least one generation.")
    config = load_config(args.config)
    connection = resolve_connection(config, preset=LlmPreset.UnitTestEvaluator)
    args.output.mkdir(parents=True, exist_ok=False)
    database = args.output / "trace.sqlite"
    evaluator = ModelSession(LazyStageModel(connection, ModelActivation(database), live_test=args.live_test))
    runtime = CompilerRuntime(evaluator, database, embedding=config.embedding)
    recipe = ResolvedSpec.load(args.recipe) if args.recipe is not None else None
    grade = evaluate_candidate(runtime, frozen, recipe, seed=args.seed, max_attempts=args.max_attempts)
    engine.save_json(args.output / "evaluation.json", grade)
    print(grade.score.model_dump_json(indent=2))  # pm-lint: allow PM007 -- show the same score saved in the trial
    return 0 if args.expected_scale is None or grade.score.scale == args.expected_scale else 3


def main(argv: list[str] | None = None) -> int:
    """Run one standalone Story subcommand."""
    parser = argparse.ArgumentParser(description="Standalone Story dialogue")
    parser.add_argument("--seed", default=str(DEFAULT_SEED))
    parser.add_argument("--situation", default=str(DEFAULT_SITUATION))
    parser.add_argument("--runtime-root", default=".runtime")
    parser.add_argument("--live-test", action=argparse.BooleanOptionalAction, default=True,
                        help="Fail fast on an unavailable endpoint instead of retrying forever.")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("show", help="print the fitted writer messages")
    sub.add_parser("accept", help="run once and commit an accepted reply")
    trials = sub.add_parser("trials", help="run N independent trials and evaluate them")
    trials.add_argument("--trials", type=int, default=10)
    grade = sub.add_parser("grade", help="grade one saved candidate or replay a debugger build")
    source = grade.add_mutually_exclusive_group(required=True)
    source.add_argument("--story-request", type=Path)
    source.add_argument("--build-id")
    grade.add_argument("--checkpoint", type=Path)
    grade.add_argument("--report", type=Path)
    grade.add_argument("--recipe", type=Path, help=f"Candidate to compare with {QUALITY_SPEC.name}")
    grade.add_argument("--config", type=Path, default=default_config_path())
    grade.add_argument("--output", type=Path, required=True)
    grade.add_argument("--seed", type=int, default=42)
    grade.add_argument("--max-attempts", type=int)
    grade.add_argument("--expected-scale", type=int, choices=(-1, 0, 1))
    args = parser.parse_args(argv)

    started = time.monotonic()
    if args.command == "show":
        code = command_show(args)
    elif args.command == "accept":
        code = command_accept(args)
    elif args.command == "grade":
        code = command_grade(args)
    else:
        code = command_trials(args)
    print(f"elapsed: {time.monotonic() - started:.1f}s")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
