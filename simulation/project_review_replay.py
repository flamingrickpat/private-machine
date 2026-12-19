"""Compare Minecraft project review recipes against one frozen request, without dispatching a body."""
from __future__ import annotations

import argparse
from pathlib import Path
from shutil import copyfile
from time import monotonic

from pydantic import BaseModel

from pm.context_render.compiler import ResolvedSpec
from pm.llm.activation import ModelActivation
from pm.llm.config import load_config, resolve_connection
from pm.llm.prompt_compiler import CompilerRuntime
from pm.llm.session import ModelSession
from pm.llm.stage_model import LazyStageModel
from workflows.minecraft_project.planning.graded_review import ProjectReviewer, ProjectReviewRequest


class ProjectTrial(BaseModel):
    build_id: str
    expected: str
    route: str
    downstream_summary: str
    evidence_requested: bool
    samples: int
    seconds: float
    passed: bool


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True, help="A decision's captured request.json")
    parser.add_argument("--expect", required=True, choices=("accepted", "good_enough", "equivalent_or_better",
        "revise", "refine", "replan", "waiting", "blocked", "request_evidence"))
    parser.add_argument("--recipe", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-attempts", type=int, default=1)
    args = parser.parse_args(argv)
    if args.max_attempts < 1:
        parser.error("--max-attempts must be positive.")
    request = ProjectReviewRequest.model_validate_json(args.request.read_bytes())
    connection = resolve_connection(load_config(args.config))
    args.output.mkdir(parents=True, exist_ok=False)
    copyfile(args.request, args.output / "input.json")
    all_passed = True
    for index, recipe in enumerate(args.recipe or [request.role.recipe_file()], 1):
        destination = args.output / f"candidate-{index}"
        destination.mkdir()
        copyfile(recipe, destination / "recipe.yaml")
        trace = destination / "trace.sqlite"
        session = ModelSession(LazyStageModel(connection, ModelActivation(trace)))
        reviewer = ProjectReviewer(CompilerRuntime(session, trace))
        started = monotonic()
        prompt = reviewer.prepare(request, ResolvedSpec.load(recipe), args.seed)
        assessment = reviewer.assess(request, prompt, args.max_attempts)
        route = assessment.route(request)
        disposition = "request_evidence" if route.evidence_requests else route.status
        trial = ProjectTrial(build_id=prompt.build_id, expected=args.expect, route=disposition,
            downstream_summary=route.summary, evidence_requested=bool(route.evidence_requests),
            samples=reviewer.compiler.last_accepted_samples, seconds=monotonic() - started, passed=disposition == args.expect)
        (destination / "result.json").write_text(trial.model_dump_json(indent=2), encoding="utf-8")
        print(f"{recipe.name}: {disposition}, expected {args.expect}, {trial.samples} sample(s)")
        all_passed = all_passed and trial.passed
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
