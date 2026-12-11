"""Compare vignette recipes on one frozen request or a debugger build.

Use --checkpoint PATH --build-id ID for a captured tom_vignette call. Supply
--expected with the predeclared disposition and any source IDs the reading must
ground in. Each recipe writes its fitted prompt, attempts and output separately.
Inspect the inferred motive and the proposed move alongside the gates.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from shutil import copyfile
from time import monotonic
from typing import Literal

from pydantic import BaseModel, ConfigDict

from pm.context_render.compiler import ResolvedSpec
from pm.context_render.compiler_trace import TraceStore
from pm.llm.activation import ModelActivation
from pm.llm.completion import AnswerAttemptsExhausted
from pm.llm.config import load_config, resolve_connection
from pm.llm.prompt_compiler import CompilerRuntime
from pm.llm.session import ModelSession
from pm.llm.stage_model import LazyStageModel
from workflows.main_cognition.vignette import VIGNETTE_SPEC, VIGNETTE_TASK, VignetteRequest, consider_partner

Disposition = Literal["unavailable", "quiet", "active", "exhausted"]


class VignetteExpectation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    disposition: Literal["unavailable", "quiet", "active"]
    required_source_ids: tuple[int, ...] = ()
    maximum_samples: int


class VignetteTrial(BaseModel):
    model: str
    seed: int
    status: Disposition
    samples: int
    seconds: float
    recommendation: str = ""
    source_ids: tuple[int, ...] = ()
    build_id: str | None = None
    diagnostic: str = ""

    def score(self, expected: VignetteExpectation) -> VignetteScore:
        return VignetteScore(disposition=self.status == expected.disposition,
            required_sources=set(expected.required_source_ids).issubset(self.source_ids),
            within_cost=self.samples <= expected.maximum_samples)


class VignetteScore(BaseModel):
    disposition: bool
    required_sources: bool
    within_cost: bool


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--request", type=Path)
    source.add_argument("--build-id")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--expected", type=Path, required=True)
    parser.add_argument("--recipe", type=Path, nargs="+", default=[VIGNETTE_SPEC])
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-attempts", type=int)
    args = parser.parse_args()
    if args.max_attempts is not None and args.max_attempts < 1:
        parser.error("--max-attempts must permit at least one generation.")
    if args.build_id is not None:
        if args.checkpoint is None or not args.checkpoint.is_file():
            parser.error("--build-id requires the existing --checkpoint holding the trace.")
        store = TraceStore(args.checkpoint)
        if store.load(args.build_id).plan.contract.prompt_id != VIGNETTE_TASK.prompt_id:
            parser.error("Choose a tom_vignette build.")
        request = VignetteRequest.model_validate_json(store.read_input(args.build_id))
    else:
        if args.checkpoint is not None:
            parser.error("--checkpoint goes with --build-id.")
        request = VignetteRequest.model_validate_json(args.request.read_bytes())
    expected = VignetteExpectation.model_validate_json(args.expected.read_bytes())
    config = load_config(args.config)
    connection = resolve_connection(config)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "input.json").write_text(request.model_dump_json(indent=2), encoding="utf-8")  # pm-lint: allow PM007 -- frozen trial input
    copyfile(args.expected, args.output / "expected.json")
    for index, recipe in enumerate(args.recipe, 1):
        case = args.output / f"candidate-{index}"
        case.mkdir()
        copyfile(recipe, case / "recipe.yaml")
        database = case / "trace.sqlite"
        runtime = CompilerRuntime(ModelSession(LazyStageModel(connection, ModelActivation(database))),
                                  database, embedding=config.embedding)
        started = monotonic()
        try:
            reading = consider_partner(runtime, request, ResolvedSpec.load(recipe), seed=args.seed,
                                       max_attempts=args.max_attempts)
        except AnswerAttemptsExhausted as error:
            trial = VignetteTrial(model=connection.model, seed=args.seed, status="exhausted", samples=len(error.samples),
                                  seconds=monotonic()-started, diagnostic=str(error))
        else:
            if reading is None:
                trial = VignetteTrial(model=connection.model, seed=args.seed, status="unavailable", samples=0,
                                      seconds=monotonic()-started)
            else:
                trial = VignetteTrial(model=connection.model, seed=args.seed, status=reading.answer.decision,
                    samples=reading.samples, seconds=monotonic()-started, recommendation=reading.recommendation,
                    source_ids=reading.evidence_ids, build_id=reading.prompt.build_id)
        score = trial.score(expected)
        (case / "result.json").write_text(trial.model_dump_json(indent=2), encoding="utf-8")  # pm-lint: allow PM007 -- trial receipt
        (case / "score.json").write_text(score.model_dump_json(indent=2), encoding="utf-8")  # pm-lint: allow PM007 -- counted gates
        print(f"{recipe.name}: {trial.status}, {trial.samples} model samples, {score}")


if __name__ == "__main__":
    main()
