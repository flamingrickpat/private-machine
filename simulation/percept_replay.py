"""Replay a frozen codelet conversion without running a codelet, tools or a cycle.

Supply --checkpoint and --build-id from a causal compiler capture, or --request
with an exported PerceptRequest. --expected names a separately frozen JSON
expectation describing the cue (active/quiet), suitable kinds, target shard
and/or endorsed record IDs. Scores count satisfied specified gates. The actual
private prose and every provider request remain available for character review.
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
from workflows.main_cognition.codelet_percepts import CodeletPerceptType
from workflows.main_cognition.percept_conversion import (
    PERCEPT_SPEC, PERCEPT_TASK, ConvertedPercepts, PerceptRequest, convert_recommendation,
)
from workflows.main_cognition.schemas import CodeletVariant


class PerceptExpectation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    decision: Literal["active", "quiet"]
    suitable_kinds: tuple[CodeletPerceptType, ...] = ()
    target: str | None = None
    required_about_ids: tuple[int, ...] = ()

    def score(self, product: ConvertedPercepts) -> list[PerceptGate]:
        answer = product.answer
        gates = [PerceptGate(name="cue", passed=self.decision == answer.decision)]
        if self.suitable_kinds:
            kinds = {draft.kind for draft in answer.percepts}
            gates.append(PerceptGate(name="suitable kind", passed=bool(kinds.intersection(self.suitable_kinds))))
        if self.target is not None:
            gates.append(PerceptGate(name="target shard", passed=answer.target == self.target))
        if self.required_about_ids:
            about = product.variant.about_ids if product.variant is not None else []
            gates.append(PerceptGate(name="grounding", passed=set(self.required_about_ids).issubset(about)))
        return gates


class PerceptGate(BaseModel):
    name: str
    passed: bool


class PerceptTrial(BaseModel):
    model: str
    seed: int
    status: Literal["active", "quiet", "exhausted"]
    seconds: float
    samples: int
    gates: list[PerceptGate]
    build_id: str | None = None
    diagnostic: str | None = None
    variant: CodeletVariant | None = None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--request", type=Path)
    source.add_argument("--build-id")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--expected", type=Path, required=True)
    parser.add_argument("--recipe", type=Path, nargs="+", default=[PERCEPT_SPEC])
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-attempts", type=int)
    args = parser.parse_args()
    if args.max_attempts is not None and args.max_attempts < 1:
        parser.error("--max-attempts must permit at least one generation.")
    if args.request is not None:
        if args.checkpoint is not None:
            parser.error("--checkpoint goes with --build-id.")
        request = PerceptRequest.model_validate_json(args.request.read_bytes())
    else:
        if args.checkpoint is None or not args.checkpoint.is_file():
            parser.error("--build-id requires the existing --checkpoint holding the trace.")
        store = TraceStore(args.checkpoint)
        build = store.load(args.build_id)
        if build.plan.contract.prompt_id != PERCEPT_TASK.prompt_id:
            parser.error("The selected build belongs to a different workflow.")
        request = PerceptRequest.model_validate_json(store.read_input(args.build_id))
    expected = PerceptExpectation.model_validate_json(args.expected.read_bytes())
    config = load_config(args.config)
    connection = resolve_connection(config)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "input.json").write_text(request.model_dump_json(indent=2), encoding="utf-8")  # pm-lint: allow PM007 -- immutable replay input
    copyfile(args.expected, args.output / "expected.json")
    for number, path in enumerate(args.recipe, 1):
        recipe = ResolvedSpec.load(path)
        case = args.output / f"candidate-{number}"
        case.mkdir()
        copyfile(path, case / "recipe.yaml")
        database = case / "trace.sqlite"
        runtime = CompilerRuntime(ModelSession(LazyStageModel(connection, ModelActivation(database))),
                                  database, embedding=config.embedding)
        started = monotonic()
        try:
            product = convert_recommendation(runtime, request, recipe, seed=args.seed, max_attempts=args.max_attempts)
        except AnswerAttemptsExhausted as error:
            trial = PerceptTrial(model=connection.model, seed=args.seed, status="exhausted",
                seconds=monotonic()-started, samples=len(error.samples), diagnostic=str(error),
                gates=[PerceptGate(name="conversion accepted", passed=False)])
        else:
            trial = PerceptTrial(model=connection.model, seed=args.seed, status=product.answer.decision,
                seconds=monotonic()-started, samples=product.samples, gates=expected.score(product),
                build_id=product.prompt.build_id, variant=product.variant)
        (case / "result.json").write_text(trial.model_dump_json(indent=2), encoding="utf-8")  # pm-lint: allow PM007 -- local comparison receipt
        passed = sum(gate.passed for gate in trial.gates)
        print(f"{path.name}: {trial.status}, {passed}/{len(trial.gates)} gates, {trial.samples} samples")


if __name__ == "__main__":
    main()
