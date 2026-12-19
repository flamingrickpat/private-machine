"""Score candidate editor or grounding recipes on one frozen A18B packet."""
from __future__ import annotations

import argparse
from pathlib import Path
from shutil import copyfile
from time import monotonic
from typing import Literal

from pydantic import BaseModel

from dev.work_items.alpha.a18b.cli import model
from dev.work_items.alpha.a18b.policy import ReviewPacket
from dev.work_items.alpha.a18b.review import evaluate
from pm.context_render.compiler import ResolvedSpec
from pm.context_render.compiler_trace import TraceStore
from pm.llm.completion import ProviderTokenUsage


class BuildReference(BaseModel):
    build_id: str


class ProofreadingCall(BaseModel):
    usage: ProviderTokenUsage


class RubricReference(BaseModel):
    # The independent reference stays outside both reviewers' prompts.
    verdicts: dict[str, Literal["sufficient", "fail", "uncertain"]]


class GraderTrial(BaseModel):
    passed: int
    tested: int
    calls: int
    tokens: int | None
    seconds: float


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", required=True, type=Path, help="Compiler SQLite trace of one panel part")
    parser.add_argument("--build", required=True)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--recipe", required=True, nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    args = parser.parse_args()
    store = TraceStore(args.capture, read_only=True)
    capture = store.load(args.build)
    packet = ReviewPacket.model_validate_json(store.read_input(args.build))
    ref = RubricReference.model_validate_json(args.reference.read_bytes())
    if ref.verdicts.keys() != {item.id for item in packet.criteria}:
        raise ValueError("Reference every criterion from this packet exactly once.")
    evaluator = model(args.config)
    original = capture.plan.binding
    if (evaluator.connection.model, evaluator.connection.base_url) != (original.model_id, original.endpoint_id):
        raise ValueError(f"Replay requires the captured route {original.model_id} at {original.endpoint_id}.")
    args.output.mkdir(parents=True, exist_ok=False)
    copyfile(args.reference, args.output / "reference.json")
    (args.output / "captured-prompt.txt").write_text(capture.built.rendered.raw_text, encoding="utf-8")
    for index, recipe in enumerate(args.recipe, 1):
        variant = ResolvedSpec.load(recipe)
        if variant.prompt_id != capture.plan.contract.prompt_id:
            raise ValueError(f"Recipe {recipe} belongs to {variant.prompt_id}.")
        folder = args.output / f"recipe-{index}"
        started = monotonic()
        result = evaluate(evaluator, packet, folder, recipe=variant, seed=original.seed)
        copyfile(recipe, folder / "recipe.yaml")
        written = TraceStore(folder / "compiler.sqlite", read_only=True)
        new_build = BuildReference.model_validate_json((folder / "request.json").read_bytes()).build_id
        attempts = written.chain_attempts(new_build)
        counts = [a.usage.total_tokens for a in attempts if a.usage is not None and a.usage.total_tokens is not None]
        calls = len(attempts)
        for receipt in folder.glob("citation-repair-*/**/raw.json"):
            calls += 1
            usage = ProofreadingCall.model_validate_json(receipt.read_bytes()).usage
            if usage.total_tokens is not None:
                counts.append(usage.total_tokens)
        matched = 0
        for item in result.judgments:
            expected = ref.verdicts[item.criterion_id]
            actual = "sufficient" if item.verdict in {"pass", "good_enough"} else item.verdict
            matched += expected == actual
        trial = GraderTrial(passed=matched, tested=len(ref.verdicts), calls=calls,
            tokens=sum(counts) if len(counts) == calls else None, seconds=monotonic() - started)
        (folder / "score.json").write_text(trial.model_dump_json(indent=2), encoding="utf-8")
        print(f"{recipe.name}: {matched}/{trial.tested} reference verdicts, {trial.calls} model calls")


if __name__ == "__main__":
    main()
