"""Compare observer recipes on the original evidence without starting a participant or repeating its work."""
from __future__ import annotations

import argparse
from pathlib import Path
from shutil import copyfile
from time import monotonic

from pydantic import BaseModel

from pm.context_render.compiler import ResolvedSpec
from pm.context_render.compiler_trace import TraceStore
from simulation.observer import Observation, ObservationFinding, ObservationTrigger, ObserverReceipt, RunFinding, RunObserver


class ObserverReference(BaseModel):
    classification: RunFinding
    required_evidence_ids: frozenset[str]


class ObserverScore(BaseModel):
    classification_match: bool
    cited_required_sources: bool
    samples: int
    tokens: int | None
    seconds: float
    finding: ObservationFinding | None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True, help="Compiler SQLite journal")
    parser.add_argument("--build", required=True)
    parser.add_argument("--recipe", type=Path, nargs="+", required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    args = parser.parse_args()
    store = TraceStore(args.capture, read_only=True)
    original = store.load(args.build)
    case = Observation.model_validate_json(store.read_input(args.build))
    ref = ObserverReference.model_validate_json(args.reference.read_bytes())
    allowed = {row.id for row in case.evidence}
    if case.trigger == ObservationTrigger.GoalEvidence:
        allowed = {case.evidence[-1].id}
    if not ref.required_evidence_ids <= allowed:
        raise ValueError("Reference only the eligible source IDs for this case.")
    args.output.mkdir(parents=True, exist_ok=False)
    copyfile(args.reference, args.output / "reference.json")
    (args.output / "captured-prompt.txt").write_text(original.built.rendered.raw_text, encoding="utf-8")
    binding = original.plan.binding
    for i, recipe in enumerate(args.recipe, 1):
        variant = ResolvedSpec.load(recipe)
        if variant.prompt_id != original.plan.contract.prompt_id:
            raise ValueError(f"{recipe} belongs to {variant.prompt_id}.")
        folder = args.output / f"recipe-{i}"
        observer = RunObserver(args.config, folder)
        connection = observer.agents.model.connection
        if connection.model != binding.model_id or connection.base_url != binding.endpoint_id:
            raise ValueError(f"Replay requires {binding.model_id} at {binding.endpoint_id}.")
        started = monotonic()
        result = observer.observe(case, recipe=variant, seed=binding.seed)
        elapsed = monotonic() - started
        copyfile(recipe, folder / "recipe.yaml")
        receipt_path, = folder.glob("observation-*.json")
        receipt = ObserverReceipt.model_validate_json(receipt_path.read_bytes())
        attempts = ()
        if receipt.build_id is not None:
            replay_store = TraceStore(folder / "simulation.db", read_only=True)
            attempts = replay_store.chain_attempts(receipt.build_id)
        counts = [a.usage.total_tokens for a in attempts if a.usage is not None and a.usage.total_tokens is not None]
        score = ObserverScore(classification_match=result is not None and result.classification == ref.classification,
            cited_required_sources=result is not None and ref.required_evidence_ids <= set(result.evidence_ids),
            samples=len(attempts), tokens=sum(counts) if len(counts) == len(attempts) else None, seconds=elapsed,
            finding=result)
        (folder / "score.json").write_text(score.model_dump_json(indent=2), encoding="utf-8")
        print(f"{recipe.name}: {int(score.classification_match) + int(score.cited_required_sources)}/2 checks, {score.samples} samples")


if __name__ == "__main__":
    main()
