"""Replay a captured structure binder decision against a predeclared grouping reference.

The source ghost is read-only. Each recipe produces a private phase result and
compiler journal in the new output directory. With --preview the captured
binding and authorized evidence render each recipe without an endpoint call.

Reference JSON contains disposition (bound, no_group or insufficient_members)
and groups (arrays of the record IDs that belong together). Membership F1
measures annotated pairs. The words of the reason, links, and downstream
attention still require review against the printed prompt and phase result.
"""
from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path
from shutil import copyfile
from time import monotonic
from typing import Self

from pydantic import BaseModel, ConfigDict, model_validator

from pm.app.operator_config import default_config_path
from pm.context_render.compiler import ResolvedSpec
from pm.context_render.compiler_trace import ReplayService, TraceStore
from pm.llm.activation import ModelActivation
from pm.llm.config import load_config, resolve_connection
from pm.llm.prompt_compiler import CompilerRuntime
from pm.llm.session import ModelSession
from pm.llm.stage_model import LazyStageModel
from workflows.main_cognition.phases.structure_binder import BINDER, BinderInput, BindingResult, StructureBinder
from workflows.main_cognition.schemas import BinderDisposition


class GroupReference(BaseModel):
    model_config = ConfigDict(extra="forbid")
    disposition: BinderDisposition
    groups: tuple[tuple[int, ...], ...]

    @model_validator(mode="after")
    def check_groups(self) -> Self:
        if self.disposition == BinderDisposition.Exhausted or bool(self.groups) != (self.disposition == BinderDisposition.Bound):
            raise ValueError("Reference a supported group, deliberate no-group, or infeasible input.")
        for group in self.groups:
            if len(group) < 2 or len(set(group)) != len(group):
                raise ValueError("A reference group needs at least two distinct members.")
        return self


def member_pairs(groups: tuple[tuple[int, ...], ...]) -> set[tuple[int, int]]:
    pairs: set[tuple[int, int]] = set()
    for group in groups:
        pairs.update(combinations(sorted(group), 2))
    return pairs


class GroupScore(BaseModel):
    matching_pairs: int
    proposed_pairs: int
    expected_pairs: int
    membership_f1: float
    expected_disposition: BinderDisposition
    matched_disposition: bool

    @classmethod
    def measure(cls, reference: GroupReference, result: BindingResult) -> Self:
        expected = member_pairs(reference.groups)
        proposed = member_pairs(tuple(tuple(draft.record_ids) for draft in result.structures))
        matched = len(expected.intersection(proposed))
        right_disposition = reference.disposition == result.receipt.disposition
        total = len(expected) + len(proposed)
        score = 2 * matched / total if total else float(right_disposition)
        return cls(matching_pairs=matched, proposed_pairs=len(proposed), expected_pairs=len(expected),
            membership_f1=score, expected_disposition=reference.disposition, matched_disposition=right_disposition)


class ReplayOutcome(BaseModel):
    model: str
    seconds: float
    attempts: int
    total_tokens: int | None
    outcome: BindingResult
    score: GroupScore | None


def replay(ghost: Path, build_id: str, recipes: list[Path], reference_path: Path | None,
           config_path: Path, output: Path, *, preview: bool) -> None:
    store = TraceStore(ghost, read_only=True)
    capture = store.load(build_id)
    if capture.plan.contract.prompt_id != BINDER:
        raise ValueError(f"{build_id} belongs to {capture.plan.contract.prompt_id}.")
    request = BinderInput.model_validate_json(store.read_input(build_id))
    reference = GroupReference.model_validate_json(reference_path.read_bytes()) if reference_path else None
    if reference is not None:
        offered = {member.record_id for member in request.members}
        for group in reference.groups:
            if not set(group) <= offered:
                raise ValueError(f"Reference group {group} includes a record outside this capture.")

    output.mkdir(parents=True, exist_ok=False)
    (output / "captured-prompt.txt").write_text(capture.built.rendered.raw_text, encoding="utf-8")
    (output / "input.json").write_text(request.model_dump_json(indent=2), encoding="utf-8")  # pm-lint: allow PM007 -- frozen input file
    if reference_path is not None:
        copyfile(reference_path, output / "reference.json")

    for index, recipe in enumerate(recipes, 1):
        folder = output / f"recipe-{index}"
        folder.mkdir()
        copyfile(recipe, folder / "recipe.yaml")
        candidate = ResolvedSpec.load(folder / "recipe.yaml")
        if preview:
            built = ReplayService(store).reselect(build_id, candidate)
            (folder / "prompt.txt").write_text(built.rendered.raw_text, encoding="utf-8")
            continue

        config = load_config(config_path)
        database = folder / "replay.db"
        connection = resolve_connection(config)
        original = capture.plan.binding
        if connection.base_url != original.endpoint_id or connection.model != original.model_id:
            raise ValueError(f"The captured model route was {original.model_id} at {original.endpoint_id}.")
        stage = LazyStageModel(connection, ModelActivation(database))
        runtime = CompilerRuntime(ModelSession(stage), database, embedding=config.embedding)
        started = monotonic()
        result = StructureBinder(runtime).bind(request, candidate=candidate, seed=original.seed)
        elapsed = monotonic() - started
        rebuilt_id = result.receipt.build_id
        if rebuilt_id is None:
            raise RuntimeError("The original fitted capture no longer reaches prompt compilation.")
        rebuilt = runtime.store.load(rebuilt_id)
        (folder / "prompt.txt").write_text(rebuilt.built.rendered.raw_text, encoding="utf-8")
        attempts = runtime.store.chain_attempts(rebuilt_id)
        counts = [a.usage.total_tokens for a in attempts if a.usage is not None and a.usage.total_tokens is not None]
        outcome = ReplayOutcome(model=connection.model, seconds=elapsed, attempts=len(attempts),
            total_tokens=sum(counts) if len(counts) == len(attempts) else None, outcome=result,
            score=GroupScore.measure(reference, result) if reference else None)
        (folder / "result.json").write_text(outcome.model_dump_json(indent=2), encoding="utf-8")  # pm-lint: allow PM007 -- replay outcome file


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ghost", required=True, type=Path)
    parser.add_argument("--build", required=True)
    parser.add_argument("--recipe", required=True, type=Path, nargs="+")
    parser.add_argument("--reference", type=Path, help="Predeclared expected disposition and member groups in JSON")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--config", type=Path, default=default_config_path())
    parser.add_argument("--preview", action="store_true")
    options = parser.parse_args()
    replay(options.ghost, options.build, options.recipe, options.reference, options.config,
           options.output, preview=options.preview)


if __name__ == "__main__":
    main()
