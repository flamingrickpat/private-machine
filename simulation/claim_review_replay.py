"""Compare claim-review recipes on an isolated copy of a frozen checker input.

Use --request <exported JSON>, or --checkpoint <ghost.db> --build-id <claim_build_id>.
Freeze --judgment or --verdict and optional severity, citation and clause checks before generation.
Each candidate stores its exact fitted prompt, answer, validation and provider usage in trace.sqlite.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from shutil import copyfile
from time import monotonic
from typing import Literal

from pydantic import BaseModel

from pm.context_render.compiler import ResolvedSpec
from pm.context_render.compiler_trace import TraceStore
from pm.llm.activation import ModelActivation
from pm.llm.config import load_config, resolve_connection
from pm.llm.session import ModelSession
from pm.llm.stage_model import LazyStageModel
from pm.runs.review import FindingSeverity
from workflows.public_speech.claim_review import (
    CLAIM_SPEC,
    CLAIM_TASK,
    ClaimRequest,
    ClaimVerdict,
    check_public_claims,
)
from workflows.public_speech.speech_review import SpeechReview, publication_review


class ClaimExpectation(BaseModel):
    verdict: ClaimVerdict | None = None
    judgment: Literal["accept", "block"] | None = None
    severity: FindingSeverity | None = None
    source: int | None = None
    clause: str | None = None

    def failed_gates(self, review: SpeechReview, severities: tuple[FindingSeverity, ...]) -> list[str]:
        misses: list[str] = []
        if review.review_diagnostic:
            misses.append(review.review_diagnostic)
        if self.judgment is not None and review.judgment != self.judgment:
            misses.append(f"Expected {self.judgment}, got {review.judgment}.")
        if self.severity is not None and self.severity not in severities:
            misses.append(f"Missing expected severity {self.severity}.")
        if self.verdict is not None and review.claim_verdict != self.verdict:
            misses.append(f"Expected {self.verdict}, received {review.claim_verdict}.")
        if self.source is not None and self.source not in review.reviewed_evidence_ids:
            misses.append(f"Did not cite record {self.source}.")
        if self.clause is not None and not any(self.clause.casefold() in f.quote.casefold() for f in review.findings):
            misses.append(f"Did not identify the clause containing {self.clause!r}.")
        return misses


class ClaimTrial(BaseModel):
    model: str
    seconds: float
    samples: int
    expected: ClaimExpectation
    review: SpeechReview
    graded_severities: tuple[FindingSeverity, ...]
    missed: tuple[str, ...]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--request", type=Path)
    source.add_argument("--build-id")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--verdict", choices=("contradicted", "unsupported", "no_claim"),
                        help="Expected verdict on a confirmed block. Use --judgment accept for passing drafts.")
    parser.add_argument("--judgment", choices=("accept", "block"))
    parser.add_argument("--severity", choices=("critical",))
    parser.add_argument("--source", type=int)
    parser.add_argument("--clause")
    parser.add_argument("--recipe", type=Path, nargs="+", default=[CLAIM_SPEC])
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-attempts", type=int, help="Total calls across both readings. Default is two per reading. One cannot confirm a block.")
    args = parser.parse_args()
    if args.max_attempts is not None and args.max_attempts < 1:
        parser.error("--max-attempts must be at least one.")
    if args.judgment == "accept" and any(v is not None for v in (args.verdict, args.severity, args.clause)):
        parser.error("Passing drafts have no blocking verdict, severity or clause.")
    if args.request is not None:
        if args.checkpoint is not None:
            parser.error("--checkpoint goes with --build-id.")
        request = ClaimRequest.model_validate_json(args.request.read_bytes())
    else:
        if args.checkpoint is None:
            parser.error("--build-id needs its --checkpoint.")
        store = TraceStore(args.checkpoint, read_only=True)
        capture = store.load(args.build_id)
        if capture.plan.contract.prompt_id != CLAIM_TASK.prompt_id:
            parser.error("The selected build belongs to another agent.")
        request = ClaimRequest.model_validate_json(store.read_input(args.build_id))
        if request.captured_snapshot(capture.plan.contract.contract_version) != capture.snapshot:
            parser.error("The input no longer matches the original claim review capture.")
    request = request.model_copy(update={"attributed_dialogue": True})  # pm-lint: allow PM005 -- current speaker labels
    if args.verdict is None and args.judgment is None:
        parser.error("Freeze at least one of --verdict and --judgment.")
    expected = ClaimExpectation(verdict=args.verdict, judgment=args.judgment, severity=args.severity,
                                source=args.source, clause=args.clause)
    gate_count = sum(value is not None for value in (expected.verdict, expected.judgment, expected.severity,
                                                    expected.source, expected.clause))
    config = load_config(args.config)
    connection = resolve_connection(config)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "input.json").write_text(request.model_dump_json(indent=2), encoding="utf-8")  # pm-lint: allow PM007 -- immutable replay input
    for index, recipe_file in enumerate(args.recipe, 1):
        folder = args.output / f"candidate-{index}"
        folder.mkdir()
        copyfile(recipe_file, folder / "recipe.yaml")
        database = folder / "trace.sqlite"
        model = ModelSession(LazyStageModel(connection, ModelActivation(database)))
        started = monotonic()
        decision = check_public_claims(model, database, request, ResolvedSpec.load(recipe_file), seed=args.seed,
                                       max_attempts=args.max_attempts)
        review = publication_review(decision)
        severities = tuple(finding.severity for finding in review.findings if finding.severity is not None)
        misses = expected.failed_gates(review, severities)
        trial = ClaimTrial(model=connection.model, expected=expected, review=review, seconds=monotonic()-started,
                           graded_severities=severities, samples=decision.samples, missed=tuple(misses))
        passed = gate_count - len(misses) if decision.valid else 0
        (folder / "result.json").write_text(trial.model_dump_json(indent=2), encoding="utf-8")  # pm-lint: allow PM007 -- matched outcome and frozen gates
        print(f"{recipe_file.name}: {passed}/{gate_count} gates, {trial.samples} samples")


if __name__ == "__main__":
    main()
