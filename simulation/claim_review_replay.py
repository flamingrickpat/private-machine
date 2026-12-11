"""Compare claim-review recipes on an isolated copy of a frozen checker input.

Use --request <exported JSON>, or --checkpoint <ghost.db> --build-id <claim_build_id>.
Freeze --verdict and optionally --source and --clause before looking at a generation.
Each candidate stores its exact fitted prompt, answer, validation and provider usage in trace.sqlite.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from shutil import copyfile
from time import monotonic

from pydantic import BaseModel

from pm.context_render.compiler import ResolvedSpec
from pm.context_render.compiler_trace import TraceStore
from pm.llm.activation import ModelActivation
from pm.llm.completion import AnswerAttemptsExhausted
from pm.llm.config import load_config, resolve_connection
from pm.llm.session import ModelSession
from pm.llm.stage_model import LazyStageModel
from workflows.public_speech.claim_review import CLAIM_SPEC, CLAIM_TASK, ClaimRequest, ClaimVerdict, check_public_claims
from workflows.public_speech.speech_review import SpeechReview, publication_review


class ClaimExpectation(BaseModel):
    verdict: ClaimVerdict
    source: int | None = None
    clause: str | None = None

    def failed_gates(self, review: SpeechReview) -> list[str]:
        misses: list[str] = []
        if review.claim_verdict != self.verdict:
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
    review: SpeechReview | None
    missed: tuple[str, ...]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--request", type=Path)
    source.add_argument("--build-id")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--verdict", choices=[item.value for item in ClaimVerdict], required=True)
    parser.add_argument("--source", type=int)
    parser.add_argument("--clause")
    parser.add_argument("--recipe", type=Path, nargs="+", default=[CLAIM_SPEC])
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-attempts", type=int)
    args = parser.parse_args()
    if args.max_attempts is not None and args.max_attempts < 1:
        parser.error("--max-attempts must be at least one.")
    if args.request is not None:
        if args.checkpoint is not None:
            parser.error("--checkpoint goes with --build-id.")
        request = ClaimRequest.model_validate_json(args.request.read_bytes())
    else:
        if args.checkpoint is None:
            parser.error("--build-id needs its --checkpoint.")
        store = TraceStore(args.checkpoint, read_only=True)
        if store.load(args.build_id).plan.contract.prompt_id != CLAIM_TASK.prompt_id:
            parser.error("The selected build belongs to another agent.")
        request = ClaimRequest.model_validate_json(store.read_input(args.build_id))
    expected = ClaimExpectation(verdict=ClaimVerdict(args.verdict), source=args.source, clause=args.clause)
    gate_count = 1 + int(expected.source is not None) + int(expected.clause is not None)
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
        try:
            decision = check_public_claims(model, database, request, ResolvedSpec.load(recipe_file), seed=args.seed,
                                           max_attempts=args.max_attempts)
        except AnswerAttemptsExhausted as error:
            trial = ClaimTrial(model=connection.model, expected=expected, review=None, seconds=monotonic()-started,
                samples=len(error.samples), missed=(str(error),))
            passed = 0
        else:
            review = publication_review(decision)
            misses = expected.failed_gates(review)
            trial = ClaimTrial(model=connection.model, expected=expected, review=review, seconds=monotonic()-started,
                               samples=decision.samples, missed=tuple(misses))
            passed = gate_count - len(misses)
        (folder / "result.json").write_text(trial.model_dump_json(indent=2), encoding="utf-8")  # pm-lint: allow PM007 -- matched outcome and frozen gates
        print(f"{recipe_file.name}: {passed}/{gate_count} gates, {trial.samples} samples")


if __name__ == "__main__":
    main()
