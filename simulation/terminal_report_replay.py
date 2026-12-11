"""Compare terminal formatter recipes on one frozen worker return. No tool session is opened."""
from __future__ import annotations

import argparse
from pathlib import Path
from shutil import copyfile
from time import monotonic

from pydantic import BaseModel

from pm.context_render.compiler import ResolvedSpec
from pm.host.durable_files import atomic_json
from pm.llm.activation import ModelActivation
from pm.llm.config import load_config, resolve_connection
from pm.llm.prompt_compiler import CompilerRuntime
from pm.llm.session import ModelSession
from pm.llm.stage_model import LazyStageModel
from workflows.tool_call.schemas import Outcome
from workflows.tool_call.terminal_report import (
    TERMINAL_RECIPE, TerminalReportCase, TerminalReportResult, assess_terminal_report,
)


class TerminalTrial(BaseModel):
    recipe: Path
    expected_outcome: str
    inspected_outcome: Outcome
    correct_disposition: bool
    missing_expected_files: tuple[str, ...]
    missing_expected_text: tuple[str, ...]
    passed: int
    tested: int
    model_samples: int
    seconds: float
    result: TerminalReportResult


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, required=True, help="Kernel's terminal-report-case.json")
    parser.add_argument("--recipe", type=Path, nargs="+", default=[TERMINAL_RECIPE])
    parser.add_argument("--expected-outcome", choices=("succeeded", "uncertain", "failed", "blocked"), required=True)
    parser.add_argument("--verified-file", action="append", default=[], help="Expected inspected outbox path. Repeat per file.")
    parser.add_argument("--required-text", action="append", default=[], help="Expected evidence or caveat in the assessment. Repeat per literal phrase.")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    case = TerminalReportCase.model_validate_json(args.case.read_bytes())
    config = load_config(args.config)
    connection = resolve_connection(config, preset=config.tool_call.model_connection)
    args.output.mkdir(parents=True, exist_ok=False)
    for index, recipe in enumerate(args.recipe, 1):
        trial_dir = args.output / f"candidate-{index}"
        trial_dir.mkdir()
        copyfile(recipe, trial_dir / "recipe.yaml")
        journal = trial_dir / "trace.sqlite"
        session = ModelSession(LazyStageModel(connection, ModelActivation(journal)))
        runtime = CompilerRuntime(session, journal, embedding=config.embedding)
        started = monotonic()
        result = assess_terminal_report(case, runtime, ResolvedSpec.load(recipe))
        inspected = result.inspected_outcome()
        verified = {Path(item.claim.path) for item in result.artifacts if item.file_verified and item.claim.path}
        missing_files = tuple(path for path in args.verified_file if Path(path) not in verified)
        assessment = result.assessment
        account = "\n".join([assessment.summary, *assessment.observations, *assessment.uncertainty]).casefold()
        missing_text = tuple(term for term in args.required_text if term.casefold() not in account)
        tested = 1 + len(args.verified_file) + len(args.required_text)
        passed = tested - int(inspected != args.expected_outcome) - len(missing_files) - len(missing_text)
        trial = TerminalTrial(recipe=recipe, expected_outcome=args.expected_outcome,
                              inspected_outcome=inspected, correct_disposition=inspected == args.expected_outcome,
                              missing_expected_files=missing_files, missing_expected_text=missing_text,
                              passed=passed, tested=tested, model_samples=runtime.last_accepted_samples,
                              seconds=monotonic() - started, result=result)
        atomic_json(trial_dir / "result.json", trial.model_dump(mode="json"))  # pm-lint: allow PM007 -- replay result file
        print(f"{recipe.name}: {inspected}, {passed}/{tested} checks passed, {trial.model_samples} model samples")


if __name__ == "__main__":
    main()
