"""Optimize one companion's prompts using its saved decisions and normal serving model."""
from __future__ import annotations

import argparse
from contextlib import closing
from dataclasses import dataclass
from math import ceil, isfinite
from pathlib import Path
import sqlite3
from time import sleep, time

from pm.llm.config import ModelConfig, compiler_route, load_config, resolve_connection
from simulation.ghost_optimization import GhostOptimization, OptimizationStatus, StudyJob
from simulation.studies.deployment import WorkflowRole
from simulation.studies.evaluation.review import resolve_review_route
from simulation.studies.settings import OptimizationSettings
from simulation.studies.targets import StudyAgent


EXAMPLES = """Examples
  python start_optimizer.py --home .runtime/jesse --agents all --dry-run
  python start_optimizer.py --home .runtime/jesse --evaluation fast --max-minutes 15 --no-swarm
  python start_optimizer.py --home .runtime/jesse --agents cycle_memory_selection codelet_percept_conversion
  python start_optimizer.py --home .runtime/jesse --evaluation deep --history-days 7 --max-minutes 240
  python start_optimizer.py --home ARCHIVED_HOME --mode research --agents all --dry-run
  python start_optimizer.py --home .runtime/jesse --status RUN_ID
  python start_optimizer.py --home .runtime/jesse --adopt RUN_ID
  python start_optimizer.py --home .runtime/jesse --rollback RUN_ID

Each role runs its own clock and POST budget. Personal tuning can use many
decision windows from one conversation. Research reserves complete scenes
and exports candidates for source review. It cannot change a companion.
Rankings and recipes live in HOME/optimizations/RUN_ID/. Adoption is manual.
Actor, story, Minecraft history and both simulation reviewers are export-only.
"""


class Help(argparse.ArgumentDefaultsHelpFormatter, argparse.RawDescriptionHelpFormatter):
    """Show each preset's resolved defaults and preserve the example commands."""

    def _get_help_string(self, action: argparse.Action) -> str:
        if action.default is None or action.nargs == 0 and not isinstance(action, argparse.BooleanOptionalAction):
            return action.help or ""
        return super()._get_help_string(action) or ""


def arguments(argv: list[str] | None) -> argparse.ArgumentParser:
    # Parse the preset first so explicit flags win regardless of command-line order.
    selector = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    selector.add_argument("--evaluation", choices=("fast", "balanced", "deep"), default="balanced",
        help="Fast reduces judge work. Balanced adds finalist checks. Deep expands cases, rounds and repeated comparisons.")
    selected, _ = selector.parse_known_args(argv)
    defaults = OptimizationSettings.preset(selected.evaluation)
    parser = argparse.ArgumentParser(description=__doc__, parents=[selector], formatter_class=Help,
                                     epilog=EXAMPLES, allow_abbrev=False)
    parser.add_argument("--home", required=True, type=Path, help="Companion home containing ghost.db.")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"),
                        help="PM model configuration. Serving limits apply to generated candidate outputs.")
    parser.add_argument("--agents", nargs="+", choices=[*StudyAgent, "all"], default=[StudyAgent.Triage.value],
                        metavar="ROLE", help="One or more roles, or all. Choices include " + ", ".join(StudyAgent) + ".")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--inventory", action="store_true", help="Count cases and confirmation groups offline.")
    mode.add_argument("--dry-run", action="store_true", help="Estimate work from local receipts without starting a study.")
    mode.add_argument("--status", metavar="RUN_ID", help="Inspect a run's budget, results and eligibility offline.")
    mode.add_argument("--adopt", metavar="RUN_ID", help="Activate a confirmed recipe on the matching companion and model.")
    mode.add_argument("--rollback", metavar="RUN_ID", help="Restore the exact previous recipe if this adoption is still current.")

    data = parser.add_argument_group("Decision history")
    data.add_argument("--mode", choices=("personal", "research"), default=defaults.mode,
        help="Personal tunes the active recipe on later decisions. Research compares repository defaults on "
             "unseen simulation scenes and exports candidates only. Without verified scenes it can only screen.")
    data.add_argument("--research-variant", type=int, default=None, metavar="N",
        help="Preselect an authored alternative by its --inventory number for a single research role. "
             "Compares only that variant and repository source, skipping proposals. Confirmation runs even "
             "if the variant loses development, so another character can reveal a regression.")
    data.add_argument("--history-days", type=int, default=defaults.history_days,
        help="Look back this many days. Zero includes all available history.")
    data.add_argument("--max-cases", type=int, default=defaults.max_cases,
        help="Total sampled decisions per role, including confirmation. Costs scale roughly with this count.")
    data.add_argument("--min-replay-cases-for-optimization", type=int, default=defaults.min_replay_cases_for_optimization,
        help="Skip a role with fewer eligible decisions after sampling.")
    data.add_argument("--holdout-fraction", type=float, default=defaults.holdout_fraction,
        help="Fraction of recent windows or complete research scenes held for confirmation (0 to 1, exclusive). A larger share leaves less training data.")
    data.add_argument("--minimum-confirmation-groups", type=int, default=defaults.minimum_confirmation_groups,
        help="Minimum fresh windows or research scenes with resolved evidence for selection. Repeats cannot replace groups.")

    search = parser.add_argument_group("Proposals and comparison")
    search.add_argument("--gepa", action=argparse.BooleanOptionalAction, default=defaults.gepa,
        help="Use GEPA reflection on development examples. Adds proposal calls and replay of proposed changes.")
    search.add_argument("--swarm", action=argparse.BooleanOptionalAction, default=defaults.swarm,
        help="Use independent drafts and critique on editable prompts. Budget about four proposal calls per round.")
    search.add_argument("--rounds", type=int, default=defaults.rounds,
        help="Rounds after the authored comparisons (1 to 20). Each round can add a full replay per proposal.")
    search.add_argument("--context-trials", type=int, default=defaults.context_trials,
        help="Up to this many context and retrieval variations per round (0 to 5), within each recipe's declared bounds.")
    search.add_argument("--proposer-model", default=defaults.proposer_model, metavar="MODEL",
        help="Proposal model on the configured endpoint. OpenRouter defaults to Qwen, local runs use the configured model.")
    search.add_argument("--reviewer-model", default=defaults.reviewer_model, metavar="MODEL",
        help="Separate judge model. Same default routing as proposals. Most extra calls are reviews.")
    search.add_argument("--repeats", type=int, default=defaults.repeats,
        help="Paired draws per development decision. Increasing this multiplies generation and judging work.")
    search.add_argument("--finalist-repeats", type=int, default=defaults.finalist_repeats,
        help="Paired draws per fresh decision for the incumbent and development winner only.")

    checks = parser.add_argument_group("Evaluator")
    checks.add_argument("--evidence", choices=("off", "disputed", "all"), default=defaults.evidence,
        help="When to investigate eligible decisions in earlier memory. Tool loops can add many model calls.")
    checks.add_argument("--downstream", choices=("off", "finalists", "all"), default=defaults.downstream,
        help="Check immediate consumer effects. May require extra reviews and embeddings. No full cycle replay.")
    checks.add_argument("--order-check", choices=("off", "finalists", "all"), default=defaults.order_check,
        help="Reverse the presentation order in blind comparisons. Roughly doubles paired judging where enabled.")
    checks.add_argument("--controls-percent", type=int, default=defaults.controls_percent,
        help="Percent of development cases sampled for harmless and harmful edits (0 to 100). With downstream checks, also runs a consumer and calibrates the effect reviewer. Adds generation, verification and review calls.")
    checks.add_argument("--legacy-sample-percent", type=int, default=defaults.legacy_sample_percent,
        help="Percent of outputs also scored by the old judge for comparison only (0 to 100).")
    checks.add_argument("--tie-margin", type=float, default=defaults.tie_margin,
        help="Treat group-averaged vote margins within this distance as equivalent. Ties prefer fewer retries.")
    checks.add_argument("--minimum-coverage", type=float, default=defaults.minimum_coverage,
        help="Minimum fraction of clear judgments needed for selection, greater than 0 and at most 1.")

    budget = parser.add_argument_group("Time, requests and concurrency")
    budget.add_argument("--max-minutes", type=float, default=defaults.max_minutes,
        help="Minutes per role once scheduled. Search reserves the last quarter for confirmation.")
    budget.add_argument("--max-posts", type=int, default=defaults.max_posts, metavar="COUNT",
        help="Optional per-role HTTP POST ceiling, including retries. Omit for no request cap. This does not cap dollars.")
    budget.add_argument("--max-concurrent-agent-optimizers", type=int, default=defaults.max_concurrent_agent_optimizers,
        help="Roles running together. More roles share workers and consume their time budgets simultaneously.")
    budget.add_argument("--max-concurrent-cases", type=int, default=defaults.max_concurrent_cases,
        help="Case workers across all roles. Model and optimizer slot limits can lower actual concurrency.")
    return parser


def settings_from(args: argparse.Namespace) -> OptimizationSettings:
    return OptimizationSettings(mode=args.mode, evaluation=args.evaluation, research_variant=args.research_variant,
        history_days=args.history_days, max_cases=args.max_cases,
        min_replay_cases_for_optimization=args.min_replay_cases_for_optimization,
        holdout_fraction=args.holdout_fraction, minimum_confirmation_groups=args.minimum_confirmation_groups,
        gepa=args.gepa, swarm=args.swarm, rounds=args.rounds, context_trials=args.context_trials,
        reviewer_model=args.reviewer_model, proposer_model=args.proposer_model, repeats=args.repeats,
        finalist_repeats=args.finalist_repeats, evidence=args.evidence, downstream=args.downstream,
        order_check=args.order_check, controls_percent=args.controls_percent,
        legacy_sample_percent=args.legacy_sample_percent, minimum_coverage=args.minimum_coverage,
        tie_margin=args.tie_margin, max_minutes=args.max_minutes, max_posts=args.max_posts,
        max_concurrent_agent_optimizers=args.max_concurrent_agent_optimizers,
        max_concurrent_cases=args.max_concurrent_cases)


@dataclass(frozen=True, slots=True)
class HistoricalRate:
    """Average of recent completed, uncached calls for one exact model ID in this home."""

    seconds: float | None
    usd: float | None
    measured: int
    priced: int

    @classmethod
    def read(cls, database: Path, model: str) -> HistoricalRate:
        with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True, timeout=30)) as db:
            if not db.execute("SELECT 1 FROM sqlite_master WHERE name='model_call_instances'").fetchone():
                return cls(None, None, 0, 0)
            seconds, usd, measured, priced = db.execute("""
                SELECT avg(seconds),avg(cost),count(seconds),count(cost) FROM (
                    SELECT seconds,CASE WHEN json_valid(response) THEN json_extract(response,'$.usage.cost') END cost
                    FROM model_call_instances WHERE model=? AND status='completed'
                    ORDER BY started_at DESC LIMIT 500)""", (model,)).fetchone()
        return cls(seconds, usd, measured, priced)


@dataclass(slots=True)
class ExpectedWork:
    requests: int = 0
    seconds: float = 0
    untimed: int = 0
    usd: float = 0
    unpriced: int = 0

    def add(self, calls: int, rate: HistoricalRate) -> None:
        self.requests += calls
        if rate.seconds is not None:
            self.seconds += rate.seconds * calls
        else:
            self.untimed += calls
        if rate.usd is not None:
            self.usd += rate.usd * calls
        else:
            self.unpriced += calls

    def describe(self, workers: int) -> str:
        elapsed = "time unknown"
        if not self.untimed:
            elapsed = f"~{self.seconds / 60:.1f} min serial"
            if workers > 1:
                elapsed += f" (~{self.seconds / (60 * workers):.1f} min at full utilization)"
        cost = "cost unknown" if self.unpriced else f"~USD {self.usd:.4f}"
        if self.unpriced and self.unpriced < self.requests:
            cost = f"~USD {self.usd:.4f} for models with price history, {self.unpriced} calls unpriced"
        return f"~{self.requests} logical calls, {elapsed}, {cost}"


def generation_model(job: StudyJob, config: ModelConfig) -> str:
    """Use the first configured route for planning. Search discovers and pins the actual endpoint."""
    if job.agent == StudyAgent.Triage:
        role = WorkflowRole.from_case(job.agent, job.inputs.source.database, job.inputs.split.cases[0])
        route = compiler_route(config.compiler_routes, role.contract.prompt_id, role.triage_companion)
        if route is not None:
            return config.compiler_endpoints[route.endpoint_id].model
    return resolve_connection(config).model


def print_budget(settings: OptimizationSettings) -> None:
    cap = f"{settings.max_posts} POSTs" if settings.max_posts is not None else "no POST cap"
    print(f"{settings.evaluation} evaluation | {settings.max_minutes:g} min per role | {cap} per role | "
          f"{settings.max_concurrent_agent_optimizers} concurrent roles and {settings.max_concurrent_cases} case workers requested")


def preview(ghost: GhostOptimization, agents: list[StudyAgent], settings: OptimizationSettings,
            config_path: Path, dry_run: bool) -> None:
    jobs = ghost.plan(agents, settings, config_path)
    config = load_config(config_path) if dry_run and config_path.is_file() else None
    rates: dict[str, HistoricalRate] = {}  # pm-lint: allow PM004 -- receipts by model ID
    reviewer = proposer = "unconfigured"
    workers = settings.max_concurrent_cases
    parallel = settings.max_concurrent_agent_optimizers
    if config is not None:
        reviewer = resolve_connection(resolve_review_route(config, settings.reviewer_model)).model
        proposer = resolve_connection(resolve_review_route(config, settings.proposer_model)).model
        chat = resolve_connection(config)
        if 0 < chat.max_concurrent_requests < 9999:
            workers = min(workers, chat.max_concurrent_requests)
        if config.optimizer and config.optimizer.max_concurrent_requests:
            workers = min(workers, config.optimizer.max_concurrent_requests)
        if chat.disable_threading:
            workers = parallel = 1
        print(f"Reviewer {reviewer} | proposer {proposer} | up to {parallel} concurrent roles and {workers} case workers")
    total = ExpectedWork()
    eligible = 0
    for job in jobs:
        split = job.inputs.split
        groups = split.confirmation_groups
        admitted = job.count >= settings.min_replay_cases_for_optimization
        state = "eligible" if admitted else "insufficient evidence"
        if admitted and groups < settings.minimum_confirmation_groups:
            state = "too few fresh groups to select a new recipe"
        if settings.mode == "research" or job.agent in (StudyAgent.Actor, StudyAgent.Story, StudyAgent.History, StudyAgent.Draft, StudyAgent.Stage):
            state += ", export only"
        unit = "case" if job.count == 1 else "cases"
        print(f"{job.agent} | {job.count} {unit} | {len(split.development)} development, "
              f"{len(split.confirmation)} confirmation in {groups} groups | {state}")
        print(f"  {split.development_windows} development and {split.confirmation_windows} confirmation windows, "
              f"{split.development_scenes} development and {split.confirmation_scenes} confirmation verified scenes")
        if split.warning:
            print(f"  {split.warning}")
        if settings.mode == "research":
            for number, option in enumerate(job.inputs.target.recipes()[1:], start=1):
                if settings.research_variant is None or settings.research_variant == number:
                    print(f"  Variant {number} {option.title} ({option.fingerprint()[:12]})")
        if not dry_run or not admitted:
            continue
        eligible += 1
        estimate = job.estimate
        serving = generation_model(job, config) if config is not None else "unconfigured"
        expected = ExpectedWork()
        for model, count in ((serving, estimate.generations), (reviewer, estimate.reviews), (proposer, estimate.proposals)):
            if not count:
                continue
            if model not in rates:
                rates[model] = HistoricalRate.read(ghost.database, model)
            expected.add(count, rates[model])
            total.add(count, rates[model])
        generation = f"{estimate.generations} generations with {serving}" if estimate.generations else "deterministic generation"
        print(f"  {estimate.candidates} recipes | {generation} | "
              f"{estimate.reviews} reviews | {estimate.proposals} proposals | {estimate.consumers} downstream checks")
        print(f"  {expected.describe(workers)}")
        if settings.max_posts is not None and settings.max_posts < estimate.requests:
            print("  The POST cap may stop this comparison early.")
        if not expected.untimed and expected.seconds > workers * settings.max_minutes * 60:
            print("  Even at full utilization, the estimated work exceeds the time budget.")
    if dry_run:
        if eligible:
            print(f"Across {eligible} eligible roles, {total.describe(workers)}.")
            minutes = ceil(eligible / parallel) * settings.max_minutes
            print(f"Budget for {ceil(eligible / parallel)} scheduled batches is {minutes:g} min plus setup and cleanup.")
            if settings.max_posts is not None:
                print(f"Eligible roles can use up to {eligible * settings.max_posts} POSTs combined.")
            if not total.untimed and total.seconds > minutes * 60 * workers:
                print("The full estimate exceeds the available worker time. Some roles may finish without a result.")
        for model, rate in rates.items():
            print(f"  {model} | {rate.measured} timed, {rate.priced} priced historical calls")
        print("Estimates use up to 500 recent completed calls per model in ghost.db, across tasks. "
              "Calls shown assume the whole plan runs before caps. Actual work varies with deduplication, "
              "early stopping, repairs, tool loops, downstream checks and endpoint fallback.")
        print("Dry run complete. No models contacted or study records written.")


def budget_receipt(ghost: GhostOptimization, status: OptimizationStatus) -> str:
    """Updated physical POST count includes retries even when a provider omits its cost."""
    with closing(sqlite3.connect(ghost.database.as_uri() + "?mode=ro", uri=True, timeout=30)) as db:
        if not db.execute("SELECT 1 FROM sqlite_master WHERE name='compiler_study_budgets'").fetchone():
            return ""
        row = db.execute("SELECT used,max_posts,deadline_utc FROM compiler_study_budgets WHERE run_key=?",
                         (status.run_id,)).fetchone()
        if row is None:
            return ""
        used, limit, deadline = row
        count = str(used) if limit == 2**63 - 1 else f"{used}/{limit}"
        if status.state == "running":
            return f" | {count} POSTs, {max(0, deadline - time()) / 60:.1f} min left"
        if not db.execute("SELECT 1 FROM sqlite_master WHERE name='compiler_study_charges'").fetchone():
            return f" | {count} POSTs"
        priced, amount = db.execute("SELECT count(reported_usd),sum(reported_usd) FROM compiler_study_charges WHERE run_key=?",
                                    (status.run_id,)).fetchone()
        known = f"USD {amount:.5f} reported" if priced else "no reported cost"
        return f" | {count} POSTs, {known}, {used - priced} unpriced"


def show_result(ghost: GhostOptimization, status: OptimizationStatus) -> None:
    print(f"{status.run_id} | {status.state} | {status.completed}/{status.total}{budget_receipt(ghost, status)}")
    print(status.message)
    folder = ghost.home.root / "optimizations" / status.run_id
    for name in ("settings.json", "split.json", "challenger.json", "calibration.json", "independent-review"):
        path = folder / name
        if path.is_file():
            print(path)
    if status.ranking_path and Path(status.ranking_path).is_file():
        print(status.ranking_path)
    if status.yaml_path:
        print(status.yaml_path)
    if status.can_adopt:
        print(f"Eligible for manual adoption with --adopt {status.run_id}")
    if status.can_rollback:
        print(f"Active on this companion. Restore the previous recipe with --rollback {status.run_id}")


def run_studies(ghost: GhostOptimization, agents: list[StudyAgent], settings: OptimizationSettings) -> int:
    previous: dict[str, OptimizationStatus] = {}  # pm-lint: allow PM004 -- last printed status by run ID
    finished = False
    try:
        statuses = ghost.start_many(agents, settings)
        while True:
            for status in statuses:
                if status.state == "running" and previous.get(status.run_id) != status:
                    print(f"{status.run_id} | {status.completed}/{status.total}{budget_receipt(ghost, status)} | "
                          f"{status.message}", flush=True)
                    previous[status.run_id] = status
            if all(status.state != "running" for status in statuses):
                finished = True
                break
            sleep(0.75)
            statuses = [ghost.status(item.run_id) for item in statuses]
    except KeyboardInterrupt:
        return 130
    finally:
        if ghost.batch is not None:
            if not finished:
                ghost.batch.cancel()
                print("Cancellation requested. Waiting for model calls and queued studies to stop.", flush=True)
            ghost.batch.join()
    for status in statuses:
        show_result(ghost, status)
    if not any(status.state == "completed" for status in statuses):
        return 1
    return 0 if all(status.state in ("completed", "insufficient_evidence") for status in statuses) else 1


def main(argv: list[str] | None = None) -> int:
    parser = arguments(argv)
    args = parser.parse_args(argv)
    if any(run_id is not None and not run_id.strip() for run_id in (args.adopt, args.rollback, args.status)):
        parser.error("Provide a nonempty run ID.")
    if not (args.home / "ghost.db").is_file():
        parser.error("--home must contain an existing ghost.db.")
    if not (args.inventory or args.dry_run or args.status) and not args.config.is_file():
        parser.error("Choose an existing model configuration with --config.")
    ghost = GhostOptimization(args.home, args.config)
    try:
        if args.status:
            show_result(ghost, ghost.status(args.status))
            return 0
        if args.adopt:
            status = ghost.adopt(args.adopt)
            print(f"Using {status.candidate_bundle} from {status.run_id} on this companion.")
            return 0
        if args.rollback:
            ghost.rollback(args.rollback)
            print(f"Restored the recipe active before {args.rollback}.")
            return 0
        if "all" in args.agents and args.agents != ["all"]:
            parser.error("Choose either all or a list of agent names.")
        agents = list(StudyAgent) if args.agents == ["all"] else [StudyAgent(name) for name in args.agents]
        if len(agents) != len(set(agents)):
            parser.error("Choose each role once.")
        settings = settings_from(args)
        if not isfinite(settings.max_minutes):
            parser.error("--max-minutes must be finite.")
        if settings.max_posts is not None and settings.max_posts > 2**63 - 1:
            parser.error("--max-posts exceeds SQLite's supported integer range.")
        print(f"Optimization mode {settings.mode}")
        if settings.research_variant is not None:
            print(f"Fixed research variant {settings.research_variant}. Proposal rounds disabled.")
        print_budget(settings)
        if args.inventory or args.dry_run:
            preview(ghost, agents, settings, args.config, args.dry_run)
            return 0
        return run_studies(ghost, agents, settings)
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
