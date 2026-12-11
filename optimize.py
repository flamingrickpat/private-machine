"""Optimize one working character home per process."""
from __future__ import annotations

import argparse
from pathlib import Path
from time import sleep

from simulation.ghost_optimization import GhostOptimization, OptimizationSettings, OptimizationStatus
from simulation.studies.targets import StudyAgent


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--home", required=True, type=Path, help="Character home containing ghost.db.")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--max-cases", type=int, default=24, help="Most recent eligible captures per study.")
    parser.add_argument("--min-replay-cases-for-optimization", type=int, default=12)
    parser.add_argument("--rounds", type=int, default=1, help="Rounds of context selection and instruction revision.")
    parser.add_argument("--max-minutes", type=float, default=30)
    parser.add_argument("--inventory", action="store_true", help="Count cases after sampling without starting any study.")
    parser.add_argument("--no-gepa", action="store_true", help="Compare authored alternatives only on new study targets.")
    parser.add_argument("--agents", nargs="+", choices=[*StudyAgent, "all"], default=[StudyAgent.Triage])
    parser.add_argument("--max-concurrent-agent-optimizers", type=int, default=8)
    parser.add_argument("--max-concurrent-cases", type=int, default=16)
    parser.add_argument("--adopt", metavar="RUN_ID", help="Use a reviewed study selection on this ghost.")
    args = parser.parse_args()
    if not args.inventory and not args.config.is_file():
        parser.exit(2, "READ ONLY - NO MODEL CONFIGURED\n")
    ghost = GhostOptimization(args.home, args.config)
    if args.adopt:
        result = ghost.adopt(args.adopt)
        print(f"Using {result.candidate_bundle} from {result.run_id} on this ghost.")
        return 0
    settings = OptimizationSettings(max_cases=args.max_cases, max_minutes=args.max_minutes, rounds=args.rounds,
        gepa=not args.no_gepa, min_replay_cases_for_optimization=args.min_replay_cases_for_optimization,
        max_concurrent_agent_optimizers=args.max_concurrent_agent_optimizers,
        max_concurrent_cases=args.max_concurrent_cases)
    if "all" in args.agents and args.agents != ["all"]:
        parser.error("Choose either all or a list of agent names.")
    agents = list(StudyAgent) if args.agents == ["all"] else [StudyAgent(name) for name in args.agents]
    if args.inventory:
        for job in ghost.plan(agents, settings, args.config):
            state = "eligible" if job.count >= settings.min_replay_cases_for_optimization else "insufficient evidence"
            print(f"{job.agent} {job.count} cases, {state}")
        return 0
    previous: dict[str, OptimizationStatus] = {}  # pm-lint: allow PM004 -- last printed status by run ID
    finished = False
    try:
        statuses = ghost.start_many(agents, settings)
        while True:
            for status in statuses:
                if previous.get(status.run_id) != status:
                    print(f"{status.run_id} {status.completed}/{status.total} {status.message}", flush=True)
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
        if status.ranking_path:
            print(status.ranking_path)
        if status.yaml_path:
            print(status.yaml_path)
    if not any(status.state == "completed" for status in statuses):
        return 1
    return 0 if all(status.state in ("completed", "insufficient_evidence") for status in statuses) else 1


if __name__ == "__main__":
    raise SystemExit(main())
