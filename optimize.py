"""Optimize input triage from a character home's committed conversation captures."""
from __future__ import annotations

import argparse
from pathlib import Path
from time import sleep

from simulation.ghost_optimization import GhostOptimization, OptimizationSettings


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--home", required=True, type=Path, help="Character home containing ghost.db.")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--max-cases", type=int, default=10, help="Most recent committed triage captures to replay.")
    parser.add_argument("--rounds", type=int, default=1, help="Rounds of context selection and instruction revision.")
    parser.add_argument("--max-minutes", type=float, default=30)
    parser.add_argument("--adopt", metavar="RUN_ID", help="Use a reviewed study selection on this ghost.")
    args = parser.parse_args()
    if not args.config.is_file():
        parser.exit(2, "READ ONLY - NO MODEL CONFIGURED\n")
    ghost = GhostOptimization(args.home, args.config)
    if args.adopt:
        result = ghost.adopt(args.adopt)
        print(f"Using {result.candidate_bundle} from {result.run_id} on this ghost.")
        return 0
    settings = OptimizationSettings(max_cases=args.max_cases, max_minutes=args.max_minutes, rounds=args.rounds)
    status = ghost.start(settings)
    print(f"{status.run_id} · {status.sampled_captures} of {status.captures} committed captures", flush=True)
    try:
        while status.state == "running":
            print(f"{status.completed}/{status.total}  {status.message}", flush=True)
            previous = status
            while status == previous:
                sleep(0.75)
                status = ghost.status(previous.run_id)
    except KeyboardInterrupt:
        status = ghost.cancel(status.run_id)
        while status.state == "running":
            sleep(0.5)
            status = ghost.status(status.run_id)
    print(status.message)
    if status.yaml_path:
        print(status.yaml_path)
    return 0 if status.state == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
