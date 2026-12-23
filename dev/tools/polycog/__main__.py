"""Explore a goal with PolyCog without dispatching actions or modifying a ghost.

Run from the checkout with uv run --locked python -m dev.tools.polycog --demo.
ghost.py projects accepted PM observations into contracts.py.
The planner receives the scenario and matched IDs in the current process.
All action effects and costs belong to the supplied scenario.
"""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from dev.tools.polycog.contracts import Interpretation, Scenario, SearchRequest
from dev.tools.polycog.ghost import match_facts, observations, write_demo
from dev.tools.polycog.search import Problem
from pm.records.base import REAL_REALITY_ID, RecordScope


def main(argv: list[str] | None = None) -> int:
    """Parse an experiment and run PolyCog in this interpreter."""
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo", action="store_true", help="Use a temporary synthetic Spamuel checkpoint")
    source.add_argument("--ghost", type=Path, help="Read a character home or ghost.db")
    parser.add_argument("--scenario", type=Path, default=Path(__file__).with_name("door.json"))
    parser.add_argument("--goal", action="append", help="Require this fact. Repeat for multiple goals")
    parser.add_argument("--assume", action="append", default=[], help="Hypothetically add a fact")
    parser.add_argument("--interpret", action="append", default=[], metavar="FACT=ID",
                        help="Use a memory as evidence for one fact by hand")
    parser.add_argument("--omit", action="append", default=[], help="Ignore a matched fact")
    parser.add_argument("--without", action="append", default=[], help="Disable a named action")
    parser.add_argument("--reality", type=int, default=REAL_REALITY_ID, help="In-world reality ID (default -1)")
    parser.add_argument("--world-time", help="ISO naive UTC for validity checks on current heads")
    parser.add_argument("--list", action="store_true", help="List eligible edges and memory IDs locally and exit")
    parser.add_argument("--trace", action="store_true", help="Print each expanded state and its transitions")
    parser.add_argument("--compare", action="store_true", help="Find a cheapest continuation for each opening move")
    parser.add_argument("--limit", type=int, default=1000, help="PolyCog search step budget")
    args = parser.parse_args(argv)
    scenario = Scenario.model_validate_json(args.scenario.read_bytes())
    if args.goal:
        scenario.goals = frozenset(args.goal)
    assumed: frozenset[str] = frozenset(args.assume)
    omitted: frozenset[str] = frozenset(args.omit)
    disabled: frozenset[str] = frozenset(args.without)
    scenario.check_names(scenario.goals | assumed | omitted)
    unknown_actions = disabled.difference(action.name for action in scenario.actions)
    if unknown_actions:
        parser.error(f"Unknown actions {sorted(unknown_actions)}")
    if assumed & omitted or args.limit < 1:
        parser.error("Use a positive step limit and disjoint assumptions and omissions")
    scope = RecordScope(reality_id=args.reality)
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    world_time = datetime.fromisoformat(args.world_time) if args.world_time else now
    if world_time.tzinfo is not None:
        parser.error("--world-time requires naive UTC")
    include_memories = bool(args.list or args.interpret)
    if args.demo:
        if scope != RecordScope() or not scenario.demo_initial:
            parser.error("--demo uses reality -1 and requires demo_initial in the scenario")
        print("Synthetic Spamuel checkpoint")
        with TemporaryDirectory() as folder:
            database = Path(folder) / "ghost.db"
            write_demo(database, scenario)
            projection = observations(database, scope, world_time, include_memories=include_memories)
    else:
        database = args.ghost / "ghost.db" if args.ghost.is_dir() else args.ghost
        print(f"Read-only {database}")
        projection = observations(database, scope, world_time, include_memories=include_memories)
    claims = projection.claims
    print(f"Reality {scope.reality_id} at {world_time} UTC | {len(claims)} eligible edges")
    if args.list:
        for memory in projection.memories.values():
            print(f"#{memory.reference.record_id} r{memory.reference.revision}  {memory.description}")
        for claim in claims:
            print(f"#{claim.edge.id} r{claim.revision}  #{claim.source.id} {claim.source.name} "
                  f"| {claim.edge.label} | #{claim.target.id} {claim.target.name}")
        return 0
    observed = match_facts(scenario, claims)
    interpreted: dict[str, Interpretation] = {}  # pm-lint: allow PM004 -- hand-selected evidence by fact ID
    for binding in args.interpret:
        fact, separator, identifier = binding.partition("=")
        if not separator or not identifier.isdecimal() or fact not in scenario.facts:
            parser.error(f"Expected a known FACT=ID, received {binding!r}")
        if int(identifier) not in projection.memories:
            parser.error(f"Memory #{identifier} is unavailable in this scope. Check --list.")
        if fact in interpreted or fact in observed:
            parser.error(f"Already grounded {fact}")
        interpreted[fact] = projection.memories[int(identifier)].reference
    if not observed and not interpreted:
        parser.error("No matching evidence. Check --list, --reality, --interpret and --scenario.")
    if assumed.intersection(observed.keys() | interpreted.keys()):
        parser.error("An assumption duplicates a grounded fact")
    for key, reference in interpreted.items():
        print(f"Interpreted {key} <- #{reference.record_id} r{reference.revision}")
    if omitted - observed.keys():
        parser.error(f"Cannot omit unmatched facts {sorted(omitted - observed.keys())}")
    for key, sources in observed.items():
        labels = [f"#{item.edge_id} r{item.revision} (memory #{item.memory_id})" for item in sources]
        print(f"{'Omitted' if key in omitted else 'Observed'} {key} <- {', '.join(labels)}")
    for key in omitted:
        del observed[key]
    print(f"Assumed {sorted(assumed)} | Disabled {sorted(disabled)} | Goals {sorted(scenario.goals)}", flush=True)
    request = SearchRequest(scenario=scenario, observed=observed,
                            interpreted=interpreted,  # pm-lint: allow PM005 -- evidence by fact ID
                            assumed=assumed, disabled=disabled,
                            trace=args.trace, compare=args.compare, limit=args.limit)
    problem = Problem(request)
    return problem.solve()


if __name__ == "__main__":
    sys.exit(main())
