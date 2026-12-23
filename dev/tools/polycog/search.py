"""In-process PolyCog search for the CLI and the plan explorer.

SearchPlanner requires two callbacks. Keep them on the problem so a breakpoint
in successors exposes the grounded relations, applicable actions and next states.
Use WorldSnapshot directly because WorldGraph keys parallel edges by relationship
class, which would collapse distinct PM predicates on the same pair of nodes.
"""
from collections.abc import Iterator

from cognition.knowledge.organization import WorldSnapshot
from cognition.knowledge.representation import BinaryRelation, Entity
from cognition.reasoning.planning import SearchPlanner
from pydantic import ConfigDict

from dev.tools.polycog.contracts import Action, Report, Route, SearchRequest, Transition


class Node(Entity):
    """Stable PM node ID when bound, otherwise a scenario-local name."""

    model_config = ConfigDict(frozen=True)


class Claim(BinaryRelation):
    """One Boolean relation used in both observed and simulated states."""

    model_config = ConfigDict(frozen=True)
    predicate: str


def names(items: frozenset[str] | set[str]) -> str:
    """Keep trace differences stable across hash seeds."""
    return ", ".join(sorted(items)) or "-"


class Problem:
    """One isolated planning request with no access to the ghost database."""

    def __init__(self, request: SearchRequest) -> None:
        self.request = request
        self.facts: dict[str, Claim] = {}  # pm-lint: allow PM004 -- PolyCog relation by scenario fact ID
        bindings: dict[str, int] = {}  # pm-lint: allow PM004 -- scenario entity name to ghost node ID
        for key, sources in request.observed.items():
            triple = request.scenario.facts[key]
            for evidence in sources:
                for name, identifier in ((triple.source, evidence.source_id), (triple.target, evidence.target_id)):
                    if bindings.setdefault(name, identifier) != identifier:
                        raise ValueError(f"Ambiguous entity {name}. Use #record IDs in the scenario.")
        for key, triple in request.scenario.facts.items():
            source = f"#{bindings[triple.source]}" if triple.source in bindings else triple.source
            target = f"#{bindings[triple.target]}" if triple.target in bindings else triple.target
            self.facts[key] = Claim(entity1=Node(name=source), entity2=Node(name=target), predicate=triple.relation)
        if len(set(self.facts.values())) != len(self.facts):
            raise ValueError("Two facts resolve to the same relation. Use one name per fact.")
        initial = request.assumed.union(request.observed, request.interpreted)
        request.scenario.check_state(initial)
        self.initial = WorldSnapshot.click().copy(add=[self.facts[key] for key in initial])
        self.actions = [action for action in request.scenario.actions if action.name not in request.disabled]
        self.encountered: set[str] = set()
        self.tracing = request.trace
        self.recording = False
        self.transitions: list[Transition] = []

    def holds_goal(self, state: WorldSnapshot) -> bool:
        """All requested relations must hold in the same snapshot."""
        return all(self.facts[key] in state for key in self.request.scenario.goals)

    def apply(self, state: WorldSnapshot, action: Action) -> WorldSnapshot:
        """Apply the declared effects without mutating the parent snapshot."""
        return state.copy(add=[self.facts[key] for key in action.add],
                          remove=[self.facts[key] for key in action.remove])

    def successors(self, state: WorldSnapshot) -> Iterator[tuple[WorldSnapshot, Action, int]]:
        """PolyCog expansion boundary. Keep alternate paths and skip unchanged states."""
        active = {key for key, claim in self.facts.items() if claim in state}
        self.encountered.update(active)
        if self.tracing:
            print(f"Explore [{names(active)}]")
        for action in self.actions:
            if not action.requires.issubset(active) or action.unless & active:
                continue
            self.request.scenario.check_state((active - action.remove) | action.add)
            after = self.apply(state, action)
            if after == state:
                continue
            if self.tracing:
                print(f"  {action.name} ({action.cost})  +[{names(action.add - active)}]  -[{names(action.remove & active)}]")
            if self.recording:
                self.transitions.append(Transition(
                    before=sorted(active), action=action.name,
                    after=sorted(key for key, claim in self.facts.items() if claim in after),
                ))
            yield after, action, action.cost

    def search_from(self, state: WorldSnapshot) -> SearchPlanner[WorldSnapshot, Action]:
        """Start a fresh bounded uniform-cost search at a specified snapshot."""
        planner: SearchPlanner[WorldSnapshot, Action] = SearchPlanner(
            state,
            self.holds_goal,  # pm-lint: allow PM003 -- PolyCog requires a goal predicate
            self.successors,  # pm-lint: allow PM003 -- PolyCog requires its successor iterator
        )
        planner.run(max_steps=self.request.limit)
        return planner

    def route(self, planner: SearchPlanner[WorldSnapshot, Action], first: Action | None = None) -> Route:
        """Include the forced first move in the route and in its total effort."""
        steps = [first.name] if first else []
        if not planner.plan_found:
            return Route(steps=steps, cost=None, undecided=planner.still_searching)
        steps.extend(step.name for step in planner.plan)
        cost = planner.plan_cost + (first.cost if first else 0)
        return Route(steps=steps, cost=int(cost), undecided=False)

    def report(self) -> Report:
        """Capture successors only during the primary search."""
        self.recording = True
        planner = self.search_from(self.initial)
        self.recording = False
        openings: list[Route] = []
        if not self.holds_goal(self.initial):
            for state, first, _cost in self.successors(self.initial):
                openings.append(self.route(self.search_from(state), first))
        return Report(best=self.route(planner), openings=openings,
                      transitions=self.transitions, explored=planner.states_explored)

    def compare_openings(self) -> None:
        """Force each first step in turn and let PolyCog choose the remaining path."""
        self.tracing = False
        print("Opening moves with their cheapest continuations")
        for state, first, cost in self.successors(self.initial):
            continuation = self.search_from(state)
            if continuation.still_searching:
                print(f"  Undecided | {first.name}")
            elif not continuation.plan_found:
                print(f"  No route | {first.name}")
            else:
                path = [first.name] + [step.name for step in continuation.plan]
                print(f"  Cost {cost + continuation.plan_cost} | {' -> '.join(path)}")
            if first.intent:
                print(f"    {first.intent}")
        self.tracing = self.request.trace
        self.encountered.clear()

    def solve(self) -> int:
        """Report uniform-cost search, separating an exhausted budget from an impossible goal."""
        if self.request.compare and not self.holds_goal(self.initial):
            self.compare_openings()
        planner = self.search_from(self.initial)
        print(f"Expanded {planner.states_explored} distinct states")
        if planner.still_searching:
            print(f"Undecided after {self.request.limit} planner steps. Raise --limit.")
            return 3
        if not planner.plan_found:
            print("No route in this action space.")
            for goal in sorted(self.request.scenario.goals - self.encountered):
                print(f"  Never reached {goal}")
                for action in self.actions:
                    if goal in action.add:
                        print(f"  {action.name} needs [{names(action.requires)}] together, absent [{names(action.unless)}]")
            for action in self.actions:
                missing = action.requires - self.encountered
                if missing:
                    print(f"  {action.name} needs unreachable facts [{names(missing)}]")
            return 2
        count = len(planner.plan)
        unit = "action" if count == 1 else "actions"
        print(f"Plan cost {planner.plan_cost} ({count} {unit})")
        state = self.initial
        for index, action in enumerate(planner.plan, 1):
            active = {key for key, claim in self.facts.items() if claim in state}
            if not action.requires.issubset(active) or action.unless & active:
                raise RuntimeError(f"Plan cannot replay step {index}: {action.name}")
            state = self.apply(state, action)
            active = {key for key, claim in self.facts.items() if claim in state}
            print(f"  {index}. {action.name} (+{action.cost}) -> [{names(active)}]")
            if action.intent:
                print(f"     {action.intent}")
        if not self.holds_goal(state):
            raise RuntimeError("Replayed PolyCog route missed its goal")
        return 0
