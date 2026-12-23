"""Shared scenario and planning contracts for the standalone experiment in __main__.

Facts are stable names for ground triples. Only the fact catalogue and applicable
evidence reach the planner. Scenarios cannot contain executable rules.
"""
from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, Field, PositiveInt, StringConstraints, model_validator

Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class Triple(BaseModel, frozen=True, extra="forbid"):
    """Match literal node names or #record IDs and an exact edge label."""

    source: Name
    relation: Name
    target: Name


class Action(BaseModel, extra="forbid"):
    """One deterministic hypothetical transition with positive effort cost."""

    name: Name
    cost: PositiveInt
    intent: Name | None = None
    requires: frozenset[Name]
    unless: frozenset[Name] = frozenset()
    add: frozenset[Name] = Field(min_length=1)
    remove: frozenset[Name] = frozenset()


class Scenario(BaseModel, extra="forbid"):
    """An editable, finite action space with a default conjunction of goals."""

    facts: dict[Name, Triple] = Field(min_length=1)  # pm-lint: allow PM004 -- fact ID to grounded relation
    actions: list[Action]
    goals: frozenset[Name] = Field(min_length=1)
    demo_initial: tuple[Name, ...] = ()
    exclusive: tuple[frozenset[Name], ...] = ()

    def check_state(self, active: set[str] | frozenset[str]) -> None:
        """An actor cannot be in two places when the scenario declares them exclusive."""
        for group in self.exclusive:
            if len(group & active) > 1:
                raise ValueError(f"Conflicting facts {sorted(group & active)}")

    def check_names(self, names: set[str] | frozenset[str]) -> None:
        """Reject misspelled facts before treating anything as unavailable."""
        unknown = names.difference(self.facts)
        if unknown:
            raise ValueError(f"Unknown facts {sorted(unknown)}. Choose from {sorted(self.facts)}")

    @model_validator(mode="after")
    def check_domain(self) -> Self:
        """Each effect has one meaning and each named action is unambiguous."""
        self.check_names(self.goals.union(self.demo_initial))
        for group in self.exclusive:
            self.check_names(group)
        self.check_state(self.goals)
        if len(set(self.facts.values())) != len(self.facts):
            raise ValueError("Give each distinct triple just one name")
        if len(set(self.demo_initial)) != len(self.demo_initial):
            raise ValueError("Duplicate initial fact")
        seen: set[str] = set()
        for action in self.actions:
            self.check_names(action.requires | action.unless | action.add | action.remove)
            self.check_state(action.requires)
            self.check_state((action.requires - action.remove) | action.add)
            if action.name in seen or action.add & action.remove or action.requires & action.unless:
                raise ValueError(f"Repeated name or contradictory effects for {action.name}")
            seen.add(action.name)
        return self


class Evidence(BaseModel, extra="forbid"):
    """The ghost edge, its revision, and the two bound graph nodes."""

    edge_id: int
    revision: int
    source_id: int
    target_id: int
    memory_id: int


class Interpretation(BaseModel, extra="forbid"):
    """A user-supplied reading of a memory, valid only for this run."""

    record_id: int
    revision: int


class SearchRequest(BaseModel):
    """Only explicitly supplied assumptions supplement selected ghost facts."""

    model_config = ConfigDict(extra="forbid")
    scenario: Scenario
    observed: dict[str, list[Evidence]]  # pm-lint: allow PM004 -- evidence by fact ID
    interpreted: dict[str, Interpretation]  # pm-lint: allow PM004 -- selected memory by fact ID
    assumed: frozenset[str]
    disabled: frozenset[str]
    limit: PositiveInt
    trace: bool
    compare: bool


class Transition(BaseModel):
    """A successor offered to the planner, including candidates it may discard."""

    before: list[str]
    action: str
    after: list[str]


class Route(BaseModel):
    """The cheapest continuation for one opening, or the overall search result."""

    steps: list[str]
    cost: int | None
    undecided: bool


class Report(BaseModel):
    """Keep the original search trace separate from forced opening comparisons."""

    best: Route
    openings: list[Route]
    transitions: list[Transition]
    explored: int
