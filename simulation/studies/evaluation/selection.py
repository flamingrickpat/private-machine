"""Aggregate matched draws within a decision and then within time blocks.

Unresolved votes contribute no directional evidence. Only a covered comparison can qualify.
Generation overhead is measured independently of how much work the reviewer needed.
"""
from __future__ import annotations

from collections import defaultdict
from statistics import mean

from simulation.studies.settings import OptimizationSettings
from .contracts import Record
from .review import Vote


class Match(Record):
    case: str
    window: str
    seed: int
    original: str
    candidate: str
    decision: Vote
    effect: Vote | None = None
    original_calls: int
    calls: int
    valid: bool
    base_valid: bool
    seconds: float
    cost: float | None = None


class Evidence(Record):
    wins: int
    ties: int
    losses: int
    unknown: int
    groups: int
    winning_groups: int
    coverage: float
    margin: float
    citation_failures: int
    disagreements: int
    resolved_groups: int

    @classmethod
    def measure(cls, matches: list[Match], effects: bool = False) -> Evidence:
        """First average repetitions, then cases. Each time block gets the same weight."""
        groups: dict[str, dict[str, list[int]]] = defaultdict(dict)  # pm-lint: allow PM004 -- window and decision identity to matched signs
        resolved: set[str] = set()
        votes: list[Vote] = []
        for match in matches:
            vote = match.effect if effects else match.decision
            if vote is None:
                continue
            votes.append(vote)
            if vote.preference != "unknown":
                resolved.add(match.window)
            groups[match.window].setdefault(match.case, []).append(vote.sign)
        scores = [mean(mean(draws) for draws in cases.values()) for cases in groups.values()]
        counts = [v.preference for v in votes]
        unknown = counts.count("unknown")
        return cls(wins=counts.count("B"), losses=counts.count("A"), ties=counts.count("tie"),
                   unknown=unknown, groups=len(groups), resolved_groups=len(resolved), winning_groups=sum(s > 0 for s in scores),
                   coverage=1 - unknown / len(votes) if votes else 0, margin=mean(scores) if scores else 0,
                   citation_failures=sum(v.citation_failures for v in votes),
                   disagreements=sum(v.disagreement for v in votes))


class Score(Record):
    quality: Evidence
    consequence: Evidence | None
    critical: int
    failures: int
    repairs: int
    baseline_repairs: int
    usd: float | None
    seconds: float
    cases: int

    @classmethod
    def measure(cls, matches: list[Match]) -> Score:
        if not matches:
            raise ValueError("A score needs at least one matched comparison.")
        effect = Evidence.measure(matches, True) if any(m.effect is not None for m in matches) else None
        prices = [m.cost for m in matches if m.cost is not None]
        return cls(quality=Evidence.measure(matches), consequence=effect,
                   critical=sum(m.decision.critical or bool(m.effect and m.effect.critical)
                                or (m.base_valid and not m.valid) for m in matches),
                   failures=sum(not m.valid for m in matches),
                   repairs=sum(max(m.calls - 1, 0) for m in matches),
                   baseline_repairs=sum(max(m.original_calls - 1, 0) for m in matches),
                   usd=sum(prices) if len(prices) == len(matches) else None,
                   seconds=sum(m.seconds for m in matches), cases=len({m.case for m in matches}))

    def eligible(self, settings: OptimizationSettings) -> bool:
        if self.critical or self.quality.coverage < settings.minimum_coverage:
            return False
        return self.consequence is None or self.consequence.coverage >= settings.minimum_coverage

    def better_than(self, other: Score, settings: OptimizationSettings) -> bool:
        if not self.eligible(settings):
            return False
        if not other.eligible(settings):
            return True
        if self.failures != other.failures:
            return self.failures < other.failures
        if self.consequence and other.consequence:
            delta = self.consequence.margin - other.consequence.margin
            if abs(delta) > settings.tie_margin:
                return delta > 0
        delta = self.quality.margin - other.quality.margin
        if abs(delta) > settings.tie_margin:
            return delta > 0
        if self.repairs != other.repairs:
            return self.repairs < other.repairs
        if self.usd is not None and other.usd is not None and self.usd != other.usd:
            return self.usd < other.usd
        return self.seconds < other.seconds

    def decision(self, settings: OptimizationSettings) -> tuple[bool, str]:
        problems: list[str] = []
        if self.critical:
            problems.append(f"{self.critical} critical regressions or newly invalid decisions")
        for label, evidence in (("decision", self.quality), ("downstream", self.consequence)):
            if evidence is None:
                continue
            if evidence.coverage < settings.minimum_coverage:
                problems.append(f"{label} coverage {evidence.coverage:.0%} below {settings.minimum_coverage:.0%}")
            if evidence.resolved_groups < settings.minimum_confirmation_groups:
                problems.append(f"only {evidence.resolved_groups} resolved {label} groups")
        if problems:
            return False, "Retained the incumbent due to " + ", ".join(problems) + "."
        for endpoint in (self.consequence, self.quality):
            if endpoint is None:
                continue
            if endpoint.margin < -settings.tie_margin:
                return False, "Confirmed regression."
            if endpoint.margin > settings.tie_margin:
                if endpoint.winning_groups < 2:
                    return False, "Quality improvement depends on a single group."
                return True, "Better immediate consequences." if endpoint == self.consequence else "Better decisions."
        if self.repairs < self.baseline_repairs:
            return True, "Equivalent quality with fewer retries."
        return False, "No confirmed quality or reliability improvement."
