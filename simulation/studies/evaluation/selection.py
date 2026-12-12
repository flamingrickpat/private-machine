"""One paired adjudication rule for personal time windows and reserved research scenes.

Count production failures even when both versions fail. Only usable pairs supply
quality votes, and only successful measured calls can establish a retry saving.
Calibration and independent review remain outside the candidate score.
"""
from __future__ import annotations

from collections import defaultdict
from statistics import mean
from typing import Literal

from simulation.studies.settings import OptimizationSettings
from .contracts import Record
from .review import Vote


class Match(Record):
    case: str
    window: str
    group: str = ""
    scene: str = ""
    seed: int
    original: str
    candidate: str
    decision: Vote
    effect: Vote | None = None
    original_calls: int | None
    calls: int | None
    valid: bool
    base_valid: bool
    seconds: float
    cost: float | None = None
    completion_tokens: int | None = None
    original_seconds: float | None = None
    original_cost: float | None = None
    original_completion_tokens: int | None = None

    @property
    def unit(self) -> str:
        return self.group or self.window

    @property
    def usable(self) -> bool:
        return self.base_valid and self.valid

    def resolved(self, require_effect: bool) -> bool:
        """Only jointly resolved pairs can support an advantage at either enabled boundary."""
        return (self.usable and self.decision.preference != "unknown" and
                (not require_effect or self.effect is not None and self.effect.preference != "unknown"))

    @property
    def opposed(self) -> bool:
        return self.usable and self.effect is not None and self.decision.sign * self.effect.sign < 0

    @property
    def critical_conflict(self) -> bool:
        """A critical objection survives a split vote. It can require review but cannot earn quality credit."""
        if not self.usable or self.effect is None:
            return False
        return ((self.decision.critical and self.effect.sign > 0) or
                (self.effect.critical and self.decision.sign > 0))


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
        """Average resolved draws per decision, then decisions per group. Keep unknowns in coverage."""
        groups: dict[str, dict[str, list[int]]] = defaultdict(dict)  # pm-lint: allow PM004 -- group and decision IDs index draws
        votes: list[Vote] = []
        citations = 0
        disputes = 0
        require_effect = effects or any(m.effect is not None for m in matches)
        for pair in matches:
            choices = groups[pair.unit].setdefault(pair.case, [])
            vote = pair.effect if effects else pair.decision
            if vote is None or not pair.usable:
                continue
            citations += vote.citation_failures
            disputes += int(vote.disagreement)
            if pair.resolved(require_effect):
                votes.append(vote)
                choices.append(vote.sign)
        scores: list[float] = []
        for within in groups.values():
            measured = [mean(draws) for draws in within.values() if draws]
            if measured:
                scores.append(mean(measured))
        counts = [v.preference for v in votes]
        resolved = len(votes)
        return cls(wins=counts.count("B"), losses=counts.count("A"), ties=counts.count("tie"),
                   unknown=len(matches) - resolved, groups=len(groups), resolved_groups=len(scores),
                   winning_groups=sum(s > 0 for s in scores),
                   coverage=resolved / len(matches) if matches else 0, margin=mean(scores) if scores else 0,
                   citation_failures=citations, disagreements=disputes)


class GenerationCost(Record):
    """Totals include failed attempts. Missing prices and tokens are never filled with zero."""

    usable: int
    completion_tokens: int | None
    seconds: float | None
    usd: float | None
    seconds_per_usable: float | None
    usd_per_usable: float | None

    @classmethod
    def measure(cls, pairs: list[Match], *, baseline: bool) -> GenerationCost:
        successes = sum(m.base_valid if baseline else m.valid for m in pairs)
        prices = [m.original_cost if baseline else m.cost for m in pairs]
        elapsed = [m.original_seconds if baseline else m.seconds for m in pairs]
        tokens = [m.original_completion_tokens if baseline else m.completion_tokens for m in pairs]
        cost = sum(x for x in prices if x is not None) if None not in prices else None
        seconds = sum(x for x in elapsed if x is not None) if None not in elapsed else None
        total = sum(x for x in tokens if x is not None) if None not in tokens else None
        return cls(usable=successes, completion_tokens=total, seconds=seconds, usd=cost,
                   seconds_per_usable=seconds / successes if seconds is not None and successes else None,
                   usd_per_usable=cost / successes if cost is not None and successes else None)


class Verdict(Record):
    outcome: Literal["retain", "inconclusive", "selected"]
    reason: str
    needs_review: bool = False

    @property
    def approved(self) -> bool:
        return self.outcome == "selected"


class Score(Record):
    quality: Evidence
    consequence: Evidence | None
    critical: int
    failures: int
    baseline_failures: int
    repairs: int
    baseline_repairs: int
    retry_pairs: int
    usable_pairs: int
    opposed_groups: int
    critical_opposition: bool = False
    windows: int
    scenes: int
    scene_grouped: bool
    baseline_use: GenerationCost
    candidate_use: GenerationCost
    usd: float | None
    seconds: float
    cases: int

    @classmethod
    def measure(cls, matches: list[Match]) -> Score:
        if not matches:
            raise ValueError("A score needs at least one matched comparison.")
        effect = Evidence.measure(matches, True) if any(m.effect is not None for m in matches) else None
        candidate = GenerationCost.measure(matches, baseline=False)
        baseline = GenerationCost.measure(matches, baseline=True)
        resolved = [m for m in matches if m.resolved(effect is not None)]
        measured = [m for m in resolved if m.calls is not None and m.original_calls is not None]
        return cls(quality=Evidence.measure(matches), consequence=effect,
                   critical=sum((m.base_valid and not m.valid) or
                                (m.usable and (m.decision.critical or bool(m.effect and m.effect.critical)))
                                for m in matches),
                   failures=len(matches) - candidate.usable, baseline_failures=len(matches) - baseline.usable,
                   repairs=sum(max(m.calls - 1, 0) for m in measured if m.calls is not None),
                   baseline_repairs=sum(max(m.original_calls - 1, 0) for m in measured if m.original_calls is not None),
                   retry_pairs=len(measured), usable_pairs=sum(m.usable for m in matches),
                   opposed_groups=len({m.unit for m in matches if m.opposed}),
                   critical_opposition=any(m.critical_conflict for m in matches),
                   windows=len({m.window for m in matches}), scenes=len({m.scene for m in matches if m.scene}),
                   scene_grouped=all(bool(m.scene) and m.unit == m.scene for m in matches),
                   candidate_use=candidate, baseline_use=baseline, usd=candidate.usd,
                   seconds=sum(m.seconds for m in matches), cases=len({m.case for m in matches}))

    def eligible(self, settings: OptimizationSettings) -> bool:
        if not self.usable_pairs or self.critical or self.quality.coverage < settings.minimum_coverage:
            return False
        return self.consequence is None or self.consequence.coverage >= settings.minimum_coverage

    def better_than(self, other: Score, settings: OptimizationSettings) -> bool:
        """Development chooses one challenger. Only a separate confirmation can authorize a change."""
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
        if self.retry_pairs == other.retry_pairs and self.retry_pairs and self.repairs != other.repairs:
            return self.repairs < other.repairs
        if self.usd is not None and other.usd is not None and self.usd != other.usd:
            return self.usd < other.usd
        return self.seconds < other.seconds

    def verdict(self, settings: OptimizationSettings) -> Verdict:
        """A directional disagreement requires independent inspection before any promotion."""
        effect = self.consequence
        margin = settings.tie_margin
        conflict = self.critical_opposition or self.opposed_groups >= 2 or (
            effect is not None and self.quality.margin * effect.margin < 0
            and min(abs(self.quality.margin), abs(effect.margin)) > margin
        )
        problems: list[str] = []
        if conflict:
            problems.append("decision and immediate outcome disagree")
        if self.critical:
            problems.append(f"{self.critical} critical regressions or newly invalid decisions")
        if not self.usable_pairs:
            problems.append("no usable paired decisions")
        if settings.mode == "research" and not self.scene_grouped:
            problems.append("unverified scene grouping")
        if effect is None and settings.downstream != "off":
            problems.append("no measured immediate outcome")
        for label, evidence in (("decision", self.quality), ("downstream", effect)):
            if evidence is None:
                continue
            if evidence.coverage < settings.minimum_coverage:
                problems.append(f"{label} coverage {evidence.coverage:.0%} below {settings.minimum_coverage:.0%}")
            if evidence.resolved_groups < settings.minimum_confirmation_groups:
                problems.append(f"only {evidence.resolved_groups} resolved {label} groups")
        if problems:
            return Verdict(outcome="retain" if self.critical else "inconclusive",
                           reason="Retained the incumbent because " + ", ".join(problems) + ".", needs_review=conflict)
        for label, endpoint in (("immediate consequences", effect), ("decisions", self.quality)):
            if endpoint is None:
                continue
            if endpoint.margin < -margin:
                return Verdict(outcome="retain", reason=f"Confirmed regression in {label}.")
            if endpoint.margin > margin:
                if endpoint.winning_groups < 2:
                    return Verdict(outcome="inconclusive", reason="Quality improvement depends on a single group.")
                return Verdict(outcome="selected", reason=f"Better {label}.")
        if self.failures < self.baseline_failures:
            return Verdict(outcome="selected", reason="Equivalent measured quality with fewer failed decisions.")
        resolved = self.quality.wins + self.quality.ties + self.quality.losses
        if self.retry_pairs == resolved and self.repairs < self.baseline_repairs:
            return Verdict(outcome="selected", reason="Equivalent quality with fewer retries on usable pairs.")
        return Verdict(outcome="retain", reason="No confirmed quality or reliability improvement.")

    def decision(self, settings: OptimizationSettings) -> tuple[bool, str]:
        result = self.verdict(settings)
        return result.approved, result.reason
