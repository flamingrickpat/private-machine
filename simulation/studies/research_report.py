"""Compare the same frozen recipes on independently reserved simulation scenes.

One invocation reads explicit ranking files only. A source contributes at most once
per role. Each character gets one vote in each descriptive mean, regardless of how
many times that companion was simulated. No profile, deployment or history changes.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

from pydantic import ValidationError

from simulation.studies.evaluation.contracts import Record, digest
from simulation.studies.evaluation.selection import Evidence, Score
from simulation.studies.search import Comparison
from simulation.studies.settings import OptimizationSettings
from simulation.studies.targets import StudyAgent


class Conditions(Record):
    agent: StudyAgent
    baseline: str
    challenger: str
    profile: str
    model: str
    reviewer: str
    proposer: str
    settings: OptimizationSettings


@dataclass(frozen=True, slots=True)
class Observation:
    index: int
    ranking: Comparison
    score: Score
    conditions: Conditions

    def flags(self) -> list[str]:
        alerts: list[str] = []
        if self.score.critical:
            alerts.append(f"VETO ({self.score.critical} critical or newly invalid)")
        if self.ranking.needs_review:
            alerts.append("independent review required")
        for label, votes in (("decision", self.score.quality), ("effect", self.score.consequence)):
            if votes is not None and votes.margin < -self.ranking.settings.tie_margin:
                alerts.append(f"{label} regression")
        if self.score.failures or self.score.baseline_failures:
            alerts.append(f"failed draws {self.score.baseline_failures} -> {self.score.failures}")
        if self.ranking.outcome == "inconclusive" and self.score.verdict(self.ranking.settings).approved:
            alerts.append("calibration veto")
        if self.ranking.missed_controls:
            alerts.append(f"missed controls {self.ranking.missed_controls}")
        return alerts


def measured(votes: Evidence | None, settings: OptimizationSettings) -> bool:
    return (votes is not None and votes.resolved_groups >= settings.minimum_confirmation_groups
            and votes.coverage >= settings.minimum_coverage)


def tag(fingerprint: str) -> str:
    """Only print short hashes, even for malformed identifiers in hand-edited files."""
    if len(fingerprint) != 64 or set(fingerprint) - set("0123456789abcdef"):
        return digest(fingerprint)[:12]
    return fingerprint[:12]


def margin(value: float | None) -> str:
    return "missing" if value is None else f"{value:+.3f}"


def endpoint(votes: Evidence | None, settings: OptimizationSettings) -> str:
    if votes is None:
        return "missing"
    value = margin(votes.margin if votes.resolved_groups else None)
    if not measured(votes, settings):
        value += " (insufficient coverage or scenes)"
    if votes.unknown:
        value += f" ({votes.unknown} unresolved)"
    return value


def comparison(index: int, report: Comparison) -> Observation:
    """Accept only the frozen challenger with fresh scene-grouped confirmation."""
    if report.settings.mode != "research":
        raise ValueError("personal tuning")
    if not all(name.strip() for name in (report.source_run_id, report.character_id, report.profile_id,
                                         report.model, report.reviewer, report.proposer)):
        raise ValueError("missing source, character or model profile")
    baseline = [row for row in report.ranking if row.file == report.baseline]
    finalists = [row for row in report.ranking if row.file == report.development_winner]
    if len(baseline) != 1 or len(finalists) != 1:
        raise ValueError("ambiguous baseline or challenger")
    base, finalist = baseline[0], finalists[0]
    if not base.fingerprint.strip() or not finalist.fingerprint.strip() or base.fingerprint == finalist.fingerprint:
        raise ValueError("no distinct frozen challenger")
    if any(row.confirmation is not None and row.file != report.development_winner for row in report.ranking):
        raise ValueError("multiple challengers opened confirmation")
    score = finalist.confirmation
    if score is None or not score.scene_grouped or score.scenes <= 0 or score.quality.groups != score.scenes:
        raise ValueError("missing scene confirmation")
    if score.consequence is not None and (report.settings.downstream == "off" or score.consequence.groups != score.scenes):
        raise ValueError("inconsistent consequence coverage")
    key = Conditions(agent=report.agent, baseline=base.fingerprint, challenger=finalist.fingerprint,
                     profile=report.profile_id, model=report.model, reviewer=report.reviewer,
                     proposer=report.proposer, settings=report.settings)
    return Observation(index, report, score, key)


def show_group(key: Conditions, trials: list[Observation]) -> list[str]:
    """Average eligible run margins by character first. Include measured losses and vetoes."""
    by_character: dict[str, list[Observation]] = defaultdict(list)  # pm-lint: allow PM004 -- character fingerprint to observations
    for trial in trials:
        by_character[trial.ranking.character_id].append(trial)
    decisions: list[float] = []
    effects: list[float] = []
    settings = key.settings
    label = digest(key.model_dump_json())[:12]  # pm-lint: allow PM007 -- comparison identity
    lines = ["", f"{key.agent.value} | {tag(key.baseline)} -> {tag(key.challenger)} | study {label} | {settings.evaluation}"]
    if settings.research_variant is None:
        lines.append("  Development-selected challenger. Other characters may have selected a different candidate.")
    else:
        lines.append(f"  Pre-registered authored variant {settings.research_variant}.")
    for character, attempts in by_character.items():
        votes: list[float] = []
        outcomes: list[float] = []
        for attempt in attempts:
            score = attempt.score
            valid = score.usable_pairs > 0 and measured(score.quality, settings)
            show_effect = settings.downstream != "off"
            covered = valid and (not show_effect or measured(score.consequence, settings))
            if covered:
                votes.append(score.quality.margin)
                if show_effect and score.consequence is not None:
                    outcomes.append(score.consequence.margin)
            line = (f"  Character {tag(character)} input #{attempt.index} | {score.scenes} scenes | {attempt.ranking.outcome}"
                    f" | decision {endpoint(score.quality, settings)}")
            if show_effect:
                line += " | effect " + endpoint(score.consequence, settings)
            if not covered:
                line += " | excluded from means"
            elapsed = score.candidate_use.seconds_per_usable
            earlier = score.baseline_use.seconds_per_usable
            if elapsed is not None and earlier is not None:
                line += f" | seconds/usable {earlier:.1f} -> {elapsed:.1f}"
            price = score.candidate_use.usd_per_usable
            earlier_price = score.baseline_use.usd_per_usable
            if price is not None and earlier_price is not None:
                line += f" | USD/usable {earlier_price:.6f} -> {price:.6f}"
            lines.append(" | ".join([line, *attempt.flags()]))
        if votes:
            decisions.append(mean(votes))
        if outcomes:
            effects.append(mean(outcomes))
    counted = len(decisions)
    lines.append(f"  Equal character weights ({counted}/{len(by_character)} measured) | decision "
                 + margin(mean(decisions) if decisions else None))
    if settings.downstream != "off":
        lines[-1] += " | effect " + margin(mean(effects) if effects else None)
    if counted < 2:
        lines.append("  Insufficient characters for cross-character evidence.")
    return lines


def summarize(paths: list[Path]) -> str:
    """Identify inputs by ordinal. Never reproduce prompts, decisions, paths or character names."""
    groups: dict[Conditions, list[Observation]] = defaultdict(list)  # pm-lint: allow PM004 -- matched study conditions
    sources: dict[tuple[StudyAgent, str], list[Observation]] = defaultdict(list)  # pm-lint: allow PM004 -- role and source ID
    excluded: list[str] = []
    for index, path in enumerate(paths, 1):
        try:
            report = Comparison.model_validate_json(path.read_bytes())
        except (OSError, ValidationError):
            excluded.append(f"Input #{index} excluded (unreadable or incompatible ranking).")
            continue
        try:
            trial = comparison(index, report)
        except ValueError as error:
            excluded.append(f"Input #{index} excluded ({error}).")
            continue
        sources[report.agent, report.source_run_id].append(trial)
    for repeats in sources.values():
        first = repeats[0]
        if any(other.ranking != first.ranking for other in repeats[1:]):
            for item in repeats:
                excluded.append(f"Input #{item.index} excluded (conflicting reports for one role and source run).")
            continue
        for copy in repeats[1:]:
            excluded.append(f"Input #{copy.index} excluded (duplicate of input #{first.index}).")
        groups[first.conditions].append(first)
    lines = ["Research confirmation across reserved scenes. Positive margins favor the challenger.",
             "Means require coverage on all enabled endpoints. Inspect individual vetoes and regressions before reuse.",
             *excluded]
    for conditions, observations in groups.items():
        lines.extend(show_group(conditions, observations))
    if not groups:
        lines.append("No comparable research confirmations.")
    lines.append("Descriptive results only. No recipe was promoted.")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare research confirmations offline with equal character weights.")
    parser.add_argument("rankings", type=Path, nargs="+", metavar="RANKING_JSON", help="Research ranking.json files in input order.")
    print(summarize(parser.parse_args().rankings))


if __name__ == "__main__":
    main()
