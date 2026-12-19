"""Run matching draws on one companion and freeze a challenger before opening recent history.

Generation and review have separate model routes. The model under study always runs
at serving limits. Independent reviewers see fitted evidence and anonymous products.
"""
from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass, field
from math import ceil
from pathlib import Path
import sqlite3
from threading import Event
from time import monotonic, time
from typing import Literal, Self

from pydantic import BaseModel

from pm.app.character_home import CharacterHome
from pm.context_render.budget import RequiredContextTooLarge
from pm.context_render.compiler_deployment import BundleService
from pm.context_render.compiler_history import StudyEvent, StudyHistory
from pm.llm.compiler_exchange import StudyPostBudget
from pm.llm.completion import AnswerAttemptsExhausted
from pm.llm.config import Connection, ModelConfig, load_config, resolve_connection
from pm.llm.http_client import EmptyCompletionError
from pm.llm.session import ModelSession
from simulation.studies.actor import ActorStudy
from simulation.studies.contracts import Product, Recipe, StudyCase, StudySource, Trial
from simulation.studies.deployment import Incumbent
from simulation.studies.evaluation import consumer
from simulation.studies.evaluation.controls import Calibration, calibrate, calibration_issue
from simulation.studies.evaluation.contracts import Control, Generated, Observation, Record, digest, save
from simulation.studies.evaluation.independent import preserve_pair, request_review
from simulation.studies.evaluation.review import (
    Judgment, Packet, Review, Vote, accepted_raw, comparison_source, legacy, resolve_review_route, session, visible, without_layout,
)
from simulation.studies.evaluation.selection import Match, Score, Verdict
from simulation.studies.sampling import Decision, Split
from simulation.studies.settings import OptimizationSettings
from simulation.studies.story import StoryStudy
from simulation.studies.targets import StudyAgent, Target
from simulation.studies.triage import TriageStudy


def route_id(route: Connection) -> str:
    """Compare model and budget policies across independent runs without persisting credentials."""
    limits = route.model_dump_json(exclude={"api_key", "startup_script"})  # pm-lint: allow PM007 -- study identity
    if route.banned_providers:
        limits += f"/{route.banned_providers}"
    return digest(f"{limits}/{route.io.reasoning_effort}/{route.io.validation_attempts}")


class Usage(BaseModel):
    calls: int
    tokens: int | None
    completion_tokens: int | None = None
    usd: float | None

    @classmethod
    def read(cls, database: Path) -> Self | None:
        """A missing receipt is unknown. A failed or unpriced attempt makes the sum unknown."""
        if not database.exists():
            return None
        with closing(sqlite3.connect(database, timeout=30)) as db:
            if not db.execute("SELECT 1 FROM sqlite_master WHERE name='model_call_instances'").fetchone():
                return None
            count, tokens, output, cost, measured, counted, priced = db.execute("""
                SELECT count(*),sum(tokens),sum(output),sum(cost),count(tokens),count(output),count(cost) FROM (
                SELECT CASE WHEN json_valid(response) THEN json_extract(response,'$.usage.total_tokens') END tokens,
                       CASE WHEN json_valid(response) THEN json_extract(response,'$.usage.completion_tokens') END output,
                       CASE WHEN json_valid(response) THEN json_extract(response,'$.usage.cost') END cost FROM model_call_instances)""").fetchone()
        return cls(calls=count, tokens=tokens if measured == count else None,
                   completion_tokens=output if counted == count else None, usd=cost if priced == count else None)


class Result(Record):
    case: StudyCase
    product: Product
    judgment: Judgment
    seconds: float
    generation: Usage | None
    folder: str
    split: str
    raw: str
    legacy: int | None = None

    def generated(self, directory: Path) -> Generated:
        return Generated(product=self.product, raw=self.raw, journal=directory / self.folder / "replay.db",
                         seconds=self.seconds)

    @property
    def calls(self) -> int | None:
        return self.generation.calls if self.generation else None


class FrozenChallenge(Record):
    variant: int
    baseline: str
    candidate: str


class Candidate(Record):
    title: str
    file: str
    fingerprint: str
    development: Score
    confirmation: Score | None = None


class Comparison(Record):
    agent: StudyAgent
    source_run_id: str
    character_id: str
    outcome: Literal["selected", "retain", "inconclusive"]
    needs_review: bool
    profile_id: str
    baseline: str
    development_winner: str
    selected: str
    ranking: list[Candidate]
    decision: str
    model: str
    reviewer: str
    proposer: str
    settings: OptimizationSettings
    warning: str
    posts: int
    priced_usd: float
    unpriced: int
    controls: int
    missed_controls: int
    calibration: list[Calibration]


@dataclass(slots=True)
class Search:
    agent: StudyAgent
    target: Target
    source: StudySource
    split: Split
    directory: Path
    config: ModelConfig
    config_path: Path
    budget: StudyPostBudget
    history: StudyHistory
    stop: Event
    pool: ThreadPoolExecutor
    settings: OptimizationSettings
    review: Review = field(init=False)
    proposer: ModelConfig = field(init=False)
    serving: ModelConfig = field(init=False)
    incumbent: Incumbent | None = field(init=False)
    baseline: Recipe = field(init=False)
    started: float = field(default_factory=time)
    confirming: bool = False
    completed: int = 0

    def __post_init__(self) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        self.review = Review(self.agent, resolve_review_route(self.config, self.settings.reviewer_model),
                             self.budget, self.stop, self.settings, self.source.database, self.directory)
        self.proposer = resolve_review_route(self.config, self.settings.proposer_model)
        self.incumbent = Incumbent.resolve(self.agent, self.source.database, self.config_path, self.split.cases, self.stop)
        self.serving = self.incumbent.serving.config if self.incumbent else load_config(self.config_path)
        self.serving.optimizer = None

    def session(self, database: Path) -> ModelSession:
        return session(self.proposer, self.stop, self.budget, database)

    def total_usage(self) -> tuple[int, float, int]:
        with closing(sqlite3.connect(self.budget.path, timeout=30)) as db:
            row = db.execute("""SELECT count(*),coalesce(sum(c.reported_usd),0),count(*)-count(c.reported_usd)
                FROM compiler_study_posts p LEFT JOIN compiler_study_charges c USING(reservation)
                WHERE p.run_key=?""", (self.history.run_id,)).fetchone()
        return row[0], row[1], row[2]

    def progress(self, message: str, increment: int = 0) -> None:
        self.completed += increment
        with closing(sqlite3.connect(self.history.path, timeout=30)) as db, db:
            db.execute("UPDATE ghost_optimizations SET completed=?,total=max(total,?),message=? WHERE run_id=?",
                       (self.completed, self.completed, message, self.history.run_id))

    def make_trial(self, case: StudyCase, recipe: Recipe, folder: Path, seed: int) -> Trial:
        return Trial(self.source, case, recipe, folder, seed, self.serving, self.stop, self.budget,
                     self.config_path, self.directory / "vectors", self.incumbent.serving if self.incumbent else None)

    def draw_seed(self, case: StudyCase, repeat: int) -> int:
        return int(digest(f"{self.history.run_id}/{self.confirming}/{case.key}/{repeat}")[:7], 16)

    def draw(self, case: StudyCase, recipe: Recipe, repeat: int) -> Result:
        """One on-disk receipt per recipe, input, stage and matched random draw."""
        if self.stop.is_set():
            raise asyncio.CancelledError
        phase = "confirmation" if self.confirming else "development"
        seed = self.draw_seed(case, repeat)
        address = digest(case.key + recipe.fingerprint() + str(seed))
        folder = self.directory / phase / address[:20]
        path = folder / "result.json"
        if path.is_file():
            return Result.model_validate_json(path.read_bytes())
        folder.mkdir(parents=True, exist_ok=True)
        trial = self.make_trial(case, recipe, folder, seed)
        started = monotonic()
        try:
            if isinstance(self.target, (ActorStudy, StoryStudy)):
                product = self.target.replay(trial, study_seed=seed)
            else:
                product = self.target.replay(trial)
        except (AnswerAttemptsExhausted, EmptyCompletionError, RequiredContextTooLarge) as error:
            product = Product(evidence="", outcome="", rubric="", valid=False, failure=str(error))
        trial.verify_serving(product)
        elapsed = monotonic() - started
        journal = folder / "replay.db"
        sample = Generated(product=product, raw=accepted_raw(journal, product), journal=journal, seconds=elapsed)
        usage = Usage.read(journal)
        diagnostic = Judgment(points=2 if product.valid else 0, reason=product.failure or "Unscored")
        if (self.settings.search_rounds and not self.confirming and repeat == 0 and self.baseline.editable
                and (self.settings.swarm or self.settings.gepa)):
            if recipe.fingerprint() == self.baseline.fingerprint() or recipe.title.startswith("GEPA"):
                diagnostic = self.review.diagnose(sample, folder)
        old_score = None
        if int(digest(case.key + str(seed))[:8], 16) % 100 < self.settings.legacy_sample_percent:
            try:
                old_score = legacy(self.review.config, self.stop, self.budget, folder, product)
            except (AnswerAttemptsExhausted, EmptyCompletionError, RequiredContextTooLarge):
                old_score = None
        result = Result(case=case, product=product, judgment=diagnostic, seconds=elapsed,
                        generation=usage, split=phase, folder=folder.relative_to(self.directory).as_posix(),
                        raw=sample.raw, legacy=old_score)
        save(path, result)
        self.history.append(StudyEvent(run_id=self.history.run_id, kind="agent replay", title=recipe.title,
                            candidate=recipe.fingerprint(), seconds=elapsed), result.model_dump_json())  # pm-lint: allow PM007 -- persist the complete replay in study history
        return result

    def batch(self, cases: list[StudyCase], recipe: Recipe) -> list[Result]:
        """Only GEPA and the independent proposal panel consume these development diagnoses."""
        allowed = {r.case.key for r in self.split.development}
        if self.confirming or any(c.key not in allowed for c in cases):
            raise ValueError("A proposal attempted to read reserved evidence.")
        jobs = [self.pool.submit(self.diagnosed, case, recipe) for case in cases]  # pm-lint: allow PM003 -- executor runs matched development draws
        return [job.result() for job in jobs]

    def diagnosed(self, case: StudyCase, recipe: Recipe) -> Result:
        """A previous round's parent may only have pairwise evidence. Reuse its exact draw."""
        result = self.draw(case, recipe, 0)
        if result.judgment.reason == "Unscored":
            diagnosis = self.review.diagnose(result.generated(self.directory), self.directory / result.folder)
            result = result.model_copy(update={"judgment": diagnosis})  # pm-lint: allow PM005 -- attach typed diagnosis
            save(self.directory / result.folder / "result.json", result)
        return result

    def downstream(self, result: Result, recipe: Recipe, seed: int) -> Observation:
        trial = self.make_trial(result.case, recipe, self.directory / result.folder / "consumer", seed)
        return consumer.observe(self.agent, trial, result.generated(self.directory))

    def match(self, row: Decision, recipe: Recipe, repeat: int) -> Match:
        seed = self.draw_seed(row.case, repeat)
        base = self.draw(row.case, self.baseline, repeat)
        next_result = self.draw(row.case, recipe, repeat)
        a, b = base.generated(self.directory), next_result.generated(self.directory)
        root = self.directory / base.folder / "pairs"
        reverse = self.settings.order_check == "all" or self.confirming and self.settings.order_check == "finalists"
        observe = self.settings.downstream == "all" or self.confirming and self.settings.downstream == "finalists"
        effect: Vote | None = None
        if not a.product.valid or not b.product.valid:
            vote = Vote(preference="unknown", critical=a.product.valid and not b.product.valid,
                        structural=True, reason="At least one generation failed. No quality comparison.")
            if observe:
                effect = Vote(preference="unknown", reason="No pair of usable inputs reached the consumer.")
        else:
            grant_a, grant_b = visible(a), visible(b)
            source = comparison_source(a, b, grants={grant_a, grant_b})
            left, right = without_layout(a.raw), without_layout(b.raw)
            if grant_a != grant_b:
                left, right = grant_a + "\nDecision\n" + left, grant_b + "\nDecision\n" + right
            if a.product.outcome != b.product.outcome:
                left += "\nHost receipt\n" + a.product.outcome
                right += "\nHost receipt\n" + b.product.outcome
            packet = Packet(task=self.agent.value, source=source, left=left, right=right)
            vote = self.review.compare(row.case, packet, root, reverse=reverse)
            if isinstance(self.target, TriageStudy) and not vote.structural:
                controls = self.target.compare_controls(a.journal.parent, b.journal.parent, self.source, row.case,
                                                        self.review.config, self.budget, self.stop)
                if controls.critical or (controls.unknown and not vote.critical):
                    vote = Vote(preference="unknown" if controls.unknown else "A",
                                critical=controls.critical or vote.critical, reason=controls.reason, aspect="control",
                                additional_evidence=vote.additional_evidence)
            if observe:
                first = self.downstream(base, self.baseline, seed)
                second = first if vote.structural else self.downstream(next_result, recipe, seed)
                if first.measured and second.measured and first.endpoint == second.endpoint:
                    consequences = Packet(task=self.agent.value, source=source + "\nEndpoint " + first.endpoint,
                                          left=first.evidence + "\nScope: " + first.limitation,
                                          right=second.evidence + "\nScope: " + second.limitation, effect=True)
                    effect = self.review.compare(row.case, consequences, root, reverse=reverse)
                    if self.confirming:
                        preserve_pair(self.directory / next_result.folder, packet.investigated(vote.additional_evidence),
                                      consequences.investigated(effect.additional_evidence))
                else:
                    effect = Vote(preference="unknown", reason=first.limitation or second.limitation or "Endpoint mismatch")
        sample = Match(case=row.case.key, window=row.window, group=row.group,
                       scene=row.case.scene if self.split.source_run_id else "",
                       seed=seed, original=base.folder,
                       candidate=next_result.folder, decision=vote, effect=effect, original_calls=base.calls,
                       calls=next_result.calls, valid=b.product.valid, base_valid=a.product.valid,
                       seconds=b.seconds, cost=next_result.generation.usd if next_result.generation else None,
                       original_seconds=a.seconds, original_cost=base.generation.usd if base.generation else None,
                       original_completion_tokens=base.generation.completion_tokens if base.generation else None,
                       completion_tokens=next_result.generation.completion_tokens if next_result.generation else None)
        save(self.directory / next_result.folder / "match.json", sample)
        return sample

    def measure(self, recipe: Recipe) -> Score:
        cases = self.split.confirmation if self.confirming else self.split.development
        repeats = self.settings.finalist_repeats if self.confirming else self.settings.repeats
        label = "Confirming" if self.confirming else "Screening"
        self.progress(f"{label} {recipe.title} on {len(cases)} decisions x {repeats}.")
        jobs = [self.pool.submit(self.match, row, recipe, repeat) for row in cases for repeat in range(repeats)]  # pm-lint: allow PM003 -- executor runs matched comparisons
        samples: list[Match] = []
        try:
            for job in jobs:
                samples.append(job.result())
                self.progress(f"{label} {recipe.title} - {len(samples)}/{len(jobs)}", 2 if self.confirming else 1)
        except BaseException:
            self.stop.set()
            for job in jobs:
                job.cancel()
            raise
        return Score.measure(samples)

    def room_for_search(self) -> bool:
        """Protect the sealed comparison. A request cap is shared by every caller in this study."""
        reserve = len(self.split.confirmation) * self.settings.finalist_repeats
        posts, _, _ = self.total_usage()
        expected = 3 + int(self.settings.order_check != "off") + 3 * int(self.settings.downstream != "off")
        remaining = self.budget.deadline_utc - time()
        return (remaining > self.settings.max_minutes * 60 * 0.25
                and (self.settings.max_posts is None or posts + reserve * expected < self.settings.max_posts))

    def expose(self, *, confirmation: bool) -> None:
        """Only open the finalist slice after freezing its recipe. Protect future compiler releases too."""
        if self.incumbent:
            rows = self.split.confirmation if confirmation else self.split.development
            keys = tuple(key for row in rows for key in ("build:" + row.case.key, "input:" + row.identity))
            BundleService(self.source.database).expose_development_cases(self.incumbent.baseline.scope, keys)
        self.split.record(self.source.database, self.agent, self.history.run_id, confirmation)

    def calibration(self, training: list[StudyCase]) -> list[Control]:
        """Select controls before considering quality, without ever touching the confirmation slice."""
        size = ceil(len(training) * self.settings.controls_percent / 100)
        sample = sorted((digest(self.history.run_id + case.key), case.key) for case in training)
        chosen = {key for _, key in sample[:size]}
        receipts: list[Control] = []
        for case in training:
            if case.key not in chosen or not self.room_for_search():
                continue
            self.progress("Checking reviewer sensitivity on a development decision.")
            result = self.draw(case, self.baseline, 0)
            folder = self.directory / result.folder / "calibration"
            seed = self.draw_seed(case, 0)
            trial = self.make_trial(case, self.baseline, folder, seed)
            answer = result.generated(self.directory)
            receipts.extend(calibrate(self.review, trial, answer))
            if self.settings.downstream != "off" and self.room_for_search():
                self.progress("Checking reviewer sensitivity on an immediate outcome.")
                observed = self.downstream(result, self.baseline, seed)
                receipts.extend(calibrate(self.review, trial, answer, observed))
        return receipts

    def compare(self) -> None:
        from simulation.studies.context_search import alternatives
        from simulation.studies.gepa_search import InstructionSearch

        save(self.directory / "split.json", self.split)
        save(self.directory / "settings.json", self.settings)
        self.expose(confirmation=False)
        authored = self.target.recipes()
        personal = self.settings.mode == "personal"
        recipes: list[Recipe] = self.incumbent.recipes(authored) if self.incumbent and personal else authored
        self.baseline = recipes[0]
        fixed = self.settings.research_variant
        if fixed is not None:
            if personal or fixed >= len(authored):
                raise ValueError("Choose a valid authored alternative in research mode.")
            recipes = [self.baseline, authored[fixed]]
            save(self.directory / "preregistered.json", FrozenChallenge(
                variant=fixed, baseline=self.baseline.fingerprint(), candidate=authored[fixed].fingerprint()))
        elif isinstance(self.target, TriageStudy):
            recipes.extend(self.target.alternatives(self.baseline.spec(), self.serving))

        training = [row.case for row in self.split.development]
        best = self.baseline
        ranking: list[Candidate] = []
        seen: set[str] = set()
        checks: list[Control] = []
        winner = 0
        # Round zero measures authored choices. All generators in round one share the same parent.
        for round_number in range(self.settings.search_rounds + 1):
            if round_number:
                if not self.room_for_search():
                    break
                parent = self.baseline if round_number == 1 else best
                recipes = []
                if parent.editable and (self.settings.gepa or self.settings.swarm):
                    panel = InstructionSearch(self, parent, round_number)
                    if self.settings.gepa:
                        self.progress(f"GEPA - round {round_number}")
                        try:
                            recipes.extend(panel.propose(training, 1))
                        except (AnswerAttemptsExhausted, EmptyCompletionError, RequiredContextTooLarge) as error:
                            self.history.append(StudyEvent(run_id=self.history.run_id, kind="GEPA exhausted",
                                                       title=type(error).__name__), str(error))
                    if self.settings.swarm and self.room_for_search():
                        self.progress(f"Independent instruction drafts and critique - round {round_number}")
                        try:
                            recipes.extend(panel.swarm(training))
                        except (AnswerAttemptsExhausted, EmptyCompletionError, RequiredContextTooLarge) as error:
                            self.history.append(StudyEvent(run_id=self.history.run_id, kind="swarm exhausted",
                                                       title=type(error).__name__), str(error))
                recipes.extend(alternatives(parent, self.settings.context_trials))
            for recipe in recipes:
                key = recipe.fingerprint()
                if key in seen:
                    continue
                if ranking and not self.room_for_search():
                    break
                seen.add(key)
                path = self.directory / f"candidate-{len(ranking)}.yaml"
                path.write_text(recipe.yaml_text, encoding="utf-8")
                if recipe.resolved is not None:
                    self.history.append(StudyEvent(run_id=self.history.run_id, kind="agent recipe",
                                        candidate=key, title=recipe.title), recipe.spec().model_dump_json())  # pm-lint: allow PM007 -- persist the full compiler recipe
                score = self.measure(recipe)
                if ranking and (fixed is not None or score.better_than(ranking[winner].development, self.settings)):
                    winner, best = len(ranking), recipe
                ranking.append(Candidate(title=recipe.title, file=path.name, fingerprint=key, development=score))
                if len(ranking) == 1 and self.settings.controls_percent:
                    checks = self.calibration(training)
        summary = Calibration.measure(checks)
        breakdown = [Calibration.measure(checks, endpoint=name) for name in ("decision", "consequence")]
        for endpoint, aspect in sorted({(check.endpoint, check.aspect) for check in checks}):
            breakdown.append(Calibration.measure(checks, aspect, endpoint))
        save(self.directory / "calibration.json", summary)
        if self.stop.is_set():
            raise asyncio.CancelledError
        save(self.directory / "challenger.json", ranking[winner])
        selected = self.baseline
        verdict = Verdict(outcome="retain", reason="Retained the incumbent on development.")
        selection = None
        if fixed is not None and not winner:
            verdict = Verdict(outcome="inconclusive", reason="The fixed challenger did not complete screening.")
        if winner and not self.split.confirmation:
            verdict = Verdict(outcome="inconclusive", reason="Development only. No fresh confirmation available.")
        elif winner:
            self.expose(confirmation=True)
            self.confirming = True
            score = self.measure(best)
            ranking[winner] = ranking[winner].model_copy(update={"confirmation": score})  # pm-lint: allow PM005 -- attach typed finalist score
            verdict = score.verdict(self.settings)
            if verdict.needs_review:
                count = request_review(self.directory)
                verdict = Verdict(outcome=verdict.outcome, needs_review=True,
                                  reason=f"{verdict.reason} Independent review requested on {count} blind pairs.")
            if verdict.approved and ranking[winner].development.critical:
                verdict = Verdict(outcome="retain", reason="Critical regression during development.")
            if verdict.approved and self.settings.controls_percent:
                issue = calibration_issue(breakdown, self.settings.downstream != "off", self.settings.minimum_coverage)
                if issue:
                    verdict = Verdict(outcome="inconclusive", reason=issue + " See the calibration breakdown in ranking.json.")
            if verdict.approved:
                selected = best
        decision = f"{verdict.outcome.capitalize()}. {verdict.reason}"
        if self.stop.is_set():
            raise asyncio.CancelledError
        export = self.directory / "selected.yaml"
        export.write_text(selected.yaml_text, encoding="utf-8")
        if personal and selected != self.baseline and self.incumbent:
            selection = self.incumbent.propose(selected, self.history.run_id,
                                               export.relative_to(self.source.database.parent).as_posix())
        posts, cost, unknown = self.total_usage()
        route = self.incumbent.serving.connection if self.incumbent else resolve_connection(self.serving)
        judge = resolve_connection(self.review.config)
        home = CharacterHome(self.source.database.parent)
        character = ""
        if not personal and home.character_yaml.is_file():
            character = digest(home.load_character().companion_name.strip().casefold())
        warning = self.incumbent.warning if self.incumbent and personal else "Export only."
        report = Comparison(agent=self.agent, baseline=ranking[0].file, development_winner=ranking[winner].file,
            source_run_id=self.split.source_run_id, character_id=character, outcome=verdict.outcome,
            needs_review=verdict.needs_review, profile_id=digest(route_id(route) + route_id(judge)),
            selected=ranking[winner if selected != self.baseline else 0].file, ranking=ranking, decision=decision,
            model=route.model, reviewer=judge.model, proposer=resolve_connection(self.proposer).model,
            settings=self.settings, warning=(warning + " " + self.split.warning).strip(),
            posts=posts, priced_usd=cost, unpriced=unknown, controls=summary.harmful + summary.equivalent,
            missed_controls=summary.misses, calibration=[summary, *breakdown])
        save(self.directory / "ranking.json", report)
        self.history.append(StudyEvent(run_id=self.history.run_id, kind="agent ranking", title=decision),
                            report.model_dump_json())  # pm-lint: allow PM007 -- persist the ranking for the inspector
        message = f"{decision} {posts} POSTs, USD {cost:.5f} known, {unknown} unpriced. {report.warning}"
        with closing(sqlite3.connect(self.history.path, timeout=30)) as db, db:
            db.execute("""UPDATE ghost_optimizations SET state='completed',message=?,yaml=?,selection=?,total=completed
                          WHERE run_id=?""", (message, selected.yaml_text,
                          selection.model_dump_json() if selection else None, self.history.run_id))  # pm-lint: allow PM007 -- serialize the deployment record for SQLite
