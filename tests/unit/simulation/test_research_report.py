"""Exercise the offline report with serialized optimizer verdicts and real score aggregation."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from simulation.studies.evaluation.contracts import digest, save
from simulation.studies.evaluation.review import Vote
from simulation.studies.evaluation.selection import Match, Score
from simulation.studies.research_report import summarize
from simulation.studies.search import Candidate, Comparison
from simulation.studies.settings import OptimizationSettings
from simulation.studies.targets import StudyAgent


def ranking(source: str, companion: str, decision: Vote, effect: Vote | None,
            *, phase: OptimizationSettings | None = None, fresh: bool = True) -> Comparison:
    settings = phase or OptimizationSettings(mode="research", controls_percent=0)
    draws = [Match(case=str(i), group=str(i), scene=str(i), window=str(i), seed=1, decision=decision, effect=effect,
                   original="before", candidate="after", original_calls=1, calls=1, valid=True, base_valid=True,
                   seconds=7, original_seconds=5) for i in range(3)]
    result = Score.measure(draws)
    verdict = result.verdict(settings)
    base = Candidate(title="private title", file="base.yaml", fingerprint=digest("base"), development=result)
    challenger = Candidate(title="alternative", file="draft.yaml", fingerprint=digest("draft"),
                           development=result, confirmation=result if fresh else None)
    return Comparison(agent=StudyAgent.Binder, baseline=base.file, development_winner=challenger.file,
                      source_run_id=source, character_id=digest(companion), profile_id="local profile",
                      model="local", reviewer="judge", proposer="swarm", settings=settings,
                      outcome=verdict.outcome, needs_review=verdict.needs_review, ranking=[base, challenger],
                      selected=challenger.file if verdict.approved else base.file, decision="private details",
                      warning="", posts=0, priced_usd=0, unpriced=0, controls=0, missed_controls=0, calibration=[])


class ResearchReportTests(unittest.TestCase):
    def summaries(self, reports: list[Comparison]) -> str:
        with TemporaryDirectory() as directory:
            paths: list[Path] = []
            for index, report in enumerate(reports):
                path = Path(directory) / f"private-{index}.json"
                save(path, report)
                paths.append(path)
            return summarize(paths)

    def test_equal_character_weights_preserve_a_regression_and_veto(self) -> None:
        win = Vote(preference="B")
        loss = Vote(preference="A", critical=True)
        text = self.summaries([ranking("run 1", "one", win, win), ranking("run 2", "one", win, win),
                               ranking("run 3", "two", loss, loss)])
        self.assertIn("2/2 measured", text)
        self.assertIn("decision +0.000 | effect +0.000", text)
        self.assertIn("decision regression", text)
        self.assertIn("effect regression", text)
        self.assertIn("VETO", text)
        self.assertNotIn("private", text)
        self.assertNotIn("run 1", text)
        self.assertNotIn("local profile", text)

    def test_incompatible_profiles_recipes_and_settings_never_pool(self) -> None:
        win = Vote(preference="B")
        row = ranking("1", "one", win, win)
        other = ranking("2", "two", win, win)
        for alternate in (
            other.model_copy(update={"agent": StudyAgent.Claim}),  # pm-lint: allow PM005 -- change one typed condition
            other.model_copy(update={"profile_id": "different"}),  # pm-lint: allow PM005 -- change one typed condition
            other.model_copy(update={"model": "new"}),  # pm-lint: allow PM005 -- change one typed condition
            other.model_copy(update={"reviewer": "new"}),  # pm-lint: allow PM005 -- change one typed condition
            ranking("2", "two", win, win, phase=OptimizationSettings(mode="research", repeats=2)),
        ):
            self.assertEqual(self.summaries([row, alternate]).count("Insufficient characters"), 2)
        for index in (0, 1):
            changed = other.model_copy(deep=True)
            changed.ranking[index] = changed.ranking[index].model_copy(update={"fingerprint": digest("changed")})  # pm-lint: allow PM005 -- one recipe
            self.assertEqual(self.summaries([row, changed]).count("Insufficient characters"), 2)

    def test_preregistered_and_post_selection_comparisons_stay_separate(self) -> None:
        win = Vote(preference="B")
        settings = OptimizationSettings(mode="research", research_variant=1, controls_percent=0)
        text = self.summaries([ranking("1", "one", win, win), ranking("2", "two", win, win, phase=settings)])
        self.assertIn("Development-selected", text)
        self.assertIn("Pre-registered authored variant 1", text)
        self.assertEqual(text.count("Insufficient characters"), 2)

    def test_duplicate_paths_do_not_vote_twice_and_conflicting_repeats_are_quarantined(self) -> None:
        win = Vote(preference="B")
        loss = Vote(preference="A")
        row = ranking("source", "one", win, win)
        duplicate = self.summaries([row, row])
        self.assertIn("duplicate of input #1", duplicate)
        self.assertIn("Insufficient characters", duplicate)
        self.assertEqual(duplicate.count("3 scenes"), 1)
        conflicting = self.summaries([row, ranking("source", "other", loss, loss)])
        self.assertIn("No comparable", conflicting)
        self.assertEqual(conflicting.count("conflicting reports"), 2)

    def test_unavailable_confirmations_and_personal_studies_cannot_supply_votes(self) -> None:
        win = Vote(preference="B")
        text = self.summaries([ranking("one", "one", win, win, phase=OptimizationSettings()),
                               ranking("two", "two", win, win, fresh=False), ranking("", "missing", win, win),
                               ranking("three", "three", win, None)])
        self.assertIn("personal tuning", text)
        self.assertIn("missing scene confirmation", text)
        self.assertIn("missing source", text)
        self.assertIn("effect missing", text)
        self.assertIn("0/1 measured", text)
        self.assertNotIn("decision +0.000", text)

    def test_opposing_signs_and_missing_coverage_remain_visible(self) -> None:
        win = Vote(preference="B")
        loss = Vote(preference="A")
        text = self.summaries([ranking("one", "one", win, loss),
                               ranking("two", "two", win, Vote(preference="unknown"))])
        self.assertIn("independent review required", text)
        self.assertIn("3 unresolved", text)
        self.assertIn("1/2 measured", text)
        self.assertIn("Insufficient characters", text)
