"""Personal history, calibrated pair ordering and the manual activation gate."""
from __future__ import annotations

from contextlib import closing
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from time import time
import unittest

from pm.llm.compiler_exchange import StudyPostBudget
from simulation.studies.context_search import alternatives
from simulation.studies.contracts import StudyCase
from simulation.studies.evaluation.controls import Calibration, change
from simulation.studies.evaluation.contracts import Control, Mutation
from simulation.studies.gepa_search import reusable
from simulation.studies.evaluation.review import Opinion, Vote, without_layout
from simulation.studies.evaluation.selection import Match, Score
from simulation.studies.sampling import Decision, partition
from simulation.studies.settings import OptimizationSettings
from simulation.studies.targets import StudyAgent


def row(index: int, group: int, *, exposed: bool = False) -> Decision:
    return Decision(case=StudyCase(key=str(index), group="one conversation"), at=float(index),
                    window=str(group), identity=str(index), exposed=exposed)


def match(index: int, vote: Vote, *, calls: int = 1, effect: Vote | None = None,
          group: str | None = None, valid: bool = True) -> Match:
    return Match(case=str(index), window=group or str(index), seed=42, original="old", candidate="new",
                 decision=vote, effect=effect, original_calls=2, calls=calls, valid=valid, base_valid=True, seconds=3.0)


class HistoryTests(unittest.TestCase):
    def test_one_conversation_many_decisions(self) -> None:
        captures = [row(i, i // 2) for i in range(160)]
        split = partition(captures, OptimizationSettings())
        self.assertEqual(len(split.cases), 24)
        self.assertEqual(len(split.confirmation), 5)
        self.assertGreaterEqual(len({r.window for r in split.confirmation}), 3)
        self.assertFalse({r.window for r in split.confirmation} & {r.window for r in split.development})
        self.assertGreater(min(r.at or 0 for r in split.confirmation), max(r.at or 0 for r in split.development))
        self.assertLess(min(r.at or 0 for r in split.development), 20)

    def test_exposed_sibling_excludes_the_whole_window(self) -> None:
        captures = [row(i, i // 2, exposed=i == 19) for i in range(20)]
        split = partition(captures, OptimizationSettings())
        self.assertEqual({r.window for r in split.confirmation}, {"8"})
        self.assertNotIn("9", {r.window for r in split.development})

    def test_sibling_crossing_the_time_boundary_purges_overlap(self) -> None:
        newest = row(9, 9).model_copy(update={"earliest": 5.0})  # pm-lint: allow PM005 -- change one typed test condition
        split = partition([row(i, i) for i in range(9)] + [newest], OptimizationSettings())
        self.assertTrue(split.development and split.confirmation)
        self.assertTrue(all((r.at or 0) < 5 for r in split.development))

    def test_no_empty_training_slice_when_a_long_invocation_spans_all_evidence(self) -> None:
        newest = Decision(case=StudyCase(key="9"), at=9, identity="9", window="9", earliest=1)
        split = partition([row(i, i) for i in range(1, 9)] + [newest], OptimizationSettings())
        self.assertEqual(len(split.development), 9)
        self.assertFalse(split.confirmation)

    def test_no_safe_confirmation(self) -> None:
        for inputs in ([row(i, 1) for i in range(20)], [row(i, i, exposed=True) for i in range(20)]):
            split = partition(inputs, OptimizationSettings())
            self.assertFalse(split.confirmation)
            self.assertEqual(len(split.development), 20)

    def test_declared_domains_and_presets(self) -> None:
        self.assertEqual(OptimizationSettings.preset("balanced"), OptimizationSettings())
        self.assertEqual(OptimizationSettings.preset("deep").finalist_repeats, 3)
        self.assertEqual(OptimizationSettings.preset("fast").evidence, "off")
        for agent in StudyAgent:
            base = agent.target().recipes()[0]
            options = alternatives(base, 5)
            self.assertLessEqual(len(options), 5)
            for option in options:
                self.assertEqual(option.spec().instructions, base.spec().instructions)
                self.assertNotEqual(base.fingerprint(), option.fingerprint())
                self.assertEqual(option.spec().layout, base.spec().layout)

    def test_bill_without_a_monetary_ceiling(self) -> None:
        with TemporaryDirectory() as temp:
            path = Path(temp) / "budget.db"
            budget = StudyPostBudget(path, "test", 2, time() + 120)
            first = budget.reserve("chat", None)
            budget.settle(first, b'{"usage":{"cost":0.012}}')
            second = budget.reserve("embedding", None)
            budget.settle(second, b'{"usage":{}}')
            with self.assertRaises(TimeoutError):
                budget.reserve("chat", None)
            with closing(sqlite3.connect(path)) as db:
                self.assertEqual(db.execute("SELECT count(*) FROM compiler_study_posts").fetchone()[0], 2)
                self.assertEqual(db.execute("SELECT reported_usd FROM compiler_study_charges").fetchall(), [(0.012,)])


class ReviewTests(unittest.TestCase):
    def test_equivalent_answers_and_significant_spaces(self) -> None:
        self.assertEqual(without_layout('{"a": 1, "b": "a  b"}'), without_layout('{"b":"a  b","a":1}'))
        self.assertNotEqual(without_layout('{"a":"a  b"}'), without_layout('{"a":"a b"}'))
        self.assertNotEqual(without_layout('{"a":2,"a":3}'), without_layout('{"a":3}'))

    def test_validate_vote_before_unblinding(self) -> None:
        vote = Opinion(difference="speaker", quote="Pat chose", reasoning="Decision assigned to the wrong speaker.",
                       preference="B", flawed="A", aspect="attribution", critical=True)
        self.assertEqual(vote.accepted("Pat chose today", True), "A")
        self.assertEqual(vote.accepted("Pat chose today", False), "B")
        self.assertEqual(vote.accepted("Lee chose today", False), "unknown")
        self.assertEqual(vote.model_copy(update={"flawed": "B"}).accepted("Pat chose", False), "unknown")  # pm-lint: allow PM005 -- change one typed test condition

    def test_damage_changes_only_the_intended_span(self) -> None:
        edit = Mutation(aspect="grounding", original="sister", replacement="friend", defect="wrong author")
        self.assertEqual(change("my sister", edit), "my friend")
        with self.assertRaises(ValueError):
            change("sister or sister", edit)

    def test_no_case_names_in_proposals(self) -> None:
        self.assertFalse(reusable("Always ask Jesse instead.", '{"speaker":"Jesse"}'))
        self.assertTrue(reusable("Ask the speaker about ambiguous statements.", '{"speaker":"Jesse"}'))

    def test_unknowns_and_skips_cannot_count_as_success_or_failure(self) -> None:
        control = Control(kind="harmful", verified=True, aspect="grounding", reason="case")
        checks = [control, control.model_copy(update={"unresolved": True}),  # pm-lint: allow PM005 -- change one typed test condition
                  control.model_copy(update={"missed": True}),  # pm-lint: allow PM005 -- change one typed test condition
                  control.model_copy(update={"verified": False}),  # pm-lint: allow PM005 -- change one typed test condition
                  Control(kind="equivalent", verified=True, aspect="layout", reason="case", false_alarm=True)]
        summary = Calibration.measure(checks)
        self.assertEqual((summary.harmful, summary.caught, summary.misses, summary.unresolved), (3, 1, 1, 1))
        self.assertEqual((summary.skipped, summary.equivalent, summary.false_alarms), (1, 1, 1))
        self.assertEqual(Calibration.measure(checks, "grounding").equivalent, 0)

    def test_only_resolved_windows_count_toward_confirmation(self) -> None:
        votes = [match(i, Vote(preference="B"), group=str(i % 2)) for i in range(10)]
        score = Score.measure([*votes, match(99, Vote(preference="unknown"))])
        self.assertGreater(score.quality.coverage, 0.75)
        self.assertFalse(score.decision(OptimizationSettings())[0])

    def test_coverage_and_critical_gates(self) -> None:
        win = Vote(preference="B")
        settings = OptimizationSettings(downstream="off")
        matches = [match(i, win) for i in range(3)]
        self.assertTrue(Score.measure(matches).decision(settings)[0])
        self.assertFalse(Score.measure(matches[:2]).decision(settings)[0])
        self.assertFalse(Score.measure([*matches, match(4, win, valid=False)]).decision(settings)[0])
        missing = [match(i, Vote(preference="unknown")) for i in range(5, 7)]
        self.assertFalse(Score.measure(matches + missing).decision(settings)[0])
        veto = match(4, Vote(preference="A", critical=True))
        self.assertFalse(Score.measure([*matches, veto]).decision(settings)[0])

    def test_earlier_repetitions_do_not_outvote_other_groups(self) -> None:
        single = [match(1, Vote(preference="B")) for _ in range(12)]
        more = [match(2, Vote(preference="A")), match(3, Vote(preference="A"))]
        score = Score.measure(single + more)
        self.assertAlmostEqual(score.quality.margin, -1 / 3)
        self.assertFalse(score.decision(OptimizationSettings())[0])

    def test_immediate_effect_precedes_raw_quality(self) -> None:
        matches = [match(i, Vote(preference="B"), effect=Vote(preference="A")) for i in range(4)]
        self.assertFalse(Score.measure(matches).decision(OptimizationSettings())[0])

    def test_equal_quality_prefers_fewer_retries(self) -> None:
        for calls, expected in [(1, True), (2, False), (3, False)]:
            matches = [match(i, Vote(preference="tie"), calls=calls) for i in range(4)]
            self.assertEqual(Score.measure(matches).decision(OptimizationSettings(downstream="off"))[0], expected)
