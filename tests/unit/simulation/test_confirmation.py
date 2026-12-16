"""Regression decisions for failed draws, mismatched endpoints and research grouping."""
from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from start_optimizer import arguments, settings_from
from simulation.studies.evaluation.contracts import Control
from simulation.studies.evaluation.controls import Calibration, calibration_issue
from simulation.studies.evaluation.independent import BlindPair, Orientation, preserve_pair, request_review
from simulation.studies.evaluation.review import Packet, Vote, ordered_verdict
from simulation.studies.evaluation.selection import Match, Score
from simulation.studies.settings import OptimizationSettings


def pair(i: int, decision: Vote, effect: Vote | None, *, valid: bool = True,
         previous: bool = True, calls: int | None = 1, original: int = 2,
         scene: str = "", time_only: bool = False) -> Match:
    return Match(case=str(i), window=f"window-{i}", group="" if time_only else scene, scene=scene,
                 seed=i, original="old", candidate="draft", decision=decision, effect=effect,
                 base_valid=previous, valid=valid, calls=calls, original_calls=original,
                 cost=0.1, original_cost=0.05, seconds=5, original_seconds=3,
                 original_completion_tokens=120, completion_tokens=220)


TIE = Vote(preference="tie", structural=True)
A = Vote(preference="A")
B = Vote(preference="B")
UNKNOWN = Vote(preference="unknown")


class Confirmation(unittest.TestCase):
    def test_previously_accepted_faster_exhaustion_cannot_win(self) -> None:
        settings = OptimizationSettings()
        failed = Score.measure([pair(i, TIE, TIE, valid=False, previous=False) for i in range(3)])
        self.assertFalse(failed.better_than(failed, settings))
        self.assertFalse(failed.decision(settings)[0])
        self.assertEqual(failed.failures, 3)
        self.assertEqual(failed.baseline_failures, 3)
        self.assertEqual(failed.quality.coverage, 0)
        self.assertEqual(failed.quality.resolved_groups, 0)
        self.assertEqual(failed.quality.ties, 0)
        self.assertEqual(failed.repairs, failed.baseline_repairs)
        self.assertIsNone(failed.candidate_use.usd_per_usable)
        self.assertTrue(failed.consequence and failed.consequence.unknown == 3)

    def test_only_shared_successes_contribute_to_retry_savings(self) -> None:
        pairs = [pair(i, TIE, TIE, original=1) for i in range(3)]
        pairs.append(pair(3, TIE, TIE, valid=False, previous=False, original=5))
        score = Score.measure(pairs)
        self.assertEqual(score.quality.coverage, 0.75)
        self.assertEqual(score.usable_pairs, 3)
        self.assertEqual(score.retry_pairs, 3)
        self.assertFalse(score.decision(OptimizationSettings())[0])
        self.assertAlmostEqual(score.candidate_use.usd_per_usable or 0, 0.4 / 3)
        self.assertEqual(score.candidate_use.completion_tokens, 880)
        self.assertEqual(score.baseline_use.completion_tokens, 480)

    def test_noncomparable_does_not_replace_a_resolved_group(self) -> None:
        mixed = [pair(i, B, B) for i in range(2)] + [pair(3, B, B, previous=False)]
        score = Score.measure(mixed)
        self.assertEqual(score.quality.resolved_groups, 2)
        self.assertFalse(score.decision(OptimizationSettings(minimum_coverage=0.5))[0])
        self.assertFalse(Score.measure([pair(i, TIE, TIE, calls=None) for i in range(3)]).decision(OptimizationSettings())[0])

    def test_opposed_endpoints_never_select_in_either_order(self) -> None:
        for first, second in [(A, B), (B, A)]:
            score = Score.measure([pair(i, first, second) for i in range(4)])
            verdict = score.verdict(OptimizationSettings())
            self.assertEqual(verdict.outcome, "inconclusive")
            self.assertTrue(verdict.needs_review)
            self.assertFalse(verdict.approved)
        disjoint = [pair(i, A, TIE) for i in range(2)] + [pair(i, TIE, B) for i in range(2, 4)]
        self.assertTrue(Score.measure(disjoint).verdict(OptimizationSettings()).needs_review)

    def test_failures_and_unmeasured_consumers_remain_in_coverage(self) -> None:
        pairs = [pair(i, TIE, B) for i in range(3)]
        self.assertTrue(Score.measure(pairs).decision(OptimizationSettings())[0])
        self.assertFalse(Score.measure([*pairs, pair(4, B, B, valid=False)]).decision(OptimizationSettings())[0])
        score = Score.measure([*pairs, pair(5, B, None), pair(6, B, UNKNOWN)])
        self.assertTrue(score.consequence and score.consequence.coverage == 0.6)
        self.assertFalse(score.decision(OptimizationSettings())[0])
        self.assertFalse(Score.measure([pair(i, B, None) for i in range(3)]).decision(OptimizationSettings())[0])

    def test_unresolved_advantages_cannot_decide_either_endpoint(self) -> None:
        ties = [pair(i, TIE, TIE, original=1) for i in range(4)]
        retry = Score.measure([*ties, pair(4, UNKNOWN, UNKNOWN, original=4)])
        self.assertEqual(retry.retry_pairs, 4)
        self.assertFalse(retry.verdict(OptimizationSettings()).approved)
        different = Score.measure([*ties, pair(5, B, UNKNOWN), pair(6, B, UNKNOWN),
                                   pair(7, UNKNOWN, B), pair(8, UNKNOWN, B)])
        self.assertEqual(different.quality.coverage, 0.5)
        self.assertEqual(different.quality.wins, 0)
        self.assertFalse(different.verdict(OptimizationSettings()).approved)

    def test_critical_disagreement_is_reviewed_even_when_averages_cancel(self) -> None:
        result = Score.measure([pair(0, B, Vote(preference="A", critical=True)),
                                pair(1, B, B), pair(2, B, TIE)])
        verdict = result.verdict(OptimizationSettings())
        self.assertEqual(verdict.outcome, "retain")
        self.assertTrue(verdict.needs_review)

    def test_split_critical_objection_triggers_review_without_quality_credit(self) -> None:
        dispute = Vote(preference="unknown", critical=True, disagreement=True, draws=("A", "tie"))
        for decision, effect in [(B, dispute), (dispute, B)]:
            score = Score.measure([pair(0, decision, effect), pair(1, B, B), pair(2, B, B), pair(3, B, B)])
            self.assertEqual(score.quality.coverage, 0.75)
            self.assertEqual(score.quality.wins, 3)
            verdict = score.verdict(OptimizationSettings())
            self.assertTrue(verdict.needs_review)
            self.assertFalse(verdict.approved)

    def test_a_persistent_left_bias_has_no_casting_vote(self) -> None:
        self.assertEqual(ordered_verdict(["A", "B"]), "unknown")
        self.assertEqual(ordered_verdict(["A", "B", "A"]), "unknown")
        self.assertEqual(ordered_verdict(["B", "B"]), "B")
        self.assertEqual(ordered_verdict(["unknown", "tie"]), "unknown")

    def test_one_scene_with_many_windows_is_one_research_group(self) -> None:
        settings = OptimizationSettings(mode="research")
        one = Score.measure([pair(i, B, B, scene="lake") for i in range(12)])
        self.assertEqual((one.windows, one.scenes, one.quality.groups), (12, 1, 1))
        self.assertFalse(one.decision(settings)[0])
        invalid = Score.measure([pair(i, B, B, scene="lake", time_only=True) for i in range(12)])
        self.assertFalse(invalid.decision(settings)[0])
        multi = Score.measure([pair(i, B, B, scene="lake") for i in range(12)]
                              + [pair(12, A, A, scene="road"), pair(13, A, A, scene="orchard")])
        self.assertAlmostEqual(multi.quality.margin, -1 / 3)
        self.assertFalse(multi.decision(settings)[0])
        clean = Score.measure([pair(i, B, B, scene=f"day-{i}") for i in range(3)])
        self.assertTrue(clean.decision(settings)[0])

    def test_wrong_effect_grade_cannot_hide_behind_decision_controls(self) -> None:
        receipts = [Control(endpoint="decision", aspect="grounding", kind="harmful", verified=True, reason="caught"),
                    Control(endpoint="consequence", aspect="grounding", kind="harmful", verified=True, reason="miss", missed=True),
                    Control(endpoint="consequence", aspect="grounding", kind="harmful", verified=False, reason="skip")]
        results = [Calibration.measure(receipts, endpoint=endpoint) for endpoint in ("decision", "consequence")]
        self.assertFalse(calibration_issue(results, False))
        self.assertIn("consequence", calibration_issue(results, True))
        self.assertEqual((results[1].caught, results[1].misses, results[1].skipped), (0, 1, 1))

    def test_many_abstentions_cannot_pass_on_a_single_detected_fault(self) -> None:
        caught = Control(kind="harmful", verified=True, reason="caught", aspect="grounding")
        abstained = Control(kind="harmful", verified=True, reason="missing", aspect="grounding", unresolved=True)
        result = Calibration.measure([caught] + [abstained] * 9, endpoint="decision")
        self.assertIn("1/10", calibration_issue([result], False))

    def test_blind_packets_share_orientation_without_an_answer_key(self) -> None:
        decision = Packet(task="cycle_event_triage", source="The speaker is quiet.", left="wait", right="go")
        effect = Packet(task=decision.task, source=decision.source, left="held", right="sent", effect=True)
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            folder = root / "confirmation" / "secret-identity"
            preserve_pair(folder, decision, effect)
            self.assertFalse((root / "independent-review").exists())
            key = Orientation.model_validate_json((folder / "orientation.json").read_bytes())
            self.assertEqual(request_review(root), 1)
            packet, = (root / "independent-review").iterdir()
            self.assertEqual(packet.stem, key.packet)
            self.assertNotIn("secret-identity", packet.read_text(encoding="utf-8"))
            anonymous = BlindPair.model_validate_json(packet.read_bytes())
            expected = ("wait", "held") if key.incumbent == "left" else ("go", "sent")
            self.assertEqual((anonymous.decision.left, anonymous.consequence.left), expected)

    def test_cli_preselection_and_work_estimate(self) -> None:
        argv = ["--mode", "research", "--research-variant", "1", "--home", "new", "--evaluation", "deep"]
        settings = settings_from(arguments(argv).parse_args(argv))
        self.assertEqual(settings.mode, "research")
        self.assertEqual(settings.search_rounds, 0)
        estimate = settings.estimate(10, 4, editable=True, contextual=True, deterministic=False, authored=3)
        self.assertEqual(estimate.candidates, 2)
        self.assertEqual(estimate.proposals, 0)
        self.assertEqual(OptimizationSettings.preset("deep").mode, "personal")
