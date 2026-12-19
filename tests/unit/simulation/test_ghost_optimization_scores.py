"""Deterministic checks on how replay evidence can displace an incumbent."""

import unittest
from typing import Literal

from simulation.ghost_trials import AgreementItem, CandidateRating, ReplayMetrics, ReplaySample, ReviewDecision
from workflows.main_cognition.schemas import TriageItem


def replay(expected: Literal["Moderate", "Critical"], category: str, *, valid: bool = True,
           calls: int = 1, omitted_claims: tuple[str, ...] = ()) -> ReplaySample:
    original = TriageItem(knoxel_id=1, category="Critical")
    answer = TriageItem(knoxel_id=1, category=category)
    review = ReviewDecision(category=expected, workflow_name=None, body_operation=None, reason="Review of the premise.")
    item = AgreementItem(observed=original, replay=answer, matches=valid and category == original.category, review=review)
    return ReplaySample(source_record=1, source_commit="commit", source_build="original", source_attempt="source-call",
        source_valid=True, source_diagnostic=None, replay_build="replay", replay_attempt="replay-call", source_text="Question",
        agreement=float(bool(item.matches)), items=(item,), valid=valid, input_tokens=100*calls, estimated_tokens=100,
        elapsed_seconds=1, rejection=None if valid else "Invalid output", model_calls=calls, total_tokens=200*calls,
        omitted_claims=omitted_claims, retained_claims=0, embedding_calls=0, embedding_input_tokens=0)


class ReplayScoringTests(unittest.TestCase):
    def test_copied_historical_hold_cannot_beat_reviewed_decision_on_cost(self) -> None:
        corrected = ReplayMetrics.measure([replay("Moderate", "Moderate", calls=3)])
        copied = ReplayMetrics.measure([replay("Moderate", "Critical")])
        self.assertEqual((copied.agreement, corrected.agreement), (1.0, 0.0))
        self.assertEqual((copied.unnecessary_holds, corrected.unnecessary_holds), (1, 0))
        self.assertFalse(copied.improves(corrected))
        self.assertTrue(corrected.improves(copied))

    def test_more_abstentions_cannot_make_up_for_a_missed_hold(self) -> None:
        old = ReplayMetrics.measure([replay("Moderate", "Critical"), replay("Critical", "Critical")])
        new = ReplayMetrics.measure([replay("Moderate", "Moderate"), replay("Critical", "Moderate")])
        self.assertEqual(new.review_hold_agreement, old.review_hold_agreement)
        self.assertFalse(new.preserves_decisions(old))
        self.assertEqual(new.review_positive_dispatches, 0)
        self.assertEqual(new.review_dispatch_agreement, 1)

    def test_discarded_claims_and_fallbacks_are_visible_to_selection(self) -> None:
        clean = ReplayMetrics.measure([replay("Moderate", "Moderate", calls=3)])
        dropped = ReplayMetrics.measure([replay("Moderate", "Moderate", omitted_claims=("unsupported quote",))])
        invalid = ReplayMetrics.measure([replay("Moderate", "Moderate", valid=False)])
        self.assertEqual((dropped.valid_samples, dropped.clean_samples, dropped.omitted_claims), (1, 0, 1))
        self.assertFalse(dropped.improves(clean))
        self.assertEqual((invalid.review_category_agreement, invalid.first_pass_samples), (0, 0))

    def test_historical_scorecards_have_no_reviewer_measurement(self) -> None:
        archived = CandidateRating(candidate="v1", agreement=1, valid_samples=4, samples=4, mean_input_tokens=160)
        self.assertIsNone(archived.review_category_agreement)
        self.assertIsNone(archived.model_calls)
        self.assertIsNone(archived.confirmation)
