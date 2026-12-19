"""Verify split integrity and a deliberately conflicting development/confirmation ranking."""
from pathlib import Path
import unittest

from pydantic import ValidationError

from simulation.dialogue_replay import DialogueCase, DialogueManifest
from simulation.experience_scoring import ScoredCase, rank_outcomes


class DialogueBatchTests(unittest.TestCase):
    def test_multiple_turns_of_one_conversation_must_share_a_split(self) -> None:
        first = DialogueCase(name="arrival", conversation="train", reserved=False,
                             ghost=Path("train.db"), request=Path("arrival.json"))
        correction = DialogueCase(name="platform-change", conversation="train", reserved=True,
                                  ghost=Path("train.db"), request=Path("correction.json"))
        with self.assertRaisesRegex(ValidationError, "both splits"):
            DialogueManifest(cases=(first, correction))

    def test_reserved_scores_are_reported_and_do_not_pick_the_development_leader(self) -> None:
        outcomes = [
            ScoredCase(recipe="V1", case=1, reserved=False, score=90, gate_failures=()),
            ScoredCase(recipe="V2", case=1, reserved=False, score=75, gate_failures=()),
            ScoredCase(recipe="V2", case=2, reserved=True, score=100, gate_failures=()),
            ScoredCase(recipe="V1", case=2, reserved=True, score=10, gate_failures=()),
        ]
        ranking = rank_outcomes(["V1", "V2"], outcomes)
        self.assertEqual(ranking.development_winner, "V1")
        self.assertEqual([row.confirmation for row in ranking.rankings], [10, 100])
        with self.assertRaisesRegex(ValueError, "every matched checkpoint"):
            rank_outcomes(["V1", "V2"], outcomes[:-1])
