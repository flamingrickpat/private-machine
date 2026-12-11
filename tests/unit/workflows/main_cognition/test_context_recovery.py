"""Exercise the exact displayed-memory grant and distinguish quiet from incomplete output."""
from __future__ import annotations

import unittest

from pydantic import ValidationError

from workflows.main_cognition.phases.memory_selection import RecallAnswer, RecallGrant
from workflows.main_cognition.schemas import ContextResult, MemoryCandidate


class RecallCandidateTests(unittest.TestCase):
    def setUp(self) -> None:
        self.candidate = MemoryCandidate(knoxel_id=15342, text="Evidence: [15368] dialogue about a body.")
        self.grant = RecallGrant(memories={"M2": self.candidate}, goals={}, reports={}, subjects=frozenset(), claims={})

    def test_only_the_fitted_label_selects_the_original_record(self) -> None:
        for label in ("15368", "M1", "H1", "E1"):
            with self.subTest(label=label), self.assertRaises(ValidationError):
                RecallAnswer.model_validate({"memory_labels":[label], "goal_labels":[], "belief_updates":[]}, context=self.grant)
        answer = RecallAnswer.model_validate_json('{"memory_labels":["M2"],"goal_labels":[],"belief_updates":[]}', context=self.grant)
        resolved = answer.resolve(self.grant)
        self.assertEqual(resolved.candidate_ids, [15342])
        self.assertEqual(resolved.memories, [self.candidate.text])

    def test_an_explicit_empty_answer_is_distinct_from_an_omitted_judgment(self) -> None:
        with self.assertRaises(ValidationError):
            RecallAnswer.model_validate_json('{"goal_labels":[],"belief_updates":[]}', context=self.grant)
        answer = RecallAnswer.model_validate_json('{"memory_labels":[],"goal_labels":[],"belief_updates":[]}', context=self.grant)
        self.assertEqual(answer.resolve(self.grant), ContextResult())

    def test_an_earlier_checkpoint_still_deserializes(self) -> None:
        self.assertEqual(ContextResult.model_validate_json('{"candidate_ids":[15342]}').candidate_ids, [15342])
