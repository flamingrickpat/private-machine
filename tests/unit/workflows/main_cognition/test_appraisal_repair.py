"""One bad measurement must leave the character's other judgments alone."""
from __future__ import annotations

import unittest

from pydantic import ValidationError

from pm.llm.structured import JsonOutputError, parse_response
from workflows.main_cognition.phases.appraisal_repair import CorrectionRequest, MeasurementPatch, Repairs
from workflows.main_cognition.phases.model import phase_prompts
from workflows.main_cognition.schemas import AppraisalDraft, AppraisalResult


class AppraisalRepairTests(unittest.TestCase):
    def setUp(self) -> None:
        self.draft = parse_response(
            '{"feeling":"That helped.","appraisal":{"goal_congruence":0.55,"attractor_distance":-0.3,'
            '"control_self":0.1,"perceived_warmth":0.8},"emotion_delta":{"fear":-0.3},'
            '"need_delta":{"connection":-0.2},"expectation_error":-0.4,'
            '"reasoning":"The request was answered.","evidence_ids":[42]}', AppraisalDraft)
        self.bad = Repairs.required(self.draft)
        self.kept = self.bad.retain(self.draft)
        self.request = CorrectionRequest(accepted=self.kept, rejected=self.bad.targets())

    def test_distance_correction_preserves_the_original_positive_judgment(self) -> None:
        patch = parse_response('{"appraisal":{"attractor_distance":0.1}}', MeasurementPatch,
                               validation_context=self.request)
        result = patch.apply(self.kept)
        self.assertEqual(result.general().attractor_distance, 0.1)
        self.assertEqual(result.general().goal_congruence, 0.55)
        self.assertEqual(result.general().control_self, 0.1)
        self.assertEqual(result.social().perceived_warmth, 0.8)
        self.assertEqual(result.emotion_delta, self.draft.emotion_delta)
        self.assertFalse(result.need_delta, "Ordinary repair cannot introduce needs changes.")
        self.assertEqual(result.expectation_error, -0.4)
        self.assertEqual(result.evidence_ids, [42])
        self.assertEqual(result.feeling, self.draft.feeling)
        self.assertEqual(result.reasoning, self.draft.reasoning)

    def test_partial_or_overwriting_answers_cannot_be_applied(self) -> None:
        for response in ('{}', '{"appraisal":{}}', '{"appraisal":{"attractor_distance":-0.3}}',
                         '{"appraisal":{"attractor_distance":0.4,"goal_congruence":-0.4}}',
                         '{"appraisal":{"novelty":0.4}}'):
            with self.subTest(response=response), self.assertRaises((JsonOutputError, ValidationError)):
                parse_response(response, MeasurementPatch, validation_context=self.request)

    def test_no_remaining_budget_keeps_all_valid_measurements(self) -> None:
        self.assertNotIn("attractor_distance", self.kept.appraisal)
        self.assertEqual(self.kept.general().goal_congruence, 0.55)
        self.assertEqual(self.kept.social().perceived_warmth, 0.8)
        with self.assertRaises(ValidationError):
            AppraisalResult.model_validate_json(self.draft.model_dump_json())  # pm-lint: allow PM007 -- strict wire check

    def test_unknown_names_do_not_trigger_guessing_or_erase_siblings(self) -> None:
        draft = parse_response('{"appraisal":{"expectation_error":0.6,"salience":0.9},'
                               '"expectation_error":0.2,"emotion_delta":{"restlessness":0.5,"joy":0.4},'
                               '"need_delta":{"closeness_need":0.2,"invalid":0.7}}', AppraisalDraft)
        errors = Repairs.required(draft)
        self.assertFalse(errors.targets())
        kept = errors.retain(draft)
        self.assertEqual(list(kept.appraisal.items()), [("salience", 0.9)])
        self.assertEqual(list(kept.emotion_delta.items()), [("joy", 0.4)])
        self.assertFalse(kept.need_delta, "Only the needs specialist owns these changes.")
        self.assertEqual(kept.expectation_error, 0.2)

    def test_unsigned_social_and_general_levels_can_be_repaired_together(self) -> None:
        draft = parse_response('{"appraisal":{"goal_congruence":-1,"fairness":1.1,"control_self":-0.2}}',
                               AppraisalDraft)
        bad = Repairs.required(draft)
        request = CorrectionRequest(accepted=bad.retain(draft), rejected=bad.targets())
        patch = parse_response('{"appraisal":{"fairness":1,"control_self":0}}', MeasurementPatch,
                               validation_context=request)
        final = patch.apply(request.accepted)
        self.assertEqual(final.general().goal_congruence, -1.0)
        self.assertEqual(final.social().fairness, 1.0)
        self.assertEqual(final.general().control_self, 0.0)

    def test_prompt_lists_the_bounds_of_each_allowed_level(self) -> None:
        template = phase_prompts("appraise").user_template
        self.assertIn('"goal_congruence" [-1, 1]', template)
        self.assertIn('"romantic_interest" [-1, 1]', template)
        for key in ("control_self", "pattern_fit", "attractor_distance", "repulsor_distance", "fairness"):
            self.assertIn(f'"{key}" [0, 1]', template)
