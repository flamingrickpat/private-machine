"""Check affect through real appraisal, storage and rendering boundaries."""

from __future__ import annotations

import unittest
from datetime import datetime

from pm.constants import AFFECT_DIRECT_DELTA_GAIN
from pm.context_render.prompt import RenderSettings
from pm.context_render.story import RecordView
from pm.records.codelet_records import CodeletPercept
from pm.records.enums import FeatureType
from pm.records.mental_state import (
    FullMentalState,
    StateNeeds,
    StateRelationship,
    derive_expression,
    features_to_history,
)
from workflows.inner_thought.prompt_selection import private_frame
from workflows.inner_thought.schemas import InnerRequest
from workflows.inner_thought.stages.nominate.steps import (
    load_prompts,
    render_nomination,
)
from workflows.main_cognition.affect import (
    appraise_state,
    describe_mental_state,
    percept_affect,
)
from workflows.main_cognition.cycle_work import CycleRequest
from workflows.main_cognition.phases import appraise, intake
from workflows.main_cognition.phases.appraisal_repair import Repairs
from workflows.main_cognition.schemas import AppraisalDraft, AppraisalResult, Stimulus


def partner_request() -> CycleRequest:
    event = Stimulus(knoxel_id=41, source="user_input", kind="user.input", text="I'm here.", entity_id=3)
    record = RecordView(record_id=41, kind="Feature", source="Nia", content=event.text,
                        record_class="Feature", feature_type=FeatureType.Dialogue.value)
    records = {41: record}
    return CycleRequest(companion_name="Moss", user_name="Nia", user_entity_id=3, self_entity_id=2,
                        stimuli=[event], records=records, observed_stimulus_ids=[41])  # pm-lint: allow PM005 -- frozen record index by ID


class EmotionFormulaTests(unittest.TestCase):
    def test_safety_and_closeness_cannot_supply_a_romantic_or_intimate_cue(self) -> None:
        state = FullMentalState(state_needs=StateNeeds(connection=0.1, closeness_need=0.9))
        friendly = {
            "perceived_warmth": 1.0, "trust_cues": 1.0, "perceived_intimacy": 1.0,
            "certainty": 1.0, "goal_congruence": 0.8, "novelty": 0.3,
        }
        answer = AppraisalResult(evidence_ids=[41], appraisal=friendly)  # pm-lint: allow PM005 -- named appraisal axes
        for _ in range(20):
            state, _ = appraise_state(state, answer, entity_id=3)
        assert state.state_relationship is not None
        self.assertGreater(state.state_relationship.affection, 0)
        self.assertGreater(state.state_relationship.privacy_trust, 0)
        self.assertEqual(state.state_relationship.romantic_affection, 0)
        self.assertEqual(state.state_emotions.intimacy_arousal, 0)
        self.assertEqual(state.state_emotions.relief, 0)
        self.assertEqual(state.state_needs.loneliness, 0.9)
        self.assertNotIn("loneliness", StateNeeds.get_vector_positions())

    def test_interest_is_signed_sparse_and_requires_a_new_observation_of_this_partner(self) -> None:
        draft = AppraisalDraft.model_validate_json('{"evidence_ids":[41],"appraisal":{"romantic_interest":-0.5}}')
        repair = Repairs.required(draft)
        self.assertFalse(repair.levels)
        answer = repair.retain(draft)
        request = partner_request()
        observed = appraise.update_affect(intake.start(request), answer)
        self.assertLess(observed.delta_vec[604], 0)
        self.assertEqual(observed.delta_vec[61], 0)
        self.assertEqual(observed.delta_vec[440], 0)
        vector = observed.appraisal_state.to_list()
        self.assertEqual(len(vector), 1024)
        self.assertEqual(FullMentalState.init_from_list(vector).appraisal_social.romantic_interest, -0.5)
        request.appraised_partner_input_ids = [41]
        self.assertEqual(appraise.update_affect(intake.start(request), answer).delta_vec[604], 0)
        existing = StateRelationship.model_validate_json('{"entity_id":3,"romantic_affection":0.6}')
        current = FullMentalState(state_relationship=existing)
        for value, expected in ((None, 0.6), (0.0, 0.0), (0.8, 0.8)):
            judgment = AppraisalResult(evidence_ids=[41])
            judgment.appraisal["perceived_warmth"] = 1.0
            if value is not None:
                judgment.appraisal["romantic_interest"] = value
            result, _ = appraise_state(current, judgment, entity_id=3)
            assert result.state_relationship is not None
            self.assertEqual(result.state_relationship.romantic_affection, expected)
            self.assertEqual(result.state_emotions.intimacy_arousal, 0)

    def test_brief_response_requires_current_evidence_and_percepts_cannot_refresh_it(self) -> None:
        responses = {"intimacy_arousal": 0.4, "relief": 0.6}
        answer = AppraisalResult(evidence_ids=[39], emotion_delta=responses)  # pm-lint: allow PM005 -- signed responses by axis
        stale = appraise.update_affect(intake.start(partner_request()), answer)
        self.assertEqual((stale.delta_vec[440], stale.delta_vec[462]), (0, 0))
        answer.evidence_ids = [41]
        fresh = appraise.update_affect(intake.start(partner_request()), answer)
        self.assertAlmostEqual(fresh.delta_vec[440], 0.4 * AFFECT_DIRECT_DELTA_GAIN)
        self.assertAlmostEqual(fresh.delta_vec[462], 0.6 * AFFECT_DIRECT_DELTA_GAIN)
        self.assertEqual(fresh.delta_vec[604], 0)
        state = fresh.appraisal_state
        private = AppraisalResult.model_validate_json('{"appraisal":{"romantic_interest":1}}')
        _, mini = percept_affect(state, private.general(), private.social(), entity_id=3)
        self.assertEqual((mini[440], mini[462], mini[604]), (0, 0, 0))
        _, silent = appraise_state(state, AppraisalResult(), entity_id=None)
        self.assertEqual((silent[440], silent[462]), (0, 0))
        _, quiet = appraise_state(state, AppraisalResult(evidence_ids=[42]), entity_id=None)
        self.assertLess(quiet[440], 0)
        self.assertLess(quiet[462], 0)
        answer.emotion_delta = {"intimacy_arousal": -0.8, "relief": -0.7}
        cooled, _ = appraise_state(state, answer, entity_id=None)
        self.assertEqual(cooled.state_emotions.intimacy_arousal, 0)
        self.assertEqual(cooled.state_emotions.relief, 0)

    def test_learning_modulates_current_interest_before_the_answer_satisfies_it(self) -> None:
        discovery = AppraisalResult.model_validate_json(
            '{"appraisal":{"novelty":0.4,"certainty":1.0},"emotion_delta":{"curiosity":0.1},'
            '"need_delta":{"learning_growth":0.2}}'
        )
        for supply in (0.0, 0.5, 0.8):
            current = FullMentalState(state_needs=StateNeeds(learning_growth=supply))
            state, delta = appraise_state(current, discovery, entity_id=None)
            expected = (0.4 * 0.65 * 0.95 + 0.1 * AFFECT_DIRECT_DELTA_GAIN) * (1.5 - supply)
            self.assertAlmostEqual(state.state_emotions.curiosity, expected)
            self.assertAlmostEqual(delta[306], 0.2 * AFFECT_DIRECT_DELTA_GAIN)
            self.assertEqual(current.state_needs.learning_growth, supply)
            derive_expression(state)
            derive_expression(state)
            self.assertAlmostEqual(state.state_emotions.curiosity, expected)
            for cues in ({}, {"salience": 1.0}, {"certainty": 0.0}, {"novelty": 0.9, "bodily_threat": 1.0}):
                assessment = AppraisalResult(appraisal=cues)
                neutral, _ = percept_affect(current, assessment.general(), assessment.social(), entity_id=None)
                self.assertEqual(neutral.state_emotions.curiosity, 0)
            gap = AppraisalResult.model_validate_json('{"appraisal":{"salience":0.6,"certainty":0.1}}')
            interested, _ = percept_affect(current, gap.general(), gap.social(), entity_id=None)
            self.assertGreater(interested.state_emotions.curiosity, 0)

    def test_admitting_recommendation_and_percept_charges_the_sum_once(self) -> None:
        now = datetime(2026, 6, 8)
        summary = CodeletPercept(id=51, content="An unfamiliar pattern", timestamp_world_begin=now, causal=True)
        source = {"recommendation_id": summary.id}
        detail = CodeletPercept(id=52, content="An unfamiliar rhythm", timestamp_world_begin=now, causal=True,
                                metadata=source)  # pm-lint: allow PM005 -- serialized recommendation reference
        summary.mental_state_delta_vec[421] = 0.3
        detail.mental_state_delta_vec[421] = 0.2
        for records in ([summary, detail], [detail, summary]):
            samples = features_to_history([], records)
            self.assertEqual([sample.timestamp for sample in samples], [now, now])
            self.assertAlmostEqual(sum(sample.vector()[421] for sample in samples), 0.3)
        self.assertEqual(detail.mental_state_delta_vec[421], 0.2)
        summary.causal = False
        self.assertEqual(features_to_history([], [detail, summary])[0].vector()[421], 0.2)

    def test_private_context_names_feelings_without_assigning_the_wrong_partner(self) -> None:
        existing = StateRelationship.model_validate_json('{"entity_id":9,"romantic_affection":0.8}')
        state = FullMentalState(state_relationship=existing)
        state.state_emotions.curiosity = 0.5
        state.state_needs.closeness_need = 0.3
        self.assertIn("romantic interest", describe_mental_state(state, name="Moss", partner_name="Alex"))
        request = InnerRequest(companion_name="Moss", user_name="Nia", mental_state=state,
                               mental_state_age_seconds=18.0)
        settings = RenderSettings(context_window=32000, reserved_output_tokens=4096, input_fraction=0.7)
        frame = private_frame(request, settings)
        self.assertEqual(frame.count("curiosity"), 1)
        self.assertIn("18s ago", frame)
        self.assertIn("longs for closeness", frame)
        self.assertNotIn("romantic interest", frame)
        prompt = render_nomination(request, load_prompts(), settings)
        self.assertIn(frame, prompt.raw_text)
        self.assertEqual(prompt.visible_source_ids, ())
        self.assertLessEqual(prompt.estimated_tokens, prompt.input_ceiling)
