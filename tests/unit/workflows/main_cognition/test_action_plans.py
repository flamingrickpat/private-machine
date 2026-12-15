"""Deterministic decision ownership checks. Live model probes exercise the choice itself."""
import unittest

from pydantic import ValidationError

from pm.records.cycle_records import (
    ActionDecision,
    ActionPlan,
    IntendedDeception,
    StimulusGroup,
)
from pm.records.workspace import ShardKey
from workflows.interaction.schemas import InteractionDecision
from workflows.main_cognition.cycle_work import CycleRequest, CycleWork
from workflows.main_cognition.phases.decide import decision_check, decision_sources
from workflows.main_cognition.phases.route import (
    action_dispatches,
    retained_route,
    routed_decisions,
)
from workflows.main_cognition.schemas import (
    DecisionAnswer,
    DecisionCheck,
    ManagedRunView,
    RouteAnswer,
    RouteCheck,
)


class ActionPlanTests(unittest.TestCase):
    def setUp(self) -> None:
        self.group = StimulusGroup(key=ShardKey(kind="entity", ref="3"), stimulus_ids=[12])
        self.bluff = ActionPlan(situation="The word is pear.", action="Pass plum off as the word.",
            intended_effect="Jesse believes the wrong codeword.", evidence_ids=(7, 12),
            deception=IntendedDeception(recipient="Jesse", false_impression="The word is plum.", known_fact_ids=(7,)))
        self.candid = ActionPlan(situation="The game ended.", action="Stop pretending and tell her the truth.",
            intended_effect="Jesse hears the real codeword.", evidence_ids=(7, 12))
        self.check = DecisionCheck(recipient="Jesse", evidence_ids=frozenset({7, 12}), known_fact_ids=frozenset({7}))

    def test_both_owners_keep_the_complete_choice_and_allow_silence(self) -> None:
        for schema in (DecisionAnswer, InteractionDecision):
            for plan in (self.candid, self.bluff):
                choice = schema(plans=(plan,))
                answer = schema.model_validate_json(choice.model_dump_json(), context=self.check)  # pm-lint: allow PM007 -- verify the encoded decision contract
                saved = answer.action_decision(self.group)
                self.assertEqual(saved.text, plan.action)
                self.assertEqual(ActionDecision.model_validate_json(saved.model_dump_json()).plan, plan)  # pm-lint: allow PM007 -- verify the encoded decision contract
            self.assertFalse(schema.model_validate_json('{"plans":[]}', context=self.check).variants)

    def test_routing_can_assess_the_move_without_being_given_the_deception_label(self) -> None:
        direction = self.bluff.private_description(include_deception=False)
        self.assertIn(self.bluff.action, direction)
        self.assertIn(self.bluff.intended_effect, direction)
        self.assertIn(self.bluff.situation, direction)
        self.assertNotIn("Chosen false impression", direction)
        self.assertNotIn("Known fact IDs", direction)
        self.assertIn("The word is plum.", self.bluff.private_description())
        self.assertTrue(self.bluff.permits_deception("Jesse", frozenset({7})))

    def test_legacy_text_is_readable_but_cannot_supply_a_new_move(self) -> None:
        old = '{"variants":["Answer Jesse honestly."]}'
        self.assertIsNone(DecisionAnswer.model_validate_json(old).action_decision(self.group).plan)
        for incomplete in (old, '{}', '{"plans":[{"action":"Tell a lie."}]}'):
            with self.assertRaises(ValidationError):
                DecisionAnswer.model_validate_json(incomplete, context=self.check)

    def test_even_a_retained_proposal_needs_original_scoped_evidence(self) -> None:
        proposal = InteractionDecision(plans=(self.bluff,)).model_dump_json()  # pm-lint: allow PM007 -- verify the encoded decision contract
        for bad in (DecisionCheck(recipient="Frank", evidence_ids=frozenset({7, 12}), known_fact_ids=frozenset({7})),
                    DecisionCheck(recipient="Jesse", evidence_ids=frozenset({12}), known_fact_ids=frozenset({7})),
                    DecisionCheck(recipient="Jesse", evidence_ids=frozenset({7, 12}), known_fact_ids=frozenset({12}))):
            bad.allow_imperfect = True
            with self.assertRaises(ValidationError):
                InteractionDecision.model_validate_json(proposal, context=bad)

    def test_outcome_can_ground_a_choice_while_an_assignment_alone_cannot(self) -> None:
        report = ManagedRunView(run_id="home", state="completed", outcome_id=7, outcome="Stayed at the beach.")
        other = ManagedRunView(run_id="road", state="completed", original_instructions="Check the gate.")
        work = CycleWork(request=CycleRequest(managed_runs=[report, other]))
        check = decision_check(work, StimulusGroup())
        self.assertEqual(check.known_fact_ids, {7})
        self.assertEqual(check.evidence_ids, {7})

    def test_body_evidence_index_does_not_repeat_a_frame(self) -> None:
        work = CycleWork(request=CycleRequest(latest_body_observation_id=7,
            latest_body_observation="The gate is shut. [image:img-1234]"))
        source, = decision_sources(work, self.group)
        self.assertIn("gate is shut", source.label)
        self.assertNotIn("[image:", source.label)
        self.assertEqual(source.record_id, 7)
        self.assertTrue(source.original)

    def test_router_cannot_invent_extend_or_transfer_a_lie(self) -> None:
        check = RouteCheck(workflow_names=["dialogue_story", "minecraft"], recipient="Jesse",
                           known_fact_ids=frozenset({7}), plan=self.bluff)
        attempt = ('{"action_type":"Reply","workflow_name":"dialogue_story","presentation":'
                   '{"mode":"deceive","purpose":"Invent a house.","known_fact_ids":[12]}}')
        reply = RouteAnswer.model_validate_json(attempt, context=check)
        self.assertEqual(reply.presentation.known_fact_ids, [7])
        self.assertIn(self.bluff.intended_effect, reply.presentation.purpose)
        self.assertNotIn("house", reply.presentation.purpose)
        with self.assertRaises(ValidationError):
            RouteAnswer.model_validate_json(attempt.replace("Reply", "ToolCallAndReply")
                                            .replace("dialogue_story", "minecraft"), context=check)
        check.recipient = "Frank"
        with self.assertRaises(ValidationError):
            RouteAnswer.model_validate_json(attempt, context=check)
        check.recipient = "Jesse"
        check.plan = self.candid
        with self.assertRaises(ValidationError):
            RouteAnswer.model_validate_json(attempt, context=check)
        self.assertEqual(retained_route((attempt,), check, partner_reply=True).presentation.mode, "candid")

    def test_parallel_observation_has_a_separate_private_effect(self) -> None:
        work = CycleWork(request=CycleRequest())
        work.state.stimulus_groups = [self.group]
        work.state.decisions = [DecisionAnswer(plans=(self.candid,)).action_decision(self.group)]
        answer = RouteAnswer.model_validate_json('{"action_type":"ToolCall","workflow_name":"minecraft",'
            '"parallel_inquiry":"Look at the gate."}', context=RouteCheck(workflow_names=["minecraft", "assistant"]))
        principal, inquiry = action_dispatches(routed_decisions(work, [answer]), decision_tick=2)
        self.assertEqual(principal.plan, self.candid)
        assert inquiry.plan is not None
        self.assertEqual(inquiry.plan.action, answer.parallel_inquiry)
        self.assertNotEqual(inquiry.plan.intended_effect, self.candid.intended_effect)
        self.assertIsNone(inquiry.plan.deception)
        self.assertEqual(inquiry.presentation.mode, "candid")
