"""Deterministic decision ownership checks. Live model probes exercise the choice itself."""
import unittest

from pydantic import ValidationError

from pm.llm.completion import AnswerAttemptsExhausted
from pm.llm.structured import JsonOutputError, parse_response
from pm.records.cycle_records import (
    ActionDecision,
    ActionPlan,
    IntendedDeception,
    SelfExpression,
    StimulusGroup,
)
from pm.records.workspace import ShardKey
from workflows.interaction.schemas import InteractionDecision
from workflows.main_cognition.cycle_work import CycleRequest, CycleWork
from workflows.main_cognition.phases.decide import can_combine_activity, decision_check, decision_sources, retained_decision
from workflows.main_cognition.phases.move_review import MoveCase
from workflows.main_cognition.phases.route import (
    action_dispatches,
    resolve_conflicts,
    retained_route,
    routed_decisions,
)
from workflows.main_cognition.schemas import (
    ActionDispatch,
    DecisionAnswer,
    DecisionCheck,
    ManagedRunView,
    RouteAnswer,
    RouteCheck,
    Stimulus,
    WorkflowOption,
)


def misplaced(plan: ActionPlan, ids: str) -> str:
    """Insert a raw answer_ids field into an otherwise valid serialized plan."""
    encoded = plan.model_dump_json()  # pm-lint: allow PM007 -- test the model's wire format
    return '{"answer_ids":' + ids + ',' + encoded.removeprefix("{")


class ActionPlanTests(unittest.TestCase):
    def setUp(self) -> None:
        self.group = StimulusGroup(key=ShardKey(kind="entity", ref="3"), stimulus_ids=[12])
        self.bluff = ActionPlan(situation="The word is pear.", action="Pass plum off as the word.",
            intended_effect="Jesse believes the wrong codeword.", evidence_ids=(7, 12),
            why_now="The joke could still work.", objection="Unfair.",
            deception=IntendedDeception(recipient="Jesse", false_impression="The word is plum.", known_fact_ids=(7,)))
        self.candid = ActionPlan(situation="The game ended.", action="Stop pretending and tell her the truth.",
            why_now="She asked.", objection="Ends the joke.",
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

    def test_one_misplaced_question_list_preserves_the_whole_decision(self) -> None:
        self.check.eligible_answer_ids = frozenset({7, 12})
        plan = self.bluff.model_dump_json()  # pm-lint: allow PM007 -- submit an otherwise valid plan
        for schema in (DecisionAnswer, InteractionDecision):
            for ids in ("[]", "[12]", "[12,7]"):
                outer = f'{{"plans":[{plan}],"answer_ids":{ids}}}'
                nested = misplaced(self.bluff, ids)
                expected = parse_response(outer, schema, validation_context=self.check)
                self.assertEqual(expected.plans, (self.bluff,))
                for raw in (f'{{"plans":[{nested}]}}', f'{{"plans":[{nested}],"answer_ids":{ids}}}'):
                    with self.subTest(schema=schema.__name__, raw=raw):
                        self.assertEqual(parse_response(raw, schema, validation_context=self.check), expected)
                        error = AnswerAttemptsExhausted(raw, "wording", samples=[raw])
                        self.assertEqual(retained_decision(schema, error, self.check), expected)

    def test_only_plan_keeps_its_guidance_even_when_answer_ids_are_repeated(self) -> None:
        self.check.eligible_answer_ids = frozenset({12})
        guidance = '"guidance_disposition":"suspend","guidance_reason":"Jesse wants quiet company."'
        plan = self.candid.model_dump_json()  # pm-lint: allow PM007 -- reproduce the wire placement of the decision
        expected = parse_response(f'{{"plans":[{plan}],"answer_ids":[12],{guidance}}}',
                                  InteractionDecision, validation_context=self.check)
        self.assertEqual(expected.guidance_disposition, "suspend")
        self.assertEqual(expected.guidance_reason, "Jesse wants quiet company.")
        for nested_ids, outer_ids in (('', ',"answer_ids":[12]'), (',"answer_ids":[12]', ''),
                                      (',"answer_ids":[12]', ',"answer_ids":[12]')):
            nested = plan[:-1] + f',{guidance},"explicit_workflow_request":false{nested_ids}}}'
            raw = f'{{"plans":[{nested}]{outer_ids}}}'
            with self.subTest(raw=raw):
                self.assertEqual(parse_response(raw, InteractionDecision, validation_context=self.check), expected)
                error = AnswerAttemptsExhausted(raw, "wording", samples=[raw])
                self.assertEqual(retained_decision(InteractionDecision, error, self.check), expected)
                with self.assertRaises(JsonOutputError):
                    parse_response(raw, DecisionAnswer, validation_context=self.check)
                self.assertFalse(retained_decision(DecisionAnswer, error, self.check).plans)

    def test_misplaced_choices_cannot_grant_task_authority_or_override_another_choice(self) -> None:
        plan = self.candid.model_dump_json()  # pm-lint: allow PM007 -- vary only the misplaced decision fields
        for inner, outer in (
            ('"explicit_workflow_request":true', ''),
            ('"explicit_workflow_request":0', ''),
            ('"explicit_workflow_request":false', ',"explicit_workflow_request":true'),
            ('"guidance_disposition":"suspend","guidance_reason":"Quiet."', ',"guidance_disposition":"follow"'),
            ('"guidance_disposition":"decline","guidance_reason":"Quiet."', ',"guidance_reason":"Different."'),
            ('"guidance_reason":"Quiet."', ''),
            ('"guidance_disposition":"unknown"', ''),
        ):
            for ids in ('', ',"answer_ids":[]'):
                nested = plan[:-1] + ',' + inner + ids + '}'
                raw = f'{{"plans":[{nested}],"answer_ids":[]{outer}}}'
                with self.subTest(raw=raw):
                    with self.assertRaises(JsonOutputError):
                        parse_response(raw, InteractionDecision, validation_context=self.check)
                    error = AnswerAttemptsExhausted(raw, "invalid", samples=[raw])
                    self.assertFalse(retained_decision(InteractionDecision, error, self.check).plans)

    def test_ambiguous_or_unlisted_answers_require_another_sample(self) -> None:
        self.check.eligible_answer_ids = frozenset({1, 12})
        nested = misplaced(self.candid, "[12]")
        invalid = [
            f'{{"plans":[{nested},{nested}]}}',
            f'{{"plans":[{nested}],"answer_ids":[]}}',
            f'{{"plans":[{nested}],"answer_ids":[1]}}',
            '{"plans": [bad], "answer_ids": []}',
        ]
        for ids in ('null', '12', '"12"', '[99]', '[true]', '["12"]', '[12.0]', '[12,99]',
                    '[12],"explicit_workflow_request":true', '[12],"guidance_disposition":"suspend"'):
            invalid.append('{"plans":[' + misplaced(self.candid, ids) + ']}')
        for raw in invalid:
            with self.subTest(raw=raw):
                with self.assertRaises(JsonOutputError):
                    parse_response(raw, InteractionDecision, validation_context=self.check)
                error = AnswerAttemptsExhausted(raw, "invalid", samples=[raw])
                self.assertFalse(retained_decision(InteractionDecision, error, self.check).plans)

    def test_moving_question_ids_cannot_supply_missing_evidence_or_deception_authority(self) -> None:
        self.check.eligible_answer_ids = frozenset({12})
        plan = self.bluff.model_dump_json()  # pm-lint: allow PM007 -- preserve deliberate deception evidence
        with self.assertRaises(ValidationError):
            parse_response(f'{{"plans":[{plan}]}}', DecisionAnswer, validation_context=self.check)
        raw = '{"plans":[' + misplaced(self.bluff, "[12]") + ']}'
        for change in ({"evidence_ids": frozenset({7})}, {"recipient": "Frank"}, {"known_fact_ids": frozenset({12})}):
            check = self.check.model_copy(update=change)
            with self.assertRaises(ValidationError):
                parse_response(raw, InteractionDecision, validation_context=check)
            error = AnswerAttemptsExhausted(raw, "invalid", samples=[raw])
            self.assertFalse(retained_decision(InteractionDecision, error, check).plans)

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

    def test_speech_gets_the_intent_and_the_workflow_keeps_the_reviewed_plan(self) -> None:
        work = CycleWork(request=CycleRequest())
        work.state.stimulus_groups = [self.group]
        decision = DecisionAnswer(plans=(self.candid,)).action_decision(self.group)
        decision.intent = "Spamuel intends to reveal the codeword to Jesse."
        work.state.decisions = [decision]
        check = RouteCheck(workflow_names=["dialogue_story", "assistant"], plan=self.candid)
        reply = RouteAnswer.model_validate_json('{"action_type":"Reply","workflow_name":"dialogue_story"}', context=check)
        speech, = action_dispatches(routed_decisions(work, [reply]), decision_tick=2)
        self.assertEqual(speech.content, decision.intent)
        assert speech.plan is not None
        self.assertEqual(speech.plan.action, decision.intent)
        self.assertEqual(speech.plan.evidence_ids, self.candid.evidence_ids)
        self.assertEqual(decision.plan, self.candid)
        task = RouteAnswer.model_validate_json('{"action_type":"ToolCall","workflow_name":"assistant"}', context=check)
        dispatch, = action_dispatches(routed_decisions(work, [task]), decision_tick=2)
        self.assertEqual(dispatch.content, self.candid.action)
        self.assertEqual(dispatch.plan, self.candid)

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

    def test_only_the_winning_action_reaches_the_move_review_and_dispatch(self) -> None:
        self.check.option_count = 2
        self.check.report_ids = frozenset({7})
        first = self.bluff
        second = ActionPlan(situation="The game ended.", action="Reveal the real word.",
            intended_effect="Jesse knows the answer.", why_now="She asked.", objection="Ends the joke.",
            evidence_ids=(7,), speech_purpose="Tell Jesse the answer.", shareable_facts=("The word was pear.",),
            self_expression=(SelfExpression.FEELING,))
        offered = DecisionAnswer(plans=(first, second), selected=2, selection_reason="She wants the truth.")
        wire = offered.model_dump_json()  # pm-lint: allow PM007 -- test the complete election on the wire
        answer = DecisionAnswer.model_validate_json(wire, context=self.check)
        work = CycleWork(request=CycleRequest(companion_name="Spamuel", user_name="Jesse"))
        group = StimulusGroup(key=self.group.key)
        case = MoveCase.from_group(work, group, answer)
        prompt = case.snapshot().query
        self.assertIn(second.action, prompt)
        self.assertNotIn(first.action, prompt)
        self.assertNotIn(first.objection, prompt)
        decision = answer.action_decision(group)
        saved = decision.model_dump_json()  # pm-lint: allow PM007 -- verify a persisted selection
        self.assertEqual(ActionDecision.model_validate_json(saved).plan, second)
        self.assertEqual(decision.plans, (first, second))
        work.state.decisions = [decision]
        work.state.stimulus_groups = [group]
        reply = RouteAnswer.model_validate_json('{"action_type":"Reply"}',
            context=RouteCheck(workflow_names=["dialogue_story"], plan=decision.plan))
        speech, = action_dispatches(routed_decisions(work, [reply]), decision_tick=2)
        self.assertEqual(speech.plan, second)
        self.assertEqual(speech.content, second.action)

    def test_incomplete_or_duplicate_options_cannot_win_by_position(self) -> None:
        self.check.option_count = 2
        first = self.bluff
        second = self.candid
        answer = DecisionAnswer(plans=(first, second), selected=2, selection_reason="She wants the truth.")
        missing = answer.model_dump_json(exclude={"selected"})  # pm-lint: allow PM007 -- remove a required JSON field
        with self.assertRaises(ValidationError):
            DecisionAnswer.model_validate_json(missing, context=self.check)
        answer.selected = 3
        for invalid in (DecisionAnswer(plans=(first, first), selected=2, selection_reason="Same."),
                        DecisionAnswer(plans=(first,)), answer):
            wire = invalid.model_dump_json()  # pm-lint: allow PM007 -- invalid elections at the model boundary
            with self.assertRaises(ValidationError):
                DecisionAnswer.model_validate_json(wire, context=self.check)

    def test_body_work_requires_a_free_body_and_its_own_scope(self) -> None:
        self.group.correlation_id = "conversation"
        request = CycleRequest(run_id="main-2", user_entity_id=3,
            available_workflows=[WorkflowOption(name="minecraft", exclusive_resource="minecraft_body")],
            stimuli=[Stimulus(knoxel_id=12, kind="user.input", entity_id=3)])
        work = CycleWork(request=request)
        work.state.stimulus_groups = [self.group]
        activity = "Build a roof over the existing entry."
        plan = ActionPlan(situation="Jesse asked for the answer.", action="Tell her the truth.",
            intended_effect="Jesse learns the answer.", evidence_ids=(12,), speech_purpose="Tell her the truth.",
            parallel_activity=activity)
        decision = DecisionAnswer(plans=(plan,)).action_decision(self.group)
        decision.intent = plan.speech_purpose
        work.state.decisions = [decision]
        route = '{"action_type":"Reply","activity_review":"start"}'
        check = RouteCheck(workflow_names=["dialogue_story", "minecraft"], plan=plan)
        answer = RouteAnswer.model_validate_json(route, context=check)
        routes = routed_decisions(work, [answer])
        proposals = action_dispatches(routes, decision_tick=2)
        for proposal in proposals:
            proposal.status = "dispatched"
        speech, task = resolve_conflicts(proposals, [self.group])
        self.assertEqual((speech.status, task.status), ("dispatched", "dispatched"))
        self.assertEqual((task.action_type, task.workflow_name), ("ToolCall", "minecraft"))
        self.assertEqual(task.arguments.instructions, activity)
        self.assertTrue(task.independent_activity)
        self.assertIsNone(task.answer_ids)
        self.assertNotEqual(speech.correlation_id, task.correlation_id)
        self.assertNotIn(activity, speech.content)
        assert speech.plan is not None
        self.assertEqual(speech.plan.parallel_activity, activity)
        self.assertEqual(len(routed_decisions(work, [retained_route((), check, partner_reply=True)])), 1)
        retained = retained_route((route,), check, partner_reply=True)
        self.assertEqual(len(routed_decisions(work, [retained])), 1)
        report = RouteAnswer.model_validate_json(
            '{"action_type":"ToolCallAndReply","workflow_name":"minecraft"}', context=check)
        single, = routed_decisions(work, [report])
        self.assertEqual(single.route.action_type, "ToolCallAndReply")
        other = StimulusGroup(key=ShardKey(kind="workflow", ref="minecraft"))
        principal = ActionDispatch(action_id="main", group=other.key, workflow_name="minecraft",
                                    status="dispatched", action_type="ToolCall")
        resolved = resolve_conflicts([speech, task, principal], [self.group, other], request.available_workflows)
        self.assertEqual([item.status for item in resolved], ["dispatched", "rejected", "dispatched"])
        request.managed_runs = [ManagedRunView(state="running", workflow_name="minecraft")]
        self.assertFalse(can_combine_activity(work, self.group))
        check.workflow_names = ["dialogue_story"]
        with self.assertRaises(ValidationError):
            RouteAnswer.model_validate_json(route, context=check)
