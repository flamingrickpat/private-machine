"""Check which managed task evidence reaches the model choosing its next move."""
import unittest

from pydantic import ValidationError

from pm.context_render.prompt import RenderSettings
from pm.llm.structured import JsonOutputError, parse_response
from pm.records.base import RecordScope
from pm.records.cycle_records import StimulusGroup
from pm.records.workspace import ShardKey
from workflows.interaction.schemas import (
    InteractionDecision,
    InteractionOutcome,
    InteractionReceipt,
    InteractionRequest,
)
from workflows.interaction.steps import quiet_receipt
from workflows.main_cognition.cycle_work import CycleRequest, CycleWork
from workflows.main_cognition.phases.decide import DecisionSelection, build_messages
from workflows.main_cognition.phases.model import phase_prompts
from workflows.main_cognition.phases.route import action_dispatches, retained_route
from workflows.main_cognition.schemas import (
    AppraisalAffect,
    DecisionInhibition,
    InhibitionVerdict,
    ManagedRunView,
    RouteAnswer,
    RouteCheck,
    RoutedDecision,
    Stimulus,
)
from workflows.main_cognition.story_prefix import StoryPrefix
from workflows.public_speech.dependencies import WorkDependencies
from workflows.public_speech.situational_guidance import GuidanceDisposition


class DecisionTaskReceiptTest(unittest.TestCase):
    def test_route_requires_one_intact_choice_before_dispatch(self) -> None:
        check = RouteCheck(workflow_names=["dialogue_story"])
        reply = '{"action_type":"Reply","workflow_name":"dialogue_story"}'
        fragment = '{"presentation":{"mode":"candid"}}'
        for sample in (reply + ', "presentation": {"mode":"candid"}}', reply + fragment, reply[:-1]):
            with self.subTest(sample=sample), self.assertRaises(JsonOutputError):
                parse_response(sample, RouteAnswer, validation_context=check, require_valid_json=True)
        with self.assertRaises(ValidationError):
            parse_response(fragment, RouteAnswer, validation_context=check, require_valid_json=True)
        for sample, action in ((reply, "Reply"), ('{"action_type":"Idle"}', "Idle")):
            answer = parse_response(f"```json\n{sample}\n```", RouteAnswer, validation_context=check,
                                    require_valid_json=True)
            self.assertEqual(answer.action_type, action)

    def test_revision_to_quiet_keeps_the_withheld_move_and_final_guidance(self) -> None:
        request = InteractionRequest(selection_id="select-1", cycle=CycleRequest(stimuli=[Stimulus(knoxel_id=7)]),
            dependencies=WorkDependencies(sources=[], input_commit_ids=[], guidance_tick=1, critical_epoch=0,
                partner_entity_id=1, scopes=[RecordScope()], source_ids=[7], latest_partner_input_id=7))
        original = InteractionDecision(variants=["Ask the same question again."],
            guidance_disposition=GuidanceDisposition.Suspend, guidance_reason="Press for an answer first.")
        revised = InteractionDecision(variants=[])
        inhibition = DecisionInhibition(verdict=InhibitionVerdict.SILENCE, reason="The question can rest.")
        receipt = quiet_receipt(request, original, DecisionSelection(revised, inhibition))
        payload = receipt.model_dump_json()  # pm-lint: allow PM007 -- check the stored receipt round trip
        stored = InteractionReceipt.model_validate_json(payload)
        self.assertEqual(stored.outcome, InteractionOutcome.Quiet)
        self.assertFalse(stored.needs_reconsideration)
        self.assertEqual(stored.decision.variants, original.variants)
        self.assertEqual(stored.inhibition, inhibition)
        self.assertIsNone(stored.dispatch)
        self.assertIsNone(stored.action_request)
        self.assertEqual(revised.variants, [])

    def test_only_direct_speech_uses_a_dialogue_workflow(self) -> None:
        check = RouteCheck(workflow_names=["dialogue_story", "dialogue_assistant", "minecraft", "self_management"])
        mismatches = (
            '{"action_type":"ToolCallAndReply","workflow_name":"dialogue_story"}',
            '{"action_type":"ToolCall","workflow_name":"dialogue_assistant"}',
            '{"action_type":"Reply","workflow_name":"minecraft"}',
            ('{"action_type":"ToolCallAndReply","workflow_name":"self_management",'
             '"arguments":{"operation":"start","workflow_name":"dialogue_story"}}'),
        )
        for sample in mismatches:
            with self.subTest(sample=sample):
                with self.assertRaises(ValidationError):
                    RouteAnswer.model_validate_json(sample, context=check)
                self.assertEqual(retained_route((sample,), check, partner_reply=False).action_type, "Idle")

    def test_private_hold_and_separate_audit_release_only_the_requested_reply(self) -> None:
        check = RouteCheck(workflow_names=["dialogue_story"])
        invalid = '{"action_type":"ToolCallAndReply","workflow_name":"dialogue_story"}'
        hold = retained_route((invalid, invalid), check, partner_reply=False)
        speech = RouteAnswer.model_validate_json('{"action_type":"Reply"}', context=check)
        routes = [RoutedDecision(group=ShardKey(kind="workflow", ref="minecraft"), stimulus_ids=[10],
                                 decision="Hold position and keep quiet.", route=hold),
                  RoutedDecision(group=ShardKey(kind="entity", ref="1"), stimulus_ids=[11],
                                 decision="Answer the audit.", route=speech)]
        [dispatch] = action_dispatches(routes, decision_tick=2)
        self.assertEqual(dispatch.action_type, "Reply")
        self.assertEqual(dispatch.workflow_name, "dialogue_story")
        self.assertEqual(dispatch.stimulus_ids, [11])
        self.assertEqual(dispatch.content, "Answer the audit.")

    def test_workers_can_still_return_private_and_public_results(self) -> None:
        check = RouteCheck(workflow_names=["minecraft", "tool_call", "self_management"])
        for sample in (
            '{"action_type":"ToolCall","workflow_name":"tool_call"}',
            '{"action_type":"ToolCallAndReply","workflow_name":"minecraft"}',
            ('{"action_type":"ToolCallAndReply","workflow_name":"self_management",'
             '"arguments":{"operation":"start","workflow_name":"minecraft"}}'),
        ):
            with self.subTest(sample=sample):
                answer = RouteAnswer.model_validate_json(sample, context=check)
                [dispatch] = action_dispatches([RoutedDecision(decision="Check the site.", route=answer)], decision_tick=2)
                self.assertEqual(dispatch.workflow_name, answer.workflow_name)
                self.assertEqual(dispatch.action_type, answer.action_type)

    def test_management_ids_reject_booleans_even_after_route_retries(self) -> None:
        check = RouteCheck(workflow_names=["self_management"], visible_run_ids=frozenset({"shelter"}),
            updatable_run_ids=frozenset({"shelter"}), change_sources=frozenset({1}))
        update = ('{"action_type":"ToolCall","workflow_name":"self_management","arguments":'
                  '{"operation":"update","run_id":"shelter","expected_epoch":1,"change_source_id":1,'
                  '"change_reason":"The partner changed the site.","instructions":"Use the west bank."}}')
        for field in ("expected_epoch", "change_source_id"):
            for value in ("true", "false"):
                with self.subTest(field=field, value=value):
                    sample = update.replace(f'"{field}":1', f'"{field}":{value}')
                    with self.assertRaises(ValidationError) as rejected:
                        parse_response(sample, RouteAnswer, validation_context=check, require_valid_json=True)
                    self.assertEqual(rejected.exception.errors()[0]["loc"], ("arguments", field))
                    self.assertEqual(retained_route((sample,), check, partner_reply=False).action_type, "Idle")

        # Captured model answers also include decimal IDs encoded as strings.
        for sample in (update, update.replace(':1', ':"1"')):
            with self.subTest(sample=sample):
                route = parse_response(sample, RouteAnswer, validation_context=check, require_valid_json=True)
                self.assertEqual(route.arguments.expected_epoch, 1)
                self.assertEqual(route.arguments.change_source_id, 1)
                self.assertEqual(retained_route((sample,), check, partner_reply=False), route)

    def test_pending_revision_needs_a_new_partner_source(self) -> None:
        check = RouteCheck(workflow_names=["self_management"], visible_run_ids=frozenset({"shelter"}),
            updatable_run_ids=frozenset({"shelter"}), pending_revision_run_ids=frozenset({"shelter"}),
            partner_sources=frozenset({30}), change_sources=frozenset({20, 30}))
        for source_id in (10, 20, 30):
            update = {"action_type": "ToolCall", "workflow_name": "self_management", "arguments": {
                "operation": "update", "run_id": "shelter", "change_source_id": source_id,
                "change_reason": "The partner changed the requested site.", "instructions": "Use the west bank."}}
            with self.subTest(source_id=source_id):
                if source_id == 30:
                    self.assertEqual(RouteAnswer.model_validate(update, context=check).arguments.run_id, "shelter")
                else:
                    with self.assertRaises(ValidationError):
                        RouteAnswer.model_validate(update, context=check)

    def test_choice_sees_the_cancelled_worker_and_its_assignment(self) -> None:
        task = ManagedRunView(run_id="shelter-worker", workflow_name="minecraft_project",
                              state="cancelled", instructions="Gather wood for the shelter.")
        work = CycleWork(request=CycleRequest(managed_runs=[task]), affect=AppraisalAffect(regulation="reflective"))
        group = StimulusGroup()
        settings = RenderSettings(context_window=32000, input_fraction=0.8, reserved_output_tokens=1024)
        prefix = StoryPrefix(work, group=group.key, settings=settings)

        turns = build_messages(work, phase_prompts("decide"), prefix, group)

        self.assertIn("[shelter-worker; minecraft_project; cancelled] Gather wood for the shelter.",
                      turns[-1].content.text)
