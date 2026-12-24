"""Verify which reviewed routes survive competition and reach real reply storage."""
from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from pm.bus.bus import BusSystem
from pm.bus.envelopes import Envelope
from pm.context_render.story import record_view
from pm.host.application import Application
from pm.records.base import RecordScope
from pm.records.conversation import ConversationContext
from pm.records.enums import FeatureType
from pm.records.memory_records import new_feature
from pm.records.workspace import SELF_SHARD, ShardKey
from pm.runs.supervisor import ManagedRunSupervisor
from tests.support import ManualClock, Recorder
from tests.unit.workflows.main_cognition.test_decisions import StoryScene, plan_for, speech_route
from workflows.main_cognition.cycle_work import CycleRequest
from workflows.main_cognition.dispatch import resolve_prerequisites, resolve_same_cycle
from workflows.main_cognition.phases import decide
from workflows.main_cognition.phases.answer_coverage import omitted_requests
from workflows.main_cognition.phases.intake import group_stimuli
from workflows.main_cognition.phases.route import action_dispatches, resolve_conflicts, routed_decisions
from workflows.main_cognition.schemas import ActionDispatch, ActionRequest, DecisionAnswer, Stimulus
from workflows.public_speech.publication import ReplyCoverage, commit_public_reply
from workflows.public_speech.reply_recovery import ReplyRecovery


class PublicTurnTests(StoryScene):
    def test_partial_targeting_checks_cited_reconsidered_turn_but_never_auto_claims_it(self) -> None:
        earlier = self.say("Jesse", "Name the first sandwich.")
        followup = self.say("Jesse", "What goes in it?")
        work = self.cycle([followup])
        group, = work.state.stimulus_groups
        view = self.ghost.snapshot(capture=False)
        work.records[earlier.knoxel_id] = record_view(view.get(earlier.knoxel_id))
        work.state.workspace.shard(group.key).conversation = ConversationContext(
            partner_entity_id=self.names["Jesse"], scope=RecordScope(), reconsidered_turn_ids=(earlier.knoxel_id,))
        plan = plan_for("Give a name and a list.", [followup.knoxel_id, earlier.knoxel_id],
                        "Name the sandwich and list the ingredients.")
        proposal = DecisionAnswer(plans=(plan,), answer_ids=[followup.knoxel_id])
        check = decide.decision_check(work, group)
        self.assertEqual(omitted_requests(work, group, proposal, check), [earlier.knoxel_id])
        self.assertEqual(proposal.answer_ids, [followup.knoxel_id])
        self.assertIn(earlier.text, decide.conversation_instruction(work, group))
        work.request.workflow_request_source_ids.append(earlier.knoxel_id)
        self.assertEqual(omitted_requests(work, group, proposal, decide.decision_check(work, group)), [])

    def test_coverage_review_requires_an_explicit_answer_and_a_winning_speech_citation(self) -> None:
        first = self.say("Jesse", "Will you come for a walk?")
        second = self.say("Jesse", "Do you like the ending?")
        another = self.say("Mara", "What about my ending?")
        work = self.cycle([first, second, another])
        group, other = work.state.stimulus_groups
        check = decide.decision_check(work, group)
        both = plan_for("Say yes to both.", group.stimulus_ids, "Accept the walk and praise the ending.")
        one = plan_for("Praise the final line.", [second.knoxel_id], "Praise the ending.")
        silent = plan_for("Wait for a pause.", group.stimulus_ids)
        partial = DecisionAnswer(plans=(one, both), selected=2, answer_ids=[second.knoxel_id])
        self.assertEqual(omitted_requests(work, group, partial, check), [first.knoxel_id])
        self.assertEqual(omitted_requests(work, other, partial, check), [])
        for choice in (
            DecisionAnswer(plans=(both, one), selected=2, answer_ids=[second.knoxel_id]),
            DecisionAnswer(plans=(silent,), answer_ids=[second.knoxel_id]),
            DecisionAnswer(plans=(both,), answer_ids=[]),
            DecisionAnswer(plans=(both,), answer_ids=list(group.stimulus_ids)),
            DecisionAnswer(variants=["Answer the second question."], answer_ids=[second.knoxel_id]),
        ):
            with self.subTest(choice=choice):
                self.assertEqual(omitted_requests(work, group, choice, check), [])

    def resume_one_reply(self, unclaimed: list[str]) -> Envelope:
        """Recover the committed request and check which questions return to cognition."""
        bus = BusSystem()
        actions = Recorder(bus, "action.request")
        retries = Recorder(bus, "user.input")
        with TemporaryDirectory() as folder:
            supervisor = ManagedRunSupervisor(self.ghost, runtime_root=Path(folder),
                workflows={}, clock=ManualClock())  # pm-lint: allow PM005 -- empty catalogue by workflow name
            recovery = ReplyRecovery("reply_recovery", Application(bus, []), None,
                                     ghost=self.ghost, supervisor=supervisor)
            recovery.resume()
        self.assertEqual([event.correlation_id for event in retries.events], unclaimed)
        action, = actions.events
        return action

    def test_resume_replays_only_unclaimed_questions_beside_the_frozen_reply(self) -> None:
        """A third message carried the dispatch, but the reply addresses the first two."""
        second = self.say("Jesse", "Can I leave the ending open?")
        third = self.say("Jesse", "And can we go for a walk later?")
        messages = [self.jesse, second, third]
        pending = self.ghost.begin_batch("pending-questions", embed=False)
        for line in messages:
            pending.set_lifecycle(line.knoxel_id, exchange_status="pending", exchange_correlation=line.correlation_id)
        self.ghost.commit(pending)
        work = self.cycle(messages)
        group, = work.state.stimulus_groups
        claimed = [self.jesse.knoxel_id, second.knoxel_id]
        winner = ActionDispatch(action_id="combined", workflow_name="dialogue_story", status="dispatched",
            group=group.key, content="Agree to leave the story unfinished.", answer_ids=claimed,
            correlation_id=group.correlation_id, stimulus_ids=group.stimulus_ids)
        action_id = self.store_reply(work, winner)
        action = self.resume_one_reply([third.correlation_id])
        request = ActionRequest.model_validate(action.payload)
        self.assertEqual((request.knoxel_id, request.answer_ids), (action_id, claimed))
        self.assertEqual(action.correlation_id, third.correlation_id)
        self.assertEqual(ReplyCoverage.read(self.ghost, set(group.stimulus_ids)).pending, set(group.stimulus_ids))

    def test_explicitly_unrelated_speech_does_not_hide_a_question_on_resume(self) -> None:
        pending = self.ghost.begin_batch("open", embed=False)
        pending.set_lifecycle(self.jesse.knoxel_id, exchange_status="pending",
                              exchange_correlation=self.jesse.correlation_id)
        self.ghost.commit(pending)
        work = self.cycle([self.jesse])
        group, = work.state.stimulus_groups
        unrelated = ActionDispatch(action_id="aside", workflow_name="dialogue_story", status="dispatched",
            group=group.key, content="Mention the weather.", answer_ids=[],
            correlation_id=group.correlation_id, stimulus_ids=group.stimulus_ids)
        self.store_reply(work, unrelated)
        action = self.resume_one_reply([self.jesse.correlation_id])
        self.assertEqual(ActionRequest.model_validate(action.payload).answer_ids, [])

    def test_only_the_partner_choice_reaches_the_writer_and_resolves_its_own_question(self) -> None:
        """A world event and a thought can both prompt the same joke as an actual question."""
        report = new_feature(self.ghost, "Found coal.", FeatureType.WorldEvent, source="minecraft")
        idea = new_feature(self.ghost, "I have an ending.", FeatureType.WorldEvent, source="inner_thought")
        world = Stimulus(knoxel_id=report.id, source="minecraft", kind="workflow.event", text=report.content)
        thought = Stimulus(knoxel_id=idea.id, source="inner_thought", kind="thought.created", text=idea.content)
        other = self.say("Jesse", "Can we go for a walk later?")
        pending = self.ghost.begin_batch("open-questions", embed=False)
        for line in (self.jesse, other):
            pending.set_lifecycle(line.knoxel_id, exchange_status="pending", exchange_correlation=line.correlation_id)
        self.ghost.commit(pending)
        work = self.cycle([world, thought, self.jesse, other])
        groups = work.state.stimulus_groups
        mine, own, partner = groups
        self.choose(work, mine, plan_for("Make a joke about the unfinished ending.", mine.stimulus_ids))
        self.choose(work, own, plan_for("Suggest an ending about coal.", own.stimulus_ids))
        plan = plan_for("Tease Jesse about the unfinished story.", partner.stimulus_ids)
        decision = DecisionAnswer(plans=(plan,), answer_ids=[self.jesse.knoxel_id])
        checked = DecisionAnswer.model_validate_json(decision.model_dump_json(),  # pm-lint: allow PM007 -- model contract round trip
            context=decide.decision_check(work, partner))
        work.state.decisions.append(checked.action_decision(partner))

        routes = routed_decisions(work, [speech_route(), speech_route(), speech_route()])
        proposals = action_dispatches(routes, decision_tick=901)
        eligible = resolve_prerequisites(resolve_same_cycle(proposals), {})  # pm-lint: allow PM005 -- empty receipt map by action ID
        resolved = resolve_conflicts(eligible, groups, request=work.request)
        self.assertEqual([item.status for item in resolved], ["rejected", "rejected", "dispatched"])
        winner = resolved[2]
        for rejected in resolved[:2]:
            self.assertIn(winner.action_id, rejected.rejection_reason)
            self.assertIn("public turn", rejected.rejection_reason)
        self.assertEqual(winner.answer_ids, [self.jesse.knoxel_id])
        self.assertEqual(winner.stimulus_ids, partner.stimulus_ids)
        self.assertEqual(winner.correlation_id, other.correlation_id)
        action_id = self.store_reply(work, winner)
        event = self.resume_one_reply([other.correlation_id])
        story = self.writer_input(event)
        assert story.public_context is not None
        self.assertEqual(story.public_context.answer_ids, winner.answer_ids)
        reply = commit_public_reply(self.ghost, "Still undecided?", winner.correlation_id, commit_id="one-turn",
            addressee_entity_id=self.names["Jesse"], action_id=action_id, context=story.public_context)
        self.assertIsNotNone(reply)
        coverage = ReplyCoverage.read(self.ghost, {self.jesse.knoxel_id, other.knoxel_id})
        self.assertEqual(coverage.resolved, {self.jesse.knoxel_id})
        self.assertEqual(coverage.pending, {other.knoxel_id})


class DispatchCompetitionTests(unittest.TestCase):
    """Deterministic resource and ordering rules at the end of route selection."""

    def setUp(self) -> None:
        self.request = CycleRequest(user_entity_id=1, stimuli=[
            Stimulus(knoxel_id=10, source="minecraft", kind="workflow.event"),
            Stimulus(knoxel_id=11, source="inner_thought", kind="thought.created"),
            Stimulus(knoxel_id=12, source="user_input", kind="user.input", entity_id=1),
            Stimulus(knoxel_id=13, source="mara", kind="user.input", entity_id=2),
        ])
        self.world = ActionDispatch(action_id="world", action_type="Reply", workflow_name="dialogue_story",
            group=ShardKey(kind="workflow", ref="minecraft"), stimulus_ids=[10])
        self.thought = ActionDispatch(action_id="thought", action_type="Reply", workflow_name="dialogue_story",
            group=SELF_SHARD, stimulus_ids=[11])
        self.direct = ActionDispatch(action_id="direct", action_type="Reply", workflow_name="dialogue_story",
            group=ShardKey(kind="entity", ref="1"), stimulus_ids=[12])
        self.second_partner = ActionDispatch(action_id="other", action_type="Reply", workflow_name="dialogue_story",
            group=ShardKey(kind="entity", ref="2"), stimulus_ids=[13])
        self.build = ActionDispatch(action_id="build", action_type="ToolCall", workflow_name="minecraft",
            independent_activity=True, group=self.direct.group, stimulus_ids=[12])

    def select(self, proposals: list[ActionDispatch]) -> list[ActionDispatch]:
        eligible = resolve_prerequisites(resolve_same_cycle(proposals), {})  # pm-lint: allow PM005 -- empty receipt map by action ID
        return resolve_conflicts(eligible, group_stimuli(self.request), request=self.request)

    def test_reconsidered_answer_beats_an_earlier_background_reply(self) -> None:
        self.request.stimuli[2].kind = "entity.action_reconsider"
        self.direct.answer_ids = [7]
        background, answer = self.select([self.world, self.direct])
        self.assertEqual(background.status, "rejected")
        self.assertEqual(answer.status, "dispatched")
        self.assertEqual(answer.answer_ids, [7])

    def test_other_people_and_independent_building_keep_their_own_actions(self) -> None:
        self.world.action_type = "ToolCallAndReply"
        self.world.workflow_name = "minecraft"
        selected = self.select([self.world, self.thought, self.direct, self.second_partner, self.build])
        self.assertEqual([item.action_id for item in selected if item.status == "dispatched"],
                         ["direct", "other", "build"])
        self.assertEqual(selected[0].action_type, "ToolCallAndReply")
        self.assertIn("public turn", selected[0].rejection_reason)

    def test_requested_result_claims_speech_and_does_not_consume_a_private_inquiry(self) -> None:
        self.direct.action_type = "ToolCallAndReply"
        self.direct.workflow_name = "note_task"
        inquiry = ActionDispatch(action_id="inspect", workflow_name="assistant",
            action_type="ToolCall", group=self.direct.group, stimulus_ids=[12])
        background, requested, private = self.select([self.thought, self.direct, inquiry])
        self.assertEqual(background.status, "rejected")
        self.assertEqual(requested.action_type, "ToolCallAndReply")
        self.assertEqual((requested.status, private.status), ("dispatched", "dispatched"))

    def test_unavailable_body_cannot_reserve_speech(self) -> None:
        self.world.action_type = "ToolCall"
        self.world.workflow_name = "minecraft"
        self.direct.action_type = "ToolCallAndReply"
        self.direct.workflow_name = "minecraft_project"
        body, fallback, task = self.select([self.world, self.thought, self.direct])
        self.assertEqual(body.status, "dispatched")
        self.assertIn("body lease", task.rejection_reason)
        self.assertEqual(fallback.status, "dispatched")

    def test_a_rejected_speaker_cannot_release_dependent_work(self) -> None:
        self.build.depends_on = ["world"]
        world, dependent, partner = self.select([self.world, self.build, self.direct])
        self.assertEqual([world.status, dependent.status, partner.status], ["rejected", "rejected", "dispatched"])
        self.assertIn("dependency not released: world", dependent.rejection_reason)

    def test_a_queued_predecessor_cannot_release_the_preferred_speaker(self) -> None:
        self.build.requires_completed = ["missing"]
        self.direct.depends_on = ["build"]
        task, partner, other = self.select([self.build, self.direct, self.thought])
        self.assertEqual([task.status, partner.status, other.status], ["queued", "rejected", "dispatched"])
        self.assertIn("dependency not released: build", partner.rejection_reason)

    def test_background_speech_addresses_one_person_even_without_a_user_entity(self) -> None:
        self.request.user_entity_id = None
        world, own, other = self.select([self.world, self.thought, self.second_partner])
        self.assertEqual([world.status, own.status, other.status], ["dispatched", "rejected", "dispatched"])
