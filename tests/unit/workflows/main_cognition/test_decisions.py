"""Exercise the typed boundaries on either side of model inference.

Start with real, attributed dialogue. Test choice validation, dispatch recovery,
Story preparation, public delivery and forecast eligibility on a real store.
The live cognition probes cover generation and move review.
"""
from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from pydantic import ValidationError

from pm.bus.bus import BusSystem
from pm.bus.envelopes import Envelope
from pm.context_render.prompt import RenderSettings
from pm.context_render.story import record_view
from pm.host.application import Application
from pm.memory.bash_view import MemoryBashTarget
from pm.memory.store import MemoryStore
from pm.records.cognitive_records import ExpectationRecord
from pm.records.cycle_records import ActionPlan, StimulusGroup
from pm.records.cycle_state import PersonaConfig
from pm.records.enums import ActionType, EntityClass, FeatureType, InterlocusType, SourceKind
from pm.records.global_workspace import ShardChange
from pm.records.memory_records import ActionSchemaRecord, Entity, Feature, new_feature
from pm.records.mental_state import FullMentalState, StateEmotions, StateRelationship
from pm.records.workspace import SELF_SHARD, ShardKey
from pm.runs.supervisor import ManagedRunSupervisor
from tests.support import ManualClock, Recorder
from workflows.dialogue_story.host import StoryDialogue
from workflows.dialogue_story.schemas import StoryRequest
from workflows.dialogue_story.standalone import MANIFEST as STORY_MANIFEST
from workflows.dialogue_story.steps import build_story_messages, load_prompts
from workflows.main_cognition.action_request import partner_key, request_shards
from workflows.main_cognition.cycle_work import CycleRequest, CycleWork
from workflows.main_cognition.dispatch import resolve_prerequisites, resolve_same_cycle
from workflows.main_cognition.dispatch_recovery import replay_intents
from workflows.main_cognition.expectations import (
    csm_expectation_ids, offered_expectations, outcome_of, uncounted_stimuli,
)
from workflows.main_cognition.host import (
    apply_expectation_outcomes, dialogue_partner, remap_pending, stage_expectations,
)
from workflows.main_cognition.interval_review import build_interval_review
from workflows.main_cognition.phases import decide, goals, intake
from workflows.main_cognition.phases.appraise import merge_expectations
from workflows.main_cognition.phases.experience import (
    continuation, enter_self_tail, experience_groups, load_experience_prompts, record_experience, seed_phrases,
)
from workflows.main_cognition.phases.model import phase_prompts
from workflows.main_cognition.phases.route import (
    action_dispatches, body_lease, resolve_conflicts, routed_decisions,
)
from workflows.main_cognition.phases.triage import rate_groups
from workflows.main_cognition.schemas import (
    ActionArguments, ActionDispatch, ActionRequest, AppraisalResult, DecisionAnswer, DecisionCheck,
    ExpectationDraft, ExperienceResult, GroupExperience, OpenExpectation, PendingDispatch, RouteAnswer, RouteCheck,
    Stimulus, TriageItem, TriageResult, WorkflowOption,
)
from workflows.main_cognition.story_prefix import StoryPrefix, shard_label
from workflows.public_speech.publication import acknowledge_reply, commit_public_reply


USER_DECISION = "He has dodged choosing four times. Call him a coward for it, then admit that you like it unfinished."
OTHER_DECISION = "She interrupts again. Tell her to wait her turn, with a grin."
WORLD_DECISION = "The mine can wait. Ignore the report for now and keep your eyes on the conversation."
JESSE_WORDS = "Fine, I still won't pick an ending."
MARA_QUESTION = "Can I add a third ending?"
SETTINGS = RenderSettings(context_window=64000, input_fraction=0.8, reserved_output_tokens=4096)


def plan_for(action: str, evidence_ids: list[int], purpose: str = "") -> ActionPlan:
    return ActionPlan(situation="The story is unfinished.", action=action, speech_purpose=purpose,
        intended_effect="Keep the ending open.", evidence_ids=tuple(evidence_ids),
        why_now="The author is still undecided.", objection="The joke might not land.")


def speech_route() -> RouteAnswer:
    return RouteAnswer.model_validate_json('{"action_type":"Reply","workflow_name":"dialogue_story"}',
                                           context=RouteCheck(workflow_names=["dialogue_story"]))


class StoryScene(unittest.TestCase):
    def setUp(self) -> None:
        self.ghost = MemoryStore(PersonaConfig(user_name="Jesse", companion_name="Spamuel",
                                               character_card_story="Spamuel likes unfinished stories."))
        anchor = self.ghost.embedding_index.anchor
        assert anchor is not None
        self.addCleanup(anchor.close)
        self.names: dict[str, int] = {}
        for name, kind in (("Spamuel", EntityClass.Self), ("Jesse", EntityClass.Human), ("Mara", EntityClass.AI)):
            self.names[name] = self.ghost.store_knoxel(Entity(content=name, aliases=[], entity_class=kind)).id
        self.jesse = self.say("Jesse", JESSE_WORDS)

    def say(self, speaker: str, words: str) -> Stimulus:
        user = speaker == "Jesse"
        line = new_feature(self.ghost, words, FeatureType.Dialogue, source=speaker,
            source_kind=SourceKind.User if user else SourceKind.Agent,
            entity_id=self.names[speaker], interlocus=InterlocusType.Public)
        return Stimulus(knoxel_id=line.id, source="user_input" if user else "mara", text=words,
                        correlation_id=f"c-{speaker.lower()}-{line.id}", entity_id=self.names[speaker])

    def cycle(self, stimuli: list[Stimulus]) -> CycleWork:
        view = self.ghost.snapshot(capture=False)
        inputs = [item.knoxel_id for item in stimuli]
        request = CycleRequest(companion_name="Spamuel", user_name="Jesse",
            user_entity_id=self.names["Jesse"], self_entity_id=self.names["Spamuel"],
            entity_names={key: name for name, key in self.names.items()}, stimuli=stimuli,
            records={key: record_view(view.get(key)) for key in inputs},
            interval_review=build_interval_review(view, after_record_id=None),
            available_workflows=[WorkflowOption(name="dialogue_story", description="speak")],
            open_expectations=offered_expectations(view, tuple(inputs)), observed_stimulus_ids=inputs)
        work = intake.start(request)
        work.triage = TriageResult(items=[TriageItem(knoxel_id=key, category="Insignificant") for key in inputs])
        rate_groups(work)
        work.affect.regulation = "reflective"
        return work

    def choose(self, work: CycleWork, group: StimulusGroup, plan: ActionPlan) -> None:
        choice = DecisionAnswer(plans=(plan,))
        checked = DecisionAnswer.model_validate_json(
            choice.model_dump_json(), context=decide.decision_check(work, group))
        work.state.decisions.append(checked.action_decision(group))

    def store_reply(self, work: CycleWork, dispatch: ActionDispatch) -> int:
        """Store an accepted speech request in the same typed form that recovery consumes."""
        partner = partner_key(dispatch.group, work.request.user_entity_id)
        assert partner is not None
        labels = {key: shard_label(key, work.request) for key in (SELF_SHARD, partner)}
        request = ActionRequest(action_id=dispatch.action_id, workflow_name=dispatch.workflow_name,
            content=dispatch.content, group=dispatch.group, partner_entity_id=int(partner.ref),
            partner_name=labels[partner], plan=dispatch.plan, answer_ids=dispatch.answer_ids,
            stimuli=[item for item in work.request.stimuli if item.knoxel_id in dispatch.stimulus_ids],
            shards=request_shards(work.state.workspace, dispatch.group, partner, labels,
                                  work.experience.hidden_for(dispatch.group)))
        pending = PendingDispatch(action_id=dispatch.action_id, workflow_name=dispatch.workflow_name,
            dispatch_status="pending", dispatch_target=dispatch.workflow_name,
            dispatch_correlation=dispatch.correlation_id, dispatch_payload=request)
        return self.ghost.store_knoxel(ActionSchemaRecord(content=dispatch.content, action_type=ActionType.Reply,
                                                         metadata=pending.model_dump(mode="json"))).id

    def recover(self) -> list[Envelope]:
        bus = BusSystem()
        requests = Recorder(bus, "action.request")
        with TemporaryDirectory() as folder:
            supervisor = ManagedRunSupervisor(self.ghost, runtime_root=Path(folder), workflows={}, clock=ManualClock())
            handled = replay_intents(self.ghost, bus, supervisor)
        self.assertEqual(handled, {event.correlation_id for event in requests.events})
        return requests.events

    def writer_input(self, request: Envelope) -> StoryRequest:
        with TemporaryDirectory() as folder:
            writer = StoryDialogue("dialogue_story", Application(BusSystem(), []), None,
                working_target=MemoryBashTarget(self.ghost, "read"), workflow=STORY_MANIFEST,
                tools_factory=None, runtime_root=Path(folder), ghost=self.ghost)
            return StoryRequest.model_validate(writer.prepare_input([request]))


class GroupDecisionTests(StoryScene):
    def test_one_decision_for_each_group_and_each_dispatch_carries_its_group(self) -> None:
        mara = self.say("Mara", MARA_QUESTION)
        coal = new_feature(self.ghost, "Found coal.", FeatureType.WorldEvent, source="minecraft_project")
        world = Stimulus(knoxel_id=coal.id, kind="workflow.event", source="minecraft_project",
                         correlation_id="c-world", text=coal.content)
        work = self.cycle([self.jesse, mara, world])
        groups = work.state.stimulus_groups
        self.assertEqual([group.key for group in groups], [
            ShardKey(kind="entity", ref=str(self.names["Jesse"])),
            ShardKey(kind="entity", ref=str(self.names["Mara"])),
            ShardKey(kind="workflow", ref="minecraft_project")])
        for group, text in zip(groups, [USER_DECISION, OTHER_DECISION, WORLD_DECISION], strict=True):
            self.choose(work, group, plan_for(text, group.stimulus_ids))
        routes = routed_decisions(work, [speech_route(), speech_route(), RouteAnswer(action_type="Ignore")])
        self.assertEqual([item.decision for item in routes], [USER_DECISION, OTHER_DECISION, WORLD_DECISION])
        proposals = action_dispatches(routes, decision_tick=1)
        released = resolve_prerequisites(resolve_same_cycle(proposals), {})
        dispatches = resolve_conflicts(released, groups)
        self.assertEqual([item.status for item in dispatches], ["dispatched", "dispatched"])
        action_ids = [self.store_reply(work, dispatch) for dispatch in dispatches]
        events = self.recover()
        self.assertEqual([event.correlation_id for event in events], [self.jesse.correlation_id, mara.correlation_id])
        for event, key, group, stimulus, text in zip(events, action_ids, groups[:2], [self.jesse, mara],
                                                     [USER_DECISION, OTHER_DECISION], strict=True):
            request = ActionRequest.model_validate(event.payload)
            self.assertEqual((request.knoxel_id, request.group, request.content), (key, group.key, text))
            self.assertEqual(request.stimuli, [stimulus])
            self.assertEqual(request.plan, plan_for(text, [stimulus.knoxel_id]))

    def test_each_group_reads_only_the_self_shard_and_its_own_shard(self) -> None:
        mara = self.say("Mara", MARA_QUESTION)
        work = self.cycle([self.jesse, mara])
        work.attention.changes.append(ShardChange(key=SELF_SHARD))
        overall = "Two people are arguing about endings."
        work.experience = ExperienceResult(text=overall, record_id=record_experience(work, overall))
        enter_self_tail(work, work.experience.record_id)
        for key, text in zip(experience_groups(work), ["Jesse is stalling.", "Mara has another idea."], strict=True):
            record_id = record_experience(work, text)
            enter_self_tail(work, record_id)
            work.experience.groups.append(GroupExperience(key=key, text=text, record_id=record_id))
        self.assertEqual(len(work.state.workspace.self_shard.tail_ids), 3)
        for index, group in enumerate(work.state.stimulus_groups):
            own, other = work.experience.groups[index], work.experience.groups[1 - index]
            prefix = StoryPrefix(work, group=group.key, settings=SETTINGS)
            messages = decide.build_messages(work, phase_prompts("decide"), prefix, group)
            rendered = "\n".join(turn.content.text for turn in messages)
            self.assertIn(work.request.stimuli[index].text, rendered)
            self.assertNotIn(work.request.stimuli[1 - index].text, rendered)
            self.assertIn(own.text, rendered)
            self.assertNotIn(other.text, rendered)
            self.assertNotIn(overall, rendered)
            labels = {key: shard_label(key, work.request) for key in (SELF_SHARD, group.key)}
            shards = request_shards(work.state.workspace, group.key, group.key, labels,
                                    hidden=work.experience.hidden_for(group.key))
            self.assertEqual(shards[0].shard.tail_ids, [own.record_id])
            self.assertEqual([item.name for item in shards], ["self", work.request.entity_names[int(group.key.ref)]])

    def test_all_groups_retain_a_selection_budget_and_their_own_experience(self) -> None:
        work = CycleWork()
        work.state.stimulus_groups = [
            StimulusGroup(key=ShardKey(kind="entity", ref="1"), stimulus_ids=[10]),
            StimulusGroup(key=ShardKey(kind="entity", ref="2"), stimulus_ids=[11]),
            StimulusGroup(key=ShardKey(kind="workflow", ref="minecraft"), stimulus_ids=[12, 13]),
            StimulusGroup(key=SELF_SHARD, stimulus_ids=[14]),
        ]
        work.triage = TriageResult(items=[
            TriageItem(knoxel_id=10, category="Insignificant"),
            TriageItem(knoxel_id=11, category="Moderate"),
            TriageItem(knoxel_id=12, category="Significant"),
            TriageItem(knoxel_id=13, category="Insignificant"),
            TriageItem(knoxel_id=14, category="Critical"),
        ])
        rate_groups(work)
        groups = work.state.stimulus_groups
        self.assertEqual([group.option_count for group in groups], [1, 2, 3, 3])
        self.assertEqual(experience_groups(work), [group.key for group in groups])
        self.assertFalse(work.request.reserved_selection_sources())

    def test_followup_and_reconsideration_share_the_higher_effort_in_either_order(self) -> None:
        message = Stimulus(knoxel_id=11, source="user_input", kind="user.input", entity_id=1,
                           correlation_id="followup", text="What goes in it?")
        marker = Stimulus(knoxel_id=12, source="main_cog", kind="entity.action_reconsider", entity_id=1,
                          correlation_id="unsent", text="The unsent naming reply expired.")
        for stimuli in ([message, marker], [marker, message]):
            work = intake.start(CycleRequest(user_entity_id=1, stimuli=stimuli))
            work.triage = TriageResult(items=[
                TriageItem(knoxel_id=11, category="Moderate"),
                TriageItem(knoxel_id=12, category="Significant"),
            ])
            rate_groups(work)
            group, = work.state.stimulus_groups
            self.assertEqual(group.correlation_id, "followup")
            self.assertEqual(group.category, "Significant")
            self.assertEqual(group.option_count, 3)

    def test_only_the_chosen_public_direction_reaches_the_dialogue_prompt(self) -> None:
        work = self.cycle([self.jesse])
        group = work.state.stimulus_groups[0]
        purpose = "Admit to liking the unfinished story."
        plan = plan_for(USER_DECISION, group.stimulus_ids, purpose)
        self.choose(work, group, plan)
        routes = routed_decisions(work, [speech_route()])
        self.store_reply(work, action_dispatches(routes, decision_tick=1)[0])
        event, = self.recover()
        story = self.writer_input(event)
        self.assertEqual(story.selected_action, USER_DECISION)
        prompt = "\n".join(turn.content.text for turn in build_story_messages(story, load_prompts()))
        self.assertIn(JESSE_WORDS, prompt)
        self.assertEqual(prompt.count(purpose), 1)
        for private in (USER_DECISION, plan.why_now, plan.objection, plan.situation):
            self.assertNotIn(private, prompt)

    def test_a_reply_to_a_second_entity_addresses_her_actual_question(self) -> None:
        mara = self.say("Mara", MARA_QUESTION)
        work = self.cycle([self.jesse, mara])
        group = work.state.stimulus_groups[1]
        purpose = "Invite Mara to pitch her ending."
        self.choose(work, group, plan_for(OTHER_DECISION, group.stimulus_ids, purpose))
        routes = routed_decisions(work, [speech_route()])
        self.store_reply(work, action_dispatches(routes, decision_tick=1)[0])
        event, = self.recover()
        request = ActionRequest.model_validate(event.payload)
        self.assertEqual((request.partner_entity_id, request.partner_name), (self.names["Mara"], "Mara"))
        self.assertEqual([item.name for item in request.shards], ["self", "Mara"])
        story = self.writer_input(event)
        self.assertEqual(story.current_message_speaker, "Mara")
        self.assertEqual(story.current_message_id, mara.knoxel_id)
        self.assertEqual(story.current_user_message, MARA_QUESTION)
        prompt = "\n".join(turn.content.text for turn in build_story_messages(story, load_prompts()))
        self.assertIn(MARA_QUESTION, prompt)
        self.assertIn(purpose, prompt)
        self.assertNotIn(JESSE_WORDS, prompt)
        reply_id = commit_public_reply(self.ghost, "Let's hear it.", "", commit_id="answer-mara",
            addressee_entity_id=request.partner_entity_id, action_id=request.knoxel_id)
        assert reply_id is not None
        view = self.ghost.snapshot()
        for key, partner in ((reply_id, "Mara"), (self.jesse.knoxel_id, "Jesse")):
            line = view.get(key)
            assert isinstance(line, Feature)
            if key == reply_id:
                self.assertEqual(line.addressee_entity_id, self.names["Mara"])
            self.assertEqual(dialogue_partner(line, self.names, self.names["Jesse"], self.names["Spamuel"]),
                             self.names[partner])


class ExperienceTests(StoryScene):
    def test_relationship_is_context_and_a_quiet_moment_needs_no_prefill(self) -> None:
        relationship = StateRelationship.model_validate_json('{"trust":1.0,"affection":1.0}')
        state = FullMentalState(state_relationship=relationship)
        table = load_experience_prompts().seed_phrases
        self.assertEqual(seed_phrases(state, table), [])
        state.state_emotions.joy = 0.6
        state.state_emotions.surprise = 0.35
        self.assertIn("joy", seed_phrases(state, table)[0])
        delta = StateEmotions.model_validate_json('{"surprise":0.3}').to_vector()
        self.assertIn("surprise", seed_phrases(state, table, delta=delta)[0])
        self.assertEqual(seed_phrases(state, table, delta=delta, group_ids=frozenset([1]),
                                      evidence_ids=[1, 2]), [])
        self.assertIn("surprise", seed_phrases(state, table, delta=delta, group_ids=frozenset([1]),
                                                evidence_ids=[1])[0])
        # A large proposed delta cannot turn a negligible readout into a strong feeling.
        self.assertEqual(seed_phrases(FullMentalState(), table, delta=delta), [])

    def test_the_subjective_experience_enters_the_self_tail_and_the_later_prompts(self) -> None:
        work = self.cycle([self.jesse])
        work.attention.changes.append(ShardChange(key=SELF_SHARD))
        text = "I'm tired of waiting for an ending."
        pending = record_experience(work, text)
        work.experience = ExperienceResult(text=text, record_id=pending)
        enter_self_tail(work, pending)
        saved = new_feature(self.ghost, text, FeatureType.SubjectiveExperience, source="Spamuel")
        remap_pending(work, {pending: saved.id})
        self.assertEqual(work.experience.record_id, saved.id)
        self.assertEqual(work.state.workspace.self_shard.tail_ids, [saved.id])
        self.assertEqual(work.attention.changes[0].tail_ids, [saved.id])
        group = work.state.stimulus_groups[0]
        goal_turns = goals.build_messages(work, phase_prompts("goals"), StoryPrefix(work, settings=SETTINGS))
        prefix = StoryPrefix(work, group=group.key, settings=SETTINGS)
        decision_turns = decide.build_messages(work, phase_prompts("decide"), prefix, group)
        for turns in (goal_turns, decision_turns):
            self.assertIn(text, turns[1].content.text)

    def test_the_continuation_follows_the_seed_with_one_space(self) -> None:
        self.assertEqual(continuation("the word hits me", "I feel it...\nAnd right now,"), " the word hits me")
        self.assertEqual(continuation("I feel it... and more", "I feel it..."), " and more")
        self.assertEqual(continuation(" already spaced", "seed"), " already spaced")
        self.assertEqual(continuation("no seed", ""), "no seed")

    def test_seed_phrases_name_the_dominant_feeling_and_the_pressing_need(self) -> None:
        state = FullMentalState()
        state.state_emotions.boredom = 0.85
        state.state_needs.creative_expression = 0.15
        state.state_cognition.mental_aperture = -0.6
        phrases = seed_phrases(state, load_experience_prompts().seed_phrases)
        self.assertIn("My focus becomes narrow, zoning in on one thing...", phrases)
        self.assertIn("A feeling of boredom is intensely present...", phrases)
        self.assertIn("I feel a desperate need for creative expression right now...", phrases)


class ExpectationTests(StoryScene):
    def stage_prediction(self, stimulus: Stimulus, replaces: list[int]) -> ExpectationRecord:
        work = self.cycle([stimulus])
        group = work.state.stimulus_groups[0]
        self.choose(work, group, plan_for(USER_DECISION, group.stimulus_ids))
        routes = routed_decisions(work, [speech_route()])
        dispatch, = action_dispatches(routes, decision_tick=1)
        action_id = self.store_reply(work, dispatch)
        dispatch.expectations = [ExpectationDraft(content="Jesse finally picks an ending.", expected_valence=0.8,
            urgency=0.4, about_entity_ids=[self.names["Jesse"]], supersedes_ids=replaces)]
        batch = self.ghost.begin_batch(f"forecast-{action_id}", embed=False)
        key, = stage_expectations(batch, batch.view(), work, dispatch, action_id)
        self.ghost.commit(batch)
        forecast = self.ghost.snapshot().get(key)
        assert isinstance(forecast, ExpectationRecord)
        self.assertEqual(forecast.created_from_action_id, action_id)
        self.assertEqual(forecast.status, "pending")
        self.assertEqual(forecast.about_entity_ids, [self.names["Jesse"]])
        self.assertEqual(forecast.evidence_ids, [stimulus.knoxel_id])
        self.assertEqual(forecast.metadata["decision"], USER_DECISION)
        self.assertEqual(forecast.metadata["replaces_expectation_ids"], replaces)
        return forecast

    def publish(self, forecast: ExpectationRecord) -> int:
        reply_id = commit_public_reply(self.ghost, "Which ending?", "", commit_id=f"reply-{forecast.id}",
            addressee_entity_id=self.names["Jesse"], action_id=forecast.created_from_action_id)
        assert reply_id is not None
        return reply_id

    def test_an_expectation_is_recorded_for_a_routed_action_and_checked_later(self) -> None:
        forecast = self.stage_prediction(self.jesse, [])
        self.assertEqual(offered_expectations(self.ghost.snapshot()), [])
        acknowledge_reply(self.ghost, self.publish(forecast))
        second = self.say("Jesse", "Okay, maybe the dragon one. Maybe.")
        work = self.cycle([second])
        offered, = work.request.open_expectations
        self.assertEqual((offered.record_id, offered.content), (forecast.id, forecast.content))
        self.assertEqual(uncounted_stimuli(work, offered), [second])
        work.expectations = [outcome_of(offered, 0.9, 0.5, [second.knoxel_id])]
        self.assertEqual(csm_expectation_ids(work), [forecast.id])
        appraisal = merge_expectations(AppraisalResult(), work.expectations)
        self.assertAlmostEqual(appraisal.expectation_error, 0.45 * 0.8 * 0.6, places=4)
        changes = self.ghost.begin_batch("check-forecast", embed=False)
        apply_expectation_outcomes(changes, changes.view(), work)
        self.ghost.commit(changes)
        replay = self.cycle([second])
        checked, = replay.request.open_expectations
        updated = self.ghost.snapshot().get(checked.record_id)
        assert isinstance(updated, ExpectationRecord)
        self.assertEqual(updated.supersedes_id, forecast.id)
        self.assertEqual(updated.status, "pending")
        self.assertEqual(updated.created_from_action_id, forecast.created_from_action_id)
        self.assertEqual(updated.metadata["last_check"], work.expectations[0].model_dump(mode="json"))
        self.assertAlmostEqual(checked.fulfillment, 0.45)
        self.assertEqual(checked.counted_observation_ids, [second.knoxel_id])
        self.assertEqual(uncounted_stimuli(replay, checked), [])

    def test_a_replacement_displaces_an_open_prediction_only_after_delivery(self) -> None:
        first = self.stage_prediction(self.jesse, [])
        acknowledge_reply(self.ghost, self.publish(first))
        second = self.stage_prediction(self.say("Jesse", "Still no ending."), [first.id])
        self.assertEqual([item.record_id for item in offered_expectations(self.ghost.snapshot())], [first.id])
        reply = self.publish(second)
        self.assertEqual([item.record_id for item in offered_expectations(self.ghost.snapshot())], [first.id])
        acknowledge_reply(self.ghost, reply)
        self.assertEqual([item.record_id for item in offered_expectations(self.ghost.snapshot())], [second.id])

    def test_outcome_rules(self) -> None:
        wanted = OpenExpectation(record_id=1, content="a yes", expected_valence=0.8, origin="main_cognition",
                                 counted_observation_ids=[])
        supported = outcome_of(wanted, 1.0, 1.0, [5])
        self.assertEqual((supported.status, supported.fulfillment), ("supported", 1.0))
        self.assertGreater(supported.valence_impact, 0.0)
        self.assertLess(supported.fear_impact, 0.0)
        contradicted = outcome_of(wanted.model_copy(update={"fulfillment": 0.5}), 0.0, 0.9, [5])
        self.assertEqual(contradicted.status, "contradicted")
        self.assertLess(contradicted.valence_impact, 0.0)
        self.assertGreater(contradicted.fear_impact, 0.0)
        unrelated = outcome_of(wanted, 0.5, 0.0, [5])
        self.assertEqual((unrelated.status, unrelated.change, unrelated.valence_impact), ("pending", 0.0, 0.0))


class ConflictTests(unittest.TestCase):
    GROUPS = [StimulusGroup(key=ShardKey(kind="entity", ref="1"), category="Moderate"),
              StimulusGroup(key=ShardKey(kind="workflow", ref="minecraft"), category="Critical"),
              StimulusGroup(key=SELF_SHARD, category="Significant")]

    def dispatch(self, action_id: str, group: ShardKey, workflow: str = "dialogue_story",
                 arguments: ActionArguments | None = None) -> ActionDispatch:
        return ActionDispatch(action_id=action_id, workflow_name=workflow, action_type="ToolCall",
            content=action_id, arguments=arguments or ActionArguments(), group=group, status="dispatched")

    def test_two_actions_cannot_claim_the_same_body_lease(self) -> None:
        talk = self.dispatch("talk", self.GROUPS[0].key, "minecraft")
        mine = self.dispatch("mine", self.GROUPS[1].key, "minecraft_project")
        project = self.dispatch("project", SELF_SHARD, "self_management",
                                ActionArguments(operation="start", workflow_name="minecraft"))
        resolved = resolve_conflicts([talk, mine, project], self.GROUPS)
        # Triage controls precision only. The first primary move gets the lease.
        self.assertEqual([item.status for item in resolved], ["dispatched", "rejected", "rejected"])
        self.assertIn("body lease minecraft already claimed by talk", resolved[1].rejection_reason)
        self.assertEqual(body_lease(self.dispatch("update", SELF_SHARD, "minecraft", ActionArguments(run_id="run-1"))), "")
        self.assertEqual(body_lease(self.dispatch("read", SELF_SHARD, "dialogue_assistant", ActionArguments(minecraft_read="state"))), "")

    def test_one_group_gets_at_most_one_action(self) -> None:
        first = self.dispatch("first", SELF_SHARD)
        second = self.dispatch("second", SELF_SHARD)
        other = self.dispatch("other", self.GROUPS[0].key)
        resolved = resolve_conflicts([first, second, other], self.GROUPS)
        self.assertEqual([item.status for item in resolved], ["dispatched", "rejected", "dispatched"])
        self.assertIn("already acts through first", resolved[1].rejection_reason)

    def test_a_dispatch_that_was_not_released_claims_nothing(self) -> None:
        queued = self.dispatch("queued", self.GROUPS[1].key, "minecraft").model_copy(update={"status": "queued"})
        later = self.dispatch("later", self.GROUPS[0].key, "minecraft")
        resolved = resolve_conflicts([queued, later], self.GROUPS)
        self.assertEqual([item.status for item in resolved], ["queued", "dispatched"])


class DecisionTextTests(unittest.TestCase):
    CHECK = DecisionCheck(workflow_names=["dialogue_story", "minecraft_project"], option_count=1,
                          evidence_ids=frozenset({17}))

    def test_planner_text_and_system_words_are_rejected(self) -> None:
        for text, reason in (("Generate an in-character reply to Jesse.", "task ticket"),
                             ("Validate the mutual agreement.", "task ticket"),
                             ("Respond to Jesse's preference.", "task ticket"),
                             ("Route this to dialogue_story.", "system terms"),
                             ("Start a ToolCall.", "system terms")):
            answer = DecisionAnswer(plans=(plan_for(text, [17]),))
            with self.subTest(text=text), self.assertRaisesRegex(ValidationError, reason):
                DecisionAnswer.model_validate_json(answer.model_dump_json(), context=self.CHECK)

    def test_an_in_character_decision_and_an_empty_choice_are_valid(self) -> None:
        choice = DecisionAnswer(plans=(plan_for(USER_DECISION, [17]),))
        checked = DecisionAnswer.model_validate_json(choice.model_dump_json(), context=self.CHECK)
        self.assertEqual(checked.variants, [USER_DECISION])
        self.assertEqual(checked.selected_plan, choice.plans[0])
        self.assertEqual(DecisionAnswer.model_validate_json('{"plans":[]}', context=self.CHECK).variants, [])
        other = plan_for(OTHER_DECISION, [17]).model_copy(update={"intended_effect": "Invite another writer."})
        multiple = DecisionAnswer(plans=(choice.plans[0], other), selected=1, selection_reason="Keep it open.")
        with self.assertRaisesRegex(ValidationError, "exactly 1"):
            DecisionAnswer.model_validate_json(multiple.model_dump_json(), context=self.CHECK)


class ActionSpaceTests(unittest.TestCase):
    def test_assistant_dialogue_is_not_offered(self) -> None:
        work = CycleWork(request=CycleRequest(available_workflows=[
            WorkflowOption(name="dialogue_story", description="speak"),
            WorkflowOption(name="dialogue_assistant", description="assistant"),
        ]))
        self.assertEqual([item.name for item in decide.available_workflows(work)], ["dialogue_story"])


if __name__ == "__main__":
    unittest.main()
