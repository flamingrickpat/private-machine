"""Deterministic evidence and scheduling checks, independent of model quality."""

import unittest
from datetime import UTC, datetime, timedelta

from pydantic import ValidationError

from pm.paths import REPO_ROOT
from simulation.actors import DeliveryEvidence
from simulation.agents import Agents, StageContext
from simulation.director_review import ReviewResult
from simulation.engine import StagePosition, stage_transition
from simulation.plans import (
    DirectorSettings,
    Fact,
    FactKind,
    ScenarioPlan,
    StageJudgment,
    Step,
    facts_for_scene,
    future_facts,
)
from simulation.simulation_launcher import open_ended_minecraft_plan
from simulation.templates import DailyPlan, DayRequest, SimulationTemplate


class SceneProgressTests(unittest.TestCase):
    def setUp(self) -> None:
        self.start = datetime(2026, 6, 1, 8, tzinfo=UTC)
        self.step = Step(
            id="visit",
            at=self.start,
            instruction="A visit",
            actor_intent="Talk",
            completion="Announce arrival and invite company.",
            fact_ids=["arrival", "invite"],
            minimum_turns=2,
        )
        self.plan = ScenarioPlan(
            title="Visit",
            brief="Arrive at eight.",
            start_time=self.start,
            facts=[
                Fact(
                    id="arrival",
                    text="I have arrived",
                    kind=FactKind.Event,
                    at=self.start,
                ),
                Fact(id="invite", text="Invite company", kind=FactKind.Event),
            ],
            steps=[self.step],
        )

    def delivery(self, number: int, scene: str = "visit") -> DeliveryEvidence:
        return DeliveryEvidence(
            kind="actor",
            speaker="Jesse",
            timestamp=self.start + timedelta(minutes=number),
            target="primary",
            content=f"Delivery {number}",
            delivery_id=f"run:stage:{scene}:turn:{number}",
        )

    def test_only_own_scene_counts_and_only_explicitly_timed_facts_need_the_opening_instant(
        self,
    ) -> None:
        wrong_speaker = self.delivery(2)
        wrong_speaker.speaker = "Another user"
        wrong_target = self.delivery(3)
        wrong_target.target = "secondary"
        reaction = self.delivery(4)
        reaction.delivery_id = "run:reaction:primary:4"
        reply = self.delivery(5)
        reply.kind = "speech"
        other_run = self.delivery(6)
        other_run.delivery_id = "elsewhere:stage:visit:turn:6"
        earlier = self.delivery(7, "previous")
        earlier.content = "A previous scene ran late."
        rows = [
            earlier,
            self.delivery(0),
            self.delivery(1),
            wrong_speaker,
            wrong_target,
            reaction,
            reply,
            other_run,
            self.delivery(8, "following"),
        ]
        context = StageContext(
            run_id="run",
            scenario=self.plan,
            stage=self.step,
            companion_name="Spamuel",
            conversation=rows,
            delivered_fact_ids=[],
        )
        case = Agents.stage_case(context)
        assert case is not None
        self.assertNotIn(earlier.content, case.required)
        self.assertEqual(case.subject, "Delivery 0\nDelivery 1")
        grants = {fact.fact_id: fact.delivery_ids for fact in case.allowed_evidence}
        self.assertEqual(grants["arrival"], ("run:stage:visit:turn:0",))
        self.assertEqual(grants["invite"], ("run:stage:visit:turn:0", "run:stage:visit:turn:1"))
        context.delivered_fact_ids = ["invite"]
        context.conversation = [self.delivery(1)]
        self.assertIsNone(Agents.stage_case(context))

    def test_no_progress_gets_a_follow_up_and_stays_uncredited(self) -> None:
        judgment = StageJudgment(step_complete=False, supported_fact_ids=[], reason="Missing invitation.")
        rows = [self.delivery(0), self.delivery(1)]
        first = stage_transition("run", self.step, rows, {"arrival"}, judgment)
        self.assertFalse(first.advance)
        self.assertIsNone(first.incomplete)
        rows.append(self.delivery(2))
        last = stage_transition("run", self.step, rows, {"arrival"}, judgment)
        self.assertFalse(last.advance)
        self.assertEqual(last.new_fact_ids, ())
        assert last.incomplete is not None
        self.assertEqual(last.incomplete.missing_fact_ids, ("invite",))
        self.assertIn("Missing invitation.", last.incomplete.reason)

    def test_unscored_review_keeps_the_delivery_and_credits_nothing(self) -> None:
        rejected = ReviewResult(build_id="review-id", samples=2, answer=None, diagnostic="Ineligible actor delivery.")
        judgment = Agents.stage_verdict(rejected)
        self.assertIn(rejected.build_id, judgment.reason)
        self.assertIn(rejected.diagnostic, judgment.reason)
        self.assertIsNone(judgment.failure)
        self.assertFalse(judgment.step_complete)
        self.assertFalse(judgment.fact_evidence)
        result = stage_transition("run", self.step, [self.delivery(0)], set(), judgment)
        self.assertEqual(result.scene_turns, 1)
        self.assertIsNone(result.incomplete)

    def test_new_evidence_continues_the_scene_and_can_complete_it(self) -> None:
        rows = [self.delivery(0), self.delivery(1), self.delivery(2)]
        partial = StageJudgment(
            step_complete=False,
            supported_fact_ids=["arrival"],
            reason="Arrival.",
            fact_evidence={"arrival": ["run:stage:visit:turn:0"]},  # pm-lint: allow PM005 -- fact ID to delivery IDs
        )
        progress = stage_transition("run", self.step, rows, set(), partial)
        self.assertIsNone(progress.incomplete)
        self.assertFalse(progress.advance)
        rows.append(self.delivery(3))
        done = StageJudgment(
            step_complete=True,
            supported_fact_ids=["invite"],
            reason="Invitation.",
            fact_evidence={"invite": ["run:stage:visit:turn:3"]},  # pm-lint: allow PM005 -- fact ID to delivery IDs
        )
        result = stage_transition("run", self.step, rows, {"arrival"}, done)
        self.assertTrue(result.advance)
        self.assertIsNone(result.incomplete)

    def test_writer_gets_pending_detail_but_only_reviewer_gets_future_goals(
        self,
    ) -> None:
        later = Step(
            id="other",
            at=self.start,
            instruction="Later.",
            actor_intent="Chat.",
            completion="Continue.",
            fact_ids=["other"],
        )
        self.plan.steps.append(later)
        self.plan.facts.append(Fact(id="other", text="Future news.", kind=FactKind.Commitment))
        pending = facts_for_scene(self.plan, self.step, {"arrival"})
        self.assertEqual([fact.id for fact in pending], ["invite"])
        self.assertEqual([fact.id for fact in future_facts(self.plan, 1)], ["other"])
        self.plan.facts[0].kind = FactKind.Commitment
        self.assertEqual(
            [fact.id for fact in facts_for_scene(self.plan, later, {"arrival"})],
            ["arrival", "other"],
        )

    def test_generated_schedule_is_not_an_exact_delivery_instruction(self) -> None:
        request = DayRequest(
            title="Visit",
            brief="A visit",
            day_number=1,
            director=DirectorSettings(),
            scene_times=[self.start],
            target="primary",
            speaker="Jesse",
            companion="Spamuel",
            previous_scenes=[],
        )
        day = DailyPlan(
            title=self.plan.title,
            brief=self.plan.brief,
            start_time=self.plan.start_time,
            facts=self.plan.facts,
            steps=self.plan.steps,
        )
        with self.assertRaisesRegex(ValueError, "ordinary scene goals"):
            day.check_timing(request)
        day.timing_sources["arrival"] = "At eight"
        with self.assertRaisesRegex(ValueError, "Quote"):
            day.check_timing(request)
        request.director.scheduled_events = "At eight Jesse reports arriving."
        day.check_timing(request)
        day.timing_sources.clear()
        day.facts[0].at = None
        day.check_timing(request)

    def test_baseline_schedules_leave_goals_open_across_turns(self) -> None:
        directory = REPO_ROOT / "test_data/simulation/baseline-v1"
        for name in (
            "jesse-spamuel",
            "jesse-spamuel-minecraft",
            "jesse-two-spamuels",
            "two-spamuels-minecraft",
        ):
            template = SimulationTemplate.model_validate_json((directory / f"{name}.json").read_bytes())
            assert template.plan is not None
            self.assertTrue(all(fact.at is None for fact in template.plan.facts))
            self.assertEqual(len({step.at for step in template.plan.steps}), 6)

    def test_free_play_preserves_remote_jesse_and_invites_only_the_companion_bodies(self) -> None:
        directory = REPO_ROOT / "test_data/simulation/baseline-v1"
        for scenario in ("jesse-spamuel-minecraft", "two-spamuels-minecraft"):
            template = SimulationTemplate.model_validate_json((directory / f"{scenario}.json").read_bytes())
            assert template.plan is not None
            free = open_ended_minecraft_plan(template)
            if scenario == "two-spamuels-minecraft":
                self.assertEqual(free.director.actor_guidance, template.director.actor_guidance)
                self.assertEqual(free.director.free_play_intents, ())
                self.assertIsNone(free.director.actor_writer_recipe)
            self.assertIn("she/her", free.director.actor_guidance)
            self.assertIn("no avatar", free.director.actor_guidance)
            self.assertEqual([step.target for step in free.steps], [body.id for body in template.participants])
            self.assertTrue(all(step.speaker == "Jesse" and step.at == free.start_time for step in free.steps))
            self.assertTrue(all(fact.at == free.start_time for fact in free.facts))
            self.assertTrue(all(fact.at is None for fact in template.plan.facts))

    def test_solo_free_play_keeps_the_invitation_and_varied_phone_motives_on_resume(self) -> None:
        path = REPO_ROOT / "test_data/simulation/baseline-v1/jesse-spamuel-minecraft.json"
        template = SimulationTemplate.model_validate_json(path.read_bytes())
        assert template.plan is not None
        free = open_ended_minecraft_plan(template)
        loaded = ScenarioPlan.model_validate_json(free.model_dump_json())  # pm-lint: allow PM007 -- frozen scenario wire round trip
        self.assertIn("wood", template.plan.facts[0].text)
        self.assertIn("of his own choosing", loaded.steps[0].instruction)
        self.assertNotIn("gather wood", loaded.facts[0].text)
        self.assertIn("your phone", loaded.director.actor_guidance)
        writer = loaded.director.actor_writer_recipe
        assert writer is not None
        self.assertIn("only player", writer.instruction)
        self.assertIsNone(template.plan.director.actor_writer_recipe)
        self.assertEqual(template.plan.director.free_play_intents, ())
        count = len(loaded.director.free_play_intents)
        self.assertGreater(count, 3)
        previous = loaded.start_time
        intents: list[str] = []
        for turn in range(1, count * 2 + 1):
            step = loaded.minecraft_follow_up(turn, previous)
            self.assertEqual(step, free.minecraft_follow_up(turn, previous))
            self.assertEqual(step.at, previous + timedelta(minutes=30))
            self.assertEqual(step.target, "primary")
            self.assertEqual(step.fact_ids, [])
            intents.append(step.actor_intent)
            previous = step.at
        self.assertCountEqual(intents[:count], loaded.director.free_play_intents)
        self.assertCountEqual(intents[count:], loaded.director.free_play_intents)
        self.assertNotEqual(intents[:count], intents[count:])

    def test_solo_texts_leave_room_after_an_unanswered_pair(self) -> None:
        path = REPO_ROOT / "test_data/simulation/baseline-v1/jesse-spamuel-minecraft.json"
        plan = open_ended_minecraft_plan(SimulationTemplate.model_validate_json(path.read_bytes()))
        first = DeliveryEvidence(kind="actor", speaker="Jesse", timestamp=self.start, content="Morning",
                                 delivery_id="a", target="primary")
        second = DeliveryEvidence(kind="actor", speaker="Jesse", timestamp=self.start + timedelta(minutes=30),
                                  content="On the bus", delivery_id="b", target="primary")
        answer = DeliveryEvidence(kind="speech", speaker="Spamuel", timestamp=self.start + timedelta(minutes=45),
                                  content="Hi", source="primary")
        state = StagePosition(turn=2, step_index=0, clock=second.timestamp, pending_input=None,
                              participants=[], timeline=[first, second])
        delayed = state.minecraft_follow_up(plan, "b")
        self.assertEqual(delayed.at, second.timestamp + timedelta(minutes=90))
        state.timeline.append(answer)
        self.assertEqual(state.minecraft_follow_up(plan, "b"), delayed)
        third = DeliveryEvidence(kind="actor", speaker="Jesse", timestamp=delayed.at, content="Back now",
                                 delivery_id="c", target="primary")
        state.timeline.append(third)
        state.turn += 1
        self.assertEqual(state.minecraft_follow_up(plan, "c").at, third.timestamp + timedelta(minutes=30))
        with self.assertRaisesRegex(ValueError, "no recorded invitation"):
            state.minecraft_follow_up(plan, "missing")

    def test_a_fact_cannot_be_credited_twice_by_different_scenes(self) -> None:
        later = Step(
            id="later",
            at=self.start,
            instruction="Chat",
            actor_intent="Talk",
            completion="Visit",
            fact_ids=["invite"],
        )
        with self.assertRaisesRegex(ValidationError, "exactly one scene"):
            ScenarioPlan(
                title="Visit",
                brief="Visit",
                start_time=self.start,
                facts=self.plan.facts,
                steps=[self.step, later],
            )
