"""Wait boundaries with real stores, checkpoints, bus delivery and main-cycle commits.

Explicit routes test scheduling only. These checks do not establish
persona behavior, model selection of Sleep, or companion quality.
"""

from pm import vclock
from pm.vclock import VirtualClock

from pm.host.application import Application
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
import sqlite3
import unittest

from pydantic import ValidationError

from pm.bus.bus import BusSystem
from pm.bus.envelopes import new_envelope
from pm.llm.activation import ModelActivation
from pm.llm.config import load_config, resolve_connection
from pm.llm.stage_model import LazyStageModel
from pm.memory.bash_view import MemoryBashTarget
from pm.memory.snapshot import GhostCancelled
from pm.memory.store import MemoryStore
from pm.paths import REPO_ROOT
from pm.records.enums import EntityClass, FeatureType
from pm.records.memory_records import Entity, new_feature
from pm.records.global_workspace import GwtTurnRecord
from tests.support import Recorder
from tests.unit.test_design_contracts import small_ghost
from workflows.cognitive_control.host import CognitiveControl
from workflows.cognitive_control.schemas import ControlConfig, WaitRequest
from workflows.main_cognition.cycle_work import CycleRequest, CycleWork
from workflows.main_cognition.dispatch import resolve_same_cycle
from workflows.main_cognition.host import MainCogLoop, MainCognitionOptions
from workflows.main_cognition.needs_contract import NeedsAnswer
from workflows.main_cognition.needs_evidence import build_packet
from workflows.main_cognition.phases.appraise import apply_needs, before_appraisal
from workflows.main_cognition.phases.commit import wait_request
from workflows.main_cognition.phases.intake import start
from workflows.main_cognition.phases.route import action_dispatches
from workflows.main_cognition.schemas import (ActionArguments, ActionDispatch, RouteAnswer, RoutedDecision,
                                              RouteChoice)
from workflows.memory_consolidation.artifact_consolidation import Consolidator
from workflows.public_speech.user_input import UserInputProxy


class WaitTests(unittest.TestCase):
    def setUp(self):
        self.ghost = small_ghost()
        self.bus = BusSystem()
        self.world_clock = VirtualClock(datetime(2026, 10, 17, 12))
        self.events = Recorder(self.bus)
        self.control = self.controller()

    def controller(self, ghost=None, **kwargs):
        return CognitiveControl("cognitive_control", Application(self.bus, [], clock=self.world_clock), 1,
                                ghost=ghost or self.ghost, **kwargs)

    def arm(self, seconds=30, control=None, commit_id="wait"):
        control = control or self.control
        batch = control.ghost.begin_batch(commit_id, new_tick=True)
        batch.set_gwt(GwtTurnRecord(tick_id=batch.tick_id))
        control.commit(batch, WaitRequest(seconds=seconds), control.generation)
        return batch

    def external(self):
        from tests.unit.workflows.main_cognition.test_cognition_state import _store
        key = _store(self.ghost, "a new message")
        return new_envelope("user_input", "data", "user.input", "new-input", {"knoxel_id": key})

    def wakes(self, ghost=None):
        return [record for record in (ghost or self.ghost).all_features
                if record.metadata.get("control_kind") == "inference_wake"]

    def test_wait_is_durable_and_timer_makes_no_event_before_deadline(self):
        with TemporaryDirectory() as tmp:
            self.ghost.checkpoint = Path(tmp) / "ghost.pickle"
            self.arm()
            self.control.handle_batch([])
            reopened = MemoryStore.from_checkpoint(self.ghost.checkpoint)
            self.assertTrue(self.controller(reopened).waiting())
            self.assertEqual(self.events.events, [])
            self.assertEqual(self.wakes(), [])

    def test_checkpoint_failure_accepts_neither_result_nor_wait(self) -> None:
        with TemporaryDirectory() as tmp:
            self.ghost.checkpoint = Path(tmp)  # A real directory cannot be a checkpoint file.
            before = self.ghost.state_dict()
            batch = self.ghost.begin_batch("failed-commit", new_tick=True)
            new_feature(self.ghost, "unaccepted result", FeatureType.Thought, source="test", changes=batch)
            with self.assertRaises(sqlite3.OperationalError) as failure:
                self.control.commit(batch, WaitRequest(seconds=30), 0)
            self.assertEqual(failure.exception.sqlite_errorcode, sqlite3.SQLITE_CANTOPEN_ISDIR)
            self.assertEqual(self.ghost.state_dict(), before)
            self.assertFalse(self.control.waiting())

    def test_new_input_invalidates_a_sleep_already_in_flight(self):
        generation = self.control.generation
        self.control.observe(self.external())
        self.control.commit(self.ghost.begin_batch("late-sleep"), WaitRequest(seconds=30), generation)
        self.assertFalse(self.control.waiting())
        rejected = [record for record in self.ghost.all_features
                    if record.metadata.get("control_kind") == "inference_wait_rejected"]
        self.assertEqual(rejected[0].metadata["status"], "superseded")

    def test_input_observed_before_run_but_not_in_batch_prevents_wait(self):
        envelope = self.external()
        self.control.observe(envelope)
        self.control.commit(self.ghost.begin_batch("not-handled-yet"), WaitRequest(seconds=30), self.control.generation)
        self.assertFalse(self.control.waiting())
        self.control.commit(self.ghost.begin_batch("handled"), WaitRequest(seconds=30), self.control.generation,
                            envelope_ids={envelope.id})
        self.assertTrue(self.control.waiting())

    def test_repeated_commit_does_not_rearm_or_advance_the_fence(self):
        self.arm()
        generation = self.control.generation
        self.world_clock.set(self.world_clock.now() + timedelta(seconds=10))
        self.arm(commit_id="wait")
        self.assertEqual(self.control.generation, generation)
        self.assertEqual(len([record for record in self.ghost.all_features
                              if record.metadata.get("control_kind") == "inference_wait"]), 1)

    def test_host_enforces_operator_maximum_on_a_valid_model_duration(self):
        control = self.controller(config=ControlConfig(maximum_wait_seconds=5))
        self.arm(seconds=100, control=control)
        self.world_clock.set(self.world_clock.now() + timedelta(seconds=5))
        control.handle_batch([])
        self.assertEqual(len(self.wakes()), 1)
        self.assertEqual(self.wakes()[0].metadata["elapsed_seconds"], 5)

    def test_timeout_commits_once_and_replays_only_until_main_acknowledges(self):
        with TemporaryDirectory() as tmp:
            self.ghost.checkpoint = Path(tmp) / "ghost.pickle"
            self.arm()
            self.world_clock.set(self.world_clock.now() + timedelta(seconds=50))
            self.control.handle_batch([])
            self.control.handle_batch([])
            self.assertEqual(len(self.events.events), 1)
            wake = self.wakes()[0]
            self.assertEqual(wake.metadata["elapsed_seconds"], 50)
            reopened = MemoryStore.from_checkpoint(self.ghost.checkpoint, raw=True)
            controller = self.controller(reopened)
            controller.handle_batch([])
            self.assertEqual(len(self.events.events), 2)
            self.assertEqual(self.events.events[-1].payload["knoxel_id"], wake.id)
            controller.commit(reopened.begin_batch("accept-wake"), None, controller.generation, wake_ids=[wake.id])
            restored = MemoryStore.from_checkpoint(self.ghost.checkpoint, raw=True)
            self.controller(restored).handle_batch([])
            self.assertEqual(len(self.events.events), 2)
            self.assertEqual(len(self.wakes(restored)), 1)

    def test_crash_after_wake_commit_before_delivery_does_not_lose_wake(self):
        with TemporaryDirectory() as tmp:
            self.ghost.checkpoint = Path(tmp) / "ghost.pickle"
            self.arm()
            self.world_clock.set(self.world_clock.now() + timedelta(seconds=30))
            def broken_delivery(envelope, recipient):
                raise ConnectionError("publication interrupted")
            self.bus.observer = broken_delivery
            with self.assertRaises(ConnectionError):
                self.control.handle_batch([])
            self.assertEqual(len(self.wakes()), 1)
            self.assertEqual(self.events.events, [])
            self.bus.observer = None
            reopened = MemoryStore.from_checkpoint(self.ghost.checkpoint, raw=True)
            self.controller(reopened).handle_batch([])
            self.assertEqual(self.events.events[0].topic, "cognition.wake")

    def test_startup_cannot_sleep_over_an_unconsumed_timeout(self):
        self.arm()
        self.world_clock.set(self.world_clock.now() + timedelta(seconds=30))
        self.control.handle_batch([])
        wake = self.wakes()[0]
        self.control.commit(self.ghost.begin_batch("startup-sleep"), WaitRequest(seconds=30), self.control.generation)
        self.assertFalse(self.control.waiting())
        self.control.commit(self.ghost.begin_batch("timeout-choice"), WaitRequest(seconds=30),
                            self.control.generation, wake_ids=[wake.id])
        self.assertTrue(self.control.waiting())
        self.assertEqual(self.ghost.get_knoxel_by_id(wake.id).metadata["wake_status"], "consumed")

    def test_cancelled_main_releases_wake_for_replay(self):
        self.arm()
        self.world_clock.set(self.world_clock.now() + timedelta(seconds=30))
        self.control.handle_batch([])
        self.control.release_wakes(self.events.events[:])
        self.control.handle_batch([])
        self.assertEqual(len(self.events.events), 2)
        self.assertEqual(len(self.wakes()), 1)

    def test_external_wake_does_not_invent_a_timer_event_or_speech(self):
        self.arm()
        envelope = self.external()
        self.control.observe(envelope)
        self.control.handle_batch([])
        self.assertFalse(self.control.waiting())
        self.assertEqual(self.events.events, [])
        self.assertEqual(self.wakes(), [])

    def test_shutdown_at_the_timer_commit_boundary_does_not_become_an_application_error(self):
        self.arm()
        before = self.ghost.state_dict()
        self.world_clock.set(self.world_clock.now() + timedelta(seconds=30))
        self.control.stop()
        self.control.handle_batch([])
        self.assertEqual(self.ghost.state_dict(), before)
        self.assertEqual(self.events.events, [])

    def test_self_feedback_and_nonterminal_worker_telemetry_do_not_wake(self):
        self.arm()
        for topic, payload in [("thought.created", {}), ("gwt.updated", {}),
                               ("system.lifecycle", {}), ("workflow.event", {"event": "running"})]:
            self.control.observe(new_envelope("test", "data", topic, "", payload))
        self.assertTrue(self.control.waiting())

    def test_arrival_alone_preserves_private_work_but_a_wait_invalidates_it(self) -> None:
        batch = self.ghost.begin_batch("private")
        thought = new_feature(self.ghost, "independent thought", FeatureType.Thought, source="test", changes=batch)
        generation = self.control.generation
        envelope = self.external()
        self.control.observe(envelope)
        self.control.commit_private(batch, generation)
        self.assertIn(thought.id, self.ghost.all_knoxels)
        late = self.ghost.begin_batch("already-calculating")
        self.control.commit(self.ghost.begin_batch("wait"), WaitRequest(seconds=30),
                            self.control.generation, envelope_ids={envelope.id})
        with self.assertRaises(GhostCancelled):
            self.control.commit_private(late, generation)
        with self.assertRaises(GhostCancelled):
            self.control.commit_private(late, self.control.generation)
        self.control.observe(self.external())
        self.assertFalse(self.control.waiting())
        with self.assertRaises(GhostCancelled):
            self.control.commit_private(late, generation)
        self.assertNotIn("already-calculating", self.ghost.applied_commits)

    def test_queued_old_thought_is_filtered_but_current_external_input_is_retained(self) -> None:
        thought = new_feature(self.ghost, "old thought", FeatureType.InnerMonologue, source="test",
                              metadata={"control_generation": self.control.generation})
        old = new_envelope("inner_thought", "data", "thought.created", "", {"knoxel_id": thought.id})
        self.arm()
        fresh = self.external()
        self.control.observe(fresh)
        accepted, generation = self.control.admit([old, fresh])
        self.assertEqual(accepted, [fresh])
        self.assertEqual(generation, self.control.generation)

    def test_sleep_rejects_bad_timeouts_inside_the_typed_stage_boundary(self):
        for value in (0, -1, 86401, float("inf"), float("nan"), True, "later", None):
            with self.subTest(value=value), self.assertRaises(ValidationError):
                RouteAnswer.model_validate({"action_type": "Sleep", "arguments": {"timeout_seconds": value}})
        answer = RouteAnswer.model_validate({"action_type": "Sleep", "arguments": {"timeout_seconds": 30}})
        self.assertEqual(answer.arguments.timeout_seconds, 30)


class KernelWaitTests(unittest.TestCase):
    def test_restart_preserves_wait_without_redispatching_its_pending_user_source(self) -> None:
        from workflows.companion import build_app

        ghost = small_ghost()
        source = new_feature(ghost, "please wait", FeatureType.Dialogue, source=ghost.get_user_name(),
                             metadata={"exchange_correlation": "paused", "exchange_status": "pending"})
        with TemporaryDirectory() as tmp:
            clock = VirtualClock(datetime(2026, 10, 17))
            control = CognitiveControl("cognitive_control", Application(BusSystem(), [], clock=clock), 1, ghost=ghost)
            control.commit(ghost.begin_batch("accepted-wait"), WaitRequest(seconds=300), 0, source_ids=[source.id])
            app = build_app(None, Path(tmp), ghost=ghost, cognition="real", clock=clock,
                            config_path="config.yaml.example", record_lifecycle=False, world_poll_seconds=None)
            try:
                assert app.cognitive_control is not None
                self.assertTrue(app.cognitive_control.waiting())
                self.assertEqual(app.main_cog.mailbox.take_batch(app.main_cog.stop_event, 0), [])
                self.assertEqual(ghost.get_knoxel_by_id(source.id).metadata["exchange_status"], "pending")
            finally:
                app.shutdown()
                app.join()

    def test_wake_outbox_cannot_be_replayed_as_public_speech(self) -> None:
        from workflows.companion import build_app

        ghost = small_ghost()
        world_clock = VirtualClock(datetime(2026, 10, 17))
        control = CognitiveControl("cognitive_control", Application(BusSystem(), [], clock=world_clock), 1,
                                   ghost=ghost)
        control.commit(ghost.begin_batch("wait"), WaitRequest(seconds=3), 0)
        world_clock.set(world_clock.now() + timedelta(seconds=3))
        control.handle_batch([])
        with TemporaryDirectory() as tmp:
            app = build_app(None, Path(tmp), ghost=ghost, cognition="real", clock=world_clock,
                            config_path="config.yaml.example", record_lifecycle=False, world_poll_seconds=None)
            try:
                assert app.cognitive_control is not None
                self.assertEqual(app.user_input.mailbox.take_batch(app.user_input.stop_event, 0), [])
                self.assertEqual(app.main_cog.mailbox.take_batch(app.main_cog.stop_event, 0), [])
                app.cognitive_control.handle_batch([])
                queued = app.main_cog.mailbox.take_batch(app.main_cog.stop_event, 0)
                self.assertEqual([item.topic for item in queued], ["cognition.wake"])
            finally:
                app.shutdown()
                app.join()


class MainWaitAcceptanceTests(unittest.TestCase):
    """Supply the chosen route at the real main host's commit boundary."""

    def setUp(self) -> None:
        self.directory = Path(self.enterContext(TemporaryDirectory()))
        self.clock = VirtualClock(datetime(2026, 10, 17))
        previous_clock = vclock.active()
        vclock.install(self.clock)
        self.addCleanup(vclock.install, previous_clock)
        self.ghost = small_ghost()
        self.ghost.store_knoxel(Entity(content="Spamuel", aliases=[], entity_class=EntityClass.Self))
        self.ghost.store_knoxel(Entity(content="Jesse", aliases=[], entity_class=EntityClass.Human))
        self.ghost.accept_import()
        self.bus = BusSystem()
        app = Application(self.bus, [], clock=self.clock)
        self.control = CognitiveControl("cognitive_control", app, 1, ghost=self.ghost)
        self.input = UserInputProxy("user_input", app, self.ghost, print)
        self.input.cognitive_control = self.control
        self.target = MemoryBashTarget(self.ghost, "read")
        model = LazyStageModel(resolve_connection(load_config(REPO_ROOT / "config.yaml.example")), ModelActivation())
        self.main = MainCogLoop("main_cog", app, None, ghost=self.ghost, working_target=self.target,
            workflow=REPO_ROOT / "workflows/main_cognition/main_cognition.workflow.md",
            runtime_root=self.directory, stage_model=model, options=MainCognitionOptions(),
            consolidator=Consolidator(self.ghost))
        self.main.cognitive_control = self.control
        self.bus.subscribe(self.main.module_id, self.main.accepts, self.main.deliver)
        self.requests = Recorder(self.bus, "action.request")

    def commit_choice(self, route: RouteChoice, purpose: str) -> int:
        """Accept exactly one queued input and commit its route, returning the source ID."""
        pending = self.main.mailbox.take_batch(self.main.stop_event, 0)
        batch, generation = self.control.admit(pending)
        source, = batch
        self.main._control_generation = generation
        self.main._private_only = source.topic == "thought.created"
        self.main.invocation_id = "choice-" + source.id
        self.main.last_environment = self.target.open(self.main.invocation_id)
        cycle = start(CycleRequest.model_validate(self.main.prepare_input(batch)))
        state = before_appraisal(cycle)
        packet = build_packet(cycle, state.state_needs)
        apply_needs(cycle, cycle.appraisal, packet, NeedsAnswer(changes=[]), prestate=state)
        group, = cycle.state.stimulus_groups
        source_id, = group.stimulus_ids
        cycle.experience.text = purpose
        cycle.experience.record_id = -2
        cycle.routes = [RoutedDecision(group=group.key, stimulus_ids=group.stimulus_ids, decision=purpose,
                                      correlation_id=group.correlation_id, route=route)]
        proposals = action_dispatches(cycle.routes, decision_tick=self.ghost.current_tick_id + 1)
        cycle.dispatches = resolve_same_cycle(proposals)
        cycle.wait_request = wait_request(cycle)
        self.main.publish_output(cycle.model_dump(mode="json"), batch)  # pm-lint: allow PM007 -- finished cycle wire format
        self.main.application.raise_if_error()
        return source_id

    def test_sleep_commits_with_its_turn_and_wakes_on_new_input(self) -> None:
        self.input.submit("Leave me quiet for now.")
        sleep = RouteChoice(action_type="Sleep", arguments=ActionArguments(timeout_seconds=30))
        key = self.commit_choice(sleep, "Leave Jesse in peace.")
        self.assertTrue(self.control.waiting())
        self.assertEqual(self.requests.events, [])
        self.assertEqual(self.ghost.states[-1].claimed_ids(), [key])
        self.assertEqual(len(self.ghost.gwt_turns_of("main")), 1)
        wait, = [item for item in self.ghost.all_features if item.metadata.get("control_kind") == "inference_wait"]
        self.assertEqual(wait.tick_id, self.ghost.states[-1].tick_id)
        self.assertEqual(wait.metadata["seconds"], 30)
        self.input.submit("Actually, hello again.")
        self.assertFalse(self.control.waiting())
        heard = self.commit_choice(RouteChoice(action_type="Reply", workflow_name="dialogue_story"), "Greet Jesse.")
        self.assertEqual(self.ghost.states[-1].claimed_ids(), [heard])
        self.assertEqual(len(self.requests.events), 1)

    def test_wait_after_private_work_also_parks_the_already_appraised_user_source(self) -> None:
        self.input.submit("I want silence.")
        source_id = self.commit_choice(RouteChoice(action_type="Ignore"), "Keep quiet.")
        thought = new_feature(self.ghost, "I will stop active thought", FeatureType.InnerMonologue,
            source="Spamuel", metadata={"control_generation": self.control.generation})
        self.bus.put(new_envelope("inner_thought", "data", "thought.created", "", {"knoxel_id": thought.id}))
        self.commit_choice(RouteChoice(action_type="Sleep"), "Rest for a while.")
        self.assertTrue(self.control.waiting())
        self.assertEqual(self.ghost.states[-1].claimed_ids(), [thought.id])
        self.assertIn(source_id, self.control.paused_source_ids())
        self.assertEqual(self.ghost.snapshot({source_id}).get(source_id).metadata["exchange_status"], "pending")
        self.assertFalse(self.requests.events)

    def test_timeout_is_system_scheduling_and_duplicate_delivery_needs_no_second_cycle(self) -> None:
        self.control.commit(self.ghost.begin_batch("wait"), WaitRequest(seconds=3), self.control.generation)
        self.clock.set(self.clock.now() + timedelta(seconds=3))
        self.control.handle_batch([])
        wake, = [item for item in self.ghost.all_features if item.metadata.get("control_kind") == "inference_wake"]
        self.assertEqual(wake.metadata["wake_status"], "pending")
        consumed = self.commit_choice(RouteChoice(action_type="Idle"), "Stay quiet after the timer.")
        self.assertEqual(consumed, wake.id)
        self.assertEqual(self.ghost.snapshot({wake.id}).get(wake.id).metadata["wake_status"], "consumed")
        count = len(self.ghost.states)
        duplicate = new_envelope("cognitive_control", "data", "cognition.wake", "", {"knoxel_id": wake.id})
        self.bus.put(duplicate)
        self.assertTrue(self.main.step(block=False))
        self.assertEqual(len(self.ghost.states), count)
        self.assertFalse(self.requests.events)


class QuietWindowTests(unittest.TestCase):
    """The quiet window that a spoken reply arms. Scheduling only.

    These checks do not establish that a model chooses to speak, nor that a
    wait produces a better reply.
    """

    def work(self, post_reply_seconds, actions, statuses=(), routes=()):
        work = CycleWork(request=CycleRequest(post_reply_seconds=post_reply_seconds))
        work.dispatches = [ActionDispatch(action_type=action, status=status)
                           for action, status in zip(actions, statuses or ["dispatched"] * len(actions))]
        work.routes = list(routes)
        return work

    def test_a_spoken_reply_arms_the_window(self):
        for action in ("Reply", "ToolCallAndReply"):
            wait = wait_request(self.work(600, [action]))
            self.assertIsNotNone(wait, action)
            self.assertEqual(wait.seconds, 600)

    def test_a_cycle_that_said_nothing_arms_no_window(self):
        self.assertIsNone(wait_request(self.work(600, [])))
        self.assertIsNone(wait_request(self.work(600, ["ToolCall"])))
        # A rejected reply never reached the partner, so nothing is owed.
        self.assertIsNone(wait_request(self.work(600, ["Reply"], ["rejected"])))

    def test_the_operator_can_disable_the_window(self):
        self.assertIsNone(wait_request(self.work(0, ["Reply"])))

    def test_expired_reply_cannot_arm_a_wait_for_independent_work(self) -> None:
        work = CycleWork(request=CycleRequest(post_reply_seconds=600))
        draft = ActionDispatch(action_type="Reply", status="dispatched")
        mining = ActionDispatch(action_type="ToolCall", workflow_name="minecraft", status="dispatched")
        work.dispatches = [draft, mining]
        self.assertIsNotNone(wait_request(work))
        self.assertIsNone(wait_request(work, released=[]))
        self.assertIsNone(wait_request(work, released=[mining]))
        self.assertIsNotNone(wait_request(work, released=[draft, mining]))

    def test_explicit_sleep_survives_a_deferred_reply(self) -> None:
        work = CycleWork(request=CycleRequest(post_reply_seconds=600))
        work.routes = [RoutedDecision(decision="Rest for a minute.", route=RouteChoice(
            action_type="Sleep", arguments=ActionArguments(timeout_seconds=60)))]
        work.dispatches = [ActionDispatch(action_type="Reply", status="dispatched")]
        wait = wait_request(work, released=[])
        assert wait is not None
        self.assertEqual(wait.seconds, 60)
        self.assertEqual(wait.reason, "Rest for a minute.")

    def test_a_sleep_route_keeps_its_own_wait(self):
        sleep = RoutedDecision(route=RouteChoice(action_type="Sleep",
                                                 arguments=ActionArguments(timeout_seconds=90)))
        wait = wait_request(self.work(600, ["Reply"], routes=[sleep]))
        self.assertEqual(wait.seconds, 90)


class WaitTierTests(unittest.TestCase):
    """Which evidence ends a wait at once, and which a wait holds.

    A 120 second world poll must not cut a 600 second quiet window down to
    two minutes. Held evidence must still reach a later cycle, or the body
    poller never clears its pending observation and stops polling.
    """

    def setUp(self):
        self.ghost = small_ghost()
        self.bus = BusSystem()
        self.world_clock = VirtualClock(datetime(2026, 10, 17, 12))
        self.events = Recorder(self.bus)
        self.control = CognitiveControl("cognitive_control", Application(self.bus, [], clock=self.world_clock), 1,
                                        ghost=self.ghost)

    def fail(self, module, error):
        raise error

    def poll(self):
        from tests.unit.workflows.main_cognition.test_cognition_state import _store
        key = _store(self.ghost, "Current Minecraft observation during user silence: {}")
        return new_envelope("world_events", "data", "minecraft.world", "world-event:1", {"knoxel_id": key})

    def run_event(self, state):
        return new_envelope("minecraft", "data", "workflow.event", "run:1", {"event": state})

    def test_a_world_poll_and_finished_work_do_not_end_a_wait(self):
        batch = self.ghost.begin_batch("wait")
        self.control.commit(batch, WaitRequest(seconds=600), self.control.generation)
        self.assertTrue(self.control.waiting())
        self.control.observe(self.poll())
        self.control.observe(self.run_event("completed"))
        self.control.observe(self.run_event("gameplay_progress"))
        self.assertTrue(self.control.waiting())
        self.assertEqual(self.events.events, [])

    def test_held_evidence_returns_to_the_bus_when_the_wait_expires(self):
        batch = self.ghost.begin_batch("wait")
        self.control.commit(batch, WaitRequest(seconds=600), self.control.generation)
        held = [self.poll(), self.run_event("completed")]
        self.assertEqual(self.control.admit(held), ([], self.control.generation))
        self.world_clock.set(self.world_clock.now() + timedelta(seconds=600))
        self.control.handle_batch([])
        self.assertFalse(self.control.waiting())
        topics = [event.topic for event in self.events.events]
        self.assertEqual(topics.count("minecraft.world"), 1)
        self.assertEqual(topics.count("workflow.event"), 1)
        # The replayed poll names the same record, so the poller can clear it.
        replayed = next(event for event in self.events.events if event.topic == "minecraft.world")
        self.assertEqual(replayed.payload, held[0].payload)
        self.assertNotEqual(replayed.id, held[0].id)

    def test_held_evidence_returns_to_the_bus_on_an_early_wake(self):
        batch = self.ghost.begin_batch("wait")
        self.control.commit(batch, WaitRequest(seconds=600), self.control.generation)
        self.assertEqual(self.control.admit([self.poll()]), ([], self.control.generation))
        self.control.observe(self.external())
        topics = [event.topic for event in self.events.events]
        self.assertIn("minecraft.world", topics)

    def test_a_failed_run_ends_the_wait_at_once(self):
        batch = self.ghost.begin_batch("wait")
        self.control.commit(batch, WaitRequest(seconds=600), self.control.generation)
        self.control.observe(self.run_event("failed"))
        self.assertFalse(self.control.waiting())

    def test_a_wait_never_holds_evidence_twice(self):
        batch = self.ghost.begin_batch("wait")
        self.control.commit(batch, WaitRequest(seconds=600), self.control.generation)
        poll = self.poll()
        self.control.admit([poll])
        self.control.admit([poll])
        self.world_clock.set(self.world_clock.now() + timedelta(seconds=600))
        self.control.handle_batch([])
        self.assertEqual([event.topic for event in self.events.events].count("minecraft.world"), 1)

    def external(self):
        from tests.unit.workflows.main_cognition.test_cognition_state import _store
        key = _store(self.ghost, "a new message")
        return new_envelope("user_input", "data", "user.input", "new-input", {"knoxel_id": key})


if __name__ == "__main__":
    unittest.main()
