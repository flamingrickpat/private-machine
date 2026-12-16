"""Exercise the body evidence boundary with the real store, bus and inference wait.

Observation inputs are the relevant fields of MC-1214 samples 11631, 11788
and 12116 plus threshold probes. Live MCP reads require a separate server.
"""

import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

from pm import vclock
from pm.bus.bus import BusSystem
from pm.bus.envelopes import Envelope, new_envelope
from pm.context_render.recent_experience import recent_experience
from pm.context_render.window import ShardContextRequest
from pm.host.application import Application
from pm.memory.store import MemoryStore
from pm.records.cycle_records import StimulusGroup
from pm.records.cycle_state import CycleState, PersonaConfig
from pm.records.global_workspace import GwtTurnRecord
from pm.records.workspace import ShardKey
from pm.runs.run_receipt import ManagedRunReceipt
from pm.runs.supervisor import ManagedRunSupervisor
from pm.vclock import VirtualClock
from tests.support import ManualClock, Recorder
from workflows.cognitive_control.host import CognitiveControl
from workflows.cognitive_control.schemas import WaitRequest
from workflows.main_cognition.cycle_work import CycleRequest
from workflows.main_cognition.phases.intake import group_key
from workflows.main_cognition.schemas import Stimulus
from workflows.minecraft_body.capabilities import CapabilitySnapshotOwner
from workflows.minecraft_body.mcp_client import (
    MinecraftTransport,
    MinecraftTransportSettings,
)
from workflows.minecraft_body.spatial import Point, WorldPosition
from workflows.minecraft_body.world_events import (
    VITALS_POLL_SECONDS,
    WorldEvents,
    world_conditions,
)
from workflows.minecraft_body.world_text import (
    BodyReading,
    StopObservation,
    WorldCamera,
    WorldItem,
    WorldObservation,
    WorldPlayer,
)


class WorldEventTests(unittest.TestCase):
    def setUp(self) -> None:
        self.world = WorldObservation(
            camera=WorldCamera(feet_position=WorldPosition(x=26.51, y=61, z=-132.38),
                               block_position=Point(x=26, y=61, z=-133), cardinal="west", yaw=48.9, pitch=-57.75),
            player=WorldPlayer(health=20, max_health=20, food=18, oxygen=20, dimension="overworld",
                               on_ground=True, in_water=False, biome="stony_shore", time_of_day=3539),
            body_session="00dc17b9db0b4c0595c30c220b77216a", death_count=0,
            held_item=WorldItem(name="gravel", count=4), inventory=(WorldItem(name="dirt", count=4),),
        )
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.clock = ManualClock()
        self.bus = BusSystem()
        self.ghost = MemoryStore(PersonaConfig(user_name="Jesse", companion_name="Spamuel"))
        self.app = Application(self.bus, [], clock=self.clock)
        self.events = Recorder(self.bus, "minecraft.world")
        self.module = WorldEvents("world_events", self.app, 120, ghost=self.ghost,
                                  transport=MinecraftTransport(MinecraftTransportSettings(), None),
                                  journal=Path(self.tmp.name) / "events.jsonl")

    def sample(self, *, regular: bool = False) -> None:
        """Replay a successful structured read through the production commit boundary."""
        self.module.accept_observation(self.world.model_dump(mode="json"), requested_at=self.clock.utc().isoformat(),
                                       regular_due=regular)

    def acknowledge(self, *record_ids: int) -> None:
        ids = list(record_ids)
        accepted = self.ghost.begin_batch("accepted-world-" + str(ids[0]), new_tick=True)
        accepted.set_gwt(GwtTurnRecord(tick_id=accepted.tick_id, stimulus_ids=ids, knoxel_ids=ids),
                         CycleState(tick_id=accepted.tick_id, stimulus_groups=[StimulusGroup(stimulus_ids=ids)]))
        self.ghost.commit(accepted)
        self.module.handle_batch([new_envelope("main_cog", "data", "gwt.updated", "",
                                               {"gwt_tick": accepted.tick_id})])

    def record_id(self, event: Envelope) -> int:
        key = event.payload["knoxel_id"]
        assert isinstance(key, int)
        return key

    def reject(self, event: Envelope) -> None:
        self.module.handle_batch([new_envelope("main_cog", "telemetry", "action.receipt", event.correlation_id,
            {"status": "stale", "recovery_outcome": "cycle_rejected"})])

    def test_silence_commits_observation_before_event_and_coalesces_backlog(self) -> None:
        self.assertEqual(self.module.tick_seconds, VITALS_POLL_SECONDS)
        self.sample(regular=True)
        self.assertEqual(self.events.events, [])
        self.module.last_user_at = -120
        self.sample()
        self.assertEqual(self.events.events, [])
        self.sample(regular=True)
        event = self.events.events[0]
        record = self.ghost.get_knoxel_by_id(self.record_id(event))
        assert record is not None
        self.assertEqual(record.metadata["evidence"], self.world.model_dump(mode="json"))
        self.assertTrue(record.metadata["self_origin"])
        self.assertEqual(record.metadata["correlation_id"], event.correlation_id)
        self.world.inventory[0].count += 1
        self.sample(regular=True)
        self.assertEqual(len(self.events.events), 1)

    def test_accepted_event_allows_a_changed_inventory_event(self) -> None:
        self.module.last_user_at = -120
        self.sample(regular=True)
        self.acknowledge(self.record_id(self.events.events[0]))
        self.assertIsNone(self.module.pending_id)
        self.sample(regular=True)
        self.assertEqual(len(self.events.events), 1)
        original = self.world.model_dump(mode="json")
        self.world.inventory[0].count += 1
        self.sample(regular=True)
        self.assertEqual(len(self.events.events), 2)
        latest = self.ghost.get_knoxel_by_id(self.record_id(self.events.events[-1]))
        assert latest is not None
        self.assertEqual(latest.metadata["previous_conditions"], world_conditions(original).model_dump(mode="json"))

    def test_shutdown_discards_late_observation_even_during_danger(self) -> None:
        self.module.stop()
        self.world.player.oxygen = 0
        self.sample(regular=True)
        self.assertEqual(self.events.events, [])
        self.assertIsNone(self.module.pending_vitals)

    def test_accelerated_clock_skips_extra_probes_before_wall_deadline(self) -> None:
        initial = datetime(2026, 12, 14, tzinfo=UTC)
        clock = VirtualClock(initial)
        self.app.clock = clock
        self.module.last_probe_wall_time = time.monotonic()
        last_read = self.module.last_probe_wall_time
        for seconds in range(5, 120, 5):
            clock.set(initial + timedelta(seconds=seconds))
            self.assertTrue(self.module.step())
        self.assertEqual(self.module.last_probe_wall_time, last_read)
        self.assertEqual(self.module.next_tick_seconds, 120)
        self.assertFalse(self.module.journal.exists())

    def test_thought_keeps_the_world_time_when_a_reading_ages(self) -> None:
        received = datetime(2026, 12, 16, 11, 47, 57, tzinfo=UTC)
        measured = datetime(2026, 6, 8, 11, 19, 37, tzinfo=UTC)
        clock = VirtualClock(measured)
        self.addCleanup(vclock.install, vclock.active())
        vclock.install(clock)
        self.world.player.is_day = False
        transport = self.module.transport
        transport.latest = BodyReading.capture(observed_at=received, observation=self.world)
        transport.connected = True
        transport.view_changed_at = received
        clock.set(measured + timedelta(minutes=5))
        supervisor = ManagedRunSupervisor(self.ghost, runtime_root=Path(self.tmp.name), clock=time.monotonic,
                                           workflows={})  # pm-lint: allow PM005 -- no managed workflows running
        capabilities = CapabilitySnapshotOwner(self.ghost, supervisor, self.app,
            endpoint=transport.settings.endpoint, transport=transport).snapshot()
        audience = ShardContextRequest(companion_name="Spamuel", user_name="Jesse",
                                       as_of_utc=vclock.utcnow(), main_tick=None)
        thought = recent_experience(self.ghost.snapshot(), audience, include_thoughts=False,
                                    body_summary=capabilities.passive_body_summary())
        self.assertIn("11:24:37 Body context", thought.text)
        self.assertIn(measured.isoformat(), thought.text)
        self.assertIn("Nighttime in Minecraft.", thought.text)
        self.assertNotIn(received.isoformat(), thought.text)
        self.assertEqual(capabilities.minecraft.observed_at, measured)
        self.assertEqual(transport.latest.observed_at, received)
        assert capabilities.camera is not None
        self.assertEqual(capabilities.camera.changed_at, received)
        stop = StopObservation(run_id="stop", epoch=1, acknowledged_at=received, reading=transport.latest)
        saved = StopObservation.model_validate_json(stop.model_dump_json())  # pm-lint: allow PM007 -- replay a saved stop receipt
        self.assertEqual(saved.reading.observed_at, received)
        self.assertIn(measured.isoformat(), saved.description())
        self.assertNotIn(received.isoformat(), saved.description())

    def test_live_and_legacy_body_readings_retain_the_original_measurement(self) -> None:
        received = datetime(2026, 12, 16, 11, 47, 57, tzinfo=UTC)
        self.addCleanup(vclock.install, vclock.active())
        vclock.install(None)
        self.world.player.alive = False
        live = BodyReading.capture(observed_at=received, observation=self.world)
        legacy = BodyReading(observed_at=received, observation=self.world)
        self.assertEqual(live.summary(), legacy.summary())
        self.assertIn(received.isoformat(), live.summary())

    def test_stop_cancels_a_probe_queued_behind_a_body_command(self) -> None:
        transport = self.module.transport
        endpoint = transport.settings.endpoint
        self.clock.advance(VITALS_POLL_SECONDS)
        with (ThreadPoolExecutor(max_workers=1) as pool, transport.leases.acquire(endpoint, "actor"),
              transport.leases.command(endpoint)):
            work = pool.submit(self.module.step)
            try:
                deadline = time.monotonic() + 2
                while not self.module.working and time.monotonic() < deadline:
                    time.sleep(0.005)
                self.assertTrue(self.module.working)
                self.assertIsNone(self.module.last_probe_wall_time)
            finally:
                self.module.stop()
            self.assertTrue(work.result(timeout=2))
        self.assertIsNone(self.module.last_probe_wall_time)
        self.assertFalse(self.module.journal.exists())

    def test_user_arrival_during_a_read_cancels_only_ordinary_observations(self) -> None:
        self.module.last_user_at = -120
        self.module.deliver(new_envelope("user_input", "data", "user.input", "return", {"knoxel_id": 1}))
        self.sample(regular=True)
        self.assertEqual(self.events.events, [])
        self.assertIsNone(self.module.last_conditions)
        self.world.player.oxygen = 10
        self.sample()
        event = self.events.events[0]
        self.assertTrue(event.payload["vitals_alert"])
        record = self.ghost.get_knoxel_by_id(self.record_id(event))
        assert record is not None
        self.assertEqual(record.metadata["vitals_alerts"], ["low_oxygen"])
        self.assertFalse(record.metadata["user_silent"])
        self.assertIn("No message requested", record.content)

    def test_rejected_cycle_reobserves_unchanged_conditions_with_a_new_id(self) -> None:
        self.module.last_user_at = -120
        self.sample(regular=True)
        original_id = self.module.pending_id
        self.reject(self.events.events[0])
        self.assertIsNone(self.module.pending_id)
        self.sample(regular=True)
        self.assertNotEqual(self.module.pending_id, original_id)
        self.assertEqual(len(self.events.events), 2)
        self.assertFalse(self.module.retry_observation)

    def test_active_project_progress_is_observed_during_conversation(self) -> None:
        self.module.last_user_at = -120
        self.sample(regular=True)
        self.acknowledge(self.record_id(self.events.events[0]))
        live = ManagedRunReceipt(run_id="6e46a11ec74d441ba312790d206460ba", action_id="minecraft",
                                 workflow_name="minecraft", parent_correlation="", state="running",
                                 latest_event="running", artifact_path="")
        self.ghost.managed_runs[live.run_id] = dict(live.to_dict())
        self.module.deliver(new_envelope("user_input", "data", "user.input", "conversation", {"knoxel_id": 1}))
        self.world.inventory[0].count += 1
        self.sample(regular=True)
        record = self.ghost.get_knoxel_by_id(self.record_id(self.events.events[-1]))
        assert record is not None
        self.assertFalse(record.metadata["user_silent"])
        self.assertIn("during active game work", record.content)
        self.world.player.food = 6
        self.sample()
        self.assertTrue(self.events.events[-1].payload["vitals_alert"])

    def test_mc1214_death_and_low_vitals_overtake_a_stalled_record(self) -> None:
        self.module.last_user_at = -120
        self.sample(regular=True)
        baseline = self.record_id(self.events.events[0])
        self.world.death_count = 1
        self.world.player.food = 20
        self.sample()
        death = self.ghost.get_knoxel_by_id(self.record_id(self.events.events[-1]))
        assert death is not None
        self.assertEqual(death.metadata["vitals_alerts"], ["death"])
        self.assertEqual(death.metadata["vitals_recoveries"], ["respawn"])
        self.world.player.health = 9
        self.world.player.food = 17
        for _ in range(8):
            self.sample(regular=True)
        self.assertEqual(len(self.events.events), 3)
        latest = self.ghost.get_knoxel_by_id(self.record_id(self.events.events[-1]))
        assert latest is not None
        self.assertEqual(latest.metadata["vitals_alerts"], ["low_health", "low_food"])
        self.assertEqual(self.module.pending_id, baseline)
        self.acknowledge(latest.id)
        self.assertIsNone(self.module.pending_vitals)
        self.assertEqual(self.module.pending_id, baseline)
        self.acknowledge(baseline)
        self.assertIsNone(self.module.pending_id)

    def test_escalation_and_recovery_only_wake_on_new_danger(self) -> None:
        control = CognitiveControl("cognitive_control", self.app, 1, ghost=self.ghost)
        control.commit(self.ghost.begin_batch("wait"), WaitRequest(seconds=600), control.generation)
        self.assertTrue(control.waiting())
        for air in (10, 11, 10, 7):
            self.world.player.oxygen = air
            self.sample()
        self.assertEqual(len(self.events.events), 1)
        warning = self.events.events[-1]
        control.observe(warning)
        self.assertFalse(control.waiting())
        control.commit(self.ghost.begin_batch("second-wait"), WaitRequest(seconds=600), control.generation,
                       envelope_ids={warning.id})
        self.assertTrue(control.waiting())
        for air in (5, 6, 4, 0, 0):
            self.world.player.oxygen = air
            self.sample()
        self.assertEqual(len(self.events.events), 2)
        critical = self.events.events[-1]
        self.assertFalse(control.is_deferred(critical))
        control.observe(critical)
        self.assertFalse(control.waiting())
        control.commit(self.ghost.begin_batch("third-wait"), WaitRequest(seconds=600), control.generation,
                       envelope_ids={critical.id})
        self.world.player.oxygen = 20
        self.sample()
        self.sample()
        self.assertEqual(len(self.events.events), 3)
        recovery = self.events.events[-1]
        control.observe(recovery)
        self.assertTrue(control.waiting())
        self.assertTrue(control.is_deferred(recovery))
        self.assertFalse(recovery.payload["vitals_alert"])

    def test_death_without_a_counter_increment_and_session_reset(self) -> None:
        self.world.death_count = 3
        self.sample()
        self.world.body_session = "new-session"
        self.world.death_count = 5
        self.sample()
        self.world.death_count = 4
        self.sample()
        self.world.death_count = 5
        self.sample()
        self.assertEqual(self.events.events, [])
        self.world.player.health = 0
        self.sample()
        self.sample()
        self.world.player.health = 20
        self.world.death_count = 6
        self.sample()
        self.assertEqual([item.payload["vitals_alert"] for item in self.events.events], [True, False])

    def test_rejected_alert_uses_current_evidence_and_ignores_stale_rejections(self) -> None:
        self.world.player.health = 9
        self.sample()
        low = self.events.events[-1]
        self.reject(low)
        self.world.player.health = 5
        self.sample()
        self.assertEqual(len(self.events.events), 2)
        latest = self.ghost.get_knoxel_by_id(self.record_id(self.events.events[-1]))
        assert latest is not None
        self.assertEqual(latest.metadata["vitals_alerts"], ["critical_health"])
        self.reject(low)
        self.sample()
        self.assertEqual(len(self.events.events), 2)
        self.reject(self.events.events[-1])
        self.world.player.health = 20
        self.sample()
        self.assertEqual(len(self.events.events), 2)

    def test_world_time_and_camera_rotation_do_not_create_per_tick_events(self) -> None:
        original = world_conditions(self.world.model_dump(mode="json"))
        self.world.camera.yaw += 90
        self.world.player.time_of_day += 1
        self.assertEqual(world_conditions(self.world.model_dump(mode="json")), original)
        self.world.player.time_of_day = 18000
        self.assertNotEqual(world_conditions(self.world.model_dump(mode="json")), original)

    def test_world_event_never_becomes_user_speech(self) -> None:
        stimulus = Stimulus(kind="minecraft.world", source="minecraft_world")
        self.assertEqual(group_key(stimulus, CycleRequest(user_entity_id=1)), ShardKey(kind="workflow", ref="minecraft"))
