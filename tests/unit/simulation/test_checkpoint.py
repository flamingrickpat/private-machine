"""Restore real ghost files and the routing ledger at one coordinated boundary."""
from datetime import datetime
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest

from pm.host.durable_files import atomic_json
from pm.app.control import OperatorStimulus
from pm.memory.checkpoint import write_checkpoint
from pm.memory.store import MemoryStore
from pm.records.cycle_state import PersonaConfig
from pm.records.enums import ActionType, EntityClass, FeatureType, InterlocusType
from pm.records.global_workspace import GwtTurnRecord
from pm.records.memory_records import ActionSchemaRecord, Entity, Feature
from pm.vclock import VirtualClock
from pm import vclock
from simulation.engine import ParticipantSelection, RunEngine
from simulation.participant import Participant
from simulation.personas import write_home
from simulation.plans import ScenarioPlan
from workflows.companion import build_app


def admit(store: MemoryStore, text: str) -> int:
    batch = store.begin_batch(text, new_tick=True)
    record = batch.create(Feature(content=text, feature_type=FeatureType.Thought))
    batch.set_gwt(GwtTurnRecord(tick_id=batch.tick_id, knoxel_ids=[record.id]))
    store.commit(batch)
    store.save()
    return record.id


class CoordinatedCheckpointTests(unittest.TestCase):
    def setUp(self) -> None:
        self.addCleanup(vclock.install, vclock.active())
        vclock.install(VirtualClock(datetime.fromisoformat("2026-05-30T21:03:00+00:00")))

    def test_terminal_freeze_interrupts_owned_work_and_keeps_a_consistent_snapshot(self) -> None:
        with TemporaryDirectory() as home:
            root = Path(home)
            store = MemoryStore(PersonaConfig(companion_name="Spamuel", user_name="Jesse"), checkpoint=root / "ghost.db")
            people = store.begin_batch("people")
            people.preserve_on_recovery()
            people.create(Entity(content="Spamuel", aliases=[], entity_class=EntityClass.Self))
            people.create(Entity(content="Jesse", aliases=[], entity_class=EntityClass.Human))
            store.commit(people)
            selection = store.begin_batch("selection", new_tick=True)
            action = selection.create(ActionSchemaRecord(content="Wait.", action_type=ActionType.ToolCall,
                metadata={"action_id": "stop-held", "dispatch_status": "pending"}))  # pm-lint: allow PM005 -- persisted action metadata
            selection.set_gwt(GwtTurnRecord(tick_id=selection.tick_id, knoxel_ids=[action.id]))
            store.commit(selection)
            app = build_app(None, root, ghost=store, cognition="dummy", enable_minecraft=False, record_lifecycle=False)
            participant = Participant(root, "unused", 0, root / "failure.json")
            participant.app = app
            operator = app.runtime_control
            try:
                task = app.supervisor.start(action_id="stop-held", workflow_name="local_task",
                    instructions="Wait.", arguments={"wait_for_cancel": True})  # pm-lint: allow PM005 -- local workflow argument
                run_id = task["run_id"]
                deadline = time.monotonic() + 10
                while app.supervisor.status(run_id)["state"] != "running" and time.monotonic() < deadline:
                    time.sleep(.01)
                self.assertEqual(app.supervisor.status(run_id)["state"], "running")
                stimulus = OperatorStimulus(text="Remember this.", delivery_id="before").model_dump(mode="json")  # pm-lint: allow PM007 -- HTTP control stimulus
                operator("/control/send", stimulus)
                self.assertGreater(app.main_cog.mailbox.pending(), 0)
                participant.control("/control/stop-for-snapshot", {})  # pm-lint: allow PM005 -- terminal HTTP freeze
                self.assertTrue(app.drained.wait(12))
                app.raise_if_error()
                self.assertTrue(app.idle())
                self.assertFalse(app.shutdown_event.is_set())
                self.assertTrue(all(module.stop_event.is_set() for module in app.modules))
                self.assertEqual(app.supervisor.status(run_id)["state"], "interrupted")
                with self.assertRaises(ValueError):
                    operator("/control/send", stimulus)
                with self.assertRaises(ValueError):
                    operator("/control/thaw", {})  # pm-lint: allow PM005 -- empty HTTP control request
                participant.control("/control/snapshot", {"name": "stop"})  # pm-lint: allow PM005 -- HTTP snapshot
                snapshot = root / "snapshots" / "stop.db"
                self.assertEqual(json.loads(snapshot.with_suffix(".json").read_bytes()), participant.clock_receipt())
                raw = MemoryStore.from_checkpoint(snapshot, raw=True)
                self.assertEqual(raw.managed_runs[run_id]["state"], "interrupted")
                self.assertFalse(any(row["message"]["event"] == "interrupted" for row in raw.managed_runs[run_id]["events"]))
                restored = MemoryStore.from_checkpoint(snapshot)
                self.assertEqual(restored.managed_runs[run_id]["state"], "cancelled")
                revived = restored.get_knoxel_by_id(action.id)
                assert isinstance(revived, ActionSchemaRecord)
                self.assertEqual(revived.metadata["execution_status"], "cancelled")
                self.assertTrue(all(row["published"] for row in restored.managed_runs[run_id]["events"]))
                self.assertEqual(sum(row.content == "Remember this." for row in restored.all_features), 1)
                participant.control("/control/shutdown", {})  # pm-lint: allow PM005 -- empty HTTP control request
                self.assertTrue(app.shutdown_event.is_set())
            finally:
                participant.close()

    def test_restore_keeps_both_ghosts_clock_and_transit_on_the_same_branch(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            seed = MemoryStore(PersonaConfig(user_name="Jesse", companion_name="Spamuel"))
            first = admit(seed, "Before the barrier")
            dialogue = seed.begin_batch("public dialogue", new_tick=True)
            public = dialogue.create(Feature(content="hey spamuel", feature_type=FeatureType.Dialogue,
                interlocus=InterlocusType.Public, override_source="Jesse",
                timestamp_world_begin=datetime.fromisoformat("2026-05-30T21:03:00+00:00")))
            dialogue.set_gwt(GwtTurnRecord(tick_id=dialogue.tick_id, knoxel_ids=[public.id]))
            seed.commit(dialogue)
            home = write_home(seed, root / "source")
            plan = ScenarioPlan.model_validate({"title": "Checkpoint", "brief": "Say hello", "start_time": "2026-10-28T21:00:00+01:00",
                "facts": [{"id": "hello", "text": "Say hello", "kind": "event"}],
                "steps": [{"id": "hello", "at": "2026-10-28T21:00:00+01:00", "instruction": "Say hello", "actor_intent": "Greet Spamuel",
                           "fact_ids": ["hello"], "completion": "Hello was delivered"}]})
            original_clock = VirtualClock(datetime.fromisoformat("2026-10-28T20:00:00+01:00"))
            original_clock.set(plan.start_time)
            atomic_json(home.root / "runtime/clock.json", {"clock": original_clock.state(), "timers": {"inner_thought": 3630}})
            engine = RunEngine.create(root / "run", plan, [ParticipantSelection(id="primary", home=str(home.root)),
                ParticipantSelection(id="other", home=str(home.root))], [], "config.alpha.example.yaml")
            engine.state["attempt"] = 1
            engine.state["transit"] = [{"delivery_id": "waiting-at-barrier", "status": "pending"}]
            engine.save()
            snapshots = {}
            for item in engine.state["participants"]:
                participant = Path(item["home"])
                store = MemoryStore.from_checkpoint(participant / "ghost.db")
                snapshot = participant / "runtime/snapshots/barrier.db"
                write_checkpoint(snapshot, store.checkpoint_data())
                atomic_json(snapshot.with_suffix(".json"), {"clock": VirtualClock(plan.start_time).state(), "timers": {"inner_thought": 30}})
                snapshots[item["id"]] = {"path": str(snapshot)}
                admit(store, "After the barrier")
            atomic_json(engine.root / "attempts/1/coordinated-checkpoint.json", {
                "clock": engine.state["clock"], "controller": engine.view(), "snapshots": snapshots})
            engine.state["attempt"] = 2
            engine.state["transit"] = []
            engine.save()
            engine.restore(1)
            self.assertEqual(engine.state["attempt"], 2)
            self.assertEqual(engine.state["transit"][0]["delivery_id"], "waiting-at-barrier")
            for item in engine.state["participants"]:
                participant = Path(item["home"])
                restored = MemoryStore.from_checkpoint(participant / "ghost.db")
                self.assertEqual(restored.get_knoxel_by_id(first).content, "Before the barrier")
                self.assertFalse(any(r.content == "After the barrier" for r in restored.all_knoxels.values()))
                archive = next(participant.glob("ghost.before-restore-*.db"))
                later = MemoryStore.from_checkpoint(archive)
                self.assertTrue(any(r.content == "After the barrier" for r in later.all_knoxels.values()))
                clock = json.loads((participant / "runtime/clock.json").read_text())
                self.assertEqual(clock["timers"]["inner_thought"], 30)
            intent = json.loads((engine.root / "restore.json").read_text())
            intent["status"] = "prepared"
            atomic_json(engine.root / "restore.json", intent)
            import shutil
            participant = Path(engine.state["participants"][0]["home"])
            shutil.copyfile(next(participant.glob("ghost.before-restore-*.db")), participant / "ghost.db")
            interrupted = RunEngine(engine.root)
            interrupted._finish_restore()
            restored = MemoryStore.from_checkpoint(participant / "ghost.db")
            self.assertFalse(any(r.content == "After the barrier" for r in restored.all_knoxels.values()))
            interrupted.restore(0)
            self.assertEqual(interrupted.state["transit"], [])
            self.assertEqual(interrupted.state["attempt"], 2)
            clock = json.loads((participant / "runtime/clock.json").read_text())
            self.assertEqual(VirtualClock.from_state(clock["clock"]).monotonic(), 3600)
            self.assertEqual(clock["timers"]["inner_thought"], 3630)
