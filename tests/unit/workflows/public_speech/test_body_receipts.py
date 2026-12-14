"""Replay selected fields from run 40b1b057 and the December 13 actor journals."""

import json
import unittest
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from pm.bus.bus import BusSystem
from pm.bus.envelopes import JsonObject, new_envelope
from pm.host.application import Application
from pm.memory.store import MemoryStore
from pm.records.base import Provenance, RecordScope
from pm.records.cycle_state import PersonaConfig
from pm.records.enums import ActionType, FeatureType, InterlocusType, SourceKind
from pm.records.memory_records import ActionSchemaRecord, Feature, RealityRecord
from pm.runs.run_receipt import ManagedRunReceipt
from pm.runs.supervisor import ManagedRunSupervisor
from tests.support import ManualClock, Recorder
from workflows.main_cognition.schemas import ActionRequest
from workflows.minecraft_body.spatial import WorldPosition
from workflows.minecraft_body.world_text import (
    BodyReading,
    StopObservation,
    WorldCamera,
    WorldObservation,
    WorldPlayer,
)
from workflows.minecraft_project.schemas import Point
from workflows.public_speech.body_status import idle_body_receipt
from workflows.public_speech.minecraft_history import historical_report
from workflows.public_speech.reply_recovery import ReplyRecovery
from workflows.public_speech.task_receipts import (
    recent_body_effects,
    render_task_receipt,
)

STAIRCASE = (
    b'{"event":"result","seq":2,"tool":"minecraft_staircase_down","result":{"ok":false,'
    b'"reason":"sand","depth_requested":6,"depth_achieved":0,"blocks_dug":0,'
    b'"end_position":{"x":74.36,"y":69.0,"z":-0.5},"inventory_delta":{"changes":[]}}}\n'
)
PICKUP = (
    b'{"event":"result","seq":6,"tool":"minecraft_mine_block","result":{"ok":true,'
    b'"block":{"position":{"x":75,"y":68,"z":-1},"block_name":"sand"},'
    b'"inventory_delta":{"changes":[{"item":"sand","before":0,"after":1}]}}}\n'
)
DISCARD = (
    b'{"event":"result","seq":9,"tool":"minecraft_discard_items","result":{"ok":true,'
    b'"discarded_count":1,"inventory_delta":{"changes":[{"item":"sand","before":1,"after":0}]}}}\n'
)


class BodyReceiptTests(unittest.TestCase):
    def setUp(self) -> None:
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.journal = self.root / "scratch" / "actor-journal.jsonl"
        self.journal.parent.mkdir()

    def test_sighting_precedes_later_inspection_and_inventory_change(self) -> None:
        # Journal 559356af, before the next observation. The two placed blocks consumed one door.
        self.journal.write_bytes(
            b'{"event":"result","seq":3,"time":1797199579.4208143,"tool":"minecraft_observe",'
            b'"result":{"ok":true,"camera":{"feet_position":{"x":23.32,"y":64,"z":200.43},'
            b'"block_position":{"x":23,"y":64,"z":200},"cardinal":"east","yaw":300.6,"pitch":0},'
            b'"player":{"health":15.33,"max_health":20,"food":20,"oxygen":20,"dimension":"overworld",'
            b'"on_ground":true},"held_item":null,"nearby_entities":[]}}\n'
            b'{"event":"result","seq":4,"time":1797199580.4577048,"tool":"minecraft_inspect_block",'
            b'"result":{"ok":true,"position":{"x":25,"y":64,"z":185},"block_name":"acacia_planks"}}\n'
            b'{"event":"result","seq":10,"time":1797199618.5432627,"tool":"minecraft_build",'
            b'"result":{"ok":true,"placed_count":2,"inventory_delta":{"changes":['
            b'{"item":"acacia_door","before":3,"after":2}]}}}\n'
        )
        lines = recent_body_effects(self.root)
        observation, inspection, building = lines
        self.assertIn("Server observation #3 logged at 2026-12-13T22:06:19.420814+00:00", observation)
        self.assertIn("#4 minecraft_inspect_block: ok=True, acacia_planks at (25.0, 64.0, 185.0)", inspection)
        self.assertIn("2026-12-13T22:06:20.457705+00:00", inspection)
        self.assertIn("#10 minecraft_build: ok=True, placed 2, inventory acacia_door 3 -> 2", building)
        self.assertIn("2026-12-13T22:06:58.543263+00:00", building)
        metadata: JsonObject = {
            "action_id": "task-reply:door", "dispatch_payload": {"task_receipt": {
                "workflow_name": "minecraft", "state": "running", "run_id": "door", "evidence": list(lines)
            }}
        }
        record = ActionSchemaRecord(action_type=ActionType.ToolCallAndReply, content="Report",
                                    metadata=metadata)  # pm-lint: allow PM005 -- persisted task reply metadata
        history = historical_report(record)
        assert history is not None
        checked, placed = history.returns
        self.assertEqual(checked.call_id, f"{self.root.name} #4")
        self.assertEqual(checked.tool, "minecraft_inspect_block")
        self.assertTrue(placed.facts.startswith("ok=True, placed 2"))
        with self.journal.open("ab") as stream:
            stream.write(b'{"event":"result","seq":11,"tool":"minecraft_observe",'
                         b'"result":{"ok":false,"reason":"not_connected"}}\n')
        after = recent_body_effects(self.root)
        self.assertEqual(lines, after[:-1])
        self.assertIn("Observation #11", after[-1])

    def test_unavailable_observation_does_not_displace_an_action(self) -> None:
        self.journal.write_bytes(b"".join(
            PICKUP.replace(b'"seq":6', f'"seq":{seq}'.encode()) for seq in range(1, 9)
        ) + b'{"event":"result","seq":9,"tool":"minecraft_observe","result":{"ok":false}}\n'
            b'{"event":"result","seq":10,"tool":"minecraft_observe","result":{"ok":false}}\n')
        lines = recent_body_effects(self.root)
        self.assertEqual(len(lines), 9)
        self.assertIn("#1 minecraft_mine_block", lines[0])
        self.assertIn("#8 minecraft_mine_block", lines[7])
        self.assertIn("Observation #10", lines[8])
        self.assertIn("no usable reading", lines[8])

    def test_bounded_inspections_keep_latest_cells_without_displacing_actions(self) -> None:
        # Journal b3f020e3. The actor mined the roof and later measured air in that exact cell.
        with self.journal.open("w", encoding="utf-8") as stream:
            stream.write('{"event":"result","seq":15,"tool":"minecraft_mine_block","result":{"ok":true,'
                         '"block":{"position":{"x":26,"y":66,"z":185},"block_name":"acacia_planks"}}}\n')
            for seq, x, y, z in ((27, 26, 65, 184), (28, 26, 65, 186), (29, 27, 64, 185), (30, 27, 65, 185),
                                 (31, 27, 65, 184), (32, 27, 65, 186), (33, 26, 66, 184), (34, 26, 66, 185)):
                found = seq != 34
                entry: JsonObject = {
                    "event": "result", "seq": seq, "tool": "minecraft_inspect_block",
                    "result": {"ok": found, "reason": None if found else "not_found",
                               "position": {"x": x, "y": y, "z": z}, "block_name": "acacia_planks" if found else "air"}
                }
                json.dump(  # pm-lint: allow PM007 -- write a selected journal row on disk
                    entry, stream  # pm-lint: allow PM005 -- actor journal wire data
                )
                stream.write("\n")
        lines = recent_body_effects(self.root)
        self.assertEqual(len(lines), 9)
        self.assertIn("1 of 1 action results and 7 of 8 block inspections", lines[0])
        self.assertIn("#15 minecraft_mine_block", lines[1])
        self.assertIn("#28 minecraft_inspect_block", lines[2])
        self.assertIn("#34 minecraft_inspect_block: ok=False, not_found, air at (26.0, 66.0, 185.0)", lines[-1])
        self.assertIn("time unknown", lines[-1])

    def test_partial_append_preserves_earlier_effects_until_discard_is_complete(self) -> None:
        self.journal.write_bytes(STAIRCASE + PICKUP + DISCARD[:45])
        steps, mined = recent_body_effects(self.root)
        self.assertIn("#2 minecraft_staircase_down: ok=False, sand, no inventory change", steps)
        self.assertIn("depth achieved 0, blocks dug 0, ended at (74.36, 69.0, -0.5)", steps)
        self.assertIn("inventory sand 0 -> 1", mined)
        with self.journal.open("ab") as stream:
            stream.write(DISCARD[45:])
        earlier, collected, discarded = recent_body_effects(self.root)
        self.assertEqual((steps, mined), (earlier, collected))
        self.assertIn("#9 minecraft_discard_items: ok=True, inventory sand 1 -> 0, discarded 1", discarded)

    def test_attempt_order_survives_restarted_sequence_numbers_without_timestamps(self) -> None:
        for attempt, data in (("actor-0001", PICKUP + DISCARD), ("actor-0002", STAIRCASE)):
            folder = self.root / "attempts" / attempt / "scratch"
            folder.mkdir(parents=True)
            (folder / "actor-journal.jsonl").write_bytes(data)
        mined, discarded, steps = recent_body_effects(self.root)
        self.assertIn("actor-0001 #6", mined)
        self.assertIn("actor-0001 #9", discarded)
        self.assertIn("actor-0002 #2", steps)

    def test_mid_character_append_does_not_invalidate_previous_rows(self) -> None:
        row = '{"event":"diagnosis","text":"–"}\n'.encode()
        self.journal.write_bytes(PICKUP + row[:-4])
        self.assertEqual(len(recent_body_effects(self.root)), 1)
        with self.journal.open("ab") as stream:
            stream.write(row[-4:] + DISCARD)
        self.assertEqual(len(recent_body_effects(self.root)), 2)

    def test_interior_corruption_is_never_an_unfinished_append(self) -> None:
        self.journal.write_bytes(PICKUP + b'{"event":\n' + DISCARD)
        with self.assertRaises(json.JSONDecodeError):
            recent_body_effects(self.root)
        self.journal.write_bytes(PICKUP + b'{"event":"\xe2"}\n' + DISCARD)
        with self.assertRaises(UnicodeDecodeError):
            recent_body_effects(self.root)

    def test_explicit_recovery_marker_keeps_prior_and_subsequent_returns(self) -> None:
        self.journal.write_bytes(PICKUP + b'{"event":\n{"event":"torn_tail","text":"{\\"event\\":"}\n' + DISCARD)
        facts = recent_body_effects(self.root)
        self.assertEqual(len(facts), 2)
        self.assertIn("inventory sand 1 -> 0", facts[-1])


class BodyReportTests(unittest.TestCase):
    def setUp(self) -> None:
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        (self.root / "scratch").mkdir()
        (self.root / "scratch" / "actor-journal.jsonl").write_bytes(PICKUP + DISCARD)
        self.ghost = MemoryStore(PersonaConfig(user_name="Jesse", companion_name="Spamuel"))

    def exchange(self, name: str, speaker: str = "Jesse", scope: RecordScope | None = None) -> int:
        return self.ghost.store_knoxel(Feature(content=name, feature_type=FeatureType.Dialogue, causal=True,
            override_source=speaker, interlocus=InterlocusType.Public, scope=scope or RecordScope(),
            provenance=Provenance(source_kind=SourceKind.User, source_ref=speaker),
            metadata={"exchange_correlation": name, "exchange_status": "pending"})).id  # pm-lint: allow PM005 -- persisted exchange metadata

    def record_run(self, name: str, created: float, *, blocked: str = "", folder: Path | None = None) -> None:
        run = ManagedRunReceipt(run_id=name, action_id=name, workflow_name="minecraft", parent_correlation=name,
            created_at=created, state="failed" if blocked else "completed", blocked_by_run_id=blocked,
            latest_event="terminal", artifact_path=str(folder or self.root))
        batch = self.ghost.begin_batch(name, embed=False)
        batch.set_run_receipt(name, dict(run.to_dict()))  # pm-lint: allow PM005 -- durable receipt payload
        self.ghost.commit(batch)

    def test_idle_uses_latest_admitted_task_for_the_same_requester_and_scope(self) -> None:
        self.exchange("dig")
        self.exchange("older")
        self.exchange("blocked")
        elsewhere = self.ghost.store_knoxel(RealityRecord(content="Other world"))
        self.exchange("elsewhere", scope=RecordScope(reality_id=elsewhere.id))
        self.exchange("other", speaker="Mara")
        self.record_run("dig", 2)
        self.record_run("older", 1)
        self.record_run("blocked", 3, blocked="dig")
        self.record_run("elsewhere", 4)
        self.record_run("other", 5)
        question = self.exchange("Last two things you touched?")
        report = idle_body_receipt(self.ghost, question)
        self.assertEqual(report.run_id, "dig")
        self.assertIsNone(report.stop_source_id)
        self.assertEqual(report.prompt_excerpt(120).report_source_id, question)
        self.assertIn("inventory sand 1 -> 0", render_task_receipt(report))
        self.assertNotIn("Stop confirmed", render_task_receipt(report))

    def test_missing_latest_journal_does_not_substitute_an_older_action(self) -> None:
        self.assertEqual(idle_body_receipt(self.ghost, self.exchange("Any work?")).evidence, ())
        self.exchange("dig")
        self.record_run("dig", 1)
        self.exchange("walk")
        self.record_run("walk", 2, folder=self.root / "walk")
        report = idle_body_receipt(self.ghost, self.exchange("What did you do?"))
        self.assertEqual(report.run_id, "walk")
        self.assertEqual(report.evidence, ())
        self.assertIn("No server returns", render_task_receipt(report))

    def test_management_reports_include_returns_without_duplicating_the_settled_reading(self) -> None:
        request = self.exchange("Freeze and tell me what you touched.")
        action = self.ghost.store_knoxel(ActionSchemaRecord(action_type=ActionType.ToolCallAndReply, content="Freeze"))
        self.ghost.accept_import()
        app = Application(BusSystem(), [], clock=ManualClock(0))
        supervisor = ManagedRunSupervisor(self.ghost, runtime_root=self.root, workflows={},  # pm-lint: allow PM005 -- no registered workers
                                          clock=app.clock.monotonic)
        recovery = ReplyRecovery("recovery", app, None, ghost=self.ghost, supervisor=supervisor)
        requests = Recorder(app.bus, "action.request")
        now = datetime.fromisoformat("2026-12-12T20:48:19+00:00")
        reading = BodyReading(observed_at=now, observation=WorldObservation(
            camera=WorldCamera(feet_position=WorldPosition(x=75.5, y=68, z=-0.5),
                block_position=Point(x=75, y=68, z=-1), cardinal="east", yaw=270, pitch=-64.8),
            player=WorldPlayer(health=20, max_health=20, food=20, oxygen=20, dimension="overworld", on_ground=True),
            held_item=None, inventory=()))
        stopped = StopObservation(run_id="dig", epoch=1, acknowledged_at=now, reading=reading)
        for operation in ("status", "stop_observed"):
            confirmed = operation == "stop_observed"
            run = ManagedRunReceipt(run_id="dig", action_id="dig", workflow_name="minecraft", parent_correlation="dig",
                state="cancelled" if confirmed else "running", latest_event=operation, artifact_path=str(self.root))
            receipt: JsonObject = {"run_id": run.run_id, "workflow_name": run.workflow_name, "state": run.state,
                                   "parent_correlation": run.parent_correlation, "artifact_path": run.artifact_path}
            if confirmed:
                receipt["stop_observation"] = stopped.model_dump(mode="json")  # pm-lint: allow PM007 -- actual serialized bus payload
            payload: JsonObject = {"workflow_name": "self_management", "status": "accepted",
                "operation": operation, "receipt": receipt, "action_schema_id": action.id,
                "public_reply_requested": True, "summary": operation}
            recovery.handle_batch([new_envelope("self_management", "telemetry", "action.receipt",
                                                "Freeze and tell me what you touched.", payload)])  # pm-lint: allow PM005 -- actual serialized bus payload
            report = ActionRequest.model_validate(requests.events[-1].payload).task_receipt
            assert report is not None
            self.assertEqual(report.stop_source_id if confirmed else report.status_source_id, request)
            compact = report.prompt_excerpt(500)
            self.assertEqual(compact.report_source_id, request)
            text = render_task_receipt(compact)
            self.assertIn("inventory sand 1 -> 0", text)
            self.assertEqual(text.count("Stop confirmed."), int(confirmed))
