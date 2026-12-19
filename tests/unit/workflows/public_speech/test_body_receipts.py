"""Replay selected fields from run 40b1b057 and the December 13–14 actor journals."""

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
from workflows.public_speech.claim_review import capture_claim_request
from workflows.public_speech.minecraft_history import (
    historical_report,
    select_minecraft_history,
)
from workflows.public_speech.public_context import (
    DialogueTurn,
    PublicContext,
    task_lines,
)
from workflows.public_speech.reply_recovery import ReplyRecovery
from workflows.public_speech.task_receipts import (
    TaskReceipt,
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
# 0a98142f. Before the walk, the server returned a negative status and a
# positive inventory delta together. Both remain material to the challenge.
RIDGE_JOURNAL = (
    b'{"seq":35,"event":"result","tool":"minecraft_walk_to_visible","revision":0,"time":1797239666.3626812,'
    b'"result":{"ok":true,"status":"reached","final_position":{"x":26.52,"y":61.23,"z":-131.41}}}\n'
    b'{"seq":51,"event":"result","tool":"minecraft_mine_block","revision":2,"time":1797240028.2163446,'
    b'"result":{"ok":false,"reason":"target_changed","tool_used":null,"block":{"position":{"x":27,"y":61,"z":-132},'
    b'"block_name":"gravel"},"inventory_delta":{"changes":[{"item":"flint","before":1,"after":2}]}}}\n'
    b'{"seq":61,"event":"result","tool":"minecraft_mine_block","revision":3,"time":1797240173.517201,'
    b'"result":{"ok":true,"inventory_delta":{"changes":[{"item":"gravel","before":0,"after":1}]}}}\n'
    b'{"seq":62,"event":"result","tool":"minecraft_mine_block","revision":3,"time":1797240175.2450001,'
    b'"result":{"ok":false,"reason":"target_changed","tool_used":"gravel",'
    b'"inventory_delta":{"changes":[{"item":"gravel","before":1,"after":2}]}}}\n'
    b'{"seq":63,"event":"result","tool":"minecraft_mine_block","revision":3,"time":1797240190.136092,'
    b'"result":{"ok":true,"tool_used":"gravel","inventory_delta":{"changes":[{"item":"gravel","before":2,"after":3}]}}}\n'
    b'{"seq":67,"event":"result","tool":"minecraft_walk_to_visible","revision":3,"time":1797240219.2950735,'
    b'"result":{"ok":true,"status":"reached","requested":{"x":20,"y":67,"z":-137},'
    b'"final_position":{"x":21.65,"y":67,"z":-136.32},"diagnostics":{"target_block":"copper_ore"}}}\n'
    b'{"seq":69,"event":"result","tool":"minecraft_walk_to_exact","revision":3,"time":1797240267.6471007,'
    b'"result":{"ok":true,"status":"reached","requested":{"x":26,"y":61,"z":-132},'
    b'"final_position":{"x":26.51,"y":61,"z":-131.45},"diagnostics":{"target_block":"air"}}}\n'
    b'{"seq":70,"event":"result","tool":"minecraft_add_waypoint","revision":3,"time":1797240267.9086416,'
    b'"result":{"ok":true,"waypoint":{"description":"Exposed copper face on ridge ~10 blocks NNW of pit: '
    b'(20,67,-137) south/east/up faces open","position":{"x":20,"y":67,"z":-137},"dimension":"overworld"}}}\n'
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

    def test_partial_walk_and_fine_movement_do_not_promote_a_target_or_failed_waypoint(self) -> None:
        self.journal.write_bytes(
            b'{"event":"result","seq":19,"tool":"minecraft_walk_to_surface","result":{"ok":false,'
            b'"status":"no_path","reason":"no_standable_surface","requested":{"x":26,"y":69,"z":-131},'
            b'"final_position":{"x":72.5,"y":69,"z":-5.5}}}\n'
            b'{"event":"result","seq":21,"tool":"minecraft_fine_control","result":{"ok":true,'
            b'"pose_after":{"x":28.3,"y":61.18,"z":-130.37}}}\n'
            b'{"event":"result","seq":22,"tool":"minecraft_add_waypoint","result":{"ok":false,'
            b'"reason":"not_connected"}}\n')
        walk, adjustment, failed = recent_body_effects(self.root)
        self.assertIn("ended at (72.5, 69.0, -5.5), status no_path, target position at (26.0, 69.0, -131.0)", walk)
        self.assertIn("ended at (28.3, 61.18, -130.37)", adjustment)
        self.assertIn("ok=False, not_connected", failed)
        self.assertNotIn("saved waypoint", failed)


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

    def historical_job(self, run_id: str, evidence: tuple[str, ...]) -> int:
        metadata: JsonObject = {
            "action_id": f"task-reply:{run_id}", "dispatch_payload": {"task_receipt": {
                "workflow_name": "minecraft", "state": "failed", "run_id": run_id, "evidence": list(evidence)
            }}
        }
        return self.ghost.store_knoxel(ActionSchemaRecord(action_type=ActionType.ToolCallAndReply,
            content="Report", metadata=metadata)).id  # pm-lint: allow PM005 -- persisted task reply metadata

    def test_challenged_trip_and_current_attempt_reach_speaker_and_reviewer(self) -> None:
        journal = self.root / "scratch" / "actor-journal.jsonl"
        journal.write_bytes(PICKUP * 1000 + RIDGE_JOURNAL)
        prior = recent_body_effects(self.root)
        self.assertIn("8 of 1008 action results", prior[0])
        self.historical_job("unrelated", ("Server return unrelated #1 minecraft_inspect_block: ok=True, gravel",))
        trip = self.historical_job(self.root.name, prior)
        question = ("Two different reports. Ridge with the waypoint, or still walking? Which one right now? "
                    "Flint out of gravel with bare hands? Show me the inventory.")
        source = self.exchange(question)
        self.historical_job("future", prior)
        selection = select_minecraft_history(self.ghost.snapshot(), source)
        assert selection is not None
        self.assertEqual(selection.available_records, 2)
        report, = selection.records
        self.assertEqual(report.record_id, trip)
        self.assertEqual([result.call_id for result in report.returns],
                         [f"{self.root.name} #{seq}" for seq in (51, 63, 67, 69, 70)])
        self.assertEqual(report.omitted_returns, 3)
        current = self.root / "0103bf83"
        (current / "scratch").mkdir(parents=True)
        (current / "scratch" / "actor-journal.jsonl").write_bytes(
            b'{"seq":6,"event":"result","tool":"minecraft_walk_to_visible","revision":0,"time":1797240518.5834699,'
            b'"result":{"ok":true,"status":"reached","requested":{"x":20,"y":67,"z":-137},'
            b'"final_position":{"x":21.65,"y":67,"z":-136.32},"diagnostics":{"target_block":"copper_ore"}}}\n'
            b'{"seq":8,"event":"result","tool":"minecraft_mine_block","revision":0,"time":1797240533.256691,'
            b'"result":{"ok":false,"reason":"unharvestable","tool_used":"gravel"}}\n')
        task = TaskReceipt(workflow_name="minecraft", state="running", run_id=current.name,
            evidence=recent_body_effects(current), status_source_id=source)
        context = PublicContext(companion_name="Spamuel", partner_name="Jesse", user_name="Jesse",
                                task_receipt=task, minecraft_history=selection)
        writer = "\n".join(task_lines(context))
        turn = DialogueTurn(speaker="Jesse", text=question, knoxel_id=source)
        review = capture_claim_request("No ridge. No waypoint.", context, (turn,), (), None)
        assert review is not None
        for text in (writer, "\n".join(fact.text for fact in review.facts)):
            self.assertIn("ok=False, target_changed", text)
            self.assertIn("inventory flint 1 -> 2, instruction revision 2", text)
            self.assertIn("ended at (21.65, 67.0, -136.32), status reached, target copper_ore at (20.0, 67.0, -137.0)", text)
            self.assertIn("ended at (26.51, 61.0, -131.45)", text)
            self.assertIn("saved waypoint in overworld at (20.0, 67.0, -137.0), worker label only", text)
            self.assertIn("2026-12-14T09:24:27.908642+00:00", text)
            self.assertIn("0103bf83 #6 minecraft_walk_to_visible", text)
            self.assertIn("0103bf83 #8 minecraft_mine_block: ok=False, unharvestable", text)
            self.assertNotIn("unrelated #", text)

    def test_present_placement_does_not_import_an_old_build_but_recap_can(self) -> None:
        build = self.historical_job("6e46a11e", (
            "Server return 6e46a11e #19 minecraft_build: ok=True, placed 2, inventory gravel 4 -> 2",))
        present = self.exchange("Still not placing? Which block are you putting down right now?")
        self.assertIsNone(select_minecraft_history(self.ghost.snapshot(), present))
        recap = self.exchange("What did you build with the gravel?")
        selected = select_minecraft_history(self.ghost.snapshot(), recap)
        assert selected is not None
        self.assertEqual([row.record_id for row in selected.records], [build])

    def test_marker_and_waypoint_share_the_same_evidence(self) -> None:
        self.historical_job("survey", ("Server return survey #5 minecraft_add_waypoint: ok=True, saved waypoint",))
        for question in ("Did you leave a marker?", "Where's the waypoint?", "Did you mark it?"):
            source = self.exchange(question)
            selected = select_minecraft_history(self.ghost.snapshot(), source)
            assert selected is not None, question
            self.assertEqual(selected.records[0].returns[0].call_id, "survey #5")

    def test_multiple_prior_jobs_stay_bounded_and_keep_both_outcomes(self) -> None:
        for index in range(80):
            job = f"task-{index}"
            evidence = tuple(f"Server return {job} #{n} minecraft_walk_to_visible: ok={n % 2 == 0}, "
                             f"status {'reached' if n % 2 == 0 else 'partial'}" for n in range(80))
            self.historical_job(job, evidence)
        source = self.exchange("Recap the trip. Where did you walk?")
        selected = select_minecraft_history(self.ghost.snapshot(), source)
        assert selected is not None
        self.assertEqual(len(selected.records), 6)
        for record in selected.records:
            self.assertEqual(len(record.returns), 5)
            self.assertEqual(record.omitted_returns, 75)
            self.assertTrue(all(call.call_id.startswith(record.run_id + " #") for call in record.returns))
            self.assertEqual({call.facts.split(",")[0] for call in record.returns}, {"ok=True", "ok=False"})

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
