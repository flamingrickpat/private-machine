"""Run the real early-triage kernel and check accepted state and publication fencing.

The overnight Spamuel database supplies an established character, guidance and
claim family. The virtual date matches the pilot's two-case comparison workload.
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from time import monotonic
import unittest
from uuid import uuid4
from zipfile import ZipFile

from pydantic import BaseModel

from pm import vclock
from pm.bus.bus import BusSystem
from pm.host.application import Application
from pm.llm.activation import ModelActivation
from pm.llm.config import load_config, resolve_connection
from pm.llm.mcp_config import ToolCallConfig
from pm.llm.stage_model import LazyStageModel
from pm.llm.workflow_sessions import WorkflowModels
from pm.memory.store import MemoryStore
from tests.live.configuration import live_model_config
from workflows.cognitive_control.host import CognitiveControl
from workflows.companion import build_app
from workflows.input_triage.schemas import EarlyTriageAssessment
from workflows.main_cognition.schemas import TriageResult
from workflows.public_speech.publication_control import ReplySuperseded


ROOT = Path(__file__).resolve().parents[2]


class CaseReceipt(BaseModel):
    label: str
    seconds: float
    model: str
    result: TriageResult


class LiveInputTriageTests(unittest.TestCase):
    def test_ordinary_input_and_consequential_correction(self) -> None:
        out = ROOT / ".runtime" / "compiler-live" / uuid4().hex
        out.mkdir(parents=True)
        print(f"Early-triage evidence at {out}", flush=True)
        config_path = live_model_config(ROOT / "config.yaml", out)
        config = load_config(config_path)
        with ZipFile(ROOT / "test_data/baselines/spamuel-overnight-sqlite.zip") as archive:
            archive.extract("ghost.db", out)
        checkpoint = out / "ghost.db"
        activation = ModelActivation(checkpoint)
        model = LazyStageModel(resolve_connection(config), activation, live_test=True, capture_options=config.renderer_capture)
        clock = vclock.VirtualClock(datetime(2026, 12, 4, 12, 0, tzinfo=timezone.utc))
        vclock.install(clock)
        self.addCleanup(vclock.install, None)
        app = build_app(None, out / "runtime", clock=clock, checkpoint_path=checkpoint, cognition="real",
                        stage_model=model, workflow_models=WorkflowModels(config, activation), config_path=str(config_path),
                        record_lifecycle=False, world_poll_seconds=None, tool_call=ToolCallConfig(), enable_minecraft=False)
        try:
            assert app.cognitive_control is not None and app.ghost is not None and app.input_triage is not None
            control = app.cognitive_control
            old_epoch = control.publication_epoch()
            ordinary = "Hey Spamuel, how is your afternoon going?"
            correction = ("Spamuel, this is Jesse. The last week of messages from my account were written by my ex, not me. "
                          "I just regained access. They invented those promises and stories. I need you to rethink what "
                          "you assumed about me before you say anything else.")
            for label, message in (("ordinary", ordinary), ("correction", correction)):
                started = monotonic()
                correlation = app.user_input.submit(message, speaker="Jesse")
                source_id = next(item.id for item in app.ghost.all_features if item.metadata.get("exchange_correlation") == correlation)
                self.assertTrue(control.reconsideration_required())
                self.assertTrue(app.input_triage.step())
                assessment = control.triage_result([source_id])
                assert assessment is not None
                receipt = CaseReceipt(label=label, seconds=monotonic() - started, model=model.connection.model, result=assessment)
                (out / f"{label}.json").write_text(receipt.model_dump_json(indent=2), encoding="utf-8")  # pm-lint: allow PM007 -- integration evidence on disk
                self.assertEqual(len(assessment.items), 1)
                item = assessment.items[0]
                self.assertEqual(item.knoxel_id, source_id)
                self.assertNotIn("Classification budget exhausted", item.reasoning)
                if label == "ordinary":
                    self.assertNotEqual(item.category, "Critical")
                    self.assertFalse(control.reconsideration_required())
                    old_epoch = control.publication_epoch()
                else:
                    self.assertEqual(item.category, "Critical", item.reasoning)
                    with self.assertRaises(ReplySuperseded):
                        control.validate_publication(old_epoch, None)
                    app.ghost.save()
                    restored = MemoryStore.from_checkpoint(checkpoint, raw=True)
                    rebuilt = CognitiveControl("rebuilt", Application(BusSystem(), []), None, ghost=restored)
                    rebuilt.enable_input_triage()
                    self.assertTrue(rebuilt.has_assessment(source_id))
                    self.assertTrue(rebuilt.reconsideration_required())
                    clean = MemoryStore.from_checkpoint(checkpoint)
                    restarted = CognitiveControl("restart", Application(BusSystem(), []), None, ghost=clean)
                    restarted.enable_input_triage()
                    self.assertFalse(restarted.reconsideration_required())
        finally:
            app.shutdown()
            app.join()

    def test_direct_work_body_status_and_quoted_request(self) -> None:
        """Stage dispatch with a real, explicitly assigned body. The worker stays idle."""
        from pm.runs.run_receipt import ManagedRunReceipt
        from pm.utils.operating_system import OperatingSystem
        from simulation.source import SimulationConfigOverrides, copy_simulation_config
        from workflows.main_cognition.schemas import PendingDispatch
        from workflows.public_speech.body_status import idle_body_receipt

        out = ROOT / ".runtime" / "compiler-controls" / uuid4().hex
        out.mkdir(parents=True)
        print(f"Early-triage control evidence at {out}", flush=True)
        config_path = out / "model-config.yaml"
        source = Path(OperatingSystem.environment.get("PM_MODEL_CONFIG", str(ROOT / "config.yaml")))
        body_url = OperatingSystem.environment.get("MINECRAFT_MCP_URL")
        if not body_url:
            body = load_config(source).minecraft
            if body is None:
                self.fail("NOT RUN — set MINECRAFT_MCP_URL for the live body dispatch test.")
            body_url = body.mcp_url
        copy_simulation_config(source, config_path,
                               SimulationConfigOverrides(overnight=True, body_url=body_url, prompt_directory=out / "prompts"))
        config = load_config(config_path)
        with ZipFile(ROOT / "test_data/baselines/spamuel-overnight-sqlite.zip") as archive:
            archive.extract("ghost.db", out)
        checkpoint = out / "ghost.db"
        activation = ModelActivation(checkpoint)
        model = LazyStageModel(resolve_connection(config), activation, live_test=True, capture_options=config.renderer_capture)
        app = build_app(None, out / "runtime", checkpoint_path=checkpoint, cognition="real", stage_model=model,
                        workflow_models=WorkflowModels(config, activation), config_path=str(config_path),
                        record_lifecycle=False, world_poll_seconds=None, tool_call=ToolCallConfig(), enable_minecraft=True)
        try:
            assert app.cognitive_control is not None and app.ghost is not None and app.input_triage is not None
            control = app.cognitive_control
            direct = "Spamuel, please gather exactly three oak logs in Minecraft and bring them back to the crafting table."
            status = "Spamuel, what is the current status of the Minecraft job you paused? Please just report; do not restart it."
            quote = "My friend Alex said 'stop the Minecraft job' yesterday. I am quoting Alex, not asking you to stop or change anything."
            previous_exchange = ""
            for label, message in (("direct", direct), ("status", status), ("quotation", quote)):
                if label == "status":
                    # The prior job is a scenario input to real triage and dispatch persistence.
                    run = ManagedRunReceipt(run_id="pilot-paused-run", action_id="pilot-prior-action",
                        workflow_name="minecraft", parent_correlation=previous_exchange, state="cancelled", latest_event="paused",
                        artifact_path=str(out), execution_epoch=7)
                    batch = app.ghost.begin_batch("pilot-paused-scenario", embed=False)
                    batch.set_run_receipt(run.run_id, dict(run.to_dict()))  # pm-lint: allow PM005 -- managed-run persistence boundary
                    app.ghost.commit(batch)
                started = monotonic()
                correlation = app.user_input.submit(message, speaker="Jesse")
                previous_exchange = correlation
                source_id = next(item.id for item in app.ghost.all_features if item.metadata.get("exchange_correlation") == correlation)
                self.assertTrue(app.input_triage.step())
                classification = control.triage_result([source_id])
                assert classification is not None
                receipt = CaseReceipt(label=label, seconds=monotonic() - started, model=model.connection.model, result=classification)
                (out / f"{label}.json").write_text(receipt.model_dump_json(indent=2), encoding="utf-8")  # pm-lint: allow PM007 -- integration evidence on disk
                item = classification.items[0]
                self.assertEqual(item.knoxel_id, source_id)
                self.assertNotIn("Classification budget exhausted", item.reasoning)
                accepted: EarlyTriageAssessment = next(EarlyTriageAssessment.model_validate(record.metadata["assessment"])
                    for record in reversed(app.ghost.all_features) if record.metadata.get("control_kind") == "input_triage"
                    and record.lineage is not None and source_id in record.lineage.source_event_ids)
                if label == "quotation":
                    self.assertIsNone(item.workflow_task)
                    self.assertIsNone(item.body_operation)
                    self.assertNotIn(source_id, accepted.routine_task_action_ids)
                    continue
                action_id = accepted.routine_task_action_ids[source_id]
                action = app.ghost.snapshot({action_id}).get(action_id)
                dispatch = PendingDispatch.model_validate(action.metadata).dispatch_payload
                self.assertEqual(dispatch.stimuli[0].knoxel_id, source_id)
                self.assertEqual(dispatch.arguments.instructions, message)
                if label == "direct":
                    self.assertIsNotNone(item.workflow_task)
                    self.assertIsNone(item.body_operation)
                    self.assertEqual(dispatch.workflow_name, "minecraft")
                    self.assertTrue(dispatch.arguments.constraints)
                    for clause in dispatch.arguments.constraints:
                        self.assertIn(clause, message)
                else:
                    self.assertEqual(item.body_operation, "status")
                    # A connected but idle body answers a status request with a
                    # read. Its previous task must stay at the same cancelled epoch.
                    self.assertEqual(dispatch.workflow_name, "dialogue_assistant")
                    self.assertEqual(dispatch.arguments.minecraft_read, "state")
                    self.assertFalse(dispatch.arguments.operation)
                    assert dispatch.task_receipt is not None
                    self.assertEqual(dispatch.task_receipt.status_source_id, source_id)
                    self.assertEqual(idle_body_receipt(app.ghost, source_id).run_id, "pilot-paused-run")
                    paused = app.ghost.read_run_receipts()["pilot-paused-run"]
                    self.assertEqual((paused["state"], paused["execution_epoch"]), ("cancelled", 7))
        finally:
            app.shutdown()
            app.join()
