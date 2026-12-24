"""Run the real early-triage kernel and check accepted state and publication fencing.

Each case forks the shipped Spamuel canon with the live embedding configuration.
The virtual date matches the pilot's two-case comparison workload.
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from time import monotonic
import unittest
from uuid import uuid4

from pydantic import BaseModel

from pm import vclock
from pm.app.operator_config import default_config_path
from pm.bus.bus import BusSystem
from pm.host.application import Application
from pm.llm.activation import ModelActivation
from pm.llm.config import load_config, resolve_connection
from pm.llm.mcp_config import ToolCallConfig
from pm.llm.stage_model import LazyStageModel
from pm.llm.workflow_sessions import WorkflowModels
from pm.memory.store import MemoryStore
from pm.utils.operating_system import OperatingSystem
from simulation.simulation_launcher import prepare_seed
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
        source = Path(OperatingSystem.environment.get("PM_MODEL_CONFIG", default_config_path()))
        config_path = live_model_config(source, out)
        config = load_config(config_path)
        checkpoint = prepare_seed(None, out, config_path) / "ghost.db"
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

    def test_direct_work_body_status_and_quoted_request_wait_for_main(self) -> None:
        """Even with a live body, triage must leave dispatch to main cognition."""
        from simulation.source import SimulationConfigOverrides, copy_simulation_config

        out = ROOT / ".runtime" / "compiler-controls" / uuid4().hex
        out.mkdir(parents=True)
        print(f"Early-triage control evidence at {out}", flush=True)
        config_path = out / "model-config.yaml"
        source = Path(OperatingSystem.environment.get("PM_MODEL_CONFIG", default_config_path()))
        body_url = OperatingSystem.environment.get("MINECRAFT_MCP_URL")
        if not body_url:
            body = load_config(source).minecraft
            if body is None:
                self.fail("NOT RUN — set MINECRAFT_MCP_URL for the live body triage test.")
            body_url = body.mcp_url
        copy_simulation_config(source, config_path,
                               SimulationConfigOverrides(body_url=body_url, prompt_directory=out / "prompts"))
        config = load_config(config_path)
        checkpoint = prepare_seed(None, out, config_path) / "ghost.db"
        activation = ModelActivation(checkpoint)
        model = LazyStageModel(resolve_connection(config), activation, live_test=True, capture_options=config.renderer_capture)
        app = build_app(None, out / "runtime", checkpoint_path=checkpoint, cognition="real", stage_model=model,
                        workflow_models=WorkflowModels(config, activation), config_path=str(config_path),
                        record_lifecycle=False, world_poll_seconds=None, tool_call=ToolCallConfig(), enable_minecraft=True)
        try:
            assert app.cognitive_control is not None and app.ghost is not None and app.input_triage is not None
            control = app.cognitive_control
            direct = "Spamuel, please gather exactly three oak logs in Minecraft and bring them back to the crafting table."
            status = "Spamuel, where are you standing in Minecraft right now? Please just report. Do not start a job."
            quote = "My friend Alex said 'stop the Minecraft job' yesterday. I am quoting Alex, not asking you to stop or change anything."
            prior_runs = app.ghost.read_run_receipts()
            for label, message in (("direct", direct), ("status", status), ("quotation", quote)):
                started = monotonic()
                correlation = app.user_input.submit(message, speaker="Jesse")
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
                self.assertIsNone(item.workflow_task)
                self.assertIsNone(item.body_operation)
                self.assertFalse(accepted.routine_task_action_ids)
                self.assertFalse(control.routine_task_sources([source_id]))
                self.assertFalse(app.supervisor.active_worker_ids())
                original = app.ghost.snapshot({source_id}).get(source_id)
                self.assertEqual(original.content, message)
                self.assertEqual(original.metadata["exchange_status"], "pending")
                self.assertEqual(app.ghost.read_run_receipts(), prior_runs)
        finally:
            app.shutdown()
            app.join()
