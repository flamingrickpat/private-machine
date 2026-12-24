"""Verify that overlapping ordinary inputs and their replies stay on the main cycle.

The test uses the real local chat and embedding endpoints, an isolated copy
of Spamuel's canon and the live workflow kernel. It starts no Minecraft body.
The retained ghost.db contains the actual requests, decisions and utterances.
"""
from __future__ import annotations

from pathlib import Path
from time import monotonic, sleep
import unittest
from uuid import uuid4

from pm.app.operator_config import default_config_path
from pm.llm.activation import ModelActivation
from pm.llm.config import load_config, resolve_connection
from pm.llm.mcp_config import ToolCallConfig
from pm.llm.stage_model import LazyStageModel
from pm.llm.workflow_sessions import WorkflowModels
from pm.records.memory_records import Feature
from pm.utils.operating_system import OperatingSystem
from simulation.simulation_launcher import prepare_seed
from tests.live.configuration import live_model_config
from workflows.companion import CompanionApplication, build_app
from workflows.interaction.records import interaction_receipts
from workflows.main_cognition.host import MainCogLoop
from workflows.main_cognition.schemas import PendingDispatch, TRIAGE_CATEGORIES


ROOT = Path(__file__).resolve().parents[2]


def published_reply(app: CompanionApplication, correlation: str, *, superseded: str | None = None) -> Feature:
    """Wait for an acknowledged utterance and keep the actual record for inspection."""
    assert app.ghost is not None
    deadline = monotonic() + 900
    while monotonic() < deadline:
        app.raise_if_error()
        with app.ghost.lock:
            for record in reversed(app.ghost.all_features):
                if record.metadata.get("publication_status") != "published":
                    continue
                owner = record.metadata.get("reply_correlation")
                if superseded is not None and owner == superseded:
                    raise AssertionError(f"An overtaken cycle published reply {record.id} for {superseded}.")
                if owner == correlation:
                    return record
        sleep(0.25)
    raise AssertionError(f"Timed out waiting for a real public reply to {correlation}.")


class LiveAsyncInteractionTests(unittest.TestCase):
    """Exercise one cold start, a message during main calculation, and graceful drain."""

    def test_follow_up_waits_for_main_selection(self) -> None:
        out = ROOT / ".runtime" / "main-selection" / uuid4().hex
        out.mkdir(parents=True)
        print(f"Main selection evidence at {out}", flush=True)
        source = Path(OperatingSystem.environment.get("PM_MODEL_CONFIG", default_config_path()))
        config_path = live_model_config(source, out)
        config = load_config(config_path)
        checkpoint = prepare_seed(None, out, config_path) / "ghost.db"
        activation = ModelActivation(checkpoint)
        model = LazyStageModel(resolve_connection(config), activation, live_test=True, capture_options=config.renderer_capture)
        app = build_app(None, out / "runtime", checkpoint_path=checkpoint, cognition="real", stage_model=model,
                        workflow_models=WorkflowModels(config, activation, live_test=True), config_path=str(config_path),
                        thought_period=3600, record_lifecycle=False, world_poll_seconds=None,
                        tool_call=ToolCallConfig(), enable_minecraft=False)
        app.run()
        try:
            assert app.cognitive_control is not None and app.ghost is not None and app.input_triage is not None
            assert isinstance(app.main_cog, MainCogLoop)
            control = app.cognitive_control
            self.assertIsNone(app.input_triage.workflow_catalogue)
            self.assertIsNone(control.workflow_catalogue)
            self.assertIsNone(control.interaction)
            self.assertFalse(app.main_cog.interaction_enabled)
            self.assertNotIn("interaction", [module.module_id for module in app.modules])

            opening = app.user_input.submit("Hey Spamuel. Let's invent a tiny sandwich shop. What do you want to call it?")
            first_reply = published_reply(app, opening)
            first = app.user_input.submit("That name is staying. Give its first sandwich an equally ridiculous name.")
            first_id = next(item.id for item in app.ghost.all_features if item.metadata.get("exchange_correlation") == first)
            deadline = monotonic() + 180
            while monotonic() < deadline:
                app.raise_if_error()
                active = app.main_cog.active_cycle
                if (active is not None and any(item.correlation_id == first for item in active.envelopes)
                        and control.has_assessment(first_id)):
                    break
                sleep(0.05)
            else:
                self.fail("Expected a classified ordinary message in an active main cycle.")
            second = app.user_input.submit("And what unnecessarily dramatic ingredients go in it? Still just playing.")
            second_id = next(item.id for item in app.ghost.all_features if item.metadata.get("exchange_correlation") == second)
            last_reply = published_reply(app, second, superseded=first)
            app.request_shutdown()
            self.assertTrue(app.drained.wait(180), f"Normal application drain timed out. Evidence at {out}")
            app.raise_if_error()
            states = app.ghost.read_cycles()
            self.assertFalse(interaction_receipts(app.ghost.recovery_snapshot(capture=False)))
            stale_replies = [record.id for record in app.ghost.all_features
                             if record.metadata.get("reply_correlation") == first
                             and record.metadata.get("publication_status") == "published"]
            self.assertFalse(stale_replies, "The new turn and deferred move require one combined choice.")
            addresses = set(last_reply.metadata["responding_to_ids"])
            self.assertEqual(addresses, {first_id, second_id}, "Expected the sandwich's name and ingredients together.")
            for source_id in (first_id, second_id):
                turn = app.ghost.snapshot({source_id}).get(source_id)
                self.assertEqual(turn.metadata["public_reply_id"], last_reply.id)
                assessment = control.triage_result([source_id])
                assert assessment is not None
                self.assertNotEqual(assessment.items[0].category, "Critical")
                self.assertFalse(control.routine_task_sources([source_id]))
                claims = [state for state in states if source_id in state.claimed_ids()]
                self.assertEqual(len(claims), 1, "Each original source must have one accepted main cycle.")
                state = claims[0]
                group = next(group for group in state.stimulus_groups if source_id in group.stimulus_ids)
                # The early receipt rates the partner input alone. A later
                # reconsideration marker in the same group can raise its effort.
                category = assessment.items[0].category
                if len(group.stimulus_ids) == 1:
                    self.assertEqual(group.category, category)
                else:
                    self.assertGreaterEqual(TRIAGE_CATEGORIES.index(group.category),
                                            TRIAGE_CATEGORIES.index(category))
                for decision in state.decisions:
                    if source_id in decision.stimulus_ids:
                        self.assertEqual(len(decision.plans), group.option_count)
            main_actions = {dispatch.action_id for state in states for dispatch in state.dispatches}
            for reply in (first_reply, last_reply):
                action_id = int(reply.metadata["action_schema_id"])
                self.assertIn(action_id, main_actions)
                action = app.ghost.snapshot({action_id}).get(action_id)
                selected = PendingDispatch.model_validate(action.metadata).dispatch_payload
                self.assertEqual(selected.action_origin, "main")
                self.assertFalse(selected.interaction_selection_id)
                self.assertLess(action_id, reply.id)
        finally:
            app.shutdown()
            app.join()
        app.raise_if_error()
