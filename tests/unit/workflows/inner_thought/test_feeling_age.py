"""Exercise the private prompt's appraisal time with real committed workspace turns.

No generation is needed to freeze an InnerRequest or render its background.
"""
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from pm import vclock
from pm.bus.bus import BusSystem
from pm.context_render.prompt import RenderSettings
from pm.host.application import Application
from pm.llm.activation import ModelActivation
from pm.llm.config import Connection
from pm.llm.stage_model import LazyStageModel
from pm.memory.bash_view import MemoryBashTarget
from pm.memory.store import MemoryStore
from pm.records.cycle_state import CycleState, PersonaConfig
from pm.records.global_workspace import GwtTurnRecord
from pm.runs.workflow_module import PROJECT_ROOT
from workflows.inner_thought.host import PrivateThoughtLoop
from workflows.inner_thought.prompt_selection import private_frame
from workflows.inner_thought.schemas import InnerRequest


class FeelingAgeTests(unittest.TestCase):
    """Only accepted main appraisals can replace or refresh the feeling readout."""

    def setUp(self) -> None:
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.now = datetime(2026, 6, 8, 11)
        self.addCleanup(vclock.install, vclock.active())
        vclock.install(vclock.VirtualClock(self.now))
        self.store = MemoryStore(PersonaConfig(user_name="Jesse", companion_name="Spamuel"))

    def private_loop(self) -> PrivateThoughtLoop:
        """Assemble the host with its ordinary read target and inactive stage model."""
        connection = Connection(base_url="https://openrouter.ai/api/v1", model="qwen/qwen4-35b-a3b")
        return PrivateThoughtLoop(
            "inner_thought", Application(BusSystem(), []), None, ghost=self.store,
            stage_model=LazyStageModel(connection, ModelActivation()),
            working_target=MemoryBashTarget(self.store, "read"),
            workflow=PROJECT_ROOT / "workflows/inner_thought/inner_thought.workflow.md",
            runtime_root=self.root,
        )

    def commit_turn(self, slot: str, seconds_ago: int) -> None:
        """Store an accepted turn and cycle on the scenario clock."""
        batch = self.store.begin_batch(f"{slot}-{seconds_ago}", new_tick=True, embed=False)
        cycle = CycleState(tick_id=batch.tick_id, timestamp=self.now - timedelta(seconds=seconds_ago))
        batch.set_gwt(GwtTurnRecord(slot_id=slot, tick_id=batch.tick_id), cycle)
        self.store.commit(batch)

    def test_private_sampling_does_not_refresh_feelings(self) -> None:
        self.commit_turn("main", 1013)
        self.commit_turn("inner", 441)
        loop = self.private_loop()
        request = InnerRequest.model_validate(loop.prepare_input([]))
        settings = RenderSettings(context_window=32000, input_fraction=0.8, reserved_output_tokens=1024)
        self.assertIn("Last accepted feelings (1013s ago", private_frame(request, settings))
        self.assertEqual(request.main_frame.tick, 1)
        self.assertEqual(request.tick_id, 2)

    def test_new_main_updates_age_only_for_new_snapshots(self) -> None:
        self.commit_turn("main", 300)
        loop = self.private_loop()
        target = MemoryBashTarget(self.store, "read")
        loop.last_environment = target.open("before")
        self.commit_turn("main", 20)
        previous = InnerRequest.model_validate(loop.prepare_input([]))
        self.assertEqual(previous.main_frame.tick, 1)
        self.assertEqual(previous.mental_state_age_seconds, 300)
        loop.last_environment = target.open("after")
        current = InnerRequest.model_validate(loop.prepare_input([]))
        self.assertEqual(current.main_frame.tick, 2)
        self.assertEqual(current.mental_state_age_seconds, 20)

    def test_seed_age_survives_private_turn_before_first_appraisal(self) -> None:
        seed = CycleState(tick_id=7, timestamp=self.now - timedelta(days=8))
        self.store = MemoryStore.from_state(self.store.state(cycles=[seed]))
        self.commit_turn("inner", 10)
        request = InnerRequest.model_validate(self.private_loop().prepare_input([]))
        self.assertEqual(request.mental_state, seed.mental_state)
        self.assertEqual(request.mental_state_age_seconds, timedelta(days=8).total_seconds())

    def test_private_sampling_before_first_appraisal_has_no_accepted_feelings(self) -> None:
        self.commit_turn("inner", 10)
        request = InnerRequest.model_validate(self.private_loop().prepare_input([]))
        self.assertIsNone(request.mental_state)
