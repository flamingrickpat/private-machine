"""Exercise the boundary between accepted task classification and ordinary routing."""
import unittest

from workflows.interaction.steps import classified_minecraft_start
from workflows.main_cognition.cycle_work import CycleRequest
from workflows.main_cognition.schemas import (
    ActionArguments, RouteChoice, Stimulus, TriageItem, TriageResult, WorkflowTaskRequest,
)


class ClassifiedMinecraftStartTests(unittest.TestCase):
    def setUp(self) -> None:
        self.source = Stimulus(knoxel_id=120, entity_id=1, text="Grab two logs and four cobblestone.")
        task = WorkflowTaskRequest(workflow_name="minecraft", constraints=["two logs", "four cobblestone"])
        self.item = TriageItem(knoxel_id=120, category="Significant", workflow_task=task)
        self.cycle = CycleRequest(user_entity_id=1, stimuli=[self.source], early_triage=TriageResult(items=[self.item]))
        self.route = RouteChoice(action_type="ToolCallAndReply", workflow_name="minecraft",
                                 arguments=ActionArguments(instructions="Start at the savanna."))

    def test_worker_receives_original_player_instruction(self) -> None:
        start = classified_minecraft_start(self.cycle, self.route)
        self.assertIsNotNone(start)
        assert start is not None
        self.assertEqual(start.instructions, self.source.text)
        self.assertEqual(start.constraints, ["two logs", "four cobblestone"])

    def test_another_speaker_or_message_cannot_authorize_start(self) -> None:
        for source in (self.source.model_copy(update={"entity_id": 2}),
                       self.source.model_copy(update={"knoxel_id": 119})):
            cycle = self.cycle.model_copy(update={"stimuli": [source]})
            self.assertIsNone(classified_minecraft_start(cycle, self.route))

    def test_classified_start_cannot_override_stop_or_critical_input(self) -> None:
        for item in (self.item.model_copy(update={"body_operation": "stop"}),
                     self.item.model_copy(update={"category": "Critical"})):
            cycle = self.cycle.model_copy(update={"early_triage": TriageResult(items=[item])})
            self.assertIsNone(classified_minecraft_start(cycle, self.route))
        update = self.route.model_copy(update={"arguments": ActionArguments(operation="update", run_id="existing")})
        self.assertIsNone(classified_minecraft_start(self.cycle, update))
