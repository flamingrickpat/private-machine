"""Pure evidence and public-receipt checks for terminal Minecraft reports."""

import unittest

from pydantic import ValidationError

from workflows.minecraft.goal_handoff import BodyGateRefusal, BodyJournalResult, GoalHandoffRequest
from workflows.minecraft_body.spatial import WorldPosition
from workflows.minecraft_body.world_text import BodyAttemptDelta, WorldCamera, WorldItem, WorldObservation, WorldPlayer
from workflows.minecraft_project.schemas import Point
from workflows.public_speech.task_receipts import TaskReceipt, TaskReportEvidence, render_task_receipt


class GoalHandoffEvidenceTests(unittest.TestCase):
    def test_scoped_journal_pins_last_action_postcheck_and_refusal(self) -> None:
        action = BodyJournalResult(seq=7, revision=3, session="one", tool="minecraft_build", time=1,
                                   arguments={"block": "cobblestone"}, ok=False, result={"reason": "refused"})
        check = BodyJournalResult(seq=8, revision=3, session="one", tool="minecraft_inspect_block", time=2,
                                  arguments={"position": {"x": 65, "y": 90, "z": 0}}, ok=True, result={"block_name": "air"})
        guard = BodyGateRefusal(event="gameplay_rejected", tool="minecraft_build", arguments={"block": "cobblestone"},
                                reason="recovery hold", time=3)
        capture = GoalHandoffRequest(owner="owner", character="Spamuel", revision=3, goal="Place one cobblestone.",
            constraints=(), actor_reply="Refused.", diagnostic="Expected a report.", journal=(action, check), refusals=(guard,))
        required = {row.key: row for row in capture.snapshot().candidates if row.required}
        self.assertIn("refused", required["result-7"].turn.content.text)
        self.assertIn("air", required["result-8"].turn.content.text)
        self.assertIn("before dispatch: recovery hold", required["refusal-0"].turn.content.text)
        with self.assertRaisesRegex(ValidationError, "one claimed session"):
            GoalHandoffRequest(owner="owner", character="Spamuel", revision=3, goal=capture.goal, constraints=(),
                actor_reply="", diagnostic="", journal=(action, check.model_copy(update={"session": "two"})))

    def test_public_report_compares_only_measured_counters_from_same_body(self) -> None:
        opening = WorldObservation(body_session="body", death_count=4, inventory=(WorldItem(name="cobblestone", count=1),),
            held_item=None, camera=WorldCamera(feet_position=WorldPosition(x=0, y=0, z=0), block_position=Point(x=0, y=0, z=0),
                                             cardinal="N", yaw=0, pitch=0),
            player=WorldPlayer(health=20, max_health=20, food=20, oxygen=20, dimension="overworld", on_ground=True))
        closing = opening.model_copy(update={"inventory": (), "death_count": 5})
        delta = BodyAttemptDelta.between(opening, closing)
        report = TaskReportEvidence.model_validate({"schema": "pm.minecraft-goal-report.v1", "body_attempt": delta})
        text = render_task_receipt(TaskReceipt(workflow_name="minecraft", state="failed", report=report))
        self.assertIn("cobblestone 1 to 0", text)
        self.assertIn("death counter increased by 1", text)
        self.assertIsNone(BodyAttemptDelta.between(opening, closing.model_copy(update={"body_session": "other"})).inventory)
        unmeasured = WorldObservation.model_validate(opening.model_dump(exclude={"death_count"}))
        self.assertIsNone(BodyAttemptDelta.between(unmeasured, closing).deaths)
