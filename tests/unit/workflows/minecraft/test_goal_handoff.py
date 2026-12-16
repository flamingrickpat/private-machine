"""Pure evidence and public-receipt checks for terminal Minecraft reports."""

import unittest

from pydantic import ValidationError

from pm.memory.store import MemoryStore
from pm.records.cycle_state import PersonaConfig
from workflows.minecraft.goal_handoff import (
    BodyGateRefusal,
    BodyJournalResult,
    GoalHandoffRequest,
)
from workflows.minecraft.host import MinecraftContextOwner
from workflows.minecraft.goal_site import site_summary
from workflows.minecraft_body.spatial import WorldPosition
from workflows.minecraft_body.world_text import (
    BodyAttemptDelta,
    WorldCamera,
    WorldItem,
    WorldObservation,
    WorldPlayer,
)
from workflows.minecraft_project.schemas import Point
from workflows.public_speech.task_receipts import (
    TaskReceipt,
    TaskReportEvidence,
    render_task_receipt,
)


class GoalHandoffEvidenceTests(unittest.TestCase):
    def test_latest_server_result_wins_at_a_cell_and_rejected_placements_do_not_count(self) -> None:
        built = BodyJournalResult.model_validate_json(
            '{"seq":1,"revision":0,"session":"one","tool":"minecraft_build","time":1,"ok":true,'
            '"arguments":{},"result":{"placed":[{"block_name":"oak_planks","position":{"x":8,"y":71,"z":9}},'
            '{"block_name":"oak_planks","position":{"x":9,"y":71,"z":9}}]}}')
        rechecked = BodyJournalResult.model_validate_json(
            '{"seq":2,"revision":0,"session":"one","tool":"minecraft_inspect_block","time":2,"ok":true,'
            '"arguments":{},"result":{"block_name":"air","position":{"x":9,"y":71,"z":9}}}')
        failed = BodyJournalResult.model_validate_json(
            '{"seq":3,"revision":0,"session":"one","tool":"minecraft_build","time":3,"ok":false,'
            '"arguments":{},"result":{"reason":"refused"}}')
        text = site_summary((built, rechecked, failed))
        self.assertIn("placed 1 oak_planks in x8..8 y71 z9..9", text)
        self.assertIn("saw 1 air in x9..9 y71 z9..9", text)
        self.assertNotIn("#3", text)
        self.assertLessEqual(len(text), 620)

    def test_body_and_report_retain_requested_meaning_only_for_the_original_revision(self) -> None:
        from workflows.minecraft.schemas import MinecraftRequest, render_goal

        wording = "Walk back and plant yourself where we started."
        ghost = MemoryStore(PersonaConfig(user_name="Jesse", companion_name="Spamuel"))
        persona = MinecraftContextOwner("minecraft").capture(ghost, {}).persona_context  # pm-lint: allow PM005 -- empty launch arguments
        request = MinecraftRequest.model_validate({  # pm-lint: allow PM005 -- exercise the managed request's public wording alias
            "_public_original_request": wording, "goal": "Plant on that block.", "persona_context": persona
        })
        actor_task = render_goal(request.goal, 0, request.original_request)
        self.assertIn(wording, actor_task)
        self.assertIn(request.goal, actor_task)
        capture = GoalHandoffRequest(owner="owner", character="Spamuel", revision=0, goal=request.goal,
            original_request=request.original_request, constraints=(), actor_reply="I walked back.", diagnostic="", journal=())
        self.assertIn(actor_task, capture.snapshot().candidates[0].turn.content.text)
        capture.revision = 1
        capture.goal = "Walk north instead."
        self.assertNotIn(wording, capture.snapshot().candidates[0].turn.content.text)
        self.assertNotIn(wording, render_goal(capture.goal, 1, wording))

    def test_feet_check_uses_continuous_distance_but_blocks_require_integer_cells(self) -> None:
        from workflows.minecraft_project.acceptance import (
            GoalEvidence,
            GoalOutcome,
            WorldCondition,
        )
        from workflows.minecraft_project.planning.context_contracts import RecordedRead

        outcome = GoalOutcome.model_validate_json(
            '{"revision":0,"status":"complete","blocker":null,"summary":"Back at the starting spot.",'
            '"conditions":[{"id":"back","kind":"position","description":"At the original position",'
            '"position":{"x":70.5,"y":68,"z":-0.5},"radius":0.1}]}')
        observation = RecordedRead.model_validate_json(
            '{"criterion_id":"back","tool":"minecraft_observe","arguments":{},"time":1,"ok":true,'
            '"result":{"player":{"dimension":"overworld"},"camera":{"feet_position":{"x":70.57,"y":68,"z":-0.5}}}}')
        evidence = GoalEvidence(goal="Stand here.", outcome=outcome, reads=[observation], revision=0)
        self.assertTrue(evidence.verified())
        self.assertEqual(outcome.blocker, "")
        outcome.conditions[0].radius = 0.05
        self.assertFalse(evidence.verified())
        with self.assertRaisesRegex(ValidationError, "fractional"):
            WorldCondition.model_validate_json(
                '{"id":"cell","kind":"block","description":"Sand","names":["sand"],'
                '"position":{"x":70.5,"y":68,"z":-0.5}}')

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

    def test_observed_blocks_reach_handoff_when_a_later_inventory_read_finishes_the_task(self) -> None:
        from workflows.minecraft_body.world_text import NearbyBlock

        world = WorldObservation(held_item=None,
            camera=WorldCamera(feet_position=WorldPosition(x=0.5, y=68, z=-0.5), block_position=Point(x=0, y=68, z=-1),
                               cardinal="N", yaw=0, pitch=0),
            player=WorldPlayer(health=20, max_health=20, food=20, oxygen=20, dimension="overworld", on_ground=True),
            nearby_blocks=(NearbyBlock(block_name="dead_bush", count=37, nearest=Point(x=2, y=68, z=-1), distance=2),))
        first = BodyJournalResult(seq=1, revision=0, session="one", tool="minecraft_observe", time=1,
            arguments=None, ok=True, result=world.model_dump(mode="json", exclude={"nearby_blocks"}))  # pm-lint: allow PM007 -- observation serialized as the actor journal stores it
        arrival = BodyJournalResult(seq=2, revision=0, session="one", tool="minecraft_observe", time=2,
            arguments=None, ok=True, result=world.model_dump(mode="json"))  # pm-lint: allow PM007 -- observation serialized as the actor journal stores it
        inventory = BodyJournalResult(seq=3, revision=0, session="one", tool="minecraft_count_inventory", time=3,
            arguments=None, ok=True, result="Empty inventory.")
        capture = GoalHandoffRequest(owner="owner", character="Spamuel", revision=0, goal="Look around.",
            constraints=(), actor_reply="I saw a bush.", diagnostic="", journal=(first, arrival, inventory))
        required = {row.key: row.turn.content.text for row in capture.snapshot().candidates if row.required}
        self.assertIn("dead_bush", required["result-2"])
        self.assertNotIn("37 blocks", required["result-2"])
        self.assertNotIn("dead_bush", required["result-1"])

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
