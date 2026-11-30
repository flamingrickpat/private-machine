"""Exercise the persona admission queue and the public whole-goal evidence contract."""
import asyncio
import unittest

from pydantic import ValidationError

from pm.llm.concurrency import InferenceAdmission, InferenceRole, inference_role
from workflows.minecraft_project.acceptance import GoalOutcome
from workflows.minecraft_project.schemas import Condition
from workflows.minecraft_body.call_outcomes import GameplayEvidence
from workflows.main_cognition.schemas import ActionArguments, RouteAnswer, RouteCheck, RouteChoice


class GameplayAdmissionTests(unittest.IsolatedAsyncioTestCase):
    async def test_next_slot_goes_to_player_then_body_then_private_thought(self) -> None:
        admission = InferenceAdmission(1)
        order: list[InferenceRole] = []

        async def request(role: InferenceRole) -> None:
            with inference_role(role):
                async with admission.slot():
                    order.append(role)

        async with admission.slot():
            private = asyncio.create_task(request(InferenceRole.Private))
            gameplay = asyncio.create_task(request(InferenceRole.ActiveGameplay))
            interaction = asyncio.create_task(request(InferenceRole.Interaction))
            await asyncio.sleep(0)
        await asyncio.gather(private, gameplay, interaction)
        self.assertEqual(order, [InferenceRole.Interaction, InferenceRole.ActiveGameplay, InferenceRole.Private])


class WholeGoalContractTests(unittest.TestCase):
    def test_local_search_history_follows_its_surveyed_terrain(self) -> None:
        history = GameplayEvidence()
        history.position = {"x": 240.5, "y": 69.0, "z": -74.5}
        original = history.method_key("minecraft_find_block", {"pattern": "*log"})
        history.position["x"] = 240.9
        self.assertEqual(history.method_key("minecraft_find_block", {"pattern": "*log"}), original)
        history.position["x"] = 320.5
        self.assertNotEqual(history.method_key("minecraft_find_block", {"pattern": "*log"}), original)

    def test_completion_requires_world_checks(self) -> None:
        with self.assertRaises(ValidationError):
            GoalOutcome(status="complete", revision=0, summary="Finished.")

    def test_body_report_schema_excludes_project_certificates(self) -> None:
        schema = GoalOutcome.model_json_schema()
        item_ref = schema["properties"]["conditions"]["items"]["$ref"]
        kinds = schema["$defs"][item_ref.split("/")[-1]]["properties"]["kind"]["enum"]
        self.assertNotIn("accepted", kinds)
        self.assertIn("position", kinds)
        certificate = Condition(id="earlier", description="Previous task", kind="accepted", node_id="past")
        with self.assertRaises(ValidationError):
            GoalOutcome.model_validate({"status": "complete", "summary": "Finished.", "revision": 0,
                                        "conditions": [certificate.model_dump()]})

    def test_world_milestone_cannot_rewrite_a_player_goal(self) -> None:
        route = RouteChoice(action_type="ToolCall", workflow_name="self_management",
                            arguments=ActionArguments(operation="update", run_id="body", change_source_id=24,
                                                      change_reason="Shelter built", instructions="Only mine iron."))
        context = RouteCheck(workflow_names=["self_management"], updatable_run_ids=frozenset({"body"}),
                             player_body_requests={"body": 18}, change_sources=frozenset({24}))
        quiet = RouteAnswer.model_validate(route.model_dump(), context=context)
        self.assertEqual(quiet.action_type, "Ignore")
        self.assertFalse(quiet.workflow_name)
        self.assertFalse(quiet.arguments.run_id)
        context.partner_sources = frozenset({24})
        accepted = RouteAnswer.model_validate(route.model_dump(), context=context)
        self.assertEqual(accepted.arguments.operation, "update")
        context.player_body_requests["body"] = 30
        stale = RouteAnswer.model_validate(route.model_dump(), context=context)
        self.assertEqual(stale.action_type, "Ignore")
