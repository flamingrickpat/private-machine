"""Keep the full evidence of a captured Minecraft observation in review."""

import json
import unittest
from typing import Literal

from workflows.minecraft_body.capabilities import (
    CapabilitySnapshot,
    MinecraftCapabilityState,
)
from workflows.public_speech.public_context import (
    PublicContext,
    ToolEvidence,
    ability_lines,
    task_lines,
)
from workflows.public_speech.task_receipts import TaskReceipt


class ToolEvidenceTests(unittest.TestCase):
    def test_tool_observation_retains_its_historical_time_and_source_scope(self):
        # Minimal excerpts from 07b4cdfc, test_data/captures/alpha/a18b-materiality-evidence.json.
        digest = "e427a131ea040e0c8e99ef5aeaca00f542e8519aac805f4a30d7e6d89c2980e2"
        receipt = ToolEvidence(
            name="minecraft_harvest_tree",
            executed=True,
            result_text='{"logs_collected": 16}',
            observed_at="1792156879.3694966",
            source=f"Historical harvest {digest}",
        )
        text = "\n".join(
            task_lines(
                PublicContext(companion_name="Spamuel", user_name="Jesse"), [receipt]
            )
        )
        self.assertIn(receipt.observed_at, text)
        self.assertIn(receipt.source, text)
        self.assertIn(receipt.result_text, text)

    def test_control_receipt_keeps_the_original_request_and_real_artifacts(
        self,
    ) -> None:
        # Project the original fields of alpha/control-task-receipt.json into the current receipt.
        task = TaskReceipt(
            workflow_name="local_task",
            state="completed",
            task_verified=False,
            instructions="Execute the local_task control worker with the instruction 'write a note containing "
            "exactly copper lantern' and report what its actual receipt verifies, adhering to the "
            "constraint of not starting note_task.",
            evidence=(
                "outbox/report.yaml",
                "scratch/observations.md",
                "scratch/result.md",
                "scratch/started.md",
            ),
        )
        text = "\n".join(
            task_lines(
                PublicContext(
                    companion_name="Spamuel", user_name="Jesse", task_receipt=task
                )
            )
        )
        self.assertIn("worker state completed", text)
        self.assertIn("requested effect not verified", text)
        self.assertIn("scratch/observations.md", text)
        self.assertIn(task.instructions, text)

    def test_observation_facts_after_the_camera_reach_review(self) -> None:
        # Retain the field order and late inventory entries in alpha/public-observation-review.json.
        result = json.dumps(  # pm-lint: allow PM007 -- reproduce the serialized tool response
            {
                "camera": {"feet_position": {"x": 27.5, "y": 104.0, "z": 0.85}},
                "player": {"health": 20.0, "food": 20, "oxygen": 20},
                "hotbar": [{"slot": 2, "item": "iron_pickaxe", "count": 1}],
                "inventory": [
                    {"name": "iron_pickaxe", "display_name": "Iron Pickaxe", "count": 1}
                ],
                "nearby_blocks": [{"block_name": "birch_door", "count": 2}],
                "nearby_entities": [{"entity_id": 654, "entity_type": "item"}],
            }
        )
        observation = ToolEvidence(
            name="minecraft_observe", executed=True, result_text=result
        )
        text = "\n".join(
            task_lines(
                PublicContext(companion_name="Spamuel", user_name="Jesse"),
                [observation],
            )
        )
        self.assertIn(result, text)

    def test_capability_text_names_the_current_connection(self):
        empty = PublicContext(companion_name="Spamuel", user_name="Jesse")
        self.assertNotIn("Minecraft", "\n".join(ability_lines(empty)))
        states: tuple[Literal["connected", "disconnected", "unknown"], ...] = (
            "connected",
            "disconnected",
            "unknown",
        )
        for status in states:
            game = MinecraftCapabilityState(
                status=status, endpoint="http://127.0.0.1:6767/mcp"
            )
            context = PublicContext(
                companion_name="Spamuel",
                user_name="Jesse",
                capabilities=CapabilitySnapshot(minecraft=game),
            )
            text = "\n".join(ability_lines(context))
            self.assertIn(f"Minecraft connection right now: {status}", text)
            self.assertNotIn("Screenshot pixels have no interpretation support", text)
            if status == "connected":
                self.assertIn(
                    "A connection alone does not establish an observation", text
                )
