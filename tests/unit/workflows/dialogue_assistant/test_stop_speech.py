"""Regression checks on the two recorded December 12 stop positions."""
from __future__ import annotations

import unittest
from datetime import datetime

from workflows.dialogue_assistant.schemas import AssistantRequest
from workflows.dialogue_assistant.steps import (
    build_messages,
    final_public_speech,
    load_prompts,
)
from workflows.minecraft_body.spatial import WorldPosition, coordinates_in_answer
from workflows.minecraft_body.world_text import (
    BodyReading,
    InspectedBlock,
    NearbyBlock,
    NearbyEntity,
    StopObservation,
    WorldCamera,
    WorldObservation,
    WorldPlayer,
    render_world_observation,
)
from workflows.minecraft_project.schemas import Point
from workflows.public_speech.claim_review import capture_claim_request
from workflows.public_speech.public_context import PublicContext, ToolEvidence
from workflows.public_speech.speech_text import SpeechOutputError
from workflows.public_speech.task_receipts import TaskReceipt


class StopSpeechTests(unittest.TestCase):
    def setUp(self) -> None:
        reading = BodyReading(
            observed_at=datetime.fromisoformat("2026-12-12T17:59:09.161908+00:00"),
            observation=WorldObservation(
                camera=WorldCamera(feet_position=WorldPosition(x=-19.5, y=61, z=18.86),
                    block_position=Point(x=-20, y=61, z=18), cardinal="north", yaw=180.15, pitch=0),
                player=WorldPlayer(health=20, max_health=20, food=18, oxygen=20, dimension="overworld",
                    on_ground=True, in_water=True, biome="desert", time_of_day=15859, is_day=False),
                held_item=None, inventory=(), nearby_entities=(),
                nearby_blocks=(
                    NearbyBlock(block_name="water", count=575, nearest=Point(x=-20, y=61, z=19), distance=0.52),
                    NearbyBlock(block_name="sand", count=821, nearest=Point(x=-20, y=60, z=19), distance=1.13),
                ),
            ),
        )
        self.stop = StopObservation(run_id="walk", epoch=2,
            acknowledged_at=datetime.fromisoformat("2026-12-12T17:59:06.836383+00:00"), reading=reading)
        self.receipt = TaskReceipt(workflow_name="minecraft", run_id="walk", state="cancelled",
                                   stop_observation=self.stop, stop_source_id=11351)
        self.context = PublicContext(companion_name="Spamuel", user_name="Jesse", partner_name="Jesse",
                                     task_receipt=self.receipt)
        self.request = AssistantRequest(companion_name="Spamuel", partner_name="Jesse", public_context=self.context,
                                        current_user_message="Stop. Where are you?")

    def test_speech_distinguishes_the_nearest_block_from_the_area_total(self) -> None:
        observation = self.stop.reading.observation
        self.assertIn("821 blocks across the sampled area", render_world_observation(observation))
        spoken = self.stop.description()
        self.assertIn("sand: Nearest single block", spoken)
        self.assertNotIn("821", spoken)

    def test_block_inspection_must_match_the_cell_below_the_observed_feet(self) -> None:
        reading = self.stop.reading.observation
        self.assertEqual(reading.cell_below(), Point(x=-20, y=60, z=18))
        beside = InspectedBlock(position=Point(x=-19, y=60, z=18), block_name="sandstone")
        self.assertIn("does not identify", reading.ground_description(beside))
        ground = InspectedBlock(position=Point(x=-20, y=60, z=18), block_name="sand")
        self.stop.ground = ground
        self.assertIn("Block directly below the body cell: sand at (-20, 60, 18)", self.stop.description())

    def test_support_and_nearby_entities_do_not_establish_a_surface_view(self) -> None:
        reading = self.stop.reading
        reading.observation.nearby_entities = (
            NearbyEntity(entity_id=39, entity_type="horse", position=WorldPosition(x=-19, y=65, z=18), distance=4.1),
        )
        text = render_world_observation(reading.observation)
        self.assertIn("foot contact with support=True", text)
        self.assertIn("also apply underground", text)
        self.assertIn("1 horse", reading.summary())
        self.assertIn("behind walls", reading.summary())

    def test_numeric_claims_allow_rounded_feet_and_the_actual_cell(self) -> None:
        for line in ("Stopped at (-19.5, 61, 18.86).", "Coordinates minus-19.5, y-level 61, z 18.86.",
                     "I'm at −20, 61, 18.", "About -19.5 61 18.9."):
            self.assertEqual(final_public_speech(line, self.request), line)
        point = WorldPosition(x=68.66, y=63.0, z=151.5)
        cell = Point(x=68, y=63, z=151)
        self.assertTrue(coordinates_in_answer("Standing at 69, 63, 152.", point, cell))
        self.assertTrue(coordinates_in_answer("68, 63, 151. Savanna.", point, cell))
        self.assertFalse(coordinates_in_answer("68.2, 63, 151.5.", point, cell))

    def test_rejects_an_earlier_position_and_preserves_a_plain_answer(self) -> None:
        for line in ("Stopped at (-70.31, 68, 37.39).", "Negative 70 on X, positive 37 on Z, elevation 68."):
            with self.assertRaisesRegex(SpeechOutputError, "18.86"):
                final_public_speech(line, self.request)
        self.request.current_user_message = "Stop and tell me if you're wet."
        self.assertEqual(final_public_speech("I'm in water.", self.request), "I'm in water.")

    def test_pending_receipt_cannot_claim_a_stop_in_prose(self) -> None:
        self.context.task_receipt = TaskReceipt(workflow_name="minecraft", run_id="walk", state="cancelled",
                                                awaiting_stop_observation=True)
        with self.assertRaisesRegex(SpeechOutputError, "pending"):
            final_public_speech("Right, right — stopped.", self.request)

    def test_writer_and_claim_review_share_the_same_settled_reading(self) -> None:
        messages = build_messages(self.request, load_prompts())
        description = self.stop.description()
        self.assertIn(description, messages[-2].content)
        self.assertIn("facing north", description)
        self.assertIn("in water=True", description)
        self.assertIn("does not identify the exact block underfoot", description)
        claim = capture_claim_request("I'm in water.", self.context, (), (), None)
        assert claim is not None
        self.assertTrue(claim.body_report)
        self.assertEqual(description.splitlines(), [fact.text for fact in claim.facts])

    def test_idle_observation_gives_each_measurement_its_own_citation(self) -> None:
        self.context.task_receipt = TaskReceipt(workflow_name="minecraft", state="idle", status_source_id=11361)
        observation = ToolEvidence(name="minecraft_observe", executed=True,
            result_text="Fresh Minecraft observation\nHeld: empty\nOwned inventory: empty")
        claim = capture_claim_request("I'm holding a diamond.", self.context, (), (observation,), None)
        assert claim is not None
        self.assertEqual([fact.text for fact in claim.facts[-2:]], ["Held: empty", "Owned inventory: empty"])
        self.assertTrue(all("\n" not in fact.text for fact in claim.facts))
