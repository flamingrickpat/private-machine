"""Pass ordinary sensory knoxels through speech without a game connection."""
from __future__ import annotations

import unittest

from pm.context_render.images import rendered_image_ids
from pm.context_render.prompt import RenderSettings
from pm.context_render.turns import Text
from pm.memory.observations import recall_observations, task_observation_ids
from pm.memory.store import MemoryStore
from pm.records.base import Provenance, RecordScope
from pm.records.cycle_state import PersonaConfig
from pm.records.enums import FeatureType, InterlocusType, SourceKind
from pm.records.media import attach_images, with_tags
from pm.records.memory_records import Feature
from pm.records.world_records import BodyEpisodeRecord
from tests.unit.workflows.public_speech.test_dialogue_image_budget import picture
from workflows.dialogue_story.context import StoryRenderInput, render_story
from workflows.dialogue_story.schemas import StoryRequest
from workflows.dialogue_story.steps import load_prompts
from workflows.main_cognition.schemas import ActionRequest, Stimulus
from workflows.public_speech.claim_review import ClaimRequest, capture_claim_request
from workflows.public_speech.public_context import build_public_context
from workflows.public_speech.publication import commit_public_reply
from workflows.public_speech.speech_review import writer_images
from workflows.public_speech.task_receipts import TaskReceipt


class ObservationRecords(unittest.TestCase):
    def setUp(self) -> None:
        self.store = MemoryStore(PersonaConfig(user_name="Rae", companion_name="Lin"))
        self.image = picture(240, tool=True)
        self.episode = BodyEpisodeRecord(content="Desk inspection", body_id="desk-probe",
            metadata={"run_id": "desk", "instruction_revision": 2})
        tags = attach_images(self.episode.metadata, [self.image])
        self.episode.content = with_tags(self.episode.content, tags)

    def ask(self, text: str = "What color did you see?") -> Feature:
        batch = self.store.begin_batch(f"question-{len(self.store.all_features)}")
        question = batch.create(Feature(content=text, feature_type=FeatureType.Dialogue,
            interlocus=InterlocusType.Public, causal=True, override_source="Rae",
            provenance=Provenance(source_kind=SourceKind.User, source_ref="desk")))
        self.store.commit(batch)
        return question

    def test_receipt_and_later_question_supply_the_same_pixels(self) -> None:
        batch = self.store.begin_batch("inspection")
        batch.create(self.episode)
        self.store.commit(batch)
        question = self.ask()
        view = self.store.snapshot()
        keys = task_observation_ids(view, question.scope, "desk", 2)
        self.assertEqual(keys, (self.episode.id,))
        self.assertFalse(task_observation_ids(view, question.scope, "desk", 3))
        self.assertFalse(task_observation_ids(view, question.scope, "other", 2))
        self.assertFalse(task_observation_ids(view, RecordScope(reality_id=90), "desk", 2))
        receipt = TaskReceipt(workflow_name="inspection", run_id="desk", state="completed",
                              observation_ids=keys, observation_revision=2)
        with self.assertRaisesRegex(ValueError, "does not belong"):
            build_public_context(self.store, ActionRequest(task_receipt=receipt.model_copy(update={"run_id": "wrong"}),
                partner_name="Rae", stimuli=[Stimulus(knoxel_id=question.id, text=question.content, source="user_input")]))
        settings = RenderSettings(context_window=32000, input_fraction=0.8, reserved_output_tokens=4096)
        for task in (receipt, None):
            context = build_public_context(self.store, ActionRequest(task_receipt=task, partner_name="Rae",
                stimuli=[Stimulus(knoxel_id=question.id, text=question.content, source="user_input")]))
            self.assertEqual([item.knoxel_id for item in context.observations], list(keys))
            self.assertIn(self.episode.id, context.revisions)
            scene = StoryRequest(companion_name="Lin", partner_name="Rae", character_card_story="Lin is curious.",
                now=question.timestamp_world_begin.isoformat(), current_user_message=question.content,
                current_message_id=question.id, current_message_speaker="Rae", images=(self.image,), public_context=context)
            rendered = render_story(StoryRenderInput(scene, load_prompts()), settings)
            self.assertEqual(rendered_image_ids(rendered.turns), (self.image.id,))
            visible = " ".join(part.text for turn in rendered.turns for part in turn.content.parts if isinstance(part, Text))
            self.assertNotIn("Minecraft", visible)
            images = writer_images(rendered.turns, scene.images)
            review = capture_claim_request("The panel looks red.", context, (), (), None, images)
            assert review is not None
            frozen = ClaimRequest.model_validate_json(review.model_dump_json())
            self.assertEqual(rendered_image_ids([row.turn for row in frozen.snapshot().candidates]), (self.image.id,))
            self.assertEqual(frozen.images[0].image.data(), self.image.data())
            self.assertEqual(frozen.facts[frozen.images[0].number - 1].record_id, self.episode.id)

    def test_observation_and_speech_commit_but_only_speech_is_published(self) -> None:
        reply_id = commit_public_reply(self.store, "I see red.", "", commit_id="look", observation=self.episode)
        assert reply_id is not None
        self.assertNotEqual(reply_id, self.episode.id)
        self.assertEqual(self.store.snapshot().get(reply_id).content, "I see red.")
        self.assertIsInstance(self.store.snapshot().get(self.episode.id), BodyEpisodeRecord)

    def test_visual_follow_up_can_recall_uncaptioned_details_without_matching_small_talk(self) -> None:
        batch = self.store.begin_batch("inspection")
        batch.create(self.episode)
        self.store.commit(batch)
        question = self.ask("What did you actually see across the water through the opening? Any green on the shore?")
        result = recall_observations(self.store.snapshot(), question.id, (), None)
        self.assertEqual([item.knoxel_id for item in result], [self.episode.id])
        for text in ("I see.", "See you later!", "How is your day?"):
            message = self.ask(text)
            self.assertEqual(recall_observations(self.store.snapshot(), message.id, (), None), ())

    def test_later_observation_cannot_enter_earlier_question(self) -> None:
        question = self.ask()
        batch = self.store.begin_batch("inspection")
        self.episode.timestamp_world_begin = self.episode.timestamp_world_end = question.timestamp_world_begin
        batch.create(self.episode)
        self.store.commit(batch)
        self.assertEqual(recall_observations(self.store.snapshot(), question.id, (self.episode.id,), None), ())
