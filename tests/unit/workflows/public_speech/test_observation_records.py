"""Pass ordinary sensory knoxels through speech without a game connection."""
from __future__ import annotations

import struct
import unittest
from datetime import datetime, timedelta

from pm.context_render.images import rendered_image_ids
from pm.context_render.prompt import RenderSettings
from pm.context_render.turns import Text
from pm.context_render.window import ShardContextRequest
from pm.llm.config import EmbeddingConfig
from pm.memory.embeddings import EmbeddingService
from pm.memory.observations import CameraContinuity, ChoiceView, VisualQuery, plan_observations, recall_observations, task_observation_ids
from pm.memory.store import MemoryStore
from pm.records.base import Provenance, RecordScope
from pm.records.cycle_state import PersonaConfig
from pm.records.enums import FeatureType, InterlocusType, SourceKind
from pm.records.media import RecordImage, attach_images, with_tags
from pm.records.memory_records import Feature
from pm.records.world_records import BodyEpisodeRecord
from pm.shard_constants import BODY_VISION_MINUTES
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

    def open_visual_index(self) -> None:
        """Use the store's real index. These tests cover selection without invoking an encoder."""
        service = EmbeddingService(EmbeddingConfig(base_url="http://localhost:8080/v1", model="index-test", dimensions=2))
        self.store.embedding_index.visual.initialize(service, self.store.all_knoxels)

    def store_orthogonal_vectors(self, best: RecordImage, other: RecordImage) -> None:
        """Supply deterministic inputs to the SQLite ranking and clustering logic."""
        index = self.store.embedding_index
        assert index.anchor is not None
        with index.anchor:
            index.anchor.executemany("insert into media_embeddings(profile, media_id, embedding) values (?, ?, ?)", (
                (index.visual.profile, best.id, struct.pack("<ee", 1, 0)),
                (index.visual.profile, other.id, struct.pack("<ee", 0, 1)),
            ))

    def capture(self, image: RecordImage, when: datetime, *, epoch: int = 1) -> int:
        batch = self.store.begin_batch(f"capture-{len(self.store.all_knoxels)}", embed=False)
        frame = BodyEpisodeRecord(content=image.tag, body_id="desk-probe",
                                  timestamp_world_begin=when, timestamp_world_end=when)
        frame.metadata = {"run_id": "desk", "kind": "visual_observation", "instruction_revision": 2,
                          "execution_epoch": epoch, "body_session": "desk-A"}
        frame.evidence["received_at"] = when.isoformat()
        attach_images(frame.metadata, [image])
        batch.create(frame)
        self.store.commit(batch)
        return frame.id

    def test_explicit_resume_requires_new_observation_even_without_an_instruction_change(self) -> None:
        batch = self.store.begin_batch("inspection")
        batch.create(self.episode)
        self.store.commit(batch)
        question = self.ask()
        old = self.store.snapshot()
        self.assertEqual(task_observation_ids(old, question.scope, "desk", 2, 1), (self.episode.id,))
        self.assertEqual(task_observation_ids(old, question.scope, "desk", 2, 2), ())
        stale = TaskReceipt(workflow_name="inspection", run_id="desk", state="completed", execution_epoch=2,
                            observation_ids=(self.episode.id,), observation_revision=2)
        with self.assertRaisesRegex(ValueError, "does not belong"):
            build_public_context(self.store, ActionRequest(task_receipt=stale.prompt_excerpt(120), partner_name="Rae",
                stimuli=[Stimulus(knoxel_id=question.id, text=question.content, source="user_input")]))

        self.open_visual_index()
        fresh = self.capture(self.image, question.timestamp_world_end, epoch=2)
        view = self.store.snapshot()
        self.assertEqual(task_observation_ids(view, question.scope, "desk", 2, 1), (self.episode.id,))
        self.assertEqual(task_observation_ids(view, question.scope, "desk", 2, 2), (fresh,))
        self.assertEqual(task_observation_ids(view, question.scope, "desk", 2, 3), ())
        self.assertEqual(task_observation_ids(old, question.scope, "desk", 2, 2), ())

    def test_camera_uses_only_the_frozen_snapshot_grant_and_audience(self) -> None:
        self.open_visual_index()
        now = self.episode.timestamp_world_end
        first = self.capture(self.image, now)
        frozen = self.store.snapshot()
        # A simultaneous second capture adds an owner of the very same pixels.
        second = self.capture(self.image, now)
        future = self.capture(picture(80, tool=True), now + timedelta(seconds=1))
        live = self.store.snapshot()
        audience = ShardContextRequest(companion_name="Lin", user_name="Rae", main_tick=7, as_of_utc=now)
        all_ids = (first, second, future)
        query = VisualQuery(all_ids, audience, "Hello!", (), frozenset())
        self.assertEqual([item.knoxel_id for item in plan_observations(frozen, query)], [first])
        self.assertEqual([item.knoxel_id for item in plan_observations(live, query)], [second])
        restricted = VisualQuery((first,), audience, "Hello!", (), frozenset())
        self.assertEqual([item.knoxel_id for item in plan_observations(live, restricted)], [first])
        excluded = ShardContextRequest(companion_name="Lin", user_name="Rae", main_tick=7, as_of_utc=now,
                                       excluded_ids=frozenset({first, second}))
        self.assertEqual(plan_observations(live, VisualQuery(all_ids, excluded, "Hello!", (), frozenset())), ())

    def test_latest_pending_capture_expires_by_world_time_even_with_a_new_terminal_report(self) -> None:
        self.open_visual_index()
        now = self.episode.timestamp_world_end
        frame = self.capture(self.image, now - timedelta(minutes=BODY_VISION_MINUTES))
        batch = self.store.begin_batch("inspection")
        batch.create(self.episode)
        self.store.commit(batch)
        view = self.store.snapshot()
        for delay, expected in ((timedelta(), [frame]), (timedelta(microseconds=1), [])):
            audience = ShardContextRequest(companion_name="Lin", user_name="Rae", main_tick=8, as_of_utc=now + delay)
            query = VisualQuery((frame, self.episode.id), audience, "Hello!", (), frozenset())
            self.assertEqual([item.knoxel_id for item in plan_observations(view, query)], expected)

    def test_historical_match_and_latest_camera_survive_an_ordinary_question(self) -> None:
        self.open_visual_index()
        now = self.episode.timestamp_world_end
        older = self.capture(self.image, now - timedelta(hours=1))
        latest = picture(63, tool=True)
        current = self.capture(latest, now)
        self.store_orthogonal_vectors(self.image, latest)
        audience = ShardContextRequest(companion_name="Lin", user_name="Rae", main_tick=7, as_of_utc=now)
        query = VisualQuery((older, current), audience, "Where did I leave the keys?", (1.0, 0.0), frozenset())
        self.assertEqual([item.knoxel_id for item in plan_observations(self.store.snapshot(), query)], [current, older])

    def test_viewpoint_requires_the_same_session_and_no_later_turn(self) -> None:
        self.open_visual_index()
        now = self.episode.timestamp_world_end
        key = self.capture(self.image, now)
        audience = ShardContextRequest(companion_name="Lin", user_name="Rae", main_tick=7, as_of_utc=now)
        view = self.store.snapshot()
        current = CameraContinuity(connected=True, session="desk-A", changed_at=now)
        preview = ChoiceView.capture(view, audience, current)
        assert preview is not None
        self.assertEqual(preview.record_id, key)
        self.assertEqual(plan_observations(view, VisualQuery((key,), audience, "", (), frozenset(), current))[0].lane,
                         "current_observation")
        for camera in (CameraContinuity(connected=False, session="desk-A"),
                       CameraContinuity(connected=True, session="desk-B"),
                       CameraContinuity(connected=True, session="desk-A", changed_at=now + timedelta(seconds=1))):
            self.assertIsNone(ChoiceView.capture(view, audience, camera))

    def test_archived_report_excludes_earlier_execution_even_when_its_pixels_rank_highest(self) -> None:
        self.open_visual_index()
        previous = picture(52, tool=True)
        previous.provenance.artifact_path = "screenshots/first.png"
        self.image.provenance.artifact_path = "screenshots/resumed.png"
        report = BodyEpisodeRecord(body_id="desk-probe", content=self.image.tag)
        report.metadata = {"run_id": "desk", "instruction_revision": 2, "execution_epoch": 2}
        report.evidence["captures"] = {
            previous.provenance.artifact_path: {"revision": 2, "execution_epoch": 1},
            self.image.provenance.artifact_path: {"revision": 2, "execution_epoch": 2},
        }
        attach_images(report.metadata, (previous, self.image))
        batch = self.store.begin_batch("archived-inspection", embed=False)
        batch.create(report)
        self.store.commit(batch)
        self.store_orthogonal_vectors(previous, self.image)
        audience = ShardContextRequest(companion_name="Lin", user_name="Rae", main_tick=8,
                                       as_of_utc=report.timestamp_world_end)
        query = VisualQuery((report.id,), audience, "What did you see?", (1.0, 0.0), frozenset())
        reading, = plan_observations(self.store.snapshot(), query)
        self.assertEqual(reading.lane, "archived_observation")
        self.assertIn(self.image.tag, reading.text)
        self.assertNotIn(previous.tag, reading.text)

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
