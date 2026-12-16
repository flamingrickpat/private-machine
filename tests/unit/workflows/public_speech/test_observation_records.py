"""Pass ordinary sensory knoxels through speech without a game connection."""
from __future__ import annotations

import struct
import unittest
from datetime import datetime, timedelta

from pm import vclock
from pm.context_render.images import rendered_image_ids
from pm.context_render.prompt import RenderSettings
from pm.context_render.turns import Text
from pm.context_render.window import ShardContextRequest
from pm.llm.config import EmbeddingConfig
from pm.memory.embeddings import EmbeddingService
from pm.memory.observations import (
    CameraContinuity, ChoiceView, VisualQuery, latest_screenshot, merge_observations, plan_observations,
    recall_observations, reserved_screenshots, screenshot_pair, task_observation, task_observation_ids,
)
from pm.memory.store import MemoryStore
from pm.records.base import Provenance, RecordScope
from pm.records.cycle_state import PersonaConfig
from pm.records.enums import FeatureType, InterlocusType, SourceKind
from pm.records.media import RecordImage, attach_images, with_tags
from pm.records.memory_records import Feature
from pm.records.world_records import BodyEpisodeRecord
from pm.records.workspace import ShardKey
from pm.shard_constants import BODY_ACTIVE_MINUTES, BODY_VISION_MINUTES
from tests.unit.workflows.public_speech.test_dialogue_image_budget import picture
from workflows.dialogue_story.context import StoryRenderInput, render_story
from workflows.dialogue_story.schemas import StoryRequest
from workflows.dialogue_story.steps import load_prompts
from workflows.main_cognition.cycle_work import CycleRequest
from workflows.main_cognition.phases.intake import refresh_workspace_tails, start
from workflows.main_cognition.schemas import ActionRequest, RequestShard, Stimulus
from workflows.main_cognition.story_prefix import StoryPrefix
from workflows.public_speech.context_planning import PlannedContext
from workflows.public_speech.dependencies import FastTurn, capture_dependencies
from workflows.public_speech.shard_context import capture_reply_window
from workflows.public_speech.claim_review import ClaimRequest, capture_claim_request
from workflows.public_speech.images import resolve_public_images
from workflows.public_speech.public_context import PublicContext, build_public_context
from workflows.public_speech.publication import commit_public_reply
from workflows.public_speech.speech_review import writer_images
from workflows.public_speech.task_receipts import TaskReceipt


class ObservationRecords(unittest.TestCase):
    def setUp(self) -> None:
        self.store = MemoryStore(PersonaConfig(user_name="Rae", companion_name="Lin"))
        self.image = picture(240, tool=True)
        self.episode = BodyEpisodeRecord(content="Desk inspection", body_id="desk-probe")
        self.episode.metadata.update(run_id="desk", instruction_revision=2)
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

    def test_fast_writer_adds_only_the_new_camera_record_to_the_cycle_view_without_an_index(self) -> None:
        camera = CameraContinuity(connected=True, session="desk-A")
        now = vclock.utcnow()
        old = self.capture(self.image, now - timedelta(minutes=15))
        audience = ShardContextRequest(companion_name="Lin", user_name="Rae", main_tick=4, as_of_utc=now)
        reference = latest_screenshot(self.store.snapshot(), audience, camera)
        self.assertIsNotNone(reference)
        main = start(CycleRequest(latest_screenshot=reference))
        workspace = main.state.workspace
        workspace.ensure_shard(ShardKey(kind="entity", ref="3"))
        workspace.ensure_shard(ShardKey(kind="workflow", ref="desk"))
        refresh_workspace_tails(workspace, CycleRequest())
        self.assertTrue(all(item.latest_screenshot == reference for item in workspace.all_shards()))
        # A later cycle refreshes (and can clear) the reference without changing an old action.
        following = start(CycleRequest(previous_state=main.state))
        self.assertTrue(all(item.latest_screenshot is None for item in following.state.workspace.all_shards()))
        frozen = self.store.snapshot()
        prior = capture_dependencies(frozen, [], guidance_tick=4, critical_epoch=0, partner_entity_id=None,
                                     scopes=[RecordScope()], turn=FastTurn(as_of_utc=now, capabilities=None))
        request = ActionRequest(shards=[RequestShard(name="Lin", shard=workspace.self_shard)],
                                interaction_dependencies=prior)
        window = capture_reply_window(frozen, request, "Lin", "Rae", now, 4)
        batch = self.store.begin_batch("new-private-evidence", embed=False)
        private = batch.create(Feature(content="Hidden detail", feature_type=FeatureType.InnerMonologue))
        self.store.commit(batch)
        new = self.capture(picture(80, tool=True), vclock.utcnow())
        context = build_public_context(self.store, request, evidence_view=frozen, writer_camera=camera,
                                      planned=PlannedContext(shard_window=window))
        self.assertEqual([(i.knoxel_id, i.lane) for i in context.observations],
                         [(new, "current_observation"), (old, "shard_observation")])
        self.assertEqual(set(context.input_record_ids) - set(frozen.revisions), {new})
        self.assertGreaterEqual(context.writer_time(), self.store.snapshot().get(new).timestamp_world_end)
        self.assertNotIn(private.id, context.revisions)
        assert context.interaction_dependencies is not None
        self.assertTrue({old, new}.issubset(context.interaction_dependencies.source_ids))
        self.assertEqual(set(context.input_commit_ids), set(frozen.commit_ids))

    def test_direct_camera_check_replaces_a_task_frame_and_survives_as_the_next_shard_picture(self) -> None:
        now = vclock.utcnow()
        camera = CameraContinuity(connected=True, session="desk-A")
        audience = ShardContextRequest(companion_name="Lin", user_name="Rae", main_tick=4, as_of_utc=now)
        old = self.capture(self.image, now - timedelta(minutes=10))
        cycle = latest_screenshot(self.store.snapshot(), audience, camera)
        photo = picture(86, tool=True)
        direct = BodyEpisodeRecord(body_id="desk-probe", content=photo.tag, outcome="observed",
                                   timestamp_world_begin=now, timestamp_world_end=now)
        direct.metadata.update(kind="episode", body_session="desk-A")
        direct.evidence.update(frame_id="still", captured_at=now.isoformat(), received_at=now.isoformat())
        attach_images(direct.metadata, [photo])
        commit_public_reply(self.store, "I checked.", "", commit_id="direct-check", observation=direct)
        view = self.store.snapshot()
        pins = reserved_screenshots(view, audience, camera, cycle)
        self.assertEqual([(pin.knoxel_id, pin.lane) for pin in pins],
                         [(direct.id, "current_observation"), (old, "shard_observation")])
        preview = ChoiceView.capture(view, audience, camera)
        assert preview is not None
        self.assertEqual(preview.record_id, direct.id)
        following = latest_screenshot(view, audience, camera)
        next_task = self.capture(picture(22, tool=True), now)
        updated = self.store.snapshot()
        pins = reserved_screenshots(updated, audience, camera, following)
        self.assertEqual([(pin.knoxel_id, pin.lane) for pin in pins],
                         [(next_task, "current_observation"), (direct.id, "shard_observation")])
        excluded = ShardContextRequest(companion_name="Lin", user_name="Rae", main_tick=4,
                                       excluded_ids=frozenset({direct.id}), as_of_utc=now)
        self.assertEqual(latest_screenshot(view, excluded, camera), cycle)
        self.assertEqual(len(screenshot_pair(updated, excluded, camera, following)), 1)

    def test_run_summary_and_upload_cannot_replace_the_latest_original_camera_frame(self) -> None:
        now = vclock.utcnow()
        camera = CameraContinuity(connected=True, session="desk-A")
        audience = ShardContextRequest(companion_name="Lin", user_name="Rae", main_tick=4, as_of_utc=now)
        original = self.capture(picture(42, tool=True), now - timedelta(minutes=BODY_VISION_MINUTES + 1))
        self.episode.metadata.update(kind="episode", body_session="desk-A")
        upload = picture(10)
        copy = BodyEpisodeRecord(body_id="desk-probe", content=upload.tag,
                                 timestamp_world_begin=now, timestamp_world_end=now)
        copy.metadata.update(kind="episode", body_session="desk-A")
        attach_images(copy.metadata, [upload])
        batch = self.store.begin_batch("later-report", embed=False)
        batch.create(self.episode)
        batch.create(copy)
        self.store.commit(batch)
        view = self.store.snapshot()
        pin, = reserved_screenshots(view, audience, camera, None)
        self.assertEqual((pin.knoxel_id, pin.lane), (original, "latest_observation"))
        self.assertIsNone(ChoiceView.capture(view, audience, camera))

    def test_reservation_expires_separately_from_viewpoint_and_rechecks_visibility(self) -> None:
        now = vclock.utcnow()
        camera = CameraContinuity(connected=True, session="desk-A", changed_at=now)
        key = self.capture(self.image, now - timedelta(minutes=BODY_ACTIVE_MINUTES))
        audience = ShardContextRequest(companion_name="Lin", user_name="Rae", main_tick=4, as_of_utc=now)
        view = self.store.snapshot()
        ref = latest_screenshot(view, audience, camera)
        frame, = reserved_screenshots(view, audience, camera, ref)
        self.assertEqual((frame.knoxel_id, frame.lane), (key, "latest_observation"))
        excluded = ShardContextRequest(companion_name="Lin", user_name="Rae", main_tick=4,
                                       excluded_ids=frozenset({key}), as_of_utc=now)
        later = ShardContextRequest(companion_name="Lin", user_name="Rae", main_tick=4,
                                    as_of_utc=now + timedelta(microseconds=1))
        self.assertFalse(reserved_screenshots(view, excluded, camera, ref))
        self.assertFalse(reserved_screenshots(view, later, camera, ref))
        self.assertFalse(reserved_screenshots(view, audience, CameraContinuity(connected=True, session="other"), ref))
        self.assertFalse(reserved_screenshots(view, audience, CameraContinuity(connected=False, session="desk-A"), ref))
        same = self.capture(self.image, now)
        repeated, = reserved_screenshots(self.store.snapshot(), audience, camera, ref)
        self.assertEqual(repeated.knoxel_id, same)

    def test_similar_images_have_one_recall_slot_but_two_distinct_reservations_survive(self) -> None:
        self.open_visual_index()
        now = vclock.utcnow()
        camera = CameraContinuity(connected=True, session="desk-A")
        audience = ShardContextRequest(companion_name="Lin", user_name="Rae", main_tick=4, as_of_utc=now)
        first = self.capture(self.image, now)
        ref = latest_screenshot(self.store.snapshot(), audience, camera)
        extra, last = picture(50, tool=True), picture(80, tool=True)
        middle = self.capture(extra, now)
        latest = self.capture(last, now)
        index = self.store.embedding_index
        assert index.anchor is not None
        with index.anchor:
            index.anchor.executemany("insert into media_embeddings(profile, media_id, embedding) values (?, ?, ?)",
                [(index.visual.profile, img.id, struct.pack("<ee", 1, 0)) for img in (self.image, extra, last)])
        view = self.store.snapshot()
        query = VisualQuery((first, middle, latest), audience, "What can you see?", (1, 0), frozenset(), camera)
        self.assertEqual([i.knoxel_id for i in plan_observations(view, query)], [latest])
        pins = reserved_screenshots(view, audience, camera, ref)
        recalled = task_observation(view, middle, self.episode.scope, "desk", 2)
        selected = merge_observations(view, pins, (recalled,), task=False)
        self.assertEqual([i.knoxel_id for i in selected], [latest, first])
        latest_ref, shard_ref = screenshot_pair(view, audience, camera, ref)
        current_frame, cycle_frame = ChoiceView.preview_of(view, latest_ref), ChoiceView.preview_of(view, shard_ref)
        request = CycleRequest(companion_name="Lin", user_name="Rae", cycle_time=now, latest_screenshot=ref,
                               choice_view=current_frame, shard_view=cycle_frame)
        encoded = request.model_dump_json()  # pm-lint: allow PM007 -- actual cycle inbox serialization boundary
        work = start(CycleRequest.model_validate_json(encoded))
        prefix = StoryPrefix(work, settings=RenderSettings(context_window=32768, input_fraction=.8,
                                                         reserved_output_tokens=2048))
        for turns in (prefix.turns, prefix.ask("Consider the evidence.")):
            self.assertCountEqual(rendered_image_ids(turns), [current_frame.preview.id, cycle_frame.preview.id])
        context = PublicContext(companion_name="Lin", user_name="Rae", observations=selected)
        for key in (first, middle, latest):
            context.revisions[key] = view.revisions[key]
        images = resolve_public_images(self.store, context, [extra.tag])
        self.assertEqual(len(context.picture_clusters), 1)
        story = StoryRequest(companion_name="Lin", partner_name="Rae", character_card_story="A curious friend.",
                             current_user_message="Look here " + extra.tag, images=images, public_context=context)
        prompt = render_story(StoryRenderInput(story, load_prompts()), prefix.settings)
        self.assertCountEqual(rendered_image_ids(prompt.turns), [last.id, self.image.id])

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
        pinned = task_observation(view, key, self.episode.scope, "desk", 2, camera=current, as_of=now)
        self.assertEqual(pinned.lane, "current_observation")
        expired = now + timedelta(minutes=BODY_VISION_MINUTES, seconds=1)
        stale = task_observation(view, key, self.episode.scope, "desk", 2, camera=current, as_of=expired)
        self.assertNotEqual(stale.lane, "current_observation")
        for camera in (CameraContinuity(connected=False, session="desk-A"),
                       CameraContinuity(connected=True, session="desk-B"),
                       CameraContinuity(connected=True, session="desk-A", changed_at=now + timedelta(seconds=1))):
            self.assertIsNone(ChoiceView.capture(view, audience, camera))
            moved = task_observation(view, key, self.episode.scope, "desk", 2, camera=camera, as_of=now)
            self.assertNotEqual(moved.lane, "current_observation")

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
        wrong = receipt.model_copy()
        wrong.run_id = "wrong"
        with self.assertRaisesRegex(ValueError, "does not belong"):
            build_public_context(self.store, ActionRequest(task_receipt=wrong,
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
            encoded = review.model_dump_json()  # pm-lint: allow PM007 -- replay the archived claim request
            frozen = ClaimRequest.model_validate_json(encoded)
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
