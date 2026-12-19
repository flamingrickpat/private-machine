"""Verify the actual Story and Assistant attachment selections before transport."""
from __future__ import annotations

import unittest
from datetime import UTC, datetime
from io import BytesIO

from PIL import Image

from pm.constants import PROMPT_MAX_IMAGES
from pm.context_render.budget import TokenEstimator, image_token_allowance
from pm.context_render.images import (
    ImageBudget,
    rendered_image_ids,
    rendered_image_sizes,
)
from pm.context_render.prompt import RenderSettings
from pm.context_render.turns import Media, Role, Turn
from pm.llm.prompt_encoding import OpenAIChatEncoder
from pm.memory.evidence import EvidenceItem
from pm.records.media import (
    MediaProvenance,
    RecordImage,
    attach_images,
    image_from_bytes,
    with_tags,
)
from pm.records.world_records import BodyEpisodeRecord
from workflows.dialogue_assistant.rendering import (
    AssistantContinuationInput,
    AssistantRenderInput,
    assistant_image_priority,
    assistant_transcript,
    render_assistant_continuation,
    render_assistant_prompt,
)
from workflows.dialogue_assistant.schemas import (
    AssistantMessage,
    AssistantRequest,
    ObservationMetadata,
    ToolReceipt,
)
from workflows.dialogue_assistant.steps import load_prompts as assistant_prompts
from workflows.dialogue_story.context import (
    StoryRenderInput,
    render_story,
    with_director_notes,
)
from workflows.dialogue_story.schemas import StoryRequest
from workflows.dialogue_story.steps import load_prompts as story_prompts
from workflows.public_speech.public_context import DialogueTurn, PromptNames, PublicContext, time_lines
from workflows.public_speech.claim_review import capture_claim_request
from workflows.public_speech.speech_review import writer_captions, writer_images
from workflows.public_speech.visual_guidance import SPEECH_VISION, picture_source, speech_vision


def picture(index: int, width: int = 640, height: int = 480, *, tool: bool = False) -> RecordImage:
    stream = BytesIO()
    Image.new("RGB", (width, height), (index, 0, 0)).save(stream, "PNG")
    provenance = MediaProvenance(source="tool", server="body") if tool else MediaProvenance(source="user_upload")
    return image_from_bytes(stream.getvalue(), alt_text=f"picture {index}", provenance=provenance)


class DialogueImageBudgetTests(unittest.TestCase):
    def test_selected_picture_clock_follows_a_new_occurrence_even_when_pixels_are_identical(self) -> None:
        image = picture(12, 1920, 1080, tool=True)
        omitted = picture(2, tool=True)
        old = BodyEpisodeRecord(id=41, body_id="body", content=image.tag,
                                timestamp_world_end=datetime(2026, 6, 8, 9, 31))
        current = BodyEpisodeRecord(id=72, body_id="body", content=image.tag,
                                    timestamp_world_end=datetime(2026, 6, 9, 0, 32))
        current.evidence["captured_at"] = "2026-12-16T07:25:00Z"
        context = PublicContext(companion_name="Spamuel", user_name="Jesse")
        context.picture_sources[omitted.id] = picture_source(old, omitted)
        turns = (Turn(Role.System, "Speak"), Turn(Role.User, omitted.tag + " and " + image.tag))
        for reading, label in ((old, "Historical observation"), (current, "Current observation")):
            context.picture_sources[image.id] = picture_source(reading, image, current_view=reading is current)
            budget = ImageBudget((omitted, image), TokenEstimator(), 32768, (image.id,), max_tool_images=1,
                                 guidance=speech_vision(context))
            selected = budget.resolve(turns)
            self.assertEqual(rendered_image_ids(selected), (image.id,))
            system = selected[0].content.text
            self.assertIn("Picture 1. " + label, system)
            self.assertNotIn("Picture 2.", system)
            self.assertIn(reading.timestamp_world_end.isoformat(), system)
            self.assertEqual(SPEECH_VISION.remove(system), "Speak")
            displayed = writer_images(selected, (image,))
            claim = capture_claim_request("I just looked.", context, [], [], None, displayed)
            assert claim is not None
            self.assertEqual(claim.facts[-1].record_id, reading.id)
            self.assertIn(label, claim.facts[-1].text)
            if reading is current:
                self.assertIn("2026-12-16T07:25:00Z (camera clock)", system)
                self.assertNotIn("2026-06-08", system)
        unknown = ImageBudget((image,), TokenEstimator(), 32768, (), guidance=SPEECH_VISION)
        self.assertIn("Undated picture", unknown.resolve((turns[0], Turn(Role.User, image.tag)))[0].content.text)

    def test_chat_elapsed_time_has_no_spatial_meaning(self) -> None:
        before = DialogueTurn(speaker="Jesse", timestamp="2026-06-01T10:00:00", text="Goodnight.")
        lines = time_lines("2026-06-09T10:00:00", [before], story_prompts(), PromptNames("Spamuel", "Jesse"))
        self.assertIn("8 days", " ".join(lines))
        self.assertIn("measures contact only", " ".join(lines))

    def test_patch_allowance_measures_actual_pixels_once_per_distinct_tag(self) -> None:
        image = picture(1)
        estimator = TokenEstimator()
        budget = ImageBudget((image,), estimator, 32000, ())
        turns = budget.resolve((Turn(Role.User, image.tag + image.tag),))
        self.assertEqual(rendered_image_ids(turns), (image.id,))
        self.assertEqual(image_token_allowance(640, 480), 414)
        self.assertEqual(image_token_allowance(1920, 1080), 2691)
        self.assertTrue(estimator.measurement_label(turns).endswith(".images_by_patch"))
        solo = budget.resolve((Turn(Role.User, image.tag),))
        self.assertEqual(estimator.estimate(solo) - estimator.estimate((Turn(Role.User, ""),)), 621)

    def test_reserved_views_survive_small_allowance_and_competing_history(self) -> None:
        when = datetime(2026, 12, 14, tzinfo=UTC).isoformat()
        cycle, latest, extra = (picture(i, 1680, 900, tool=True) for i in (21, 22, 23))
        observations = (
            EvidenceItem(knoxel_id=41, lane="shard_observation", text=cycle.tag, timestamp=when),
            EvidenceItem(knoxel_id=42, lane="latest_observation", text=latest.tag, timestamp=when),
            EvidenceItem(knoxel_id=43, lane="observation", text=extra.tag, timestamp=when),
        )
        context = PublicContext(companion_name="Lin", user_name="Rae", observations=observations)
        vision = speech_vision(context)
        budget = ImageBudget((cycle, latest, extra), TokenEstimator(), 1600, (extra.id,), max_tool_images=1,
                             max_visual_tokens=1, guidance=vision)
        fitted = budget.resolve((Turn(Role.User, extra.tag + cycle.tag + latest.tag),), fit_required=True)
        vision.verify(fitted)
        self.assertEqual(rendered_image_ids(fitted), (cycle.id, latest.id))
        self.assertLessEqual(max(rendered_image_sizes(fitted).values()), 384)
        self.assertLessEqual(TokenEstimator().estimate(fitted), budget.input_ceiling)
        with self.assertRaisesRegex(ValueError, "Required images missing"):
            vision.verify(budget.resolve((Turn(Role.User, latest.tag),)))

        # Both real speech renderers and the tool continuation carry the same pins.
        settings = RenderSettings(context_window=32768, input_fraction=.8, reserved_output_tokens=4096)
        images = (extra, cycle, latest)
        story = StoryRequest(companion_name="Lin", partner_name="Rae", character_card_story="A curious friend.",
                             current_user_message="Still there?", images=images, public_context=context)
        assistant = AssistantRequest(companion_name="Lin", partner_name="Rae", current_user_message="Still there?",
                                     images=images, public_context=context)
        spoken = render_story(StoryRenderInput(story, story_prompts()), settings)
        initial = render_assistant_prompt(AssistantRenderInput(assistant, assistant_prompts()), settings)
        continuation = AssistantContinuationInput(tuple(assistant_transcript(initial)), (), images,
            priority_image_ids=assistant_image_priority(assistant), vision=vision)
        for prompt in (spoken, initial, render_assistant_continuation(continuation, settings)):
            self.assertTrue({cycle.id, latest.id}.issubset(rendered_image_ids(prompt.turns)))
            self.assertLessEqual(prompt.estimated_tokens, prompt.input_ceiling)

    def test_priority_and_bounds_apply_only_to_visible_images(self) -> None:
        photos = tuple(picture(i, 20, 20) for i in range(10))
        frames = tuple(picture(i, tool=True) for i in range(10, 14))
        photos_and_frames = (*photos, *frames)
        selected = (photos[0].id, frames[0].id, frames[1].id)
        budget = ImageBudget(photos_and_frames, TokenEstimator(), 32000, selected)
        all_tags = " ".join(image.tag for image in photos_and_frames)
        visible = rendered_image_ids(budget.resolve((Turn(Role.User, all_tags),)))
        self.assertEqual(len(visible), PROMPT_MAX_IMAGES)
        self.assertTrue(set(selected).issubset(visible))
        self.assertNotIn(frames[3].id, visible)
        self.assertEqual(rendered_image_ids(budget.resolve((Turn(Role.User, frames[-1].tag),))), (frames[-1].id,))

    def test_large_upload_is_resized_before_omission_and_original_is_unchanged(self) -> None:
        large = picture(9, 3840, 2160)
        original = large.data()
        # A stale archive entry cannot bypass the ceiling on the actual pixels.
        large.width, large.height = 640, 480
        user = picture(1)
        body = picture(2, tool=True)
        budget = ImageBudget((large, user, body), TokenEstimator(), 4000, (large.id, user.id, body.id))
        turns = budget.resolve((Turn(Role.User, body.tag + user.tag + large.tag),))
        self.assertEqual(rendered_image_ids(turns), (user.id, large.id))
        self.assertEqual(rendered_image_sizes(turns), {user.id: 640, large.id: 512})
        self.assertEqual(writer_captions(turns, budget.records), (body.alt_text,))
        review = writer_images(turns, budget.records)
        self.assertEqual((review[1].width, review[1].height), (512, 288))
        self.assertEqual(review[1].provenance.original_image_id, large.id)
        self.assertNotEqual(review[1].id, large.id)
        self.assertEqual([item.data() for item in review],
                         [part.data for part in turns[0].content.parts if isinstance(part, Media)])
        self.assertEqual(large.data(), original)
        tiny = ImageBudget((large,), TokenEstimator(), 600, (large.id,))
        scaled = tiny.resolve((Turn(Role.User, large.tag),))
        self.assertEqual(rendered_image_sizes(scaled), {large.id: 256})
        tight = (Turn(Role.User, user.tag + " words" * 2300),)
        self.assertGreater(budget.estimator.estimate(budget.resolve(tight)), budget.input_ceiling)
        fitted = budget.resolve(tight, fit_required=True)
        self.assertEqual(rendered_image_sizes(fitted), {user.id: 512})
        self.assertLessEqual(budget.estimator.estimate(fitted), budget.input_ceiling)

    def test_multiple_pasted_images_share_the_available_pixels(self) -> None:
        uploads = tuple(picture(i, 1280, 960) for i in range(PROMPT_MAX_IMAGES))
        keys = tuple(item.id for item in uploads)
        images = ImageBudget(uploads, TokenEstimator(), 32768, keys)
        turns = images.resolve((Turn(Role.User, " ".join(item.tag for item in uploads)),))
        self.assertEqual(rendered_image_ids(turns), keys)
        self.assertLess(images.estimator.estimate(turns), 4096 + 100)

    def test_vision_prompt_tracks_actual_pixels_on_each_call(self) -> None:
        image = picture(12, 1920, 1080)
        settings = RenderSettings(context_window=32768, input_fraction=.8, reserved_output_tokens=4096)
        for tagged in (False, True):
            message = "Which color?" + (image.tag if tagged else "")
            story = StoryRequest(companion_name="Lin", partner_name="Rae", character_card_story="Curious.",
                                 current_message_id=2, current_user_message=message, images=(image,))
            assistant = AssistantRequest(companion_name="Lin", partner_name="Rae", current_message_id=2,
                                         current_user_message=message, images=(image,))
            spoken = render_story(StoryRenderInput(story, story_prompts()), settings)
            initial = render_assistant_prompt(AssistantRenderInput(assistant, assistant_prompts()), settings)
            for prompt in (spoken, with_director_notes(spoken, ("Answer naturally.",), settings), initial):
                system = prompt.turns[0].content.text
                self.assertEqual(SPEECH_VISION.with_pixels in system, tagged)
                self.assertEqual(SPEECH_VISION.text_only in system, not tagged)
                self.assertEqual(bool(rendered_image_ids(prompt.turns)), tagged)
                self.assertEqual(prompt.estimated_tokens, TokenEstimator().estimate(prompt.turns))
            transcript = assistant_transcript(initial)
            transcript.append(AssistantMessage(role=Role.User, content="Fresh reading " + image.tag))
            retry = render_assistant_continuation(AssistantContinuationInput(
                tuple(transcript), (), (image,), director_notes=("Check the picture.",)), settings)
            self.assertEqual(retry.turns[0].content.text.count(SPEECH_VISION.with_pixels), 1)
            self.assertNotIn(SPEECH_VISION.text_only, retry.turns[0].content.text)
        budget = ImageBudget((image,), TokenEstimator(), 500, (), guidance=SPEECH_VISION)
        caption = budget.resolve((Turn(Role.System, "Speak"), Turn(Role.User, image.tag)))
        self.assertFalse(rendered_image_ids(caption))
        self.assertIn(SPEECH_VISION.text_only, caption[0].content.text)
        self.assertEqual(writer_captions(caption, (image,)), (image.alt_text,))

    def test_public_writers_and_continuation_share_actual_attachments(self) -> None:
        now = datetime(2026, 12, 14, tzinfo=UTC)
        user = picture(1)
        first, second = picture(2, tool=True), picture(3, tool=True)
        item = EvidenceItem(knoxel_id=21, timestamp=now.isoformat(),
            text=with_tags("Earlier view", [first.tag, second.tag]))
        context = PublicContext(companion_name="Spamuel", user_name="Jesse", partner_name="Jesse", observations=(item,))
        images = (user, first, second)
        settings = RenderSettings(context_window=32768, input_fraction=.8, reserved_output_tokens=4096)
        question = "What changed? " + user.tag
        story = StoryRequest(companion_name="Spamuel", partner_name="Jesse", character_card_story="A helpful friend.",
            current_message_id=2, current_user_message=question, images=images, public_context=context)
        assistant = AssistantRequest(companion_name="Spamuel", partner_name="Jesse", current_message_id=2,
            current_user_message=question, images=images, public_context=context)
        spoken = render_story(StoryRenderInput(story, story_prompts()), settings)
        initial = render_assistant_prompt(AssistantRenderInput(assistant, assistant_prompts()), settings)
        continuation = AssistantContinuationInput(tuple(assistant_transcript(initial)), (), images,
            priority_image_ids=assistant_image_priority(assistant), director_notes=("Check the view again.",))
        retry = render_assistant_continuation(continuation, settings)
        for prompt in (spoken, initial, retry):
            self.assertCountEqual(rendered_image_ids(prompt.turns), [image.id for image in images])
            self.assertEqual(prompt.estimated_tokens, TokenEstimator().estimate(prompt.turns))
            self.assertLessEqual(prompt.estimated_tokens, prompt.input_ceiling)
            for turn in prompt.turns:
                for part in turn.content.parts:
                    if isinstance(part, Media):
                        self.assertEqual(turn.role, Role.User)
            wire = OpenAIChatEncoder().encode(prompt.turns)
            for image in images:
                self.assertEqual(str(wire).count(image.data_url()), 1)

        # A direct camera request displaces the older view on both the tool
        # continuation and any rewrite while preserving the incoming photo.
        live = picture(4, tool=True)
        episode = BodyEpisodeRecord(body_id="body", content="Live view")
        episode.content = with_tags(episode.content, attach_images(episode.metadata, [live]))
        episode.metadata["private_note"] = "Not for the speaker."
        original = ObservationMetadata(episode=episode)
        restored = ObservationMetadata.model_validate_json(original.model_dump_json())
        self.assertEqual(restored.text, "Live view")
        observation = ToolReceipt(tool_call_id="inspect", name="observe",
            succeeded=True, executed=True, observation=restored.episode, result_text=restored.text)
        self.assertEqual(observation.evidence().source, "observation")
        self.assertEqual(observation.evidence().result_text, "Live view")
        public = observation.model_dump_json(exclude={"observation"})
        self.assertNotIn(live.data_b64, public)
        self.assertNotIn("Not for the speaker.", public)
        transcript = (*assistant_transcript(initial), AssistantMessage(role=Role.User, content=episode.content))
        priority = assistant_image_priority(assistant, (observation,))
        for notes in ((), ("Check the view again.",)):
            after_tool = AssistantContinuationInput(transcript, (), (*images, live),
                priority_image_ids=priority, director_notes=notes)
            prompt = render_assistant_continuation(after_tool, settings)
            self.assertCountEqual(rendered_image_ids(prompt.turns), [user.id, second.id, live.id])
            self.assertLessEqual(prompt.estimated_tokens, prompt.input_ceiling)
