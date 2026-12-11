"""Verify that the actual Story chat payload keeps attachment evidence out of speech."""
from __future__ import annotations

import base64
import unittest

from pydantic import TypeAdapter

from pm.context_render.prompt import RenderSettings
from pm.llm.chat_protocol import ChatProfile, FittedChatRequest, prepare_chat
from pm.llm.generation import GenerationSettings
from pm.llm.prompt_encoding import OpenAIRequest
from pm.records.media import image_from_bytes, with_tags
from workflows.dialogue_story.context import StoryRenderInput, render_story
from workflows.dialogue_story.media import split_story_attachments
from workflows.dialogue_story.schemas import StoryRequest
from workflows.dialogue_story.steps import load_prompts
from workflows.public_speech.public_context import DialogueTurn


class StoryImageRolesTests(unittest.TestCase):
    def test_attachment_bytes_and_alt_cannot_become_entity_speech(self) -> None:
        image_bytes = base64.b64decode(
            "iVBORw0KGgoAAAANSUhEUgAAABAAAAAQCAIAAACQkWg2AAAAIklEQVR4nGPUqHBjIAUwkaSaYVQDcYCJSHVwMKqBGECyBgDypAEGbN17rwAAAABJRU5ErkJggg==")
        image = image_from_bytes(image_bytes, alt_text="An image describer guessed a meadow.")
        words = "Look what I found."
        request = StoryRequest(companion_name="Spamuel", partner_name="Jesse", character_card_story="Dry sense of humor.",
            current_message_id=2, current_user_message=with_tags(words, [image.tag]), images=(image,))
        settings = RenderSettings(context_window=32768, input_fraction=0.9, reserved_output_tokens=4096)
        rendered = render_story(StoryRenderInput(request, load_prompts()), settings)
        profile = ChatProfile(endpoint="http://127.0.0.1:8080/v1", model="qwen", provider=None,
                              require_reasoning=False, output_tokens=256)
        prepared = prepare_chat(FittedChatRequest(rendered, GenerationSettings(), settings), profile, seed=42)
        wire = TypeAdapter(OpenAIRequest).validate_json(prepared.body)
        utterances: list[str] = []
        images: list[str] = []
        for message in wire["messages"]:
            assert "content" in message
            content = message["content"]
            if message["role"] == "assistant":
                assert isinstance(content, str)
                utterances.append(content)
            if isinstance(content, list):
                for part in content:
                    if part["type"] == "image_url":
                        self.assertEqual(message["role"], "user")
                        images.append(part["image_url"]["url"])
        self.assertEqual(len(utterances), 1)
        self.assertIn(words, utterances[0])
        self.assertNotIn(image.alt_text, utterances[0])
        self.assertNotIn("[image:", utterances[0])
        self.assertEqual(images, ["data:image/png;base64," + base64.b64encode(image_bytes).decode("ascii")])

    def test_image_only_message_has_an_event_and_no_spoken_words(self) -> None:
        turn = DialogueTurn(speaker="Jesse", knoxel_id=22, text="[image:missing]")
        result = split_story_attachments((turn,))
        self.assertEqual(result.speech, ())
        self.assertEqual(len(result.artifacts), 1)
        self.assertEqual(result.artifacts[0].record_id, 22)
        self.assertIn("Jesse", result.artifacts[0].text)
        self.assertIn(turn.text, result.artifacts[0].text)
