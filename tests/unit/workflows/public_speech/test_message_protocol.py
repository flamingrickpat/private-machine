"""Classify the actual A10 parser rejection captured from local chat.

These checks establish HTTP error classification. The A09 citation checks of
the old claim review were removed with that review. The hallucination review
(``speech_review``) has its own tests.
"""
import unittest

import httpx

from pm.llm.http_client import rejected_message_protocol
from workflows.public_speech.speech_text import validate_public_speech


class MessageProtocolTests(unittest.TestCase):
    def test_captured_parser_rejection_is_permanent(self):
        # Provider failure and tool markup retained from the A10 captures at 24092646^.
        message = ('Failed to parse messages: Missing tool call type: {"id":"inventory-observation",'
                   '"function":{"name":"minecraft_observe","arguments":{"include_image":false}}}')
        response = httpx.Response(500, json={"error": {"code": 500, "message": message, "type": "server_error"}})
        self.assertTrue(rejected_message_protocol(response))

    def test_other_server_failures_remain_transient(self):
        self.assertFalse(rejected_message_protocol(httpx.Response(500, content=b"service unavailable")))
        self.assertFalse(rejected_message_protocol(httpx.Response(503, json={"error": {"message": "busy"}})))
        self.assertFalse(rejected_message_protocol(httpx.Response(200, json={"choices": []})))

    def test_captured_tool_markup_cannot_be_published_as_speech(self):
        captured = ("<tool_call>\n<function=minecraft_count_inventory>\n<parameter=include_empty>\n"
                    "false\n</parameter>\n</function>\n</tool_call>\n")
        with self.assertRaisesRegex(ValueError, "tool protocol"):
            validate_public_speech(captured)

    def test_deepseek_minecraft_markup_is_rejected_with_or_without_a_preamble(self) -> None:
        for prefix in ("", "I'll check.\n"):
            with self.subTest(prefix=prefix), self.assertRaisesRegex(ValueError, "tool protocol"):
                validate_public_speech(prefix + '<｜DSML｜ calls>\n<｜DSML｜ invoke name="minecraft">')
