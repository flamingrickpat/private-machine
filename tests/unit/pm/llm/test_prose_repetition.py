"""Deterministic checks of the prose heuristic, independent of model generation."""

import unittest

from pm.llm.activation import ChatFunctionCall, ChatMessage, ChatToolCall
from pm.llm.generation import ResponseFormat
from pm.llm.http_client import RetryableCompletionError


class ProseRepetitionTests(unittest.TestCase):
    def test_two_distinct_words_must_both_exceed_32(self) -> None:
        body = "shore gull " * 32
        ChatMessage(content=body).check_repetition(None)
        ChatMessage(content=body + "shore.").check_repetition(None)
        with self.assertRaisesRegex(RetryableCompletionError, "33 and 33") as caught:
            ChatMessage(content=body + "SHORE! Gull? Different ending.").check_repetition(None)
        self.assertNotIn("shore", str(caught.exception).casefold())

    def test_whole_words_only_and_english_stop_words(self) -> None:
        text = "the and in my hands on the sea_wall tree93 " * 45
        ChatMessage(content=text).check_repetition(None)
        ChatMessage(content="shore " * 80 + "a single gull").check_repetition(None)

    def test_same_word_suffix_still_fails(self) -> None:
        ChatMessage(content="shore, " * 95).check_repetition(None)
        with self.assertRaisesRegex(RetryableCompletionError, "96 repetitions"):
            ChatMessage(content="shore, " * 95 + "Shore.").check_repetition(None)

    def test_reasoning_tools_and_schema_output_are_exempt(self) -> None:
        repeated = "shore gull " * 52
        ChatMessage(content="Done.", reasoning=repeated, reasoning_content=repeated).check_repetition(None)
        tool = ChatToolCall(id="read", function=ChatFunctionCall(name="read", arguments="{}"))
        ChatMessage(content=repeated, tool_calls=[tool]).check_repetition(None)
        for kind in ("json_schema", "json_object"):
            ChatMessage(content=repeated).check_repetition(ResponseFormat(type=kind))

    def test_json_without_declared_schema_is_distinct_from_bracketed_prose(self) -> None:
        rows = "[" + ",".join(['{"distance": 1, "speed": 2}'] * 40) + "]"
        ChatMessage(content=rows).check_repetition(None)
        ChatMessage(content=f"```json\n{rows}\n```").check_repetition(None)
        with self.assertRaises(RetryableCompletionError):
            ChatMessage(content="[scene] " + "shore gull " * 40 + "[end]").check_repetition(ResponseFormat(type="text"))
