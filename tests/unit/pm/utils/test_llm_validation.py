"""Check the model correction and process diagnostics for one actual Pydantic rejection."""
import logging
import sys
import threading
import unittest

from pydantic import BaseModel, ConfigDict, ValidationError

from pm.utils.llm_validation import ErrorFormatter, format_error, readable_diagnostic


class Task(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str


class Answer(BaseModel):
    items: list[Task]


class ValidationFeedbackTests(unittest.TestCase):
    def test_existing_diagnostic_can_be_reused_in_a_new_prompt(self) -> None:
        original = "items.0.task\n  Extra inputs are not permitted\r\n    For further information visit https://errors.pydantic.dev/2.13/v/extra_forbidden\r\nNext field"
        self.assertEqual(readable_diagnostic(original), "items.0.task\n  Extra inputs are not permitted\r\nNext field")

    def test_nested_field_repair_and_wrapped_exception(self) -> None:
        try:
            Answer.model_validate_json('{"items":[{"task":"reply"}]}')
        except ValidationError as rejected:
            diagnostic = format_error(rejected)
            self.assertIn("$.items[0].name", diagnostic)
            self.assertIn('Remove this unrecognized field. (got "reply")', diagnostic)
            self.assertNotIn("errors.pydantic.dev", str(rejected))
            try:
                raise ValueError(f"Cannot accept answer. {diagnostic}") from rejected
            except ValueError as wrapped:
                self.assertEqual(format_error(wrapped).count("$.items[0].task"), 1)
                self.assertNotIn(__file__, format_error(wrapped))
                self.assertIn(__file__, format_error(wrapped, full=True))
            with self.assertLogs("validation-test") as records:
                logging.getLogger("validation-test").exception("Model output rejected")
            record = records.records[0]
            log = ErrorFormatter().format(record)
            self.assertIn("$.items[0].task", log)
            self.assertIn("Traceback", log)
            self.assertNotIn("errors.pydantic.dev", log)
        else:
            self.fail("An extra task field passed validation.")

    def test_pm_startup_installs_process_and_worker_hooks(self) -> None:
        self.assertEqual(sys.excepthook.__module__, "pm.utils.llm_validation")
        self.assertEqual(threading.excepthook.__module__, "pm.utils.llm_validation")
