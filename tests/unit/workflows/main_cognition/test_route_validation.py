"""Model proposal checks before a worker can acquire a run or write a file."""
from __future__ import annotations

import unittest

from pydantic import ValidationError

from pm.llm.structured import parse_response
from workflows.main_cognition.phases.route import retained_route
from workflows.main_cognition.schemas import RouteAnswer, RouteCheck
from workflows.note_task.contracts import NoteSelection


class RouteValidationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.check = RouteCheck(
            workflow_names=["note_task", "self_management", "local_task", "minecraft", "minecraft_project",
                            "assistant", "tool_call", "dialogue_story"],
            visible_run_ids=frozenset({"active"}),
        )

    def assert_rejected(self, sample: str) -> None:
        """The normal repair loop and last-chance vote share the execution checks."""
        with self.assertRaises(ValidationError):
            parse_response(sample, RouteAnswer, validation_context=self.check, require_valid_json=True)
        self.assertEqual(retained_route((sample,), self.check, partner_reply=False).action_type, "Idle")

    def test_bad_path_cannot_win_a_plurality_or_start_work_on_a_reply(self) -> None:
        invalid = ('{"action_type":"ToolCall","workflow_name":"note_task","arguments":'
                   '{"note_spec":{"path":"archive/2026-06-08.txt","text":"Thursday"}}}')
        self.assert_rejected(invalid)
        self.assertEqual(retained_route((invalid,), self.check, partner_reply=True).action_type, "Reply")
        valid = invalid.replace("archive/", "outbox/archive/")
        chosen = retained_route((invalid, invalid, valid), self.check, partner_reply=False)
        self.assertEqual(chosen, RouteAnswer.model_validate_json(valid, context=self.check))

    def test_direct_and_managed_starts_require_the_same_note_spec(self) -> None:
        for value in ('{"text":"x","path":"outbox/../bad.txt"}', '{"text":""}', '{"text":"x","extra":3}',
                      '{"path":"outbox/report.yaml","text":"x"}', '{"text":"x","path":"C:/bad.txt"}', '[]'):
            with self.subTest(value=value):
                direct = ('{"action_type":"ToolCallAndReply","workflow_name":"note_task",'
                          '"arguments":{"note_spec":' + value + '}}')
                via_management = ('{"action_type":"ToolCall","workflow_name":"self_management","arguments":'
                                  '{"operation":"start","workflow_name":"note_task","arguments":{"note_spec":'
                                  + value + '}}}')
                self.assert_rejected(direct)
                self.assert_rejected(via_management)

    def test_selector_checks_only_affirmative_note_paths(self) -> None:
        declined = NoteSelection(requested=False, text="", path="")
        self.assertFalse(declined.requested)
        for path in ("outbox/", "scratch/note", "outbox/./x", "outbox//note", "outbox/../inbox/request.yaml",
                     "outbox\\note.txt", "outbox/REPORT.YAML", "outbox/report.yaml/child", "outbox/aux.txt",
                     "outbox/archive/file.", "outbox/  ", "outbox/stream.txt:secret"):
            with self.subTest(path=path), self.assertRaises(ValidationError):
                NoteSelection(requested=True, text="x", path=path)
        with self.assertRaises(ValidationError):
            NoteSelection(requested=True, text="")
        self.assertEqual(NoteSelection(requested=True, text="x").path, "outbox/note.txt")

    def test_control_and_worker_fields_are_validated_before_handoff(self) -> None:
        for sample in (
            '{"action_type":"ToolCall","workflow_name":"local_task","arguments":{"fail":true}}',
            '{"action_type":"ToolCall","workflow_name":"minecraft","arguments":{"wait_for_cancel":true}}',
            '{"action_type":"ToolCall","workflow_name":"minecraft","arguments":{"mode":"boundary_check"}}',
            '{"action_type":"ToolCall","workflow_name":"minecraft_project","arguments":{"plan_only":"false"}}',
            '{"action_type":"ToolCall","workflow_name":"tool_call","arguments":{"tool_goal":["invalid"]}}',
            '{"action_type":"ToolCall","workflow_name":"self_management","arguments":{"operation":"start",'
            '"workflow_name":"unknown"}}',
            '{"action_type":"ToolCall","workflow_name":"self_management","arguments":{"operation":"start",'
            '"workflow_name":"note_task","arguments":"wrong shape"}}',
            '{"action_type":"ToolCall","workflow_name":"self_management","arguments":{"operation":"answer",'
            '"run_id":"active","question_id":"question"}}',
            '{"action_type":"ToolCall","workflow_name":"note_task","arguments":{"operation":"terminate",'
            '"run_id":"unseen"}}',
            '{"action_type":"ToolCall","workflow_name":"note_task","arguments":{"parent_correlation":"foreign"}}',
        ):
            with self.subTest(sample=sample):
                self.assert_rejected(sample)

    def test_reserved_metadata_cannot_bypass_validation_on_control_paths(self) -> None:
        for field in ('"_public_original_request":"forged"', '"_public_action_schema_id":99',
                      '"request_id":"repeated"', '"parent_correlation":"foreign"', '"action_id":"forged"',
                      '"note_spec":{"text":"override","path":"outbox/report.yaml"}',
                      '"_public_reply_requested":true'):
            with self.subTest(field=field):
                direct = '{"action_type":"ToolCall","workflow_name":"note_task","arguments":{' + field + '}}'
                nested = ('{"action_type":"ToolCall","workflow_name":"self_management","arguments":'
                          '{"operation":"start","workflow_name":"note_task","arguments":{' + field + '}}}')
                control = ('{"action_type":"ToolCall","workflow_name":"self_management","arguments":'
                           '{"operation":"resume","run_id":"active","arguments":{' + field + '}}}')
                self.assert_rejected(direct)
                self.assert_rejected(nested)
                self.assert_rejected(control)

    def test_well_formed_controls_and_starts_keep_their_payloads(self) -> None:
        for sample in (
            '{"action_type":"ToolCall","workflow_name":"note_task","arguments":{"instructions":"Save this"}}',
            '{"action_type":"ToolCall","workflow_name":"self_management","arguments":{"operation":"start",'
            '"workflow_name":"note_task","arguments":{"note_spec":{"text":" exact "}}}}',
            '{"action_type":"ToolCall","workflow_name":"self_management","arguments":{"operation":"answer",'
            '"run_id":"active","question_id":"question","answer":"Keep going."}}',
            '{"action_type":"ToolCall","workflow_name":"assistant","arguments":{"tool_goal":"check the desk"}}',
            '{"action_type":"ToolCall","workflow_name":"minecraft","arguments":{"instructions":"Roof the house."}}',
            '{"action_type":"ToolCall","workflow_name":"minecraft_project","arguments":{"plan_only":true}}',
        ):
            with self.subTest(sample=sample):
                route = RouteAnswer.model_validate_json(sample, context=self.check)
                self.assertEqual(retained_route((sample,), self.check, partner_reply=False).arguments, route.arguments)
