"""Separate inspection of completed work from authorization for new work."""
import unittest

from workflows.dialogue_assistant.tools import reply_tools


class ReplyToolTests(unittest.TestCase):
    def test_terminal_reply_can_inspect_but_cannot_repeat_execution(self):
        offered = reply_tools(terminal_receipt=True)
        names = {tool.name for tool in offered}
        self.assertIn("managed_status", names)
        self.assertNotIn("minecraft_observe", names)
        self.assertTrue(all(tool.read_only for tool in offered))
        self.assertTrue({"managed_start", "managed_update", "managed_terminate", "managed_answer"}.isdisjoint(names))

    def test_a_new_action_keeps_management_tools(self):
        self.assertIn("managed_start", {tool.name for tool in reply_tools()})

    # TODO: Check the current task history reaches speech review with the latest partner message in order.
