"""W7 grading and completion use the saved conversation artifact."""
import unittest
from tests.live.conversation import SCENARIOS, generation_complete
from tests.live.conversation_review import ConversationGradeRequest, GradingPersona, SavedExchange, Scope, W7Summary


class ConversationEvidenceTests(unittest.TestCase):
    def summary(self) -> W7Summary:
        return W7Summary(execution_path="application", scenarios=[s.name for s in SCENARIOS],
                         exchanges_per_scenario=20, completed_exchanges=200)

    def test_incomplete_or_assistant_only_generation_cannot_pass(self) -> None:
        self.assertTrue(generation_complete(self.summary()))
        for override in ({"completed_exchanges": 192}, {"execution_path": "assistant"},
                         {"infrastructure_errors": ["HTTP 400"]}, {"scenarios": ["casual_banter"]}):
            self.assertFalse(generation_complete(self.summary().model_copy(update=override)))

    def test_reply_context_preserves_pairing_and_tool_evidence(self) -> None:
        exchanges = [
            {"index": 0, "jesse": "first user", "companion": "first reply"},
            {"index": 1, "error": "backend failed"},
            {"index": 2, "jesse": "current user", "companion": "current reply",
             "tool_receipts": [{"name": "managed_status", "result": {"state": "failed"}}]},
        ]
        request = ConversationGradeRequest(scope=Scope.Reply, persona=GradingPersona(
            user_name="Jesse", companion_name="Spamuel", character_card_story=""),
            exchanges=tuple(SavedExchange.model_validate(row) for row in exchanges))
        context = "\n".join(row.turn.content.text for row in request.snapshot().candidates)
        self.assertIn("Jesse: current user\nSpamuel: current reply", context)
        self.assertIn('"state":"failed"', context)
        self.assertIn("backend failed", context)

