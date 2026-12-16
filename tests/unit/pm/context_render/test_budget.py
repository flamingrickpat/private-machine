"""Exercise real rendered evidence selection and conservative token planning."""
import unittest

from pm.context_render import Role, Turn
from pm.context_render.budget import ContextBudget, RequiredContextTooLarge


class ContextBudgetTests(unittest.TestCase):
    # TODO: Check that the workflow ranks optional evidence by salience after reserving every required group.
    def test_required_overflow_fails_before_any_inference(self) -> None:
        with self.assertRaises(RequiredContextTooLarge):
            ContextBudget(context_window=300).require_fit([Turn(Role.System, "Instructions " * 1000)])

    def test_unused_capacity_does_not_add_unrequested_context(self) -> None:
        prompt = [Turn(Role.System, "One small decision.")]
        estimate = ContextBudget(context_window=131072).require_fit(prompt)
        self.assertLess(estimate, 1000)
        self.assertEqual(len(prompt), 1)

    def test_measurement_preserves_original_text_and_uses_a_safety_margin(self) -> None:
        turn = Turn(Role.User, "A message with IDs 1002, 1003 and an exact value 0.0012345.")
        bare = ContextBudget(context_window=1000, estimate_factor=1)
        safe = ContextBudget(context_window=1000)
        self.assertGreater(safe.estimate([turn]), bare.estimate([turn]))
        self.assertIn("0.0012345", turn.content.text)
