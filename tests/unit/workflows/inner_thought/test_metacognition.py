"""Check metacognitive cues from the recent thought window."""
from __future__ import annotations

import unittest

from workflows.inner_thought.metacognition import (
    METACOGNITION_OPERATIONS, activity_rule, render_thought_activity, thought_activity,
)
from workflows.inner_thought.request_views import InquiryThoughtView, RecentThoughtView


def step_view(*, knoxel_id: int, source_ids: tuple[int, ...], loop: str = "inquiry",
              operation: str = "perspective_shift", progress: str = "none",
              outcome: str = "continue", episode: str = "ep-a") -> RecentThoughtView:
    """One typed recent-thought view, newest first in the caller's window."""
    inquiry = InquiryThoughtView(episode_id=episode, outcome=outcome, reason="A recorded step.",
        information_gap="", progress_kind=progress) if loop == "inquiry" else None
    return RecentThoughtView(knoxel_id=knoxel_id, text="A recent private step.", revision=1,
        operation=operation, source_ids=list(source_ids), loop=loop, inquiry=inquiry)


class ThoughtActivityTests(unittest.TestCase):
    """Pure counting of a mixed window; no store needed."""

    def test_mixed_window_counts_and_repeats(self) -> None:
        recent = [
            step_view(knoxel_id=500, source_ids=(12,), operation="future_projection", progress="discrimination", episode="ep-c"),
            step_view(knoxel_id=400, source_ids=(10,), loop="inner", operation="recall"),
            step_view(knoxel_id=300, source_ids=(10,), progress="none", episode="ep-a"),
            step_view(knoxel_id=200, source_ids=(11,), progress="new_evidence", episode="ep-b"),
            step_view(knoxel_id=100, source_ids=(10,), progress="none", episode="ep-a"),
        ]
        activity = thought_activity(recent)
        self.assertEqual(activity.window_step_ids, (500, 400, 300, 200, 100))
        self.assertEqual(activity.stalled_step_count, 2)  # 300 and 100; the linear 400 was never stalled.
        self.assertEqual(activity.new_evidence_step_count, 1)
        self.assertEqual(len(activity.repeated), 1)
        repeated = activity.repeated[0]
        self.assertEqual(repeated.source_id, 10)
        self.assertEqual(repeated.step_ids, (400, 300, 100))  # newest first.
        self.assertEqual(repeated.stalled_step_ids, (300, 100))
        self.assertEqual(repeated.episode_ids, ("ep-a",))

    def test_rendered_activity_states_facts_without_cause(self) -> None:
        activity = thought_activity([step_view(knoxel_id=100, source_ids=(10,), progress="none", episode="ep-a")])
        text = render_thought_activity(activity)
        self.assertIn("1 of them accepted no new evidence", text)
        self.assertIn("No source returns in more than one", text)
        rule = activity_rule(text)
        self.assertIn("They are not evidence about anyone else.", rule)
        self.assertIn("Returning to a thought adds no support for it.", rule)

    def test_noticing_operations_are_the_delivered_pair(self) -> None:
        self.assertEqual(METACOGNITION_OPERATIONS, frozenset({"rumination_notice", "attention_drift_notice"}))


# TODO: Check a live noticing prompt includes the recorded activity window only in its instruction.
# TODO: Verify a memory search prompt omits activity evidence even when the same recent thoughts exist.


if __name__ == "__main__":
    unittest.main()
