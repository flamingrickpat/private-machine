"""Check timeline interval rules that cannot be inferred safely from a single sequential call."""

from datetime import datetime, timedelta, timezone
import unittest

from pm.tools.inspector.profile_spans import CycleBounds, MeasuredSpan, ProfileQuery, ProfileSpanIndex, SpanEntry


class ConcurrentTimingTests(unittest.TestCase):
    start = datetime(2026, 12, 10, tzinfo=timezone.utc)

    def interval(self, key: str, kind: str, begin: int, end: int, tick: int | None, thread: int | None) -> SpanEntry:
        span = MeasuredSpan(
            id=key,
            kind=kind,
            label=key,
            operation=key,
            invocation="same invocation",
            tick=tick,
            started=self.start + timedelta(seconds=begin),
            ended=self.start + timedelta(seconds=end),
            outcome="finished",
            thread_id=thread,
            process_id=1,
            lane=kind,
            source="interval rule case",
        )
        return SpanEntry(span)

    def test_simultaneous_workers_require_thread_evidence(self) -> None:
        root = self.interval("workflow", "workflow", 0, 60, 10, 1)
        phase = self.interval("phase", "phase", 1, 59, 10, 1)
        worker = self.interval("worker-a", "codelet", 5, 40, 10, 2)
        sibling = self.interval("worker-b", "codelet", 8, 35, 10, 3)
        unidentified = self.interval("old-call", "model", 12, 14, 10, None)
        measured = self.interval("new-call", "model", 12, 14, 10, 2)
        index = ProfileSpanIndex()
        group = [root, phase, worker, sibling, unidentified, measured]
        for entry in group:
            index.entries[entry.span.id] = entry
        index.link_parent(unidentified.span, group, root)
        index.link_parent(measured.span, group, root)
        self.assertEqual(unidentified.span.parent_id, phase.span.id)
        self.assertEqual(measured.span.parent_id, worker.span.id)

    def test_overlap_includes_unassigned_and_foreign_ticks_without_claiming_them(self) -> None:
        owned = self.interval("owned", "workflow", 10, 30, 10, 1).span
        crossing = self.interval("crossing", "workflow", 29, 55, 11, 2).span
        background = self.interval("background", "model", 4, 17, None, 3).span
        outside = self.interval("outside", "model", 31, 40, None, 3).span
        index = ProfileSpanIndex()
        index.bounds[10] = CycleBounds(owned.started, owned.ended, owned.ended or owned.started, "Cognition workflow")
        index.timeline = [owned, crossing, background, outside]
        result = index.selected(ProfileQuery(cycles=(10,)))
        self.assertEqual(
            [(span.id, span.tick) for span in result], [("owned", 10), ("crossing", 11), ("background", None)]
        )
