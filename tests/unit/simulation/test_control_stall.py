"""Control stall diagnostics against real process stacks and the incident call paths."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from threading import get_ident
import unittest

from simulation.control_stall import ControlStall, INSPECT_AFTER_SECONDS, StallReport, ThreadStack, publication_wait


class ControlStallTests(unittest.TestCase):
    def test_time_alone_cannot_end_a_request_or_leak_locals(self) -> None:
        with TemporaryDirectory() as root:
            path = Path(root) / "diagnostic.json"
            monitor = ControlStall(path)
            self.assertFalse(monitor.inspect(10, INSPECT_AFTER_SECONDS))
            self.assertFalse(path.exists())
            for now in (1000, 2000, 3000):
                self.assertFalse(monitor.inspect(10, now))
                report = StallReport.model_validate_json(path.read_bytes())
                self.assertEqual(report.control_seconds, now - 10)
                self.assertFalse(report.confirmed_publication_wait)
                stack = next(row for row in report.threads if row.thread == get_ident())
                self.assertIn("ControlStall.inspect", stack.functions)
                self.assertEqual(len(stack.functions), len(stack.locations))
                self.assertNotIn(str(path), path.read_text(encoding="utf-8"))

    def test_wait_requires_all_three_distinct_paths(self) -> None:
        # Minimal call sequences retained from the blocked participant.
        controller = ThreadStack(thread=8808, functions=("event_cursor", "RuntimeControl.state", "Participant.control"),
                                 locations=())
        writer = ThreadStack(thread=27220, functions=("run_embedding_work", "MemoryStore.commit", "commit_public_reply"),
                             locations=())
        worker = ThreadStack(thread=29476, functions=("MemoryStore.find_image", "complete_alt_text", "_WorkItem.run"),
                             locations=())
        self.assertEqual(publication_wait([controller, writer, worker]), (8808, 27220, 29476))
        self.assertIsNone(publication_wait([controller, writer]))
        self.assertIsNone(publication_wait([worker, writer]))
        self.assertIsNone(publication_wait([controller, worker]))
        with TemporaryDirectory() as root:
            samples = [controller, writer, worker]
            monitor = ControlStall(Path(root) / "wait.json")
            self.assertFalse(monitor.record(10, 620, samples))
            self.assertFalse(monitor.record(10, 621, samples))
            self.assertFalse(monitor.record(750, 1500, samples))
            self.assertFalse(monitor.record(750, 1600, [controller, writer]))
            self.assertFalse(monitor.record(750, 1700, samples))
            self.assertTrue(monitor.record(750, 1800, samples))
