"""Verify that frozen replay plans reserve whole conversations."""
from pathlib import Path
import unittest

from pydantic import ValidationError

from simulation.experience_study import ReplayCase, ReplayManifest


class ReplayManifestTests(unittest.TestCase):
    def test_same_conversation_cannot_cross_the_split(self) -> None:
        first = ReplayCase(case=1, conversation="station", reserved=False,
                           snapshot=Path("station-1.db"), message=Path("message-1.json"))
        held = ReplayCase(case=2, conversation="station", reserved=True,
                          snapshot=Path("station-2.db"), message=Path("message-2.json"))
        with self.assertRaisesRegex(ValidationError, "both development and confirmation"):
            ReplayManifest(cases=(first, held))

    def test_multiple_reserved_inputs_share_a_conversation(self) -> None:
        development = ReplayCase(case=1, conversation="station", reserved=False,
                                 snapshot=Path("station.db"), message=Path("message-1.json"))
        first = ReplayCase(case=2, conversation="books", reserved=True,
                           snapshot=Path("books-1.db"), message=Path("message-2.json"))
        second = ReplayCase(case=3, conversation="books", reserved=True,
                            snapshot=Path("books-2.db"), message=Path("message-3.json"))
        manifest = ReplayManifest(cases=(development, first, second))
        self.assertEqual([case.case for case in manifest.cases if case.reserved], [2, 3])
        with self.assertRaisesRegex(ValidationError, "Duplicate checkpoint"):
            ReplayManifest(cases=(development, first, second, first))
