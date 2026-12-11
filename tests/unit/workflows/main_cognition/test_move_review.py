"""Check which visible sources can veto a proposed move."""
from datetime import datetime
import unittest

from pm.runs.review import FindingSeverity
from workflows.main_cognition.phases.move_review import MoveAnswer, MoveCase, MoveFinding, MoveIssue, MoveSource, SourceKind
from workflows.main_cognition.schemas import DecisionAnswer, InhibitionVerdict, ReminderEvidence


class MoveReviewTests(unittest.TestCase):
    def setUp(self) -> None:
        self.case = MoveCase(invocation="test", ghost="local", character="A walker.", partner="Ash",
            at=datetime(2026, 12, 10), orientation="", proposal=DecisionAnswer(variants=["Ask about the shelter."]),
            evidence=(MoveSource(key="R8", kind=SourceKind.Own, record_id=8, text="Which site?"),
                      MoveSource(key="R9", kind=SourceKind.Partner, record_id=9, text="Remind me now.")))

    def test_only_a_delivered_purpose_can_ground_a_material_repeat(self) -> None:
        for kind, source, expected in ((MoveIssue.Tone, "R8", InhibitionVerdict.ALLOW),
                                       (MoveIssue.Repeated, "R9", InhibitionVerdict.ALLOW),
                                       (MoveIssue.Repeated, "R8", InhibitionVerdict.REVISE)):
            finding = MoveFinding(severity=FindingSeverity.Error, kind=kind, source=source, clause="Ask")
            answer = MoveAnswer(findings=(finding,), reminds_partner_about_unanswered_question=False, reminder_evidence=None)
            self.assertEqual(answer.decision(self.case).verdict, expected)

    def test_reminder_requires_both_exact_quotes(self) -> None:
        citation = ReminderEvidence(question_record_id=8, question_quote="Which site?", partner_or_event_record_id=9,
                                    reason_to_interrupt_quote="Remind me now.")
        answer = MoveAnswer(findings=(), reminds_partner_about_unanswered_question=True, reminder_evidence=citation)
        self.assertEqual(answer.decision(self.case).verdict, InhibitionVerdict.ALLOW)
        citation.reason_to_interrupt_quote = "invented cue"
        self.assertEqual(answer.decision(self.case).verdict, InhibitionVerdict.REVISE)
