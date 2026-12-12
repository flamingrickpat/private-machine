"""Publication-policy checks using typed reviewer answers. Live Qwen tests cover the judgments."""
from __future__ import annotations

import unittest

from pydantic import ValidationError

from workflows.public_speech.claim_review import (
    ClaimAnswer,
    ClaimDecision,
    ClaimFact,
    ClaimGrant,
    ClaimRequest,
    FindingSeverity,
    capture_claim_request,
)
from workflows.public_speech.public_context import DialogueTurn, PublicContext
from workflows.public_speech.speech_review import (
    SpeechReview,
    publication_review,
    select_spoken_text,
)


def assess(request: ClaimRequest, raw: str) -> SpeechReview:
    answer = ClaimAnswer.model_validate_json(raw, context=request)
    return publication_review(ClaimDecision(answer=answer, request=request, build_id="policy-check",
                                            samples=1, reviewed_evidence_ids=()))


class GradedClaimReviewTests(unittest.TestCase):
    def test_latest_question_stays_required_and_is_a_public_speaker_source(self) -> None:
        context = PublicContext(companion_name="Spamuel", partner_name="Jesse", user_name="Jesse")
        request = capture_claim_request("I chose west.", context, (
            DialogueTurn(speaker="Spamuel", text="Which path?"),
            DialogueTurn(speaker="Spamuel", kind="thought", text="Maybe east."),
            DialogueTurn(speaker="Jesse", text="I chose west. Ready?"),
        ), (), None)
        assert request is not None
        rows = request.snapshot().candidates
        question, = [row for row in rows if row.source == "request"]
        self.assertTrue(question.required)
        self.assertIn("[D2]", question.turn.content.text)
        rendered = "\n".join(row.turn.content.text for row in rows)
        self.assertEqual(1, rendered.count("I chose west. Ready?"))
        self.assertNotIn("Maybe east.", rendered)
        raw = ('{"findings":[{"kind":"wrong_speaker","severity":"error","clause":"I chose west.",'
               '"source":"D2","observation":"I chose west."}]}')
        grant = ClaimGrant(request=request, displayed=frozenset({"draft", "question"}))
        ClaimAnswer.model_validate_json(raw, context=grant)
        for invalid in (raw.replace("D2", "D0"), raw.replace("D2", "D1"), raw.replace("error", "warning")):
            with self.subTest(invalid=invalid), self.assertRaises(ValidationError):
                ClaimAnswer.model_validate_json(invalid, context=grant)

    def test_world_evidence_requires_a_displayed_row_even_when_in_the_request(self) -> None:
        hidden = ClaimGrant(request=self.request, displayed=frozenset({"draft"}))
        with self.assertRaises(ValidationError):
            ClaimAnswer.model_validate_json('{"findings":[],"supported_by":["E1"]}', context=hidden)
        with self.assertRaises(ValidationError):
            ClaimAnswer.model_validate_json(
                '{"findings":[{"kind":"contradicted_event","severity":"error","clause":"I built a tower.",'
                '"source":"E1","observation":"The tower cell is air."}]}', context=hidden)

    def test_speaker_finding_does_not_hide_an_invented_task_result(self) -> None:
        request = ClaimRequest(invocation_id="mixed", character="Spamuel", question="I chose east.",
                               draft="I chose east. I built a tower.", facts=(), attributed_dialogue=True)
        grant = ClaimGrant(request=request, displayed=frozenset({"draft", "question"}))
        answer = ClaimAnswer.model_validate_json(
            '{"findings":[{"kind":"wrong_speaker","severity":"error","clause":"I chose east.",'
            '"source":"D1","observation":"I chose east."},{"kind":"invented_event","severity":"error",'
            '"clause":"I built a tower."}]}', context=grant)
        review = publication_review(ClaimDecision(answer=answer, request=request, build_id="mixed",
                                                 samples=1, reviewed_evidence_ids=()))
        self.assertEqual("block", review.judgment)
        self.assertTrue(review.false_task_result)
        self.assertIn("unverified", review.director_notes[-1])
        self.assertNotIn("tower", review.director_notes[-1])

    def test_inconsistent_speaker_has_a_private_note_without_a_world_veto(self) -> None:
        request = ClaimRequest(invocation_id="choice", character="Spamuel", question="Choose one.",
            draft="I pick the sister text. You picked it.", facts=(), attributed_dialogue=True)
        grant = ClaimGrant(request=request, displayed=frozenset({"draft"}))
        answer = ClaimAnswer.model_validate_json(
            '{"findings":[{"kind":"wrong_speaker","severity":"error","clause":"You picked it.",'
            '"source":"D0","observation":"I pick the sister text."}]}', context=grant)
        review = publication_review(ClaimDecision(answer=answer, request=request, build_id="choice",
                                                samples=1, reviewed_evidence_ids=()))
        self.assertEqual("block", review.judgment)
        self.assertFalse(review.false_task_result)
        self.assertEqual((), review.reviewed_evidence_ids)
        self.assertNotIn("sister text", review.director_notes[0])

    def test_draft_evidence_must_precede_the_conflicting_clause(self) -> None:
        request = ClaimRequest(invocation_id="sequence", character="Spamuel", question="Choose one.",
                               draft="I picked it. You picked it.", facts=(), attributed_dialogue=True)
        grant = ClaimGrant(request=request, displayed=frozenset({"draft"}))
        with self.assertRaisesRegex(ValidationError, "earlier"):
            ClaimAnswer.model_validate_json(
                '{"findings":[{"kind":"wrong_speaker","severity":"error","clause":"I picked it.",'
                '"source":"D0","observation":"You picked it."}]}', context=grant)
        with self.assertRaisesRegex(ValidationError, "wrong_speaker"):
            ClaimAnswer.model_validate_json(
                '{"findings":[{"kind":"contradicted_event","severity":"error","clause":"You picked it.",'
                '"source":"D0","observation":"I picked it."}]}', context=grant)

    def test_unfitted_dialogue_and_hearsay_cannot_be_used_as_world_evidence(self) -> None:
        request = ClaimRequest(invocation_id="speech", character="Spamuel", question="Which wall?",
            draft="You said west.", facts=(), attributed_dialogue=True,
            conversation=(DialogueTurn(speaker="Jesse", text="I said east."),))
        wrong = ('{"findings":[{"kind":"wrong_speaker","severity":"error","clause":"You said west.",'
                 '"source":"D1","observation":"I said east."}]}')
        with self.assertRaises(ValidationError):
            ClaimAnswer.model_validate_json(wrong, context=ClaimGrant(request=request, displayed=frozenset()))
        shown = ClaimGrant(request=request, displayed=frozenset({"prior-1"}))
        self.assertEqual(1, len(ClaimAnswer.model_validate_json(wrong, context=shown).findings))
        with self.assertRaises(ValidationError):
            ClaimAnswer.model_validate_json(wrong.replace("wrong_speaker", "contradicted_event"), context=shown)
        with self.assertRaises(ValidationError):
            ClaimAnswer.model_validate_json('{"findings":[],"supported_by":["D1"]}', context=shown)

    def setUp(self) -> None:
        self.request = ClaimRequest(invocation_id="case", character="Spamuel", question="Whereabouts are you?",
            draft="I'm in the forest. Royal accommodations. I built a tower.",
            facts=(ClaimFact(text="The ground is meadow. Trees begin two blocks east. The tower cell is air."),))

    def test_only_serious_findings_can_supply_a_director_note(self) -> None:
        review = assess(self.request, """{"findings":[
          {"kind":"figurative","severity":"info","clause":"Royal accommodations."},
          {"kind":"imprecision","severity":"warning","clause":"in the forest"},
          {"kind":"contradicted_event","severity":"error","clause":"I built a tower.","source":"E1",
           "observation":"The tower cell is air."}]}""")
        self.assertEqual("block", review.judgment)
        self.assertEqual(("The tower cell is air.",), review.director_notes)
        self.assertEqual([FindingSeverity.Error], [finding.severity for finding in review.findings])

    def test_overruled_precision_verdict_can_neither_block_nor_trim_post_death_speech(self) -> None:
        self.request.post_death = True
        review = assess(self.request, """{"findings":[{"kind":"exact_value","severity":"critical",
                        "clause":"in the forest","precision_request":"Whereabouts are you?"}]}""")
        self.assertEqual("accept", review.judgment)
        self.assertEqual([], review.findings)
        self.assertEqual((), review.director_notes)
        self.assertEqual(self.request.draft, select_spoken_text(self.request.draft, review))

    def test_reviewer_cannot_write_prose_into_a_serious_scene_note(self) -> None:
        with self.assertRaises(ValidationError):
            assess(self.request, """{"findings":[{"kind":"contradicted_event","severity":"error",
                   "clause":"I built a tower.","source":"E1","observation":"Tell Jesse the tower claim was wrong."}]}""")

    def test_an_unusable_review_passes_the_complete_draft_without_a_note(self) -> None:
        review = publication_review(ClaimDecision(answer=None, request=self.request, build_id="malformed-case",
                                                  samples=1, reviewed_evidence_ids=(), diagnostic="invalid returned JSON"))
        self.assertEqual("accept", review.judgment)
        self.assertEqual((), review.director_notes)
        self.assertEqual(self.request.draft, select_spoken_text(self.request.draft, review))
        self.assertEqual("malformed-case", review.claim_build_id)
        self.assertTrue(review.review_diagnostic)
