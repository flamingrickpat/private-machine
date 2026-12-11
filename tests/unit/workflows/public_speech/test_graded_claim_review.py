"""Publication-policy checks using typed reviewer answers. Live Qwen tests cover the judgments."""
from __future__ import annotations

import unittest

from pydantic import ValidationError

from workflows.public_speech.claim_review import (
    ClaimAnswer, ClaimDecision, ClaimFact, ClaimRequest, FindingSeverity,
)
from workflows.public_speech.speech_review import SpeechReview, publication_review, select_spoken_text


def assess(request: ClaimRequest, raw: str) -> SpeechReview:
    answer = ClaimAnswer.model_validate_json(raw, context=request)
    return publication_review(ClaimDecision(answer=answer, request=request, build_id="policy-check",
                                            samples=1, reviewed_evidence_ids=()))


class GradedClaimReviewTests(unittest.TestCase):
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
