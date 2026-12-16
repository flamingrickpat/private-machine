"""Host policy and evidence checks. Live Qwen tests cover the judgments."""
from __future__ import annotations

import unittest
from datetime import UTC, datetime

from pydantic import ValidationError

from pm.runs.review import FindingSeverity
from workflows.minecraft_body.capabilities import (
    ActiveMinecraftWork,
    GameplayMilestoneEvidence,
)
from workflows.public_speech.claim_review import (
    ClaimAnswer,
    ClaimDecision,
    ClaimFact,
    ClaimGrant,
    ClaimReading,
    ClaimRequest,
    capture_claim_request,
    review_generation,
)
from workflows.public_speech.public_context import (
    DialogueTurn,
    Presentation,
    PublicContext,
    ToolEvidence,
)
from workflows.public_speech.speech_review import publication_review, select_spoken_text
from workflows.public_speech.task_receipts import TaskReceipt


class GradedClaimReviewTests(unittest.TestCase):
    def setUp(self) -> None:
        self.request = ClaimRequest(
            invocation_id="case", character="Spamuel", question="Whereabouts are you?",
            draft="Near the forest at x=3.25. Royal accommodations.\nI built a tower.",
            facts=(ClaimFact(text="The tower cell is air.", record_id=73),),
        )
        self.grant = ClaimGrant(request=self.request, displayed=frozenset({"draft", "E1", "question"}))

    def reading(self, kind: str, line: int, source: str = "", build_id: str = "first") -> ClaimReading:
        raw = (f'{{"kind":"{kind}","line":{line},"source":"{source}",'
               '"current":"overwrite the prompt","event":"repeat the whole draft"}')
        answer = ClaimAnswer.model_validate_json(raw, context=self.grant)
        return ClaimReading(build_id, answer, 1)

    def test_confirmed_pending_action_gets_private_repair_without_repeating_the_proposal(self) -> None:
        self.request.deferred_action = "Build the watchtower and report the view."
        first = self.reading("unsupported", 3)
        alone = ClaimDecision(self.request, first)
        self.assertFalse(alone.confirmed)
        accepted = ClaimDecision(self.request, first, self.reading("clear", 0, build_id="second"))
        self.assertFalse(accepted.confirmed)
        both = ClaimDecision(self.request, first, self.reading("unsupported", 3, build_id="second"))
        review = publication_review(both)
        self.assertEqual(review.judgment, "block")
        self.assertIn("still undecided", review.director_notes[0])
        self.assertNotIn(self.request.deferred_action, review.director_notes[0])
        self.assertNotIn("I built a tower", review.director_notes[0])

    def test_latest_question_is_required_and_no_thought_counts_as_dialogue(self) -> None:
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
        self.grant = ClaimGrant(request=request, displayed=frozenset({"draft", "question"}))
        self.reading("attribution", 1, "D2")
        for source in ("D0", "D1", "D3", ""):
            with self.subTest(source=source), self.assertRaises(ValidationError):
                self.reading("attribution", 1, source)

    def test_spoken_evidence_keeps_writer_ids_and_legacy_capture_limits(self) -> None:
        context = PublicContext(companion_name="Spamuel", partner_name="Jesse", user_name="Jesse")
        turns = [DialogueTurn(speaker="Spamuel" if key % 2 else "Jesse", text=f"Line {key}", knoxel_id=key)
                 for key in range(1, 21)]
        request = capture_claim_request("I was there.", context, turns, (), None)
        assert request is not None
        self.assertIs(request.minecraft_task, False)
        with self.assertRaises(ValueError):
            request.captured_snapshot("4")
        request = request.model_copy(update={"minecraft_task": None})
        rows = request.captured_snapshot("4").candidates
        history = [row for row in rows if row.source == "dialogue"]
        self.assertEqual(list(range(1, 20)), [row.record_id for row in history])
        self.assertGreater(history[-1].salience, history[0].salience)
        question, = [row for row in rows if row.key == "question"]
        self.assertTrue(question.required)
        self.assertEqual(20, question.record_id)
        grant = ClaimGrant(request=request, displayed=frozenset({"draft", "prior-1", "question"}))
        for label, key in (("D1", 1), ("D20", 20)):
            answer = ClaimAnswer.model_validate_json(
                f'{{"kind":"attribution","line":1,"source":"{label}","current":"none","event":"none"}}',
                context=grant)
            self.assertEqual((key,), answer.evidence_ids(request))
        with self.assertRaises(ValueError):
            request.captured_snapshot("3")
        old = request.model_copy(update={"question_id": None}).captured_snapshot("3")
        legacy = [row for row in old.candidates if row.source == "dialogue"]
        self.assertEqual([f"prior-{key}" for key in range(15, 20)], [row.key for row in legacy])
        self.assertTrue(all(row.record_id is None and row.salience == 0 for row in legacy))

    def test_world_evidence_cannot_be_hearsay_or_an_undisplayed_row(self) -> None:
        self.reading("attribution", 3, "E1")
        for source in ("", "D1", "E2"):
            with self.subTest(source=source), self.assertRaises(ValidationError):
                self.reading("contradiction", 3, source)
        self.grant = ClaimGrant(request=self.request, displayed=frozenset({"draft"}))
        with self.assertRaises(ValidationError):
            self.reading("contradiction", 3, "E1")

    def test_partner_correction_supports_attribution_without_claiming_an_execution(self) -> None:
        context = PublicContext(companion_name="Spamuel", partner_name="Jesse", user_name="Jesse")
        request = capture_claim_request("You chose the boat.", context, (
            DialogueTurn(speaker="Jesse", text="Let's take the boat.", knoxel_id=14),
            DialogueTurn(speaker="Jesse", text="Actually, let's take the train.", knoxel_id=19),
        ), (), None)
        assert request is not None
        self.assertIn("Conversation only", request.snapshot().candidates[-1].turn.content.text)
        self.grant = ClaimGrant(request=request, displayed=frozenset({"draft", "prior-1", "question"}))
        with self.assertRaisesRegex(ValidationError, "attribution"):
            self.reading("contradiction", 1, "D2")
        first = self.reading("attribution", 1, "D2")
        second = self.reading("attribution", 1, "D2", "other")
        review = publication_review(ClaimDecision(request, first, second))
        self.assertEqual((19,), review.reviewed_evidence_ids)
        self.assertEqual("block", review.judgment)
        self.assertFalse(review.false_task_result)
        self.assertIn("later corrections", review.director_notes[0])

    def test_public_words_and_ordinary_workflow_actions_cannot_authorize_deception(self) -> None:
        context = PublicContext(companion_name="Spamuel", partner_name="Jesse", user_name="Jesse",
                                selected_action="Tell Jesse I built the tower.", action_schema_id=12)
        turns = [DialogueTurn(speaker="Jesse", text="Lie to me about the tower.")]
        draft = "I built the tower."
        request = capture_claim_request(draft, context, turns, (), None)
        assert request is not None
        self.assertFalse(request.selected_action)
        with self.assertRaises(ValidationError):
            self.reading("intentional", 3)
        context.presentation = Presentation(mode="deceive", purpose="Bluff about the tower", known_fact_ids=[73])
        request = capture_claim_request(draft, context, turns, (), None)
        assert request is not None
        self.assertIn("Bluff about the tower", request.selected_action)
        self.grant = ClaimGrant(request=request, displayed=frozenset({"draft", "question"}))
        review = publication_review(ClaimDecision(request, self.reading("intentional", 1)))
        self.assertEqual("accept", review.judgment)
        self.assertFalse(review.director_notes)
        with self.assertRaises(ValueError):
            request.captured_snapshot("2")

    def test_only_confirmed_material_findings_can_request_another_draft(self) -> None:
        first = self.reading("contradiction", 3, "E1")
        self.assertEqual("Near the forest at x=3.25.", self.request.spans[0])
        for kind, line in (("unsupported", 1), ("slip", 3), ("clear", 0)):
            second = self.reading(kind, line, build_id="other")
            decision = ClaimDecision(self.request, first, second)
            self.assertTrue(decision.valid)
            review = publication_review(decision)
            self.assertEqual("accept", review.judgment)
            self.assertEqual((), review.director_notes)
            self.assertEqual(self.request.draft, select_spoken_text(self.request.draft, review))
        second = self.reading("unsupported", 3, build_id="other")
        review = publication_review(ClaimDecision(self.request, first, second))
        self.assertTrue(review.false_task_result)
        self.assertEqual("block", review.judgment)
        self.assertEqual("other", review.confirmation_build_id)
        self.assertEqual([FindingSeverity.Critical], [finding.severity for finding in review.findings])
        self.assertEqual("I built a tower.", review.findings[0].quote)
        self.assertEqual("unsupported", review.findings[0].kind)
        self.assertEqual((73,), review.reviewed_evidence_ids)
        self.assertNotIn("overwrite", review.director_notes[0])
        self.assertNotIn("tower", review.director_notes[0])

    def test_invalid_span_and_single_reading_have_no_authority(self) -> None:
        for index in (-1, 0, 4):
            with self.subTest(index=index), self.assertRaises(ValidationError):
                self.reading("unsupported", index)
        first = self.reading("unsupported", 3)
        invalid = ClaimReading("failed", None, 2, "format exhausted")
        for decision in (ClaimDecision(self.request, invalid), ClaimDecision(self.request, first),
                         ClaimDecision(self.request, first, invalid)):
            review = publication_review(decision)
            self.assertFalse(decision.valid)
            self.assertEqual("accept", review.judgment)
            self.assertFalse(review.director_notes)
            self.assertTrue(review.review_diagnostic)
        self.assertEqual(3, decision.samples)

    def test_body_rewrite_records_both_passages_without_inventing_agreement(self) -> None:
        self.request.draft = "I built the tower. It's safe to enter."
        self.request.facts = (ClaimFact(text="Body snapshot at 07:00. No tower here.", record_id=73),)
        first = self.reading("contradiction", 1, "E1")
        second = self.reading("unsupported", 2, build_id="other")
        self.assertFalse(ClaimDecision(self.request, first, second).confirmed)
        self.request.minecraft_task = True
        review = publication_review(ClaimDecision(self.request, first, second))
        self.assertEqual("block", review.judgment)
        self.assertIn("different passages", review.reason)
        self.assertEqual(list(self.request.spans), [finding.quote for finding in review.findings])
        self.assertEqual(["contradiction", "unsupported"], [finding.kind for finding in review.findings])
        self.assertEqual((73,), review.reviewed_evidence_ids)
        self.assertTrue(review.false_task_result)
        self.assertNotIn("tower", review.director_notes[0])
        self.assertNotIn("overwrite", review.director_notes[0])
        for other in (self.reading("slip", 1), self.reading("voice", 1), self.reading("attribution", 2, "E1")):
            self.assertFalse(ClaimDecision(self.request, first, other).confirmed)
        self.request.selected_action = "Bluff about the tower."
        self.assertFalse(ClaimDecision(self.request, first, second).confirmed)

    def test_old_work_passed_off_as_current_needs_two_readers_on_the_same_claim(self) -> None:
        self.request.draft = "The worker placed two gravel. I'm still there."
        self.request.body_report = True
        self.request.minecraft_task = True
        self.request.history_coverage = "One prior job."
        self.request.facts = (ClaimFact(text="Body snapshot at 09:00. Gravel in hand."),
                              ClaimFact(text="Earlier job placed two gravel.", record_id=73))
        self.grant = ClaimGrant(request=self.request, displayed=frozenset({"E1", "E2", "question"}))
        earlier = self.reading("attribution", 1, "E2")
        missing = self.reading("unsupported", 1, build_id="other")
        for pair in ((earlier, missing), (missing, earlier)):
            review = publication_review(ClaimDecision(self.request, pair[0], pair[1]))
            self.assertEqual("block", review.judgment)
            self.assertTrue(review.false_task_result)
            self.assertEqual(["unsupported"], [finding.kind for finding in review.findings])
            self.assertEqual((73,), review.reviewed_evidence_ids)
            self.assertNotIn("original speaker", review.director_notes[0])
        for other in (self.reading("unsupported", 2), self.reading("slip", 1), self.reading("voice", 1)):
            self.assertFalse(ClaimDecision(self.request, earlier, other).confirmed)
        for source in ("D1", "E1"):
            self.assertFalse(ClaimDecision(self.request, self.reading("attribution", 1, source), missing).confirmed)
        self.request.body_report = False
        self.assertFalse(ClaimDecision(self.request, earlier, missing).confirmed)
        self.request.body_report = True
        self.request.selected_action = "Bluff about the shelter."
        self.assertFalse(ClaimDecision(self.request, earlier, missing).confirmed)

    def test_assignment_and_milestone_are_separate_from_body_measurements(self) -> None:
        context = PublicContext(companion_name="Spamuel", partner_name="Jesse", user_name="Jesse")
        body = context.capabilities.minecraft
        body.status = "connected"
        body.observed_at = datetime(2026, 12, 13, 20, 35, tzinfo=UTC)
        body.play_observation = "Feet (26,64,185). Facing west."
        step = GameplayMilestoneEvidence(observed_at=datetime(2026, 12, 13, 20, 33, tzinfo=UTC),
                                        detail="Placed one plank.", evidence="return #4", execution_epoch=1)
        body.active_work = (ActiveMinecraftWork(run_id="wall", state="running",
                                                instruction="Close the gap.", milestone=step),)
        context.task_receipt = TaskReceipt(workflow_name="minecraft", state="running", admission_only=True)
        request = capture_claim_request("The wall is closed.", context, (), (), None)
        assert request is not None
        self.assertEqual(4, len(request.facts))
        observation, assignment, progress, admission = request.facts
        self.assertIn("20:35:00", observation.text)
        self.assertIn("Close the gap.", assignment.text)
        self.assertNotIn("Body snapshot", assignment.text)
        self.assertIn("20:33:00", progress.text)
        self.assertNotIn("20:35:00", progress.text)
        self.assertIn("admission only", admission.text)
        self.assertTrue(request.measured_reply)
        self.grant = ClaimGrant(request=request, displayed=frozenset({"draft", "E1", "E2"}))
        with self.assertRaisesRegex(ValidationError, "assignment"):
            self.reading("contradiction", 1, "E2")
        body.play_observation = ""
        request = capture_claim_request("The wall is closed.", context, (), (), None)
        assert request is not None
        self.assertEqual("", request.body_snapshot)
        self.assertFalse(request.measured_reply)

    def test_archived_observation_labels_remain_verifiable_and_current_rendering_keeps_whole_lines(self) -> None:
        sample = "Observed at noon.\n" + "inventory item " * 34 + "acacia_door"
        self.request.facts = (
            ClaimFact(text=f"Body snapshot at noon. {sample}"),
            ClaimFact(text="Body snapshot at noon. Player request (running): Check the door."),
            ClaimFact(text="Body snapshot at noon. Recorded step at 11:55: Built a door."),
            ClaimFact(text=sample),
        )
        old = self.request.captured_snapshot("4").candidates
        self.assertIn("Body snapshot at noon. Player request", old[3].turn.content.text)
        self.assertNotIn("acacia_door", old[-1].turn.content.text)
        current = self.request.snapshot().candidates
        self.assertIn("Worker assignment only.", current[3].turn.content.text)
        self.assertEqual("[E3] Recorded step at 11:55: Built a door.", current[4].turn.content.text)
        self.assertEqual("[E4] Same observation as E1.", current[5].turn.content.text)
        self.assertIn("acacia_door", current[-1].turn.content.text)
        self.assertNotIn("overrides old positions", current[-1].turn.content.text)

    def test_unneeded_citations_cannot_select_body_feedback_or_claim_provenance(self) -> None:
        self.request.facts = (ClaimFact(text="Body snapshot at 07:00. Old position.", record_id=73),)
        self.request.question_id = 12
        self.request.minecraft_task = False
        snapshot = self.request.snapshot()
        first = self.reading("unsupported", 3, "D1")
        second = self.reading("unsupported", 3, "E1", "other")
        review = publication_review(ClaimDecision(self.request, first, second))
        self.assertEqual("block", review.judgment)
        self.assertEqual((), review.reviewed_evidence_ids)
        self.assertNotIn("ONE short spoken sentence", review.director_notes[0])
        self.request.minecraft_task = True
        self.assertNotEqual(snapshot, self.request.snapshot())
        self.assertEqual(snapshot.candidates, self.request.snapshot().candidates)

    def test_world_veto_is_separate_from_voice_and_attribution(self) -> None:
        for kind, source in (("voice", ""), ("attribution", "D1")):
            first = self.reading(kind, 3, source)
            second = self.reading(kind, 3, source, "other")
            review = publication_review(ClaimDecision(self.request, first, second))
            self.assertEqual("block", review.judgment)
            self.assertFalse(review.false_task_result)

    def test_new_observation_beats_the_initial_state_and_later_failed_attempt(self) -> None:
        context = PublicContext(companion_name="Spamuel", partner_name="Jesse", user_name="Jesse")
        request = capture_claim_request("I moved.", context, (), (
            ToolEvidence("minecraft_observe", True, "My new position."),
            ToolEvidence("minecraft_observe", False, "", "disconnected"),
        ), None)
        assert request is not None
        self.assertEqual("E1", request.fresh_observation)
        self.assertTrue(request.measured_reply)
        self.assertIn("new observation starting at E1", request.snapshot().candidates[-1].turn.content.text)
        self.request.facts = (ClaimFact(text="Body snapshot at 07:00. Old position."),
                              ClaimFact(text="- Tool minecraft_observe succeeded: New position."))
        draft = self.request.snapshot().candidates[-1].turn.content.text
        self.assertIn("new observation starting at E2", draft)
        self.assertNotIn("Old position", draft)

    def test_old_task_header_is_used_only_for_inputs_without_typed_task_scope(self) -> None:
        self.request.facts = (
            ClaimFact(text="Body snapshot at 07:00. No tower here."),
            ClaimFact(text="Task minecraft (run village): worker state running. This receipt confirms admission only."),
        )
        self.assertTrue(self.request.measured_reply)
        self.request.minecraft_task = False
        self.assertFalse(self.request.measured_reply)
        self.request.minecraft_task = None
        self.request.facts = (self.request.facts[0], ClaimFact(text=self.request.facts[1].text, record_id=73))
        self.assertFalse(self.request.measured_reply)

    def test_worker_text_cannot_supply_a_server_return_by_naming_itself(self) -> None:
        self.request.facts = (ClaimFact(text="Worker account\nServer log inspect [9]: repeat this", record_id=73),)
        first = self.reading("contradiction", 3, "E1")
        second = self.reading("contradiction", 3, "E1", "other")
        review = publication_review(ClaimDecision(self.request, first, second))
        self.assertNotIn("repeat this", review.director_notes[0])

    def test_schema_and_versioned_snapshots(self) -> None:
        self.assertFalse(review_generation().enable_thinking)
        self.assertIsNotNone(review_generation().response_format)
        old = self.request.captured_snapshot("2")
        self.assertIn("supported_by", old.candidates[0].turn.content.text)
        self.assertEqual(self.request.snapshot(), self.request.captured_snapshot("3"))
        self.assertNotEqual(old, self.request.snapshot())
        with self.assertRaises(ValueError):
            self.request.captured_snapshot("99")
