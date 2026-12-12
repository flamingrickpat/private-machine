"""Exercise the exact displayed-memory grant and distinguish quiet from incomplete output."""
from __future__ import annotations

import unittest

from pydantic import ValidationError

from pm.records.base import RecordScope
from pm.records.enums import FrameEnum
from workflows.main_cognition.phases.correction_review import CorrectionAnswer, CorrectionEvidence, CorrectionPair, apply_verdicts
from workflows.main_cognition.phases.memory_selection import RecallAnswer, RecallGrant, recover_selection
from workflows.main_cognition.phases.selection_input import CycleDecisionInput, CycleEvent, RecallClaim
from workflows.main_cognition.schemas import ContextResult, MemoryCandidate


class RecallCandidateTests(unittest.TestCase):
    def fitted_grant(self, event: CycleEvent, claims: tuple[RecallClaim, ...]) -> RecallGrant:
        request = CycleDecisionInput(invocation="test", ghost="companion", tick=1, frame="private", background=(),
            goals=(), entities={1: "Partner", 2: "Peer"}, claims=claims, events=(event,),  # pm-lint: allow PM005 -- known identities by subject ID
            history=(), memories=(), images=())
        return RecallGrant.from_display(request, {"E1", *(f"C{i}" for i in range(1, len(claims) + 1))})

    def test_entity_correction_needs_an_explicit_unique_displayed_target(self) -> None:
        event = CycleEvent(record_id=8, source="partner", kind="user.input", timestamp=None,
                           reported=True, original="It was my sister", displayed="It was my sister")
        claim = RecallClaim(claim_id="old", subject_id=1, description="A friend wrote it.")
        request = CycleDecisionInput(invocation="test", ghost="companion", tick=1, frame="private", background=(),
            goals=(), entities={1: "Partner"}, claims=(claim,), events=(event,), history=(), memories=(), images=())  # pm-lint: allow PM005 -- displayed subject ID to name
        grant = RecallGrant.from_display(request, {"C1", "E1"})
        valid = ('{"memory_labels":[],"goal_labels":[],"belief_updates":[{"event":"E1",'
                 '"quote":"It was my sister","belief_key":"writer","correction":true,'
                 '"subject_entity_id":1,"correction_targets":["C1"]}]}')
        for targets in ('[]', '["C1","C1"]', '["C2"]'):
            with self.subTest(targets=targets), self.assertRaises(ValidationError):
                RecallAnswer.model_validate_json(valid.replace('["C1"]', targets), context=grant)
        answer = RecallAnswer.model_validate_json(valid, context=grant)
        self.assertEqual(["old"], answer.resolve(grant).belief_updates[0].correction_target_ids)

    def test_implicit_subject_and_scope_are_bound_to_the_actual_speaker(self) -> None:
        event = CycleEvent(record_id=8, source="partner", kind="user.input", timestamp=None,
            reported=True, original="It was my sibling", displayed="It was my sibling", speaker_entity_id=1,
            scope=RecordScope())
        claim = RecallClaim(claim_id="old", subject_id=1, description="A friend wrote it.", scope=RecordScope())
        peer = RecallClaim(claim_id="peer", subject_id=2, description=claim.description, scope=RecordScope())
        meta = RecallClaim(claim_id="meta", subject_id=1, description=claim.description,
                           scope=RecordScope(frame=FrameEnum.Meta))
        grant = self.fitted_grant(event, (claim, peer, meta))
        valid = ('{"memory_labels":[],"goal_labels":[],"belief_updates":[{"event":"E1",'
                 '"quote":"It was my sibling","belief_key":"writer","correction":true,'
                 '"subject_entity_id":null,"correction_targets":["C1"]}]}')
        answer = RecallAnswer.model_validate_json(valid, context=grant)
        resolved = answer.resolve(grant)
        self.assertEqual(resolved.correction_checks[0].subject_entity_id, 1)
        for targets in ('[]', '["C2"]', '["C3"]'):
            with self.subTest(targets=targets), self.assertRaises(ValidationError):
                RecallAnswer.model_validate_json(valid.replace('["C1"]', targets), context=grant)
        partial = recover_selection(valid.replace('["C1"]', '["C1","C2","C3"]'), grant)
        self.assertEqual(partial, answer)
        self.assertIsNone(recover_selection(valid.replace('["C1"]', '["C2","C3"]'), grant))

    def test_one_unrelated_target_cannot_suppress_an_exact_correction(self) -> None:
        quote = "My sibling wrote the letter."
        event = CycleEvent(record_id=8, source="partner", kind="user.input", timestamp=None,
            reported=True, original=quote, displayed=quote, speaker_entity_id=1)
        claims = [RecallClaim(claim_id="author", subject_id=1, description="A friend wrote the letter."),
                  RecallClaim(claim_id="location", subject_id=1, description="I put it on the desk.")]
        grant = self.fitted_grant(event, tuple(claims))
        answer = RecallAnswer.model_validate_json('{"memory_labels":[],"goal_labels":[],"belief_updates":['
            '{"event":"E1","quote":"My sibling wrote the letter.","belief_key":"author","correction":true,'
            '"correction_targets":["C1","C2"]},{"event":"E1","quote":"the letter","belief_key":"topic"}]}',
            context=grant)
        packet = CorrectionEvidence(pairs=[CorrectionPair(label=f"P{index}", subject="Partner",
            speaker="Partner", prior=claim.description, quote=quote) for index, claim in enumerate(claims, 1)])
        verdicts = ('{"decisions":[{"label":"P1","verdict":"replace","prior_excerpt":"A friend wrote",'
            '"replacement_excerpt":"My sibling wrote","reason":"The writer changed."},'
            '{"label":"P2","verdict":"unrelated","prior_excerpt":"","replacement_excerpt":""}]}')
        decision = CorrectionAnswer.model_validate_json(verdicts, context=packet)
        result = answer.resolve(grant)
        apply_verdicts(result, decision, "review")
        self.assertEqual(result.belief_updates[0].correction_target_ids, ["author"])
        self.assertEqual(result.belief_updates[1].belief_key, "topic")
        self.assertEqual([check.verdict for check in result.correction_checks], ["replace", "unrelated"])
        for invalid in (verdicts.replace("P2", "P1"), verdicts.replace("P1", "P3"),
                        verdicts.replace("A friend wrote", "desk"), verdicts.replace("My sibling wrote", "fake")):
            with self.assertRaises(ValidationError):
                CorrectionAnswer.model_validate_json(invalid, context=packet)
        abstained = answer.resolve(grant)
        apply_verdicts(abstained, None, "review")
        self.assertEqual([update.belief_key for update in abstained.belief_updates], ["topic"])
        self.assertTrue(all(check.verdict == "uncertain" for check in abstained.correction_checks))

    def setUp(self) -> None:
        self.candidate = MemoryCandidate(knoxel_id=15342, text="Evidence: [15368] dialogue about a body.")
        self.grant = RecallGrant(memories={"M2": self.candidate}, goals={}, reports={}, subjects=frozenset(), claims={})

    def test_only_the_fitted_label_selects_the_original_record(self) -> None:
        for label in ("15368", "M1", "H1", "E1"):
            with self.subTest(label=label), self.assertRaises(ValidationError):
                RecallAnswer.model_validate({"memory_labels":[label], "goal_labels":[], "belief_updates":[]}, context=self.grant)
        answer = RecallAnswer.model_validate_json('{"memory_labels":["M2"],"goal_labels":[],"belief_updates":[]}', context=self.grant)
        resolved = answer.resolve(self.grant)
        self.assertEqual(resolved.candidate_ids, [15342])
        self.assertEqual(resolved.memories, [self.candidate.text])

    def test_an_explicit_empty_answer_is_distinct_from_an_omitted_judgment(self) -> None:
        with self.assertRaises(ValidationError):
            RecallAnswer.model_validate_json('{"goal_labels":[],"belief_updates":[]}', context=self.grant)
        answer = RecallAnswer.model_validate_json('{"memory_labels":[],"goal_labels":[],"belief_updates":[]}', context=self.grant)
        self.assertEqual(answer.resolve(self.grant), ContextResult())

    def test_an_earlier_checkpoint_still_deserializes(self) -> None:
        self.assertEqual(ContextResult.model_validate_json('{"candidate_ids":[15342]}').candidate_ids, [15342])
