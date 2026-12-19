"""Exercise the same pure host decisions used by simulation and isolated replay."""
from datetime import datetime, timezone
import unittest

from simulation.actors import ConversationTurn, DeliveryEvidence
from simulation.agents import Agents
from simulation.director_review import ReviewCase, ReviewTask
from simulation.engine import stage_transition
from simulation.plans import StageJudgment, Step
from simulation.studies.evaluation.cognition_percept import verify_csm
from simulation.studies.evaluation.cognition_state import CycleAnchor, MissingBoundary
from workflows.main_cognition.csm_view import MissingRetrievalVectors, StoredVectors, enter_retrieval
from workflows.main_cognition.cycle_work import CycleWork
from workflows.main_cognition.phases.codelets import appraise_variant, enter
from pm.records.workspace import SELF_SHARD
from workflows.main_cognition.schemas import CodeletVariant, MemoryCandidate, RecordView, VariantPercept


class ControllerBoundaryTests(unittest.TestCase):
    def test_only_the_current_scene_and_credited_facts_can_advance(self) -> None:
        now = datetime(2026, 12, 11, tzinfo=timezone.utc)
        stage = Step(id="visit", at=now, instruction="Share a location.", actor_intent="Arrange a visit.",
                     completion="Both times offered.", fact_ids=["today", "tomorrow"], minimum_turns=2)
        first = DeliveryEvidence(kind="actor", speaker=stage.speaker, target=stage.target, timestamp=now, content="Today?",
                                 delivery_id="run:stage:visit:turn:1")
        prior = first.model_copy(update={"delivery_id": "run:stage:previous:turn:1"})  # pm-lint: allow PM005 -- change one typed test condition
        reply = first.model_copy(update={"kind": "speech"})  # pm-lint: allow PM005 -- change one typed test condition
        second = first.model_copy(update={"delivery_id": "run:stage:visit:turn:2", "content": "Tomorrow?"})  # pm-lint: allow PM005 -- change one typed test condition
        evidence = {"today": ["run:stage:visit:turn:1"]}
        judgment = StageJudgment(step_complete=True, supported_fact_ids=["today"], reason="Offered today.",
                                 fact_evidence=evidence)  # pm-lint: allow PM005 -- fact ID to credited delivery IDs
        ledger = {"tomorrow"}
        timeline = [prior, first, reply]
        transition = stage_transition("run", stage, timeline, ledger, judgment)
        self.assertEqual(transition.scene_turns, 1)
        self.assertFalse(transition.advance)
        self.assertEqual(transition.new_fact_ids, ("today",))
        timeline.append(second)
        self.assertFalse(stage_transition("run", stage, timeline, set(), judgment).advance)
        self.assertTrue(stage_transition("run", stage, timeline, ledger, judgment).advance)
        self.assertEqual(ledger, {"tomorrow"})
        with self.assertRaises(RuntimeError):
            stage_transition("run", stage, timeline, ledger, judgment.model_copy(update={"failure": "stopped"}))  # pm-lint: allow PM005 -- change one typed test condition

    def test_replacing_a_draft_recomputes_the_host_repeat_certificate(self) -> None:
        last = ConversationTurn(speaker="Blue", at="12:30", text="I have two more places to show you tonight.")
        case = ReviewCase(task=ReviewTask.Actor, subject=last.text.upper(), required="", optional=())
        Agents.mark_repetition(case, "Blue", [last])
        self.assertIsNotNone(case.verbatim_repeat)
        Agents.mark_repetition(case, "Green", [last])
        self.assertIsNone(case.verbatim_repeat)
        case.subject = "Would you like to come along?"
        Agents.mark_repetition(case, "Blue", [last])
        self.assertIsNone(case.verbatim_repeat)


class CognitionBoundaryTests(unittest.TestCase):
    def test_exact_frozen_vectors_merge_and_an_unseen_excerpt_stops(self) -> None:
        work = CycleWork()
        vectors = {"The rain stopped.": [0.2, 0.3]}
        stored = StoredVectors(work.records, vectors)  # pm-lint: allow PM005 -- exact excerpt to archived vector
        for key in (-2, -3):
            enter(work, stored, record_id=key, codelet="Observation", content="The rain stopped.",
                  activation=0.4, valence=0.2, salience=0.7, shard=SELF_SHARD)
        self.assertEqual(work.state.csm.items[-2].merged_ids, [-3])
        self.assertGreater(work.state.csm.items[-2].activation, 0.4)
        with self.assertRaises(MissingRetrievalVectors):
            enter(work, stored, record_id=-4, codelet="Observation", content="The rain started.",
                  activation=0.4, valence=0.2, salience=0.7, shard=SELF_SHARD)
        self.assertEqual(list(work.state.csm.items), [-2])

    def test_parity_requires_the_same_activation_and_original_item_order(self) -> None:
        work = CycleWork()
        vectors = {"Rain": [1.0, 0.0], "Sun": [0.0, 1.0]}
        stored = StoredVectors(work.records, vectors)  # pm-lint: allow PM005 -- exact excerpt to archived vector
        for key, text in [(-2, "Rain"), (-3, "Sun")]:
            enter(work, stored, record_id=key, codelet="Observation", content=text,
                  activation=0.4, valence=0.2, salience=0.7, shard=SELF_SHARD)
        committed = work.state.model_copy(deep=True)
        published = {-2: 8, -3: 9}
        original = {value: key for key, value in published.items()}
        committed.csm.rekey(published)  # pm-lint: allow PM005 -- private ID to published record ID
        anchor = CycleAnchor(work, committed, [], [], [])
        verify_csm(anchor, original, work.state.csm)  # pm-lint: allow PM005 -- published ID to private record ID
        committed.csm.items[8].activation = 0.7
        with self.assertRaises(MissingBoundary):
            verify_csm(anchor, original, work.state.csm)  # pm-lint: allow PM005 -- published ID to private record ID
        committed.csm.items[8].activation = 0.4
        committed.csm.items = dict(reversed(list(committed.csm.items.items())))
        with self.assertRaises(MissingBoundary):
            verify_csm(anchor, original, work.state.csm)  # pm-lint: allow PM005 -- published ID to private record ID

    def test_retrieval_never_replaces_a_missing_vector(self) -> None:
        work = CycleWork()
        work.request.memory_candidates = [MemoryCandidate(knoxel_id=4, text="A path.")]
        work.records[4] = RecordView(record_id=4, content="A path.")
        with self.assertRaises(MissingRetrievalVectors):
            enter_retrieval(work, None)
        self.assertFalse(work.state.csm.items)

    def test_mini_appraisal_preserves_the_original_state_until_attention(self) -> None:
        work = CycleWork()
        before = work.state.mental_state.model_copy(deep=True)
        variant = CodeletVariant(percepts=[VariantPercept(text="The rain stopped.", salience=0.8, valence=0.4),
                                           VariantPercept(text="The path is muddy.", salience=0.2, valence=-0.2)])
        appraise_variant(work, variant)
        self.assertEqual(variant.salience, 0.5)
        self.assertEqual(variant.valence, 0.1)
        self.assertTrue(variant.recommendation_delta_vec)
        self.assertEqual(work.state.mental_state, before)
        self.assertFalse(work.state.csm.items)
