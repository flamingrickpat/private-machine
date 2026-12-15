"""One accepted credit across retries, time gaps and repeated views of one event."""
from __future__ import annotations

import unittest
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

from pydantic import ValidationError

from pm.context_render.story import RecordView
from pm.context_render.window import ShardContextRequest, capture_shard_context
from pm.memory.snapshot import GhostConflict
from pm.memory.store import MemoryStore
from pm.records.base import RecordScope
from pm.records.cycle_state import PersonaConfig
from pm.records.enums import FeatureType, FrameEnum, InterlocusType
from pm.records.memory_records import Feature
from pm.records.mental_state import StateNeeds, feature_state_sample
from workflows.main_cognition.cycle_commits import apply_appraisal
from workflows.main_cognition.cycle_work import CycleRequest, CycleWork
from workflows.main_cognition.interval_review import IntervalMove, build_interval_review
from workflows.main_cognition.needs_contract import (
    NeedAxis,
    NeedChange,
    NeedsAnswer,
    NeedsPacket,
    Pressure,
    Strength,
    validate_answer,
)
from workflows.main_cognition.needs_evidence import (
    build_packet,
    ordered_events,
    render_packet,
    reviewed_moves,
)
from workflows.main_cognition.needs_history import capture_history, review_versions
from workflows.main_cognition.phases.appraise import apply_needs, before_appraisal
from workflows.main_cognition.phases.intake import start
from workflows.main_cognition.schemas import (
    AppraisalResult,
    GoalRecordView,
    OpenExpectation,
    Stimulus,
)
from workflows.public_speech.situational_guidance import RecentMove, SituationSource


def judgment(key: int, axis: NeedAxis = NeedAxis.LEARNING_GROWTH) -> NeedsAnswer:
    """A signed semantic judgment supplied directly to the deterministic consumer."""
    return NeedsAnswer(changes=[NeedChange(axis=axis, pressure=Pressure.EASES, strength=Strength.CLEAR,
                                           evidence_ids=[key], reason="The answer resolved a question.")])


class SpecialistTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.store = MemoryStore(PersonaConfig(user_name="Jesse", companion_name="Spamuel"),
                                 checkpoint=self.directory / "ghost.db")
        self.first = self.outcome("run-one")

    def outcome(self, run_id: str) -> Feature:
        """A terminal result can be reported more than once for the same run."""
        batch = self.store.begin_batch(f"outcome-{len(self.store.all_features)}", new_tick=True, embed=False)
        feature = batch.create(Feature(content="The sample is basalt.", feature_type=FeatureType.WorldEvent,
            interlocus=InterlocusType.Public,
            metadata={"origin": "workflow.event", "run_id": run_id, "event": "completed"}))  # pm-lint: allow PM005 -- test the stored workflow metadata contract
        self.store.commit(batch)
        return feature

    def prepare(self, feature: Feature) -> tuple[CycleWork, NeedsPacket]:
        """Freeze a real snapshot where the stimulus is outside the review interval."""
        view = self.store.snapshot()
        now = feature.timestamp_world_begin + timedelta(minutes=5)
        window = capture_shard_context(view, ShardContextRequest(companion_name="Spamuel", user_name="Jesse",
            as_of_utc=now, main_tick=None, excluded_ids=frozenset([feature.id])))
        request = CycleRequest(run_id="main", companion_name="Spamuel", user_name="Jesse", cycle_time=now,
            interval_review=build_interval_review(view, after_record_id=None), shard_window=window,
            observed_stimulus_ids=[feature.id], stimulus_revisions={feature.id: view.revisions[feature.id]},  # pm-lint: allow PM005 -- revisions by source ID
            stimuli=[Stimulus(knoxel_id=feature.id, kind="workflow.event", text=feature.content, source="workflow")],
            records={feature.id: RecordView(record_id=feature.id, feature_type=feature.feature_type.value,  # pm-lint: allow PM005 -- record views by ID
                     timestamp=feature.timestamp_world_begin, content=feature.content)})
        request.needs_history = capture_history(request, view, [feature])
        work = start(request)
        return work, build_packet(work, before_appraisal(work).state_needs)

    def test_only_the_displayed_grant_can_change_needs(self) -> None:
        _, packet = self.prepare(self.first)
        self.assertIn(f"#{self.first.id} v", render_packet(packet))
        self.assertEqual(len(packet.granted), 1)
        with self.assertRaises(ValueError):
            validate_answer(packet, judgment(self.first.id + 1))
        with self.assertRaises(ValueError):
            validate_answer(packet, judgment(self.first.id, NeedAxis.PROCESSING_POWER))
        with self.assertRaises(ValueError):
            validate_answer(packet, judgment(self.first.id, NeedAxis.CONNECTION))
        answer = judgment(self.first.id)
        answer.changes.extend(answer.changes.copy())
        with self.assertRaises(ValueError):
            validate_answer(packet, answer)
        with self.assertRaises(ValidationError):
            NeedsAnswer.model_validate_json("{}")

    def test_other_frame_is_excluded_without_losing_the_current_stimulus(self) -> None:
        batch = self.store.begin_batch("elsewhere", new_tick=True, embed=False)
        outside = batch.create(Feature(content="Find the hosting company", scope=RecordScope(frame=FrameEnum.Meta),
            feature_type=FeatureType.WorldEvent, interlocus=InterlocusType.Public))
        self.store.commit(batch)
        work, _ = self.prepare(self.first)
        request = work.request
        request.active_goal_records.append(GoalRecordView(knoxel_id=outside.id, text=outside.content))
        request.open_expectations.append(OpenExpectation(record_id=outside.id, content=outside.content,
            origin="main_cognition", counted_observation_ids=[]))
        request.needs_history = capture_history(request, self.store.snapshot(), [self.first])
        packet = build_packet(work, before_appraisal(work).state_needs)
        self.assertEqual(packet.eligible_ids, frozenset([self.first.id]))
        self.assertNotIn(outside.content, render_packet(packet))
        self.assertFalse(packet.context)

    def test_mixed_review_text_stays_private_and_its_credit_still_counts(self) -> None:
        work, packet = self.prepare(self.first)
        apply_needs(work, AppraisalResult(), packet, judgment(self.first.id))
        review = work.needs_review
        assert review is not None
        self.assertEqual(review.scopes, (self.first.scope,))
        review.scopes += (RecordScope(frame=FrameEnum.Meta),)
        next_work, next_packet = self.prepare(self.first)
        next_packet.recent.append(review)
        apply_needs(next_work, AppraisalResult(), next_packet, judgment(self.first.id))
        assert next_work.needs_review is not None
        self.assertEqual(next_work.needs_review.scopes, review.scopes)
        batch = self.store.begin_batch("mixed", new_tick=True, embed=False)
        apply_appraisal(batch, next_work.appraisal, next_work.affect, needs_review=next_work.needs_review,
                        evidence_ids=[self.first.id], companion_name="Spamuel")
        self.store.commit(batch)
        _, repeated = self.prepare(self.first)
        self.assertFalse(repeated.eligible_ids)
        self.assertFalse(repeated.recent)

    def test_only_the_delivered_words_can_reveal_a_new_wish_for_company(self) -> None:
        work, packet = self.prepare(self.first)
        review = work.request.interval_review
        history = work.request.needs_history
        assert review is not None and history is not None
        action = SituationSource(record_id=701, revision=1, occurred_at_utc=packet.cycle_time,
            source="Spamuel", kind="purpose", text="Reply about the walk.", scope=self.first.scope)
        speech = SituationSource(record_id=702, revision=1, occurred_at_utc=packet.cycle_time,
            source="Spamuel", kind="Dialogue", text="I just realized I want you here.", scope=self.first.scope)
        move = RecentMove(action=action, utterance=speech, status="committed")
        review.moves.append(IntervalMove(origin="interaction", move=move, governing=[], expectation_ids=[]))
        self.assertFalse(any(item.eligible for item in reviewed_moves(work.request)))
        move.status = "delivered"
        packet.events = reviewed_moves(work.request)
        claim = judgment(speech.record_id, NeedAxis.CLOSENESS_NEED)
        with self.assertRaises(ValueError):
            validate_answer(packet, claim)
        claim.changes[0].pressure = Pressure.RISES
        validate_answer(packet, claim)
        self.assertIn("closeness_need rises only", render_packet(packet))
        claim.changes[0].evidence_ids = [action.record_id]
        with self.assertRaises(ValueError):
            validate_answer(packet, claim)
        history.considered.append(speech.record_id)
        repeated = ordered_events(packet.events, history, packet.cycle_time)
        self.assertFalse(any(item.eligible for item in repeated if item.record_id == speech.record_id))

    def test_duplicates_keep_one_eligible_cause(self) -> None:
        work, packet = self.prepare(self.first)
        history = work.request.needs_history
        assert history is not None
        events = ordered_events(packet.events * 2, history, packet.cycle_time)
        self.assertEqual(len(events), 1)
        self.assertTrue(events[0].eligible)

    def test_over_budget_closes_no_causes(self) -> None:
        work, packet = self.prepare(self.first)
        apply_needs(work, AppraisalResult(), packet, None, over_budget=True)
        assert work.needs_review is not None
        self.assertFalse(work.needs_review.considered)
        self.assertEqual(work.needs_review.status, "over_budget")

    def test_one_merge_separate_relationship_authority_and_zero_credit(self) -> None:
        work, packet = self.prepare(self.first)
        ordinary = AppraisalResult(need_delta={"connection": 1.0})  # pm-lint: allow PM005 -- legacy axis map
        answer = judgment(self.first.id)
        answer.changes.extend(judgment(self.first.id, NeedAxis.CLOSENESS_NEED).changes)
        apply_needs(work, ordinary, packet, answer)
        receipt = work.needs_review
        assert receipt is not None
        self.assertEqual(receipt.status, "judged")
        self.assertEqual(len(receipt.credits), 2)
        self.assertAlmostEqual(receipt.applied["learning_growth"], 0.1)
        self.assertEqual(receipt.applied["closeness_need"], 0)
        self.assertEqual(receipt.after.connection, 0.5)
        self.assertGreater(work.state.mental_state.state_needs.learning_growth, 0.5)
        self.assertFalse(work.appraisal.evidence_ids)
        with self.assertRaises(ValueError):
            apply_needs(work, ordinary, packet, answer)

    def test_no_change_and_exhaustion_are_distinct(self) -> None:
        for answer, status in [(None, "exhausted"), (NeedsAnswer(changes=[]), "judged")]:
            work, packet = self.prepare(self.first)
            apply_needs(work, AppraisalResult(), packet, answer)
            receipt = work.needs_review
            assert receipt is not None
            self.assertEqual(receipt.status, status)
            self.assertEqual(receipt.considered, [] if answer is None else [self.first.id])
            self.assertEqual(receipt.after, receipt.before)

    def test_commit_guard_repetition_and_distinct_outcomes(self) -> None:
        work, packet = self.prepare(self.first)
        apply_needs(work, AppraisalResult(), packet, judgment(self.first.id))
        view = self.store.snapshot()
        batches = [self.store.begin_batch(key, new_tick=True, embed=False) for key in ("first", "rival")]
        for batch in batches:
            batch.expect_metadata_version("needs_appraisal", True, review_versions(view))
            result = apply_appraisal(batch, work.appraisal, work.affect, needs_review=work.needs_review,
                                     evidence_ids=[self.first.id], companion_name="Spamuel")
            sample = feature_state_sample(result)
            self.assertEqual(sample.timestamp, packet.cycle_time)
            self.assertIn(StateNeeds.get_vector_positions()["learning_growth"], sample.delta)
        self.store.commit(batches[0])
        with self.assertRaises(GhostConflict):
            self.store.commit(batches[1])
        _, repeated = self.prepare(self.outcome("run-one"))
        self.assertFalse(repeated.eligible_ids)
        self.assertEqual(len(repeated.recent), 1)
        novel = self.outcome("run-two")
        _, fresh = self.prepare(novel)
        self.assertEqual(fresh.eligible_ids, frozenset([novel.id]))

    def test_branch_inherits_credits_then_changes_independently(self) -> None:
        work, packet = self.prepare(self.first)
        apply_needs(work, AppraisalResult(), packet, judgment(self.first.id))
        batch = self.store.begin_batch("accepted", new_tick=True, embed=False)
        apply_appraisal(batch, work.appraisal, work.affect, needs_review=work.needs_review,
                        evidence_ids=[self.first.id], companion_name="Spamuel")
        self.store.commit(batch)
        new = self.outcome("run-two")
        original = self.store
        self.store = MemoryStore.load(self.directory / "ghost.db", checkpoint=self.directory / "fork.db", raw=True)
        _, inherited = self.prepare(self.first)
        self.assertFalse(inherited.eligible_ids)
        work, packet = self.prepare(new)
        apply_needs(work, AppraisalResult(), packet, judgment(new.id))
        second = self.store.begin_batch("fork-accepted", new_tick=True, embed=False)
        apply_appraisal(second, work.appraisal, work.affect, needs_review=work.needs_review,
                        evidence_ids=[new.id], companion_name="Spamuel")
        self.store.commit(second)
        _, consumed = self.prepare(new)
        self.assertFalse(consumed.eligible_ids)
        self.store = original
        _, untouched = self.prepare(new)
        self.assertEqual(untouched.eligible_ids, frozenset([new.id]))
