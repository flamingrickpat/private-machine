"""One accepted credit across retries, time gaps and repeated views of one event."""
from __future__ import annotations

import unittest
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

from pydantic import ValidationError

from pm.context_render.story import RecordView
from pm.context_render.window import ShardContextRequest, capture_shard_context
from pm.memory.dependencies import capture_source
from pm.memory.snapshot import GhostConflict
from pm.memory.store import MemoryStore
from pm.records.base import Provenance, RecordScope
from pm.records.cycle_state import PersonaConfig
from pm.records.enums import FeatureType, FrameEnum, InterlocusType, SourceKind
from pm.records.lineage import RecordLineage
from pm.records.memory_records import Feature
from pm.records.mental_state import StateNeeds, feature_state_sample
from workflows.inner_thought.expectations import open_expectation
from workflows.inner_thought.graph_outcomes import GraphOutcomePayload
from workflows.inner_thought.schemas import ExpectationUpdate, IntegrationResult
from workflows.main_cognition.codelet_percepts import CodeletFamily
from workflows.main_cognition.codelet_registry import family_state_pressure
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
    INTERNAL,
    build_packet,
    ordered_events,
    render_packet,
    reviewed_moves,
)
from workflows.main_cognition.needs_history import capture_history, review_versions
from workflows.main_cognition.phases.appraise import apply_needs, before_appraisal
from workflows.main_cognition.phases.experience import load_experience_prompts, seed_phrases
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
        private = feature.feature_type == FeatureType.InnerMonologue
        stimulus = Stimulus(knoxel_id=feature.id, text=feature.content, kind="thought.created" if private else "workflow.event",
                            source="Spamuel" if private else "workflow")
        request = CycleRequest(run_id="main", companion_name="Spamuel", user_name="Jesse", cycle_time=now,
            interval_review=build_interval_review(view, after_record_id=None), shard_window=window,
            observed_stimulus_ids=[] if private else [feature.id], stimuli=[stimulus],
            stimulus_revisions={feature.id: view.revisions[feature.id]},  # pm-lint: allow PM005 -- revisions by source ID
            records={feature.id: RecordView(record_id=feature.id, feature_type=feature.feature_type.value,  # pm-lint: allow PM005 -- record views by ID
                     timestamp=feature.timestamp_world_begin, content=feature.content)})
        request.needs_history = capture_history(request, view, [feature])
        work = start(request)
        return work, build_packet(work, before_appraisal(work).state_needs)

    def private_finding(self, operation: str, thought: str, outcome: GraphOutcomePayload | None) -> Feature:
        """Store an actual private finding with its original graph integration when present."""
        feature = Feature(content=thought, feature_type=FeatureType.InnerMonologue,
            interlocus=InterlocusType.PrivateInternal, provenance=Provenance(source_kind=SourceKind.Self),
            lineage=RecordLineage(episode_id="inquiry", operation=operation))
        if outcome is not None:
            feature.metadata["graph_outcome"] = outcome.model_dump(mode="json")  # pm-lint: allow PM007 -- durable graph metadata
        stored = self.store.store_knoxel(feature)
        assert isinstance(stored, Feature)
        return stored

    def test_unverified_expectation_review_cannot_supply_learning(self) -> None:
        outcome = GraphOutcomePayload(integration=IntegrationResult(
            expectation=ExpectationUpdate(action="none", reason="No new observations.")), sources=())
        for integration in (outcome, None):
            finding = self.private_finding("expectation_review", "Her last answer proved I was right.", integration)
            work, packet = self.prepare(finding)
            event = next(item for item in packet.events if item.record_id == finding.id)
            self.assertEqual(set(event.axes), set(INTERNAL) - {NeedAxis.LEARNING_GROWTH})
            self.assertIn("without a verified outcome", render_packet(packet))
            validate_answer(packet, judgment(finding.id, NeedAxis.CLOSENESS_NEED))
            with self.assertRaisesRegex(ValueError, "learning_growth"):
                validate_answer(packet, judgment(finding.id))
            replay = CycleRequest.model_validate_json(work.request.model_dump_json())  # pm-lint: allow PM007 -- saved request replay
            self.assertEqual(build_packet(start(replay), packet.prior).events, packet.events)

    def test_resolved_expectation_and_self_observation_can_still_supply_learning(self) -> None:
        batch = self.store.begin_batch("prediction", embed=False)
        prediction = open_expectation(batch, anticipation="She might reply.", expected_outcome="A yes.",
            expected_valence=0.8, uncertainty=0.5, goal_ids=[], evidence_ids=[])
        self.store.commit(batch)
        reply = self.store.store_knoxel(Feature(content="Yes.", feature_type=FeatureType.Dialogue,
            interlocus=InterlocusType.Public, provenance=Provenance(source_kind=SourceKind.User)))
        view = self.store.snapshot()
        resolution = GraphOutcomePayload(integration=IntegrationResult(expectation=ExpectationUpdate(
            action="resolve", status="supported", expectation_id=prediction.id, observation_ids=[reply.id])),
            sources=(capture_source(view, prediction.id, current_head=True),
                     capture_source(view, reply.id, current_head=True)))
        verified = self.private_finding("expectation_review", "She agreed.", resolution)
        insight = self.private_finding("rumination_notice", "I keep predicting the same thing.", None)
        for finding in (verified, insight):
            _, packet = self.prepare(finding)
            validate_answer(packet, judgment(finding.id))

    def test_sensed_supplies_move_pressure_even_when_the_others_are_neutral(self) -> None:
        work, _ = self.prepare(self.first)
        state = work.state.mental_state
        family = CodeletFamily.DriversHomeostatis
        baseline = family_state_pressure(family, state)
        state.state_needs.learning_growth = 0.65
        self.assertLess(family_state_pressure(family, state), baseline)
        state.state_needs.learning_growth = 0.05
        self.assertGreaterEqual(family_state_pressure(family, state), 0.9)
        state.state_needs.closeness_need = 0.99
        self.assertEqual(family_state_pressure(family, state), 0.99)

    def test_a_small_verified_new_want_is_felt_only_in_its_own_group(self) -> None:
        work, packet = self.prepare(self.first)
        answer = judgment(self.first.id)
        answer.changes[0].reason = "I can identify the stone but still need to learn how it formed."
        answer.changes[0].pressure = Pressure.RISES
        answer.changes[0].strength = Strength.SMALL
        apply_needs(work, AppraisalResult(), packet, answer)
        state = work.state.mental_state
        table = load_experience_prompts().seed_phrases
        cue = table.need_onset[NeedAxis.LEARNING_GROWTH]
        self.assertNotIn(cue, seed_phrases(state, table))
        self.assertIn(cue, seed_phrases(state, table, review=work.needs_review))
        local = seed_phrases(state, table, review=work.needs_review, group_ids=frozenset([self.first.id]))
        self.assertEqual(local, [cue])
        self.assertNotIn(answer.changes[0].reason, local[0])
        other = seed_phrases(state, table, review=work.needs_review, group_ids=frozenset([999]))
        self.assertEqual(other, [])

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
        move.status = "failed"
        failed = reviewed_moves(work.request)
        self.assertEqual([item.record_id for item in failed], [action.record_id])
        self.assertFalse(failed[0].eligible)
        packet.events.extend(failed)
        with self.assertRaises(ValueError):
            validate_answer(packet, judgment(action.record_id))
        # The independently observed workflow result still counts.
        validate_answer(packet, judgment(self.first.id))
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
