"""Main cognition owns the expectation check; one observation moves an expectation once.

Real store, no model (B07 Pass 2, decisions D2 and D3). Each check that would
need a model call is shown to make none: the guard embedder below fails if it
is ever asked for a vector.
"""
from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from pm.memory.dependencies import capture_source, changed_dependencies
from pm.memory.snapshot import GhostConflict
from pm.memory.store import MemoryStore
from pm.memory.write_batch import WriteBatch
from pm.records.base import Provenance, RecordScope
from pm.records.cognitive_records import ExpectationRecord
from pm.records.cycle_state import CycleState, PersonaConfig
from pm.records.enums import ActionType, EntityClass, FeatureType, FrameEnum, InterlocusType, SourceKind
from pm.records.lineage import RecordLineage
from pm.records.memory_records import ActionSchemaRecord, Entity, Feature
from workflows.inner_thought.expectations import eligible_observations, open_expectation, pending_expectations, resolve_expectation
from workflows.inner_thought.graph_outcomes import graph_outcome_rules
from workflows.inner_thought.nominations import capture_inquiry_grant
from workflows.inner_thought.pipeline import IntegrationError, validate_graph_outcome_rules
from workflows.inner_thought.request_views import ExpectationView
from workflows.inner_thought.schemas import ExpectationUpdate, InnerRequest, IntegrationResult
from workflows.main_cognition.cycle_commits import apply_goal_changes
from workflows.main_cognition.cycle_work import CycleRequest, CycleWork
from workflows.main_cognition.expectations import (
    SOURCE_REF, is_observed, offered_expectations, outcome_of, recent_expectations, relevant_expectations, uncounted_stimuli,
)
from workflows.main_cognition.host import apply_expectation_outcomes
from workflows.main_cognition.schemas import GoalChange, OpenExpectation, Stimulus
from workflows.public_speech.publication import acknowledge_reply, commit_public_reply


class NoEmbedding:
    """Fail the check if an expectation that has nothing new to rate reaches the embedding endpoint."""

    def prefetch(self, texts: list[str]) -> dict[str, list[float]]:
        raise AssertionError(f"No embedding request is allowed here: {texts}")


class ExpectationOwnershipTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.store = MemoryStore(PersonaConfig(user_name="Jesse", companion_name="Spamuel"),
                                 checkpoint=Path(directory.name) / "expectations.pickle")
        batch = self.store.begin_batch("inputs", embed=False)
        self.observer = batch.create(Entity(content="Spamuel", aliases=[], entity_class=EntityClass.Self))
        self.jesse = batch.create(Entity(content="Jesse", aliases=[], entity_class=EntityClass.Human))
        question = batch.create(Feature(content="Should we keep writing?", feature_type=FeatureType.Dialogue,
            causal=True, entity_id=self.jesse.id, addressee_entity_id=self.observer.id, interlocus=InterlocusType.Public,
            provenance=Provenance(source_kind=SourceKind.User)))
        self.main_expectation = batch.create(ExpectationRecord(content="Jesse agrees to finish the story.",
            anticipation="Jesse agrees to finish the story.", expected_outcome="Jesse agrees to finish the story.",
            expected_valence=0.6, urgency=0.6, provenance=Provenance(source_kind=SourceKind.Self, source_ref=SOURCE_REF)))
        self.private_expectation = open_expectation(batch, anticipation="Jesse wants to keep writing together.",
            expected_outcome="Jesse proposes another session.", expected_valence=0.5, uncertainty=0.5,
            goal_ids=[], evidence_ids=[question.id])
        batch.preserve_on_recovery()
        self.store.commit(batch)
        batch = self.store.begin_batch("later answer", embed=False)
        self.reply = batch.create(Feature(content="Yes, let's finish the story tomorrow.",
            feature_type=FeatureType.Dialogue, causal=True, entity_id=self.jesse.id,
            addressee_entity_id=self.observer.id, interlocus=InterlocusType.Public,
            provenance=Provenance(source_kind=SourceKind.User), metadata={"memory_kind": "utterance"}))
        self.thought = batch.create(Feature(content="Jesse said yes to finishing the story.",
            feature_type=FeatureType.InnerMonologue, entity_id=self.observer.id,
            interlocus=InterlocusType.PrivateInternal, provenance=Provenance(source_kind=SourceKind.Self),
            metadata={"memory_kind": "interpretation"},
            lineage=RecordLineage(episode_id="private", operation="expectation_review",
                                  source_event_ids=[self.reply.id])))
        imagined = open_expectation(batch, anticipation="The Minecraft server stays online tonight.",
            expected_outcome="The server stays up.", expected_valence=0.4, uncertainty=0.5, goal_ids=[], evidence_ids=[])
        imagined.scope = RecordScope(frame=FrameEnum.Meta)
        batch.revise(imagined)
        self.imagined_expectation = imagined
        batch.preserve_on_recovery()
        self.store.commit(batch)

    def work(self, stimulus_ids: list[int]) -> CycleWork:
        """Build one cycle's request the way the host does: offered expectations and observed stimuli."""
        view = self.store.snapshot(capture=False)
        stimuli = [Stimulus(knoxel_id=record_id, text=view.get(record_id).content) for record_id in stimulus_ids]
        observed = [record_id for record_id in stimulus_ids if is_observed(view, view.get(record_id))]
        request = CycleRequest(stimuli=stimuli, open_expectations=offered_expectations(view, tuple(observed)),
                               observed_stimulus_ids=observed)
        return CycleWork(request=request, state=CycleState(tick_id=self.store.current_tick_id))

    def offered(self, work: CycleWork, record_id: int) -> OpenExpectation:
        return next(item for item in work.request.open_expectations if item.record_id == record_id)

    def stage_forecast(self) -> ExpectationRecord:
        batch = self.store.begin_batch("action", embed=False)
        batch.preserve_on_recovery()
        action = batch.create(ActionSchemaRecord(content="Ask who wrote it.", action_type=ActionType.Reply,
            metadata={"dispatch_status": "pending"}))  # pm-lint: allow PM005 -- persisted action metadata
        forecast = batch.create(ExpectationRecord(content="Jesse names the author.", about_entity_ids=[self.jesse.id],
            provenance=Provenance(source_kind=SourceKind.Self, source_ref=SOURCE_REF),
            created_from_action_id=action.id,
            metadata={"replaces_expectation_ids": [self.main_expectation.id]}))  # pm-lint: allow PM005 -- persisted forecast metadata
        self.store.commit(batch)
        return forecast

    def test_only_the_addressees_later_response_can_resolve_a_delivered_prediction(self) -> None:
        forecast = self.stage_forecast()
        self.assertNotIn(forecast.id, [item.id for item in pending_expectations(self.store)])
        published = commit_public_reply(self.store, "Who wrote the note?", "", commit_id="utterance",
            addressee_entity_id=self.jesse.id, action_id=forecast.created_from_action_id)
        assert published is not None
        interim = self.store.begin_batch("before-ack", embed=False)
        interim.preserve_on_recovery()
        early = interim.create(Feature(content="Not yet.", feature_type=FeatureType.Dialogue, causal=True,
            entity_id=self.jesse.id, interlocus=InterlocusType.Public, provenance=Provenance(source_kind=SourceKind.User)))
        self.store.commit(interim)
        waiting = self.store.snapshot()
        self.assertNotIn(forecast.id, [item.id for item in pending_expectations(waiting)])
        acknowledge_reply(self.store, published)
        after = self.store.begin_batch("after-ack", embed=False)
        after.preserve_on_recovery()
        frank = after.create(Entity(content="Frank", aliases=[], entity_class=EntityClass.Human))
        bystander = after.create(Feature(content="Me.", entity_id=frank.id, feature_type=FeatureType.Dialogue,
            causal=True, interlocus=InterlocusType.Public, provenance=Provenance(source_kind=SourceKind.User)))
        assessment = after.create(Feature(content="She probably means her sister.", feature_type=FeatureType.StateUpdate,
            metadata={"memory_kind": "internal_state"}))  # pm-lint: allow PM005 -- persisted appraisal metadata
        actual = after.create(Feature(content="My sister.", entity_id=self.jesse.id, feature_type=FeatureType.Dialogue,
            causal=True, interlocus=InterlocusType.Public, provenance=Provenance(source_kind=SourceKind.User)))
        self.store.commit(after)
        candidates = [self.reply.id, published, early.id, bystander.id, assessment.id, actual.id]
        view = self.store.snapshot()
        self.assertLess(waiting.lifecycle_sequence(published), view.lifecycle_sequence(published))
        self.assertNotIn(self.main_expectation.id, [item.id for item in pending_expectations(view)])
        self.assertEqual(eligible_observations(view, forecast, candidates), (actual.id,))
        path = self.store.checkpoint
        assert path is not None
        after_restart = MemoryStore.from_checkpoint(path).recovery_snapshot(capture=False)
        self.assertEqual(after_restart.lifecycle_sequence(published), view.lifecycle_sequence(published))
        self.assertEqual(eligible_observations(after_restart, forecast, candidates), (actual.id,))
        cycle = self.work(candidates)
        prediction = self.offered(cycle, forecast.id)
        self.assertEqual([item.knoxel_id for item in uncounted_stimuli(cycle, prediction)], [actual.id])
        request = InnerRequest(pending_expectations=[ExpectationView(knoxel_id=forecast.id, text=forecast.content)])
        citable = {forecast.id, *candidates}
        grant = capture_inquiry_grant(view, observer_entity_id=self.observer.id, scope=RecordScope(),
            source_ids=candidates, governing_ids=[forecast.id], critical_epoch=0)
        rules = graph_outcome_rules(view, request, citable, grant=grant)
        proposal = IntegrationResult(expectation=ExpectationUpdate(action="resolve", expectation_id=forecast.id,
            observation_ids=[assessment.id], status="supported"))
        with self.assertRaisesRegex(IntegrationError, "right speaker"):
            validate_graph_outcome_rules(proposal, rules, citable)
        proposal.expectation.observation_ids = [actual.id]
        validate_graph_outcome_rules(proposal, rules, citable)
        cycle.expectations = [outcome_of(prediction, 1.0, 1.0, [actual.id])]
        self.commit_check(cycle)
        self.assertEqual(self.head(forecast.content).status, "supported")

    def test_cancelled_reply_neither_gets_credit_nor_displaces_its_predecessor(self) -> None:
        forecast = self.stage_forecast()
        assert forecast.created_from_action_id is not None
        cancel = self.store.begin_batch("cancel", embed=False)
        cancel.set_lifecycle(forecast.created_from_action_id, dispatch_status="cancelled", execution_status="cancelled")
        self.store.commit(cancel)
        view = self.store.snapshot()
        active = [item.record_id for item in offered_expectations(view)]
        self.assertNotIn(forecast.id, active)
        self.assertIn(self.main_expectation.id, active)
        with self.assertRaisesRegex(ValueError, "attributed observation"):
            resolve_expectation(self.store.begin_batch("invalid", embed=False), forecast, status="supported",
                observation_ids=[self.reply.id], reason="The answer looks similar.", revision=1)

    def test_private_forecast_cannot_use_its_own_question_or_a_self_appraisal(self) -> None:
        batch = self.store.begin_batch("self-assessment", embed=False)
        assessment = batch.create(Feature(content="Jesse probably agrees.", feature_type=FeatureType.StateUpdate,
            metadata={"memory_kind": "internal_state"}))  # pm-lint: allow PM005 -- persisted appraisal metadata
        self.store.commit(batch)
        candidates = [*self.private_expectation.evidence_ids, assessment.id, self.reply.id]
        self.assertEqual(eligible_observations(self.store.snapshot(), self.private_expectation, candidates),
                         (self.reply.id,))

    def test_corrected_response_invalidates_a_check_already_in_progress(self) -> None:
        cycle = self.work([self.reply.id])
        prediction = self.offered(cycle, self.private_expectation.id)
        cycle.expectations = [outcome_of(prediction, 1.0, 1.0, [self.reply.id])]
        correction = self.store.begin_batch("correction", embed=False)
        revised = self.reply.copy_for_edit()
        revised.content = "Sorry, I meant another story."
        correction.replace(revised)
        self.store.commit(correction)
        with self.assertRaises(GhostConflict):
            self.commit_check(cycle)
        self.assertEqual(self.head(self.private_expectation.content).status, "pending")

    def test_routine_window_expires_without_destroying_older_forecasts(self) -> None:
        from pm.constants import EXPECTATION_OPEN_LIMIT
        batch = self.store.begin_batch("backlog", embed=False)
        backlog = [batch.create(ExpectationRecord(content=f"Possible reaction {i}"))
                   for i in range(3 * EXPECTATION_OPEN_LIMIT)]
        self.store.commit(batch)
        view = self.store.snapshot()
        self.assertEqual([item.id for item in pending_expectations(view)],
                         [item.id for item in backlog[-EXPECTATION_OPEN_LIMIT:]])
        self.assertEqual(pending_expectations(view, tick_id=backlog[-1].tick_id + 100), [])
        self.assertIn(backlog[0].id, view.all_knoxels)

    def commit_check(self, work: CycleWork, commit_id: str = "main-check") -> None:
        """Stage the check results through the main commit function and accept them."""
        changes: WriteBatch = self.store.begin_batch(commit_id, new_tick=True, embed=False)
        apply_expectation_outcomes(changes, changes.view(), work)
        self.store.commit(changes)

    def head(self, content: str) -> ExpectationRecord:
        heads = [item for item in self.store.all_knoxels.values()
                 if isinstance(item, ExpectationRecord) and item.content == content]
        self.assertEqual(len(heads), 1)
        return heads[0]

    def test_every_pending_expectation_of_the_accepted_reality_is_offered_with_its_origin(self) -> None:
        offered = offered_expectations(self.store.snapshot(capture=False))
        self.assertEqual([(item.record_id, item.origin) for item in offered],
                         [(self.main_expectation.id, "main_cognition"), (self.private_expectation.id, "private_loop")])
        self.assertTrue(all(item.counted_observation_ids == [] for item in offered))

    def test_only_observed_stimuli_enter_the_check(self) -> None:
        view = self.store.snapshot(capture=False)
        self.assertTrue(is_observed(view, view.get(self.reply.id)))
        self.assertFalse(is_observed(view, view.get(self.thought.id)))
        # A thought that restates the reply moves no expectation and costs no call.
        work = self.work([self.thought.id])
        self.assertEqual(work.request.observed_stimulus_ids, [])
        self.assertEqual(relevant_expectations(work, NoEmbedding()), [])

    def test_the_same_observation_moves_an_expectation_once(self) -> None:
        first = self.work([self.reply.id])
        expectation = self.offered(first, self.main_expectation.id)
        self.assertEqual([item.knoxel_id for item in uncounted_stimuli(first, expectation)], [self.reply.id])
        # A partial fulfilment: the expectation moves and stays pending. The
        # private expectation is rated too and does not move.
        first.expectations = [outcome_of(expectation, 0.6, 0.8, [self.reply.id]),
                              outcome_of(self.offered(first, self.private_expectation.id), 0.5, 0.0, [self.reply.id])]
        self.commit_check(first)
        moved = self.head(self.main_expectation.content)
        self.assertEqual(moved.status, "pending")
        self.assertEqual(moved.counted_observation_ids, [self.reply.id])
        self.assertGreater(moved.fulfillment, 0.0)
        # The same observation is presented again (Critical requeue, wait flush, restart).
        second = self.work([self.reply.id])
        again = self.offered(second, moved.id)
        self.assertEqual(uncounted_stimuli(second, again), [])
        # Nothing is left to rate, so the check makes no embedding and no model call.
        self.assertEqual(relevant_expectations(second, NoEmbedding()), [])
        second.expectations = [outcome_of(again, 1.0, 1.0, [self.reply.id])]
        changes = self.store.begin_batch("double-count", new_tick=True, embed=False)
        with self.assertRaisesRegex(ValueError, "already counted"):
            apply_expectation_outcomes(changes, changes.view(), second)

    def test_reassessment_keeps_prediction_age_in_both_loops(self) -> None:
        first = self.work([self.reply.id])
        original = self.offered(first, self.main_expectation.id)
        first.expectations = [outcome_of(original, 0.5, 0.0, [self.reply.id])]
        self.commit_check(first)
        head = self.head(original.content)
        self.assertGreater(head.tick_id, original.tick_id)
        batch = self.store.begin_batch("later response", new_tick=True, embed=False)
        later = batch.create(Feature(content="We could write after lunch.", feature_type=FeatureType.Dialogue,
            causal=True, entity_id=self.jesse.id, addressee_entity_id=self.observer.id, interlocus=InterlocusType.Public,
            provenance=Provenance(source_kind=SourceKind.User)))
        self.store.commit(batch)
        second = self.work([later.id])
        second.expectations = [outcome_of(self.offered(second, head.id), 0.6, 0.8, [later.id])]
        self.commit_check(second, commit_id="second-check")
        head = self.head(original.content)
        self.assertEqual(head.counted_observation_ids, [self.reply.id, later.id])
        next_work = self.work([])
        checked = self.offered(next_work, head.id)
        self.assertEqual(checked.tick_id, original.tick_id)
        view = self.store.snapshot()
        # Main cognition evaluates the upcoming tick. Private thought receives it directly.
        for age in (13, 14):
            tick = original.tick_id + age
            next_work.state.tick_id = tick - 1
            self.assertEqual(checked in recent_expectations(next_work), age == 13)
            self.assertEqual(head in pending_expectations(view, tick_id=tick), age == 13)
        self.assertEqual(head.status, "pending")

    def test_a_rating_that_does_not_move_the_expectation_still_counts_the_observation(self) -> None:
        work = self.work([self.reply.id])
        expectation = self.offered(work, self.main_expectation.id)
        work.expectations = [outcome_of(expectation, 0.5, 0.0, [self.reply.id])]
        self.commit_check(work)
        unmoved = self.head(self.main_expectation.content)
        self.assertEqual((unmoved.fulfillment, unmoved.counted_observation_ids), (0.0, [self.reply.id]))

    def test_a_private_expectation_is_resolved_once_and_the_late_private_resolution_is_refused(self) -> None:
        # The private loop read the expectation with current authority before main checked it.
        captured = capture_source(self.store.snapshot(capture=False), self.private_expectation.id, current_head=True)
        old_record = self.store.snapshot(capture=False).get(self.private_expectation.id)
        assert isinstance(old_record, ExpectationRecord)
        old_revision = self.store.revisions[self.private_expectation.id]
        work = self.work([self.reply.id])
        expectation = self.offered(work, self.private_expectation.id)
        work.expectations = [outcome_of(expectation, 1.0, 1.0, [self.reply.id])]
        self.commit_check(work)
        resolved = self.head(self.private_expectation.content)
        self.assertEqual(resolved.status, "supported")
        self.assertEqual(resolved.observation_ids, [self.reply.id])
        # The old payload still reads pending; only the head guard sees the change.
        self.assertEqual(old_record.status, "pending")
        late = self.store.begin_batch("late-private-resolution", embed=False)
        resolve_expectation(late, old_record, status="supported", observation_ids=[self.reply.id],
                            reason="The reply agrees.", revision=old_revision)
        with self.assertRaises(GhostConflict):
            self.store.commit(late)
        # The private loop sees the same change before its next model call and
        # closes that inquiry (B07 Q1) instead of repeating the refused commit.
        self.assertEqual(changed_dependencies(self.store.snapshot(capture=False), [captured]),
                         (self.private_expectation.id,))
        supported = [item for item in self.store.all_knoxels.values()
                     if isinstance(item, ExpectationRecord) and item.status == "supported"]
        self.assertEqual(len(supported), 1)

    def private_answer(self, answer_id: int, *, status: str = "supported") -> ExpectationRecord:
        batch = self.store.begin_batch("private-resolution", new_tick=True, embed=False)
        target = self.private_expectation
        winner = resolve_expectation(batch, target, status=status, observation_ids=[answer_id],
                                     reason="Jesse answered.", revision=self.store.revisions[target.id])
        self.store.commit(batch)
        return winner

    def test_private_resolution_during_staging_keeps_main_work_and_one_live_verdict(self) -> None:
        captured = self.store.snapshot(capture=False)
        cycle = self.work([self.reply.id])
        checked = self.offered(cycle, self.private_expectation.id)
        other = self.offered(cycle, self.main_expectation.id)
        cycle.expectations = [outcome_of(checked, 0.25, 0.55, [self.reply.id]),
                              outcome_of(other, 1.0, 1.0, [self.reply.id])]
        self.assertEqual(cycle.expectations[0].status, "pending")
        changes = self.store.begin_batch("main-check", new_tick=True, embed=False)
        # A newer message can reach the private loop even after staging begins.
        arrived = self.store.begin_batch("new-answer", embed=False)
        later = arrived.create(Feature(content="Let's write another chapter.", feature_type=FeatureType.Dialogue,
            causal=True, entity_id=self.jesse.id, addressee_entity_id=self.observer.id,
            interlocus=InterlocusType.Public, provenance=Provenance(source_kind=SourceKind.User)))
        self.store.commit(arrived)
        winner = self.private_answer(later.id)
        with self.store.lock:
            apply_expectation_outcomes(changes, captured, cycle, current=self.store.snapshot(capture=False))
            self.store.commit(changes)
        self.assertEqual(self.head(checked.content).id, winner.id)
        self.assertEqual(self.head(checked.content).observation_ids, [later.id])
        self.assertEqual(self.head(other.content).counted_observation_ids, [self.reply.id])
        self.assertEqual(cycle.expectations[0].observation_ids, [self.reply.id])
        assert self.store.causal_history is not None
        receipt = self.store.causal_history.transactions["main-check"]
        self.assertIn(winner.id, receipt.input_ids)
        self.assertEqual(receipt.manifest["retained_private_resolutions"], [winner.id])

    def test_action_cancelled_after_rating_conflicts_against_the_frozen_effect(self) -> None:
        forecast = self.stage_forecast()
        action_id = forecast.created_from_action_id
        assert action_id is not None
        published = commit_public_reply(self.store, "Who wrote it?", "", commit_id="published-question",
                                        action_id=action_id, addressee_entity_id=self.jesse.id)
        assert published is not None
        acknowledge_reply(self.store, published)
        answer = self.store.begin_batch("reaction", embed=False)
        author = answer.create(Feature(content="My sister.", entity_id=self.jesse.id, causal=True,
            feature_type=FeatureType.Dialogue, interlocus=InterlocusType.Public,
            provenance=Provenance(source_kind=SourceKind.User)))
        self.store.commit(answer)
        frozen = self.store.snapshot(capture=False)
        cycle = self.work([author.id])
        proposal = self.offered(cycle, forecast.id)
        cycle.expectations = [outcome_of(proposal, 1.0, 1.0, [author.id])]
        revoked = self.store.begin_batch("cancel-effect", embed=False)
        revoked.set_lifecycle(action_id, execution_status="cancelled")
        self.store.commit(revoked)
        check = self.store.begin_batch("after-cancel", new_tick=True, embed=False)
        apply_expectation_outcomes(check, frozen, cycle, current=check.view())
        with self.assertRaises(GhostConflict):
            self.store.commit(check)
        self.assertEqual(self.head(forecast.content).status, "pending")

    def test_matching_verdict_does_not_count_an_answer_twice(self) -> None:
        cycle = self.work([self.reply.id])
        proposal = self.offered(cycle, self.private_expectation.id)
        cycle.expectations = [outcome_of(proposal, 1.0, 1.0, [self.reply.id])]
        winner = self.private_answer(self.reply.id)
        self.commit_check(cycle)
        self.assertEqual(self.head(proposal.content).id, winner.id)
        self.assertEqual(self.head(proposal.content).observation_ids, [self.reply.id])

    def test_opposite_verdict_requires_reconsideration(self) -> None:
        cycle = self.work([self.reply.id])
        proposal = self.offered(cycle, self.private_expectation.id)
        cycle.expectations = [outcome_of(proposal, 1.0, 1.0, [self.reply.id])]
        winner = self.private_answer(self.reply.id, status="contradicted")
        with self.assertRaisesRegex(GhostConflict, "Conflicting resolutions"):
            self.commit_check(cycle)
        self.assertEqual(self.head(proposal.content).id, winner.id)
        self.assertNotIn("main-check", self.store.applied_commits)

    def test_reconciled_check_cannot_override_a_separate_live_head_requirement(self) -> None:
        cycle = self.work([self.reply.id])
        target = self.private_expectation
        proposal = self.offered(cycle, target.id)
        cycle.expectations = [outcome_of(proposal, 0.25, 0.5, [self.reply.id])]
        authority = capture_source(self.store.snapshot(), target.id, current_head=True)
        self.private_answer(self.reply.id)
        batch = self.store.begin_batch("independent-use", new_tick=True, embed=False)
        batch.expect_source(authority)
        apply_expectation_outcomes(batch, batch.view(), cycle)
        with self.assertRaises(GhostConflict):
            self.store.commit(batch)

    def test_private_resolution_with_a_changed_prediction_still_conflicts(self) -> None:
        cycle = self.work([self.reply.id])
        target = self.private_expectation
        proposal = self.offered(cycle, target.id)
        cycle.expectations = [outcome_of(proposal, 0.25, 0.5, [self.reply.id])]
        changes = self.store.begin_batch("edited-forecast", embed=False)
        edited = resolve_expectation(changes, target, status="supported", observation_ids=[self.reply.id],
                                     reason="Accepted.", revision=self.store.revisions[target.id])
        edited.content = "Jesse says something else."
        changes.revise(edited)
        self.store.commit(changes)
        with self.assertRaisesRegex(GhostConflict, "changed the original prediction"):
            self.commit_check(cycle)

    def test_an_expectation_record_from_before_b07_reads_as_no_check_history(self) -> None:
        stored = self.main_expectation.model_dump(mode="json")
        del stored["counted_observation_ids"]
        loaded = ExpectationRecord.model_validate(stored)
        self.assertEqual(loaded.counted_observation_ids, [])

    def test_completing_a_goal_twice_completes_it_once(self) -> None:
        add = self.store.begin_batch("add-goal", embed=False)
        apply_goal_changes(add, add.view(), [GoalChange(change="add", goal="Finish the story with Jesse",
                                                        goal_key="finish-story", reason="We agreed.")])
        self.store.commit(add)
        complete = GoalChange(change="complete", goal="Finish the story with Jesse", goal_key="finish-story",
                              reason="The story is finished.")
        first = self.store.begin_batch("complete-1", embed=False)
        receipts = apply_goal_changes(first, first.view(), [complete])
        self.store.commit(first)
        second = self.store.begin_batch("complete-2", embed=False)
        again = apply_goal_changes(second, second.view(), [complete])
        self.store.commit(second)
        self.assertEqual([receipts[0]["result"], again[0]["result"]], ["completed", "missing"])
        completed = [item for item in self.store.all_knoxels.values()
                     if type(item).__name__ == "Intention" and item.metadata.get("goal_key") == "finish-story"]
        self.assertEqual([item.status for item in completed], ["completed"])


if __name__ == "__main__":
    unittest.main()
