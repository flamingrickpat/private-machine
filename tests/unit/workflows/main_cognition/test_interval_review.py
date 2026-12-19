"""The interval review shows each action once, under the goal version that held then.

Real store, no model (B07 Pass 3, decision D4).
"""
from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from pm.context_render.compiler.records import CommittedRecordKey, GrantedRecord
from pm.memory.dependencies import capture_source, changed_dependencies
from pm.memory.snapshot import GhostConflict
from pm.memory.store import MemoryStore
from pm.memory.write_batch import WriteBatch
from pm.records.base import Provenance, RecordScope
from pm.records.cognitive_records import ExpectationRecord, Intention
from pm.records.cycle_state import CycleState, PersonaConfig
from pm.records.enums import (
    ActionType,
    EntityClass,
    FeatureType,
    InterlocusType,
    SourceKind,
)
from pm.records.global_workspace import GwtTurnRecord
from pm.records.memory_records import ActionSchemaRecord, Entity, Feature
from pm.records.mental_state import FullMentalState
from workflows.interaction.schemas import (
    InteractionDecision,
    InteractionOutcome,
    InteractionReceipt,
)
from workflows.main_cognition.cycle_commits import apply_goal_changes
from workflows.main_cognition.expectations import SOURCE_REF
from workflows.main_cognition.host import guard_guidance
from workflows.main_cognition.interval_review import (
    IntervalReview,
    build_interval_review,
    render_interval_review,
)
from workflows.main_cognition.needs_history import capture_purpose_source, guard_needs_record
from workflows.main_cognition.schemas import ActionRequest, GoalChange
from workflows.public_speech.dependencies import WorkDependencies
from workflows.public_speech.publication import acknowledge_reply, commit_public_reply
from workflows.public_speech.situational_guidance import (
    EntitySituationEvidence,
    GuidanceDisposition,
    SituationalGuidance,
)


class IntervalReviewTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "review.pickle"
        self.store = MemoryStore(PersonaConfig(user_name="Jesse", companion_name="Spamuel"), checkpoint=self.path)
        batch = self.store.begin_batch("anchors", embed=False)
        self.observer = batch.create(Entity(content="Spamuel", aliases=[], entity_class=EntityClass.Self))
        self.jesse = batch.create(Entity(content="Jesse", aliases=[], entity_class=EntityClass.Human))
        self.message = batch.create(Feature(content="Can we finish the story tomorrow?", causal=True,
            feature_type=FeatureType.Dialogue, entity_id=self.jesse.id, addressee_entity_id=self.observer.id,
            interlocus=InterlocusType.Public, provenance=Provenance(source_kind=SourceKind.User)))
        batch.preserve_on_recovery()
        self.store.commit(batch)
        self.goal_v1 = self.change_goal("add")

    def change_goal(self, kind: str) -> int:
        """Apply one goal change through the main commit function; return the active or final head id."""
        batch = self.store.begin_batch(f"goal-{kind}-{self.store.current_knoxel_id}", embed=False)
        receipts = apply_goal_changes(batch, batch.view(), [GoalChange(change=kind, goal="Finish the story with Jesse",
            goal_key="finish-story", reason="The story matters.", priority=0.8 if kind == "reprioritize" else 0.5)])
        self.store.commit(batch)
        heads = [record for record in self.store.all_knoxels.values()
                 if isinstance(record, Intention) and record.metadata.get("goal_key") == "finish-story"]
        self.assertEqual(len(heads), 1, receipts)
        return heads[0].id

    def act(self, content: str, *, intention_ids: list[int], action_type: ActionType = ActionType.Reply) -> ActionSchemaRecord:
        """Commit one main action with its governing versions and one expectation, as the main commit does."""
        batch = self.store.begin_batch(f"act-{content[:8]}", embed=False)
        action = batch.create(ActionSchemaRecord(content=content, action_type=action_type,
            intention_ids=list(intention_ids),
            metadata={"action_id": f"act:{content}", "dispatch_status": "pending",
                      "dispatch_payload": {"action_origin": "main"}}))
        batch.create(ExpectationRecord(content="Jesse says yes.", created_from_action_id=action.id,
            goal_ids=list(intention_ids), provenance=Provenance(source_kind=SourceKind.Self, source_ref=SOURCE_REF)))
        self.store.commit(batch)
        return action

    def frontier(self) -> int:
        return max(self.store.snapshot(capture=False).revisions)

    def accept_main_cycle(self, batch: WriteBatch, *, through: int, sequence: int | None = None,
                          pending: tuple[int, ...] = ()) -> None:
        """Commit a main turn whose state records the review frontier, as ``_accepted_state`` does."""
        view = self.store.snapshot(capture=False)
        batch.depend_on(view.revisions)
        batch.depend_on_commits(view.commit_ids)
        batch.set_gwt(GwtTurnRecord(tick_id=batch.tick_id, slot_id="main", knoxel_ids=[self.message.id],
                                    summary="Main cognition took stock."),
                      CycleState(tick_id=batch.tick_id, mental_state=FullMentalState(), interval_reviewed_through=through,
                                 interval_reviewed_sequence=sequence, interval_pending_action_ids=pending))
        self.store.commit(batch)

    def accept_review(self, name: str, review: IntervalReview) -> None:
        self.accept_main_cycle(self.store.begin_batch(name, new_tick=True, embed=False),
                               through=review.through_record_id, sequence=review.through_sequence,
                               pending=review.pending_action_ids)

    def review_since_acceptance(self, store: MemoryStore) -> IntervalReview:
        view = store.snapshot(capture=False)
        previous = store.latest_main_state(view)
        if previous is None:
            raise AssertionError("Expected a visible accepted main cycle.")
        return build_interval_review(view, after_record_id=previous.interval_reviewed_through,
                                     after_sequence=previous.interval_reviewed_sequence,
                                     pending_action_ids=previous.interval_pending_action_ids)

    def latest_main_frontier(self, store: MemoryStore) -> int | None:
        main_ticks = {tick for tick, turn in store.gwt_turns.items() if turn.slot_id == "main"}
        return [state for state in store.read_cycles() if state.tick_id in main_ticks][-1].interval_reviewed_through

    def test_an_action_keeps_the_goal_version_it_was_chosen_under(self) -> None:
        start = self.frontier()
        action = self.act("Ask Jesse whether tomorrow works.", intention_ids=[self.goal_v1])
        goal_v2 = self.change_goal("reprioritize")
        self.assertNotEqual(goal_v2, self.goal_v1)
        review = build_interval_review(self.store.snapshot(capture=False), after_record_id=start)
        self.assertEqual([item.move.action.record_id for item in review.moves], [action.id])
        governing = review.moves[0].governing[0]
        self.assertEqual((governing.intention_id, governing.text, governing.later_state, governing.current_id),
                         (self.goal_v1, "Finish the story with Jesse", "changed", goal_v2))
        self.assertEqual(review.moves[0].move.status, "selected")
        self.assertEqual(len(review.moves[0].expectation_ids), 1)
        self.change_goal("complete")
        completed = build_interval_review(self.store.snapshot(capture=False), after_record_id=start)
        self.assertEqual(completed.moves[0].governing[0].later_state, "completed")
        self.assertIsNone(completed.moves[0].governing[0].current_id)
        text = render_interval_review(completed, companion_name="Spamuel")
        self.assertIn(f"[action {action.id}]", text)
        self.assertIn(f"goal then [{self.goal_v1}]: Finish the story with Jesse (since completed)", text)

    def test_an_accepted_cycle_moves_the_frontier_and_the_next_review_does_not_repeat_the_action(self) -> None:
        start = self.frontier()
        action = self.act("Ask Jesse whether tomorrow works.", intention_ids=[self.goal_v1])
        first = build_interval_review(self.store.snapshot(capture=False), after_record_id=start)
        self.assertEqual([item.move.action.record_id for item in first.moves], [action.id])
        self.accept_main_cycle(self.store.begin_batch("main-1", new_tick=True, embed=False),
                               through=first.through_record_id)
        self.assertEqual(self.latest_main_frontier(self.store), first.through_record_id)
        second = build_interval_review(self.store.snapshot(capture=False), after_record_id=first.through_record_id)
        self.assertEqual(second.moves, [])

    def test_review_preserves_the_origin_of_a_direct_workflow_dispatch(self) -> None:
        start = self.frontier()
        request = ActionRequest(action_id="task-request", workflow_name="minecraft_project",
                                content="Gather wood.", action_origin="input_triage")
        batch = self.store.begin_batch("direct-task", embed=False)
        action = batch.create(ActionSchemaRecord(content=request.content, action_type=ActionType.ToolCallAndReply,
            metadata={"action_id": request.action_id, "dispatch_status": "pending",  # pm-lint: allow PM005 -- serialized action record metadata
                      "dispatch_payload": request.payload()}))
        self.store.commit(batch)
        review = build_interval_review(self.store.snapshot(capture=False), after_record_id=start)
        [move] = review.moves
        self.assertEqual(move.move.action.record_id, action.id)
        self.assertEqual(move.origin, request.action_origin)
        self.assertEqual(review.pending_action_ids, ())
        self.assertIn("in response to a direct task request", render_interval_review(review, companion_name="Spamuel"))

    def test_a_low_id_action_committed_after_acceptance_is_reviewed_exactly_once_even_across_restart(self) -> None:
        first = self.store.begin_batch("main-1", new_tick=True, embed=False)
        self.accept_main_cycle(first, through=self.frontier())
        slow = self.store.begin_batch("slow-selection", embed=False)
        slow.start_subtick(first.tick_id)
        slow.preserve_on_recovery()
        request = ActionRequest(action_id="late", action_origin="interaction", content="Answer Jesse.")
        action = slow.create(ActionSchemaRecord(content=request.content, action_type=ActionType.Reply,
            metadata={"action_id": request.action_id, "dispatch_status": "pending",  # pm-lint: allow PM005 -- stored dispatch metadata
                      "dispatch_payload": request.payload()}))
        fast = self.store.begin_batch("fast-arrival", embed=False)
        arrival = fast.create(Feature(content="New arrival", feature_type=FeatureType.StateUpdate))
        fast.preserve_on_recovery()
        self.store.commit(fast)
        frozen = self.store.snapshot(capture=False)
        earlier = self.review_since_acceptance(self.store)
        self.accept_review("main-2", earlier)
        self.store.commit(slow)
        self.assertLess(action.id, arrival.id)
        self.assertNotIn(action.id, frozen.revisions)
        self.assertEqual(frozen.latest_producer_sequence(), earlier.through_sequence)
        self.assertEqual(earlier.through_record_id, arrival.id)
        self.assertEqual(earlier.moves, [])
        later = self.review_since_acceptance(self.store)
        self.assertEqual([item.move.action.record_id for item in later.moves], [action.id])
        self.assertEqual(later.through_record_id, earlier.through_record_id)
        self.assertGreater(later.through_sequence, earlier.through_sequence)
        # Older accepted states had only the highest visible ID.
        legacy = build_interval_review(self.store.snapshot(capture=False), after_record_id=arrival.id)
        self.assertEqual(legacy.moves, later.moves)
        # A normal restart cancels pending dispatches, preserving the original choice.
        self.store = MemoryStore.load(self.path)
        restored = self.review_since_acceptance(self.store)
        [choice] = restored.moves
        self.assertEqual(choice.move.action.record_id, action.id)
        self.assertEqual(choice.move.status, "failed")
        self.assertFalse(choice.delivery_update)
        self.accept_review("main-3", restored)
        self.assertEqual(self.review_since_acceptance(MemoryStore.load(self.path)).moves, [])

    def test_delivery_on_an_existing_record_survives_restart_and_reports_only_the_outcome_once(self) -> None:
        start = self.frontier()
        action = self.act("Ask about tomorrow.", intention_ids=[self.goal_v1])
        selected = build_interval_review(self.store.snapshot(capture=False), after_record_id=start)
        self.assertEqual(selected.pending_action_ids, (action.id,))
        self.accept_review("main-1", selected)
        line = "Is tomorrow still good?"
        reply_id = commit_public_reply(self.store, line, "", commit_id="committed-reply", action_id=action.id,
                                       addressee_entity_id=self.jesse.id)
        if reply_id is None:
            raise AssertionError("The chosen reply was unexpectedly retired.")
        committed = self.review_since_acceptance(self.store)
        self.assertEqual(committed.moves, [])
        self.assertEqual(committed.pending_action_ids, (action.id,))
        # A first review at this point knows words were drafted but cannot say they went out.
        before_publication = build_interval_review(self.store.snapshot(capture=False), after_record_id=start)
        self.assertEqual(before_publication.moves[0].move.status, "committed")
        self.assertNotIn(line, render_interval_review(before_publication, companion_name="Spamuel"))
        self.accept_review("main-2", committed)
        acknowledge_reply(self.store, reply_id)
        delivered = self.review_since_acceptance(self.store)
        self.assertEqual(delivered.through_sequence, committed.through_sequence)
        [outcome] = delivered.moves
        self.assertTrue(outcome.delivery_update)
        self.assertEqual(outcome.move.status, "delivered")
        self.assertEqual(delivered.pending_action_ids, ())
        rendered = render_interval_review(delivered, companion_name="Spamuel")
        self.assertIn(f"said [{reply_id}]: {line}", rendered)
        self.assertNotIn("Spamuel chose", rendered)
        self.accept_review("main-3", delivered)
        self.assertEqual(self.review_since_acceptance(MemoryStore.load(self.path)).moves, [])

    def test_two_choices_in_one_interval_follow_commit_order(self) -> None:
        start = self.frontier()
        slow = self.store.begin_batch("slow", embed=False)
        first_id = slow.create(ActionSchemaRecord(content="Ask when she will be here.", action_type=ActionType.Reply,
            metadata={"action_id": "slow", "dispatch_status": "pending",  # pm-lint: allow PM005 -- stored dispatch metadata
                      "dispatch_payload": {"action_origin": "main"}}))
        first_commit = self.act("Ask whether tomorrow works.", intention_ids=[self.goal_v1])
        self.store.commit(slow)
        review = build_interval_review(self.store.snapshot(capture=False), after_record_id=start)
        self.assertLess(first_id.id, first_commit.id)
        self.assertEqual([item.move.action.record_id for item in review.moves], [first_commit.id, first_id.id])

    def test_restart_discards_unsent_words_and_settles_pending_delivery_as_failed(self) -> None:
        start = self.frontier()
        action = self.act("Ask about tomorrow.", intention_ids=[self.goal_v1])
        line = "Is tomorrow still good?"
        reply_id = commit_public_reply(self.store, line, "", commit_id="draft", action_id=action.id)
        self.assertIsNotNone(reply_id)
        first = build_interval_review(self.store.snapshot(capture=False), after_record_id=start)
        self.assertEqual(first.pending_action_ids, (action.id,))
        self.accept_review("main-1", first)
        self.store = MemoryStore.load(self.path)
        after_restart = self.review_since_acceptance(self.store)
        [outcome] = after_restart.moves
        self.assertTrue(outcome.delivery_update)
        self.assertEqual(outcome.move.status, "failed")
        self.assertEqual(after_restart.pending_action_ids, ())
        self.assertNotIn(line, render_interval_review(after_restart, companion_name="Spamuel"))
        self.accept_review("main-2", after_restart)
        self.assertEqual(self.review_since_acceptance(MemoryStore.load(self.path)).moves, [])

    def test_cancellation_retires_pending_speech_without_reporting_it_as_said(self) -> None:
        start = self.frontier()
        action = self.act("Ask about tomorrow.", intention_ids=[self.goal_v1])
        self.accept_review("main-1", build_interval_review(self.store.snapshot(capture=False), after_record_id=start))
        cancel = self.store.begin_batch("cancel", embed=False)
        cancel.set_lifecycle(action.id, dispatch_status="cancelled", execution_status="cancelled")
        self.store.commit(cancel)
        cancelled = self.review_since_acceptance(self.store)
        [outcome] = cancelled.moves
        self.assertTrue(outcome.delivery_update)
        self.assertEqual(outcome.move.status, "failed")
        self.assertIsNone(outcome.move.utterance)
        self.assertEqual(cancelled.pending_action_ids, ())

    def test_question_may_settle_but_cannot_be_replaced_during_appraisal(self) -> None:
        frozen = self.store.snapshot(capture=False)
        key = self.message.id
        source = capture_source(frozen, key, current_head=True)
        grant = GrantedRecord(key=CommittedRecordKey(ghost_id="self", record_id=key),
                              revision=source.revision, fingerprint=source.fingerprint, scope=self.message.scope)
        resolution = self.store.begin_batch("answer", embed=False)
        resolution.set_lifecycle(key, exchange_status="resolved")
        self.store.commit(resolution)
        accepted = self.store.begin_batch("resolution-review", embed=False)
        guard_needs_record(accepted, frozen, grant, ())
        self.store.commit(accepted)
        correction = self.store.begin_batch("correction", embed=False)
        replacement = correction.view().get(key).copy_for_edit()
        replacement.content = "I meant next Friday."
        correction.replace(replacement)
        self.store.commit(correction)
        rejected = self.store.begin_batch("correction-review", embed=False)
        guard_needs_record(rejected, frozen, grant, ())
        with self.assertRaises(GhostConflict):
            self.store.commit(rejected)

    def test_delivery_during_appraisal_does_not_invalidate_the_pending_purpose(self) -> None:
        start = self.frontier()
        action = self.act("Ask tomorrow.", intention_ids=[self.goal_v1])
        frozen = self.store.snapshot(capture=False)
        review = build_interval_review(frozen, after_record_id=start)
        line = "Are we finishing tomorrow?"
        reply_id = commit_public_reply(self.store, line, "", commit_id="concurrent-reply",
                                       action_id=action.id, addressee_entity_id=self.jesse.id)
        assert reply_id is not None
        acknowledge_reply(self.store, reply_id)
        batch = self.store.begin_batch("slow-appraisal", new_tick=True, embed=False)
        source = capture_source(frozen, action.id, current_head=True)
        grant = GrantedRecord(key=CommittedRecordKey(ghost_id="self", record_id=action.id),
                              revision=source.revision, fingerprint=source.fingerprint, scope=action.scope)
        guard_needs_record(batch, frozen, grant, review.pending_action_ids)
        self.accept_main_cycle(batch, through=review.through_record_id, sequence=review.through_sequence,
                               pending=review.pending_action_ids)
        [update] = self.review_since_acceptance(self.store).moves
        self.assertTrue(update.delivery_update)
        self.assertEqual(update.move.status, "delivered")
        assert update.move.utterance is not None
        self.assertEqual(update.move.utterance.text, line)

    def test_context_guard_never_overrides_a_decision_about_execution(self) -> None:
        action = self.act("Ask tomorrow.", intention_ids=[self.goal_v1])
        frozen = self.store.snapshot(capture=False)
        source = capture_source(frozen, action.id, current_head=True)
        grant = GrantedRecord(key=CommittedRecordKey(ghost_id="self", record_id=action.id),
                              revision=source.revision, fingerprint=source.fingerprint, scope=action.scope)
        cancel = self.store.begin_batch("cancel", embed=False)
        cancel.set_lifecycle(action.id, dispatch_status="cancelled", execution_status="cancelled")
        self.store.commit(cancel)
        exact = self.store.begin_batch("execution", embed=False)
        exact.expect_revision(action.id, source.revision)
        guard_needs_record(exact, frozen, grant, (action.id,))
        with self.assertRaises(GhostConflict):
            self.store.commit(exact)
        settled = self.store.begin_batch("settled", embed=False)
        guard_needs_record(settled, frozen, grant, ())
        with self.assertRaises(GhostConflict):
            self.store.commit(settled)

    def test_a_tool_purpose_survives_first_run_binding_but_other_readers_remain_strict(self) -> None:
        for channel, terminal in ((ActionType.ToolCall, "failed"), (ActionType.ToolCallAndReply, "completed")):
            prior_record_id = self.frontier()
            action = self.act(f"{terminal} inspect the path", intention_ids=[self.goal_v1], action_type=channel)
            if channel == ActionType.ToolCallAndReply:
                running = self.store.begin_batch("start-tool", embed=False)
                running.set_lifecycle(action.id, execution_status="running")
                self.store.commit(running)
            frozen = self.store.snapshot(capture=False)
            review = build_interval_review(frozen, after_record_id=prior_record_id)
            selected = frozenset(entry.move.action.record_id for entry in review.moves
                                 if entry.move.status == "selected")
            self.assertEqual(selected, {action.id})
            self.assertEqual(review.pending_action_ids, ())
            ordinary = capture_source(frozen, action.id, current_head=True)
            purpose = capture_purpose_source(frozen, action.id)
            grant = GrantedRecord(key=CommittedRecordKey(ghost_id="self", record_id=action.id),
                                  revision=ordinary.revision, fingerprint=ordinary.fingerprint, scope=action.scope)
            settled = self.store.begin_batch(f"settle-{terminal}", embed=False)
            settled.set_lifecycle(action.id, dispatch_status="admitted", execution_status=terminal,
                                  run_id=f"run-{terminal}")
            self.store.commit(settled)
            current = self.store.snapshot(capture=False)
            self.assertEqual(changed_dependencies(current, [ordinary]), (action.id,))
            self.assertEqual(changed_dependencies(current, [purpose]), ())
            self.assertEqual(current.get(action.id).metadata["run_id"], f"run-{terminal}")
            for mode in ("revision", "meaning"):
                for strict_first in (True, False):
                    guarded = self.store.begin_batch(f"{mode}-{terminal}-{strict_first}", embed=False)
                    for strict in (strict_first, not strict_first):
                        if not strict:
                            guard_needs_record(guarded, frozen, grant, (), selected_purpose_ids=selected)
                        elif mode == "revision":
                            guarded.expect_revision(action.id, ordinary.revision)
                        else:
                            guarded.expect_source(ordinary)
                    with self.assertRaises(GhostConflict):
                        self.store.commit(guarded)
            # A grant reused for a different purpose is still revision sensitive.
            outside = self.store.begin_batch(f"other-{terminal}", embed=False)
            guard_needs_record(outside, frozen, grant, ())
            with self.assertRaises(GhostConflict):
                self.store.commit(outside)
            accepted = self.store.begin_batch(f"purpose-{terminal}", embed=False)
            guard_needs_record(accepted, frozen, grant, (), selected_purpose_ids=selected)
            accepted.expect_source(purpose)
            self.store.commit(accepted)

    def test_guidance_keeps_a_separate_source_guard_when_a_selected_tool_is_also_context(self) -> None:
        start = self.frontier()
        action = self.act("Check the trail for Jesse.", intention_ids=[self.goal_v1], action_type=ActionType.ToolCall)
        frozen = self.store.snapshot(capture=False)
        review = build_interval_review(frozen, after_record_id=start)
        move = next(entry.move for entry in review.moves if entry.move.action.record_id == action.id)
        self.assertEqual(move.status, "selected")
        guidance = SituationalGuidance(as_of_utc=move.action.occurred_at_utc, companion_name="Spamuel",
                                        recent_moves=[move])
        selected = self.store.begin_batch("guidance-purpose", embed=False)
        guard_guidance(selected, frozen, guidance)
        guidance.partner = EntitySituationEvidence(entity_id=self.jesse.id, revision=frozen.revisions[self.jesse.id],
            name="Jesse", entity_class=EntityClass.Human, context=[move.action])
        combined = self.store.begin_batch("guidance-overlap", embed=False)
        guard_guidance(combined, frozen, guidance)
        settled = self.store.begin_batch("settle-trail", embed=False)
        settled.set_lifecycle(action.id, dispatch_status="admitted", execution_status="completed", run_id="trail")
        self.store.commit(settled)
        self.store.commit(selected)
        with self.assertRaises(GhostConflict):
            self.store.commit(combined)

    def test_a_purpose_cannot_gain_a_different_plan_or_rebind_an_existing_run(self) -> None:
        action = self.act("Read the sign.", intention_ids=[self.goal_v1], action_type=ActionType.ToolCall)
        frozen = self.store.snapshot(capture=False)
        purpose = capture_purpose_source(frozen, action.id)
        altered = frozen.get(action.id).copy_for_edit()
        altered.metadata["run_id"] = "run-one"
        self.assertFalse(purpose.matches(altered))  # No terminal receipt.
        altered.metadata.update(dispatch_status="admitted", execution_status="completed")
        self.assertTrue(purpose.matches(altered))
        altered.metadata["dispatch_payload"]["run_id"] = "nested"
        self.assertFalse(purpose.matches(altered))
        settled = self.store.begin_batch("terminal", embed=False)
        settled.set_lifecycle(action.id, dispatch_status="admitted", execution_status="completed", run_id="run-one")
        self.store.commit(settled)
        bound = capture_purpose_source(self.store.snapshot(capture=False), action.id)
        self.assertFalse(bound.unbound_tool_purpose)
        other = self.store.begin_batch("rebind", embed=False)
        other.set_lifecycle(action.id, run_id="run-two")
        self.store.commit(other)
        self.assertFalse(self.store.source_matches(bound))

        updated = self.store.begin_batch("edit", embed=False)
        replacement = updated.view().get(action.id).copy_for_edit()
        replacement.content = "Read the other sign."
        updated.replace(replacement)
        self.store.commit(updated)
        self.assertFalse(self.store.source_matches(purpose))

    def test_a_cycle_that_is_not_accepted_leaves_the_frontier_unchanged(self) -> None:
        start = self.frontier()
        self.accept_main_cycle(self.store.begin_batch("main-0", new_tick=True, embed=False), through=start)
        action = self.act("Ask Jesse whether tomorrow works.", intention_ids=[self.goal_v1])
        review = build_interval_review(self.store.snapshot(capture=False), after_record_id=start)
        refused = self.store.begin_batch("main-refused", new_tick=True, embed=False)
        refused.expect_source(capture_source(refused.view(), self.goal_v1, current_head=True))
        self.change_goal("reprioritize")  # A concurrent goal change makes the cycle stale.
        with self.assertRaises(GhostConflict):
            self.accept_main_cycle(refused, through=review.through_record_id)
        self.assertEqual(self.latest_main_frontier(self.store), start)
        again = build_interval_review(self.store.snapshot(capture=False), after_record_id=start)
        self.assertEqual([item.move.action.record_id for item in again.moves], [action.id])

    def test_a_set_aside_guidance_appears_once_with_its_reason(self) -> None:
        start = self.frontier()
        view = self.store.snapshot(capture=False)
        receipt = InteractionReceipt(selection_id="select-1", source_ids=[self.message.id],
            outcome=InteractionOutcome.Quiet,
            decision=InteractionDecision(variants=[], guidance_disposition=GuidanceDisposition.Suspend,
                guidance_reason="Jesse is busy right now, so the planned question waits."),
            dependencies=WorkDependencies(sources=[capture_source(view, self.message.id, current_head=True)],
                input_commit_ids=[], guidance_tick=0, critical_epoch=0, partner_entity_id=self.jesse.id,
                scopes=[RecordScope()], source_ids=[self.message.id], latest_partner_input_id=self.message.id))
        batch = self.store.begin_batch("interaction", embed=False)
        record = batch.create(Feature(content="Ordinary character choice: wait.", feature_type=FeatureType.StateUpdate,
            interlocus=InterlocusType.PrivateInternal, provenance=Provenance(source_kind=SourceKind.Self, source_ref="interaction"),
            metadata={"interaction_receipt": receipt.model_dump(mode="json"), "exchange_correlation": "c-1"}))
        self.store.commit(batch)
        review = build_interval_review(self.store.snapshot(capture=False), after_record_id=start)
        self.assertEqual([(item.receipt_id, item.disposition, item.reason) for item in review.suspensions],
                         [(record.id, GuidanceDisposition.Suspend, "Jesse is busy right now, so the planned question waits.")])
        self.assertIn("set the accepted direction aside (suspend)", render_interval_review(review, companion_name="Spamuel"))
        later = build_interval_review(self.store.snapshot(capture=False), after_record_id=review.through_record_id)
        self.assertEqual(later.suspensions, [])

    def test_a_state_without_a_frontier_starts_at_the_current_head_and_reviews_nothing(self) -> None:
        self.act("Ask Jesse whether tomorrow works.", intention_ids=[self.goal_v1])
        review = build_interval_review(self.store.snapshot(capture=False), after_record_id=None)
        self.assertTrue(review.first_review)
        self.assertEqual((review.moves, review.suspensions), ([], []))
        self.assertEqual(review.through_record_id, self.frontier())
        self.assertIn("nothing", render_interval_review(review, companion_name="Spamuel"))
        # A checkpoint state from before B07 carries no frontier.
        self.assertIsNone(CycleState.model_validate({"tick_id": 1}).interval_reviewed_through)

    def test_a_clean_restart_keeps_the_frontier(self) -> None:
        through = self.frontier()
        self.accept_main_cycle(self.store.begin_batch("main-1", new_tick=True, embed=False), through=through)
        restored = MemoryStore.load(self.path)
        self.assertEqual(self.latest_main_frontier(restored), through)


if __name__ == "__main__":
    unittest.main()
