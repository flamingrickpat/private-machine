"""Verify auxiliary turn order, frozen bases and real SQLite recovery."""
from __future__ import annotations

import asyncio
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from pm.memory.causal import SubTick
from pm.memory.retrieval import RecallPolicy, episode_search_text, scoped_records
from pm.memory.store import MemoryStore
from pm.memory.write_batch import WriteBatch
from pm.records.cycle_state import CycleState, PersonaConfig
from pm.records.enums import ClusterType, EntityClass, FeatureType
from pm.records.global_workspace import GwtTurnRecord
from pm.records.memory_records import Entity, Feature, MemoryClusterRecord


class SubTickTests(unittest.TestCase):
    """Interleave real batch acceptance and checkpoint reads."""

    def setUp(self) -> None:
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "ghost.db"
        self.store = MemoryStore(PersonaConfig(user_name="Jesse", companion_name="Spamuel"), checkpoint=self.path)

    def main_turn(self) -> int:
        """Supply a committed workspace boundary without invoking the model."""
        batch = self.store.begin_batch(f"main-{self.store.current_tick_id}", new_tick=True, embed=False)
        state = batch.create(Feature(content="Current situation", feature_type=FeatureType.StateUpdate))
        batch.set_gwt(GwtTurnRecord(tick_id=batch.tick_id, slot_id="main", knoxel_ids=[state.id]),
                      CycleState(tick_id=batch.tick_id))
        self.store.commit(batch)
        self.assertEqual(state.sub_tick_id, 0)
        return state.tick_id

    def auxiliary_turn(self, name: str, basis: int, *, inner: bool = False) -> WriteBatch:
        """Stage a turn against an explicit main basis before its execution completes."""
        batch = self.store.begin_batch(name, embed=False, new_tick=inner)
        batch.start_subtick(basis)
        batch.preserve_on_recovery()
        batch.create(Feature(content=name, feature_type=FeatureType.Thought))
        return batch

    def test_interleaved_acceptance_counts_turns_once_and_survives_restart(self) -> None:
        basis = self.main_turn()
        slow = self.auxiliary_turn("first-started", basis)
        fast = self.auxiliary_turn("second-started", basis)
        fast.create(Feature(content="More on the same turn", feature_type=FeatureType.Thought))
        fast_receipt = self.store.commit(fast)
        self.assertEqual(self.store.commit(fast), fast_receipt)
        slow_receipt = self.store.commit(slow)
        self.assertLess(slow_receipt.added_ids[0], fast_receipt.added_ids[0])

        self.store = MemoryStore.load(self.path)
        view = self.store.snapshot(capture=False)
        self.assertEqual([view.get(key).sub_tick_id for key in fast_receipt.added_ids], [1, 1])
        self.assertEqual(view.get(slow_receipt.added_ids[0]).sub_tick_id, 2)
        next_receipt = self.store.commit(self.auxiliary_turn("next-selection", basis))
        self.assertEqual(self.store.snapshot().get(next_receipt.added_ids[0]).sub_tick_id, 3)

    def test_delayed_step_keeps_old_basis_across_main_advance(self) -> None:
        first = self.main_turn()
        self.store.commit(self.auxiliary_turn("first-selection", first))
        second = self.main_turn()
        late = self.store.commit(self.auxiliary_turn("private-step", first, inner=True))
        self.assertGreater(late.tick_id, second)
        projection = self.store.begin_batch("projection", new_tick=True, embed=False)
        projection.continue_subtick(late.added_ids[0])
        sample = projection.create(Feature(content="Inner sample", feature_type=FeatureType.Thought))
        projection.set_gwt(GwtTurnRecord(tick_id=projection.tick_id, slot_id="inner", knoxel_ids=[sample.id]),
                           CycleState(tick_id=projection.tick_id))
        self.store.commit(projection)
        self.assertGreater(sample.tick_id, late.tick_id)
        self.assertEqual(sample.sub_tick_id, 2)
        self.store.commit(self.auxiliary_turn("new-selection", second))
        history = MemoryStore.load(self.path, raw=True).causal_history
        assert history is not None
        for name in ("private-step", "projection"):
            self.assertEqual(history.transactions[name].subtick, SubTick(basis_tick=first, number=2))
        self.assertEqual(history.transactions["new-selection"].subtick, SubTick(basis_tick=second, number=1))
        recovered = MemoryStore.load(self.path, raw=True).snapshot()
        self.assertEqual(recovered.get(sample.id).logical_position, (first, 2))
        self.assertEqual(recovered.get(late.added_ids[0]).logical_position, (first, 2))

    def test_later_input_observes_previous_turn_without_starting_another(self) -> None:
        basis = self.main_turn()
        first = self.store.commit(self.auxiliary_turn("chosen", basis))
        intake = self.store.begin_batch("follow-up", embed=False)
        message = intake.create(Feature(content="Following question", feature_type=FeatureType.Dialogue))
        self.store.commit(intake)
        second = self.store.commit(self.auxiliary_turn("next", basis))
        self.assertEqual(message.sub_tick_id, 1)
        view = self.store.snapshot(capture=False)
        self.assertEqual(view.get(second.added_ids[0]).sub_tick_id, 2)
        visible = scoped_records(view, frontier=(message.tick_id, message.sub_tick_id))
        self.assertIn(first.added_ids[0], visible.records)
        self.assertEqual(visible.rejected[second.added_ids[0]], "beyond_frontier")

    def test_recall_uses_commit_order_across_overlapping_bases(self) -> None:
        """A delayed turn retains its old position without advancing the current main basis."""
        first = self.main_turn()
        self.store.commit(self.auxiliary_turn("first-selection", first))
        second = self.main_turn()
        late = self.store.commit(self.auxiliary_turn("late-selection", first))
        intake = self.store.begin_batch("incoming", embed=False)
        message = intake.create(Feature(content="What was the selection?", feature_type=FeatureType.Dialogue))
        sibling = intake.create(Feature(content="Concurrent selection", feature_type=FeatureType.Thought))
        self.store.commit(intake)
        new = self.auxiliary_turn("fresh-selection", second)
        future = new.create(Entity(content="Future", aliases=["Eagle"], entity_class=EntityClass.Agent))
        fresh = self.store.commit(new)
        view = self.store.snapshot(capture=False)
        self.assertEqual(fresh.tick_id, message.tick_id)
        delayed = view.get(late.added_ids[0])
        self.assertEqual(delayed.tick_id, message.tick_id)
        self.assertEqual(delayed.logical_position, (first, 2))
        self.assertEqual(message.logical_position, (second, 0))
        self.assertEqual(view.get(fresh.added_ids[0]).logical_position, (second, 1))
        main_tick, step = message.logical_position
        self.assertFalse(delayed.is_beyond_frontier(main_tick, step))
        self.assertGreater(view.commit_order(delayed.id), view.commit_order(self.store.gwt_turns[second].knoxel_ids[0]))
        boundary = view.commit_order(message.id).sequence
        recall = RecallPolicy(current_event_ids=frozenset({message.id}), observer_entity_id=None,
                              event_evidence=False, through_sequence=boundary)
        result = asyncio.run(self.store.retrieve_experiences("selection", view=view, recall=recall))
        self.assertEqual(result.trace.through_sequence, boundary)
        self.assertIn(late.added_ids[0], result.trace.selected_ids)
        self.assertIn(sibling.id, result.trace.selected_ids)
        self.assertNotIn(message.id, result.trace.selected_ids)
        self.assertNotIn(fresh.added_ids[0], result.trace.selected_ids)
        episode = MemoryClusterRecord(content="A shared choice.", cluster_type=ClusterType.Topical, level=100)
        episode.metadata["participant_ids"] = [future.id]
        self.assertIn("Eagle", episode_search_text(view, episode, None))
        self.assertNotIn("Eagle", episode_search_text(view, episode, None, through_sequence=boundary))

    def test_discarded_proposal_and_unaccepted_branch_do_not_consume_turns(self) -> None:
        basis = self.main_turn()
        self.auxiliary_turn("abandoned", basis).discard()
        provisional = self.store.begin_batch("branch", embed=False)
        provisional.start_subtick(basis)
        provisional.create(Feature(content="Speculation", feature_type=FeatureType.Thought))
        self.store.commit(provisional)
        self.store = MemoryStore.load(self.path)
        receipt = self.store.commit(self.auxiliary_turn("accepted", basis))
        self.assertEqual(self.store.snapshot().get(receipt.added_ids[0]).sub_tick_id, 1)

    def test_invalid_or_ambiguous_basis_is_rejected(self) -> None:
        basis = self.main_turn()
        step = self.auxiliary_turn("step", basis)
        with self.assertRaisesRegex(ValueError, "only one auxiliary turn"):
            step.start_subtick(basis)
        with self.assertRaisesRegex(ValueError, "visible main basis"):
            self.auxiliary_turn("unknown", basis + 1)
