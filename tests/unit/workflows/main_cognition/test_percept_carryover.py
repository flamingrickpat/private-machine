"""A fresh percept gets one selection opportunity before the carryover limit."""

import unittest

from pm.constants import CSM_CAPACITY
from pm.context_render.story import RecordView
from pm.records.cycle_records import StimulusGroup
from pm.records.situational_model import SituationalItem
from pm.records.workspace import SELF_SHARD, ShardKey
from workflows.main_cognition.cycle_work import CycleRequest, CycleWork
from workflows.main_cognition.host import remap_pending
from workflows.main_cognition.phases.attention import select
from workflows.main_cognition.phases.structure_binder import BINDER, BinderInput
from workflows.main_cognition.phases.structures import structure_candidates
from workflows.main_cognition.schemas import (
    RatedStructure,
    ShardRatings,
    Stimulus,
    StructureDraft,
)


class PerceptCarryoverTests(unittest.TestCase):
    def setUp(self) -> None:
        self.partner = ShardKey(kind="entity", ref="1")
        self.other = ShardKey(kind="entity", ref="3")
        request = CycleRequest(self_entity_id=2, user_entity_id=1)
        request.entity_names = {1: "Jesse", 3: "Frank"}
        work = self.work = CycleWork(request=request)
        for key in (self.partner, self.other):
            work.state.stimulus_groups.append(StimulusGroup(key=key))
            work.state.workspace.ensure_shard(key)
        for record_id in range(1, CSM_CAPACITY + 1):
            work.records[record_id] = RecordView(record_id=record_id, kind="Memory", record_class="MemoryClusterRecord",
                                                 content=f"Earlier event {record_id}")
            work.state.csm.items[record_id] = SituationalItem(record_id=record_id, activation=0.8)
        self.fresh = work.allocate_pending_id()
        work.records[self.fresh] = RecordView(record_id=self.fresh, kind="CodeletPercept", record_class="CodeletPercept",
                                              source="BoredomThresholdCross", content="Jesse may want a change.")
        work.state.csm.items[self.fresh] = SituationalItem(record_id=self.fresh, activation=0.5513,
                                                           salience=0.5, valence=0.1, shard_hint=self.partner)

    def test_selected_percept_keeps_its_shard_and_entry_activation_after_pruning(self) -> None:
        work = self.work
        self.assertIn(self.fresh, structure_candidates(work))
        members = [self.fresh, 1]
        request = BinderInput.from_cycle(work, members)
        self.assertEqual({row.record_id for row in request.members}, set(members))
        structure = StructureDraft(record_id=work.allocate_pending_id(), builder=BINDER, kind="binding",
                                   record_ids=members, target_shard=self.other)
        work.structures.structures.append(structure)
        work.state.structure_ids = [structure.record_id]
        winner = RatedStructure(structure_id=structure.record_id, rating=0.9, score=0.9, won=True)
        ratings = [ShardRatings(key=key, ratings=[winner]) for key in (SELF_SHARD, self.partner, self.other)]
        work.attention.changes = select(work, ratings, {})  # pm-lint: allow PM005 -- no per-record focus bonuses
        workspace = work.state.workspace
        entered = [item for item in workspace.shard(self.partner).items if item.record_id == self.fresh]
        self.assertEqual(len(entered), 1)
        self.assertEqual(entered[0].activation_at_entry, 0.5513)
        self.assertEqual(entered[0].structure_id, structure.record_id)
        self.assertNotIn(self.fresh, workspace.shard(self.other).item_ids())
        self.assertNotIn(self.fresh, workspace.self_shard.item_ids())
        self.assertEqual(len(work.state.csm.items), CSM_CAPACITY)
        self.assertNotIn(self.fresh, work.state.csm.items)
        self.assertIn(self.fresh, structure.record_ids)
        self.assertTrue(set(structure.record_ids) <= work.records.keys())
        percept_id, structure_id = CSM_CAPACITY + 1, CSM_CAPACITY + 2
        remap_pending(work, {self.fresh: percept_id, structure.record_id: structure_id})  # pm-lint: allow PM005 -- host ID allocation
        self.assertIn(percept_id, workspace.shard(self.partner).item_ids())
        self.assertEqual(work.records[percept_id].record_id, percept_id)
        self.assertEqual(work.state.structure_ids, [structure_id])
        self.assertNotIn(percept_id, work.state.csm.items)

    def test_no_winners_still_enforces_capacity_and_protects_the_current_stimulus(self) -> None:
        work = self.work
        work.request.stimuli.append(Stimulus(knoxel_id=1, entity_id=1, text="Hello"))
        work.state.stimulus_groups[0].stimulus_ids.append(1)
        work.state.csm.items[1].activation = 0.01
        self.assertNotIn(1, structure_candidates(work))
        select(work, [], {})  # pm-lint: allow PM005 -- no per-record focus bonuses
        self.assertEqual(len(work.state.csm.items), CSM_CAPACITY)
        self.assertIn(1, work.state.csm.items)
        self.assertNotIn(self.fresh, work.state.csm.items)
