"""Exercise cycle evidence across real SQLite commits, without running a language model."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from pm.memory.store import MemoryStore
from pm.records.cognitive_records import Intention
from pm.records.cycle_records import StimulusGroup
from pm.records.cycle_state import CycleState, PersonaConfig
from pm.records.enums import FeatureType, IntentionType
from pm.records.global_workspace import GwtTurnRecord, ShardChange
from pm.records.memory_records import Feature
from pm.records.workspace import WorkspaceItem
from pm.tools.inspector.activity import GhostActivity
from pm.tools.inspector.flow import cycle_flow
from pm.tools.inspector.model import MemoryIndex
from pm.tools.inspector.relations import NeighborhoodQuery, neighborhood


class CycleFlowTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.database = Path(directory.name) / "ghost.db"
        self.store = MemoryStore(PersonaConfig(user_name="Jesse", companion_name="Spamuel"), checkpoint=self.database)
        anchor = self.store.embedding_index.anchor
        if anchor is not None:
            self.addCleanup(anchor.close)
        self.activity = GhostActivity(self.database)
        self.addCleanup(self.activity.close_profile)

    def test_revision_heads_are_historical_and_main_remains_the_default(self) -> None:
        first = self.store.begin_batch("open", new_tick=True, embed=False)
        goal = first.create(Intention(content="Make a cottage", entity_id=0, affective_valence=0.5,
                                      intention_type=IntentionType.WorldState))
        first.set_gwt(GwtTurnRecord(tick_id=first.tick_id, knoxel_ids=[goal.id]), CycleState(tick_id=first.tick_id))
        self.store.commit(first)
        initial = cycle_flow(self.activity, ())
        self.assertEqual(initial.cycles, (first.tick_id,))

        second = self.store.begin_batch("reconsider", new_tick=True, embed=False)
        changed = goal.copy_for_edit()
        changed.active = False
        changed.status = "deferred"
        successor = second.replace(changed)
        second.set_gwt(GwtTurnRecord(tick_id=second.tick_id, knoxel_ids=[successor.id]),
                       CycleState(tick_id=second.tick_id))
        self.store.commit(second)

        private = self.store.begin_batch("thought", new_tick=True, embed=False)
        thought = private.create(Feature(content="Rain", feature_type=FeatureType.Thought))
        private.set_gwt(GwtTurnRecord(tick_id=private.tick_id, slot_id="inner", knoxel_ids=[thought.id]),
                        CycleState(tick_id=private.tick_id))
        self.store.commit(private)
        self.store.save()

        before = self.database.read_bytes()
        historical = cycle_flow(self.activity, (first.tick_id,))
        self.assertEqual(next(n.status for n in historical.nodes if n.record_id == goal.id), "active")
        self.assertFalse(any(n.record_id == successor.id for n in historical.nodes))

        latest = cycle_flow(self.activity, ())
        self.assertEqual(latest.cycles, (second.tick_id,))
        self.assertEqual(next(n.status for n in latest.nodes if n.record_id == goal.id), "superseded")
        self.assertEqual(next(n.status for n in latest.nodes if n.record_id == successor.id), "deferred")
        self.assertTrue(any(e.source == f"k:{goal.id}" and e.target == f"k:{successor.id}"
                            and e.basis == "supersedes_id" and not e.inferred for e in latest.edges))
        self.assertFalse(any(e.label == "active" for e in latest.edges))
        combined = cycle_flow(self.activity, (second.tick_id, first.tick_id, private.tick_id))
        self.assertEqual(sum(n.record_id == goal.id for n in combined.nodes), 1)
        self.assertTrue(any(e.label == "active" and e.target == f"w:{first.tick_id}:Intentions" and e.inferred
                            for e in combined.edges))
        self.assertTrue(any(e.source == f"k:{thought.id}" and e.label == "broadcast" for e in combined.edges))
        index = MemoryIndex.open_checkpoint(self.database, raw=True)
        query = NeighborhoodQuery(record_id=successor.id, per_direction=32, excluded_fields=frozenset(),
                                  excluded_kinds=frozenset(), lineage=True)
        family = neighborhood(index, query)
        self.assertEqual(family.contents[goal.id].text, "Make a cottage")
        self.assertTrue(index.detail(goal.id).label.historical)
        self.assertFalse(index.detail(successor.id).label.historical)
        self.assertEqual(family.contents[successor.id].status, "deferred")
        self.assertEqual(len(family.edges), 1)
        self.assertEqual(family.edges[0].source_id, successor.id)
        self.assertEqual(family.edges[0].target_id, goal.id)
        self.assertEqual(before, self.database.read_bytes())

    def test_shard_and_stimulus_share_one_input_without_fabricating_a_selection(self) -> None:
        batch = self.store.begin_batch("signal", new_tick=True, embed=False)
        text = batch.create(Feature(content="Which door?", feature_type=FeatureType.Dialogue))
        item = WorkspaceItem(record_id=text.id, entered_tick=batch.tick_id, reason="Important question", tokens=3)
        state = CycleState(tick_id=batch.tick_id, stimulus_groups=[StimulusGroup(stimulus_ids=[text.id])])
        state.workspace.self_shard.items.append(item)
        turn = GwtTurnRecord(tick_id=batch.tick_id, knoxel_ids=[text.id], stimulus_ids=[text.id],
                             shard_changes=[ShardChange(entered=[item])])
        batch.set_gwt(turn, state)
        self.store.commit(batch)
        flow = cycle_flow(self.activity, ())
        self.assertEqual(sum(n.record_id == text.id for n in flow.nodes), 1)
        self.assertTrue(any(e.label == "entered" and "Important question" in e.basis for e in flow.edges))
        self.assertTrue(any(e.label == "claimed" for e in flow.edges))
        self.assertFalse(any(e.label == "decision record" for e in flow.edges))
        self.assertFalse(any(n.span_id for n in flow.nodes))
        with self.assertRaisesRegex(KeyError, "No recorded profiler span"):
            cycle_flow(self.activity, (), "call:missing")

    def test_published_reply_uses_the_commit_receipt_and_does_not_leak_into_previous_tick(self) -> None:
        first = self.store.begin_batch("question", new_tick=True, embed=False)
        question = first.create(Feature(content="Which door?", feature_type=FeatureType.Dialogue))
        first.set_gwt(GwtTurnRecord(tick_id=first.tick_id, knoxel_ids=[question.id]), CycleState(tick_id=first.tick_id))
        self.store.commit(first)
        next_turn = self.store.begin_batch("answer", new_tick=True, embed=False)
        reply = next_turn.create(Feature(content="Birch", feature_type=FeatureType.Dialogue))
        next_turn.set_lifecycle(question.id, exchange_status="resolved", public_reply_id=reply.id)
        next_turn.set_lifecycle(reply.id, publication_status="published")
        next_turn.set_gwt(GwtTurnRecord(tick_id=next_turn.tick_id, knoxel_ids=[question.id, reply.id]),
                          CycleState(tick_id=next_turn.tick_id))
        self.store.commit(next_turn)
        historical = cycle_flow(self.activity, (first.tick_id,))
        self.assertFalse(any(n.status == "published" for n in historical.nodes))
        self.assertFalse(any(e.label == "public reply" for e in historical.edges))
        latest = cycle_flow(self.activity, ())
        self.assertEqual(next(n.status for n in latest.nodes if n.record_id == reply.id), "published")
        self.assertTrue(any(e.source == f"k:{question.id}" and e.target == f"k:{reply.id}" and e.label == "public reply"
                            and not e.inferred for e in latest.edges))
