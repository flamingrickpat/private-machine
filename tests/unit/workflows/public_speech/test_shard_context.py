"""The reply context comes from the workspace shards of the choosing cycle.

No model. The tests build real records in a real MemoryStore and a typed
action request with a self shard and a partner shard.
"""
from __future__ import annotations

from datetime import datetime, timedelta
import unittest

from pm.memory.store import MemoryStore
from pm.records.cycle_state import PersonaConfig
from pm.records.enums import EntityClass, FeatureType, InterlocusType, SourceKind
from pm import shard_constants, vclock
from pm.records.base import Provenance
from pm.records.memory_records import Entity, Feature, new_feature
from pm.records.workspace import SELF_SHARD, ShardKey, WorkspaceItem, WorkspaceShard
from workflows.main_cognition.schemas import ActionRequest, RequestShard, Stimulus
from workflows.public_speech.public_context import build_public_context
from workflows.public_speech.context_planning import PlannedContext
from workflows.public_speech.shard_context import capture_reply_window, exchange_thoughts, shard_context, shard_story


class ShardContextTests(unittest.TestCase):
    def setUp(self):
        self.ghost = MemoryStore(PersonaConfig(user_name="Uma", companion_name="Kit"))
        self.other = self.ghost.store_knoxel(Entity(content="Ollie", aliases=[], entity_class=EntityClass.AI))
        self.ghost.store_knoxel(Entity(content="Kit", aliases=[], entity_class=EntityClass.Self))
        self.line = new_feature(self.ghost, "Can I pitch a third ending?", FeatureType.Dialogue,
                                source="Ollie", source_kind=SourceKind.Agent)
        self.reply = self.ghost.store_knoxel(Feature(content="Only if it is a good one.",
            feature_type=FeatureType.Dialogue, causal=True, override_source="Kit", addressee_entity_id=self.other.id,
            interlocus=InterlocusType.Public, provenance=Provenance(source_kind=SourceKind.Self, source_ref="Kit")))
        self.thought = new_feature(self.ghost, "Ollie always wants the last word.", FeatureType.Thought, source="Kit")
        self.memory = new_feature(self.ghost, "Ollie once rewrote a whole chapter.", FeatureType.WorldEvent, source="Ollie")
        self.current = new_feature(self.ghost, "Everyone dies, but politely.", FeatureType.Dialogue,
                                   source="Ollie", source_kind=SourceKind.Agent)
        partner = ShardKey(kind="entity", ref=str(self.other.id))
        self.request = ActionRequest(
            content="Tell Ollie that the polite deaths are lazy.", group=partner,
            partner_entity_id=self.other.id, partner_name="Ollie",
            stimuli=[Stimulus(knoxel_id=self.current.id, text=self.current.content, entity_id=self.other.id)],
            shards=[RequestShard(name="self", shard=WorkspaceShard(key=SELF_SHARD, tail_ids=[self.thought.id])),
                    RequestShard(name="Ollie", shard=WorkspaceShard(
                        key=partner, items=[WorkspaceItem(record_id=self.memory.id)],
                        tail_ids=[self.line.id, self.reply.id]))])

    def plan(self) -> PlannedContext:
        view = self.ghost.snapshot()
        window = capture_reply_window(view, self.request, "Kit", "Uma", vclock.utcnow(), None)
        return shard_context(view, self.request, "Kit", window=window)

    def test_the_transcript_is_the_partner_tail_and_the_private_thoughts(self):
        planned = self.plan()
        self.assertEqual([(turn.speaker, turn.kind) for turn in planned.dialogue],
                         [("Ollie", "speech"), ("Kit", "speech"), ("Kit", "thought")])
        self.assertNotIn(self.current.id, [turn.knoxel_id for turn in planned.dialogue])

    def test_the_story_renders_the_shard_items_without_the_verbatim_lines(self):
        planned = self.plan()
        self.assertIn("Kit AND Ollie", planned.story)
        self.assertIn("in the story transcript", planned.story)
        self.assertIn("rewrote a whole chapter", planned.story)
        self.assertNotIn("third ending", planned.story)
        self.assertNotIn("[id", planned.story)
        self.request.shard_window = planned.shard_window
        self.assertIn("third ending", shard_story(self.ghost.snapshot(), self.request, "Kit"))

    def test_shard_speech_keeps_verbatim_words_and_excludes_a_workflow_voice(self) -> None:
        spoken = new_feature(self.ghost, "Stanza one.\n\n  Stanza two.", FeatureType.Dialogue, source="Ollie",
                             source_kind=SourceKind.Agent, interlocus=InterlocusType.Public)
        reviewer = new_feature(self.ghost, "This draft is inaccurate.", FeatureType.Dialogue, source="Ollie",
                               source_kind=SourceKind.Workflow, interlocus=InterlocusType.Public)
        self.request.shards[1].shard.tail_ids.extend((spoken.id, reviewer.id))
        planned = self.plan()
        selected = {turn.knoxel_id: turn.text for turn in planned.dialogue}
        self.assertEqual(selected[spoken.id], spoken.content)
        self.assertNotIn(reviewer.id, selected)

    def test_the_public_context_names_the_partner_and_keeps_the_shard_evidence(self):
        planned = self.plan()
        context = build_public_context(self.ghost, self.request, planned=planned)
        self.assertEqual((context.partner_name, context.user_name), ("Ollie", "Uma"))
        lanes = {item.knoxel_id: item.lane for item in context.evidence}
        self.assertEqual(lanes[self.memory.id], "shard:Ollie")
        self.assertEqual(lanes[self.thought.id], "shard:self")
        self.assertIn(self.current.id, lanes)
        self.assertEqual(context.shard_story, planned.story)

    def test_empty_history_stays_in_evidence_without_becoming_a_turn(self):
        for text in ("", " \t\r\n", "\u00a0\u2003"):
            for kind, shard in ((FeatureType.Dialogue, self.request.shards[1]),
                                (FeatureType.Thought, self.request.shards[0]),
                                (FeatureType.InnerMonologue, self.request.shards[0])):
                with self.subTest(text=text, kind=kind):
                    blank = new_feature(self.ghost, text, kind, source="Kit")
                    shard.shard.tail_ids.append(blank.id)
        before = self.ghost.snapshot().serialize_knoxels()
        planned = self.plan()
        self.assertEqual([turn.knoxel_id for turn in planned.dialogue],
                         [self.line.id, self.reply.id, self.thought.id])
        omitted = set(planned.trace.empty_transcript_ids)
        self.assertEqual(len(omitted), 9)
        self.assertTrue(omitted <= {item.knoxel_id for item in planned.evidence})
        self.assertEqual(planned.trace.transcript, 3)
        self.assertEqual(self.ghost.snapshot().serialize_knoxels(), before)
        context = build_public_context(self.ghost, self.request, planned=planned)
        self.assertTrue(omitted <= set(context.revisions))

    def test_empty_recent_thoughts_do_not_displace_the_last_useful_thought(self):
        for _ in range(shard_constants.DIALOGUE_THOUGHT_LIMIT + 1):
            blank = new_feature(self.ghost, " \n", FeatureType.Thought, source="Kit")
            self.request.shards[0].shard.tail_ids.append(blank.id)
        planned = self.plan()
        self.assertIn(self.thought.id, [turn.knoxel_id for turn in planned.dialogue])

    def test_missing_history_still_raises(self):
        self.request.shards[1].shard.tail_ids.append(999999)
        with self.assertRaises(KeyError):
            self.plan()

    def test_shard_evidence_keeps_the_selected_version_after_supersession(self):
        edit = self.memory.copy_for_edit()
        edit.content = "A later account of the chapter."
        batch = self.ghost.begin_batch("later-memory")
        successor = batch.replace(edit)
        self.ghost.commit(batch)
        self.assertNotIn(self.memory.id, self.ghost.snapshot().serialize_knoxels())
        planned = self.plan()
        evidence = next(item for item in planned.evidence if item.knoxel_id == self.memory.id)
        self.assertIn("rewrote a whole chapter", evidence.text)
        self.assertTrue(evidence.historical)
        self.assertNotIn(successor.id, [item.knoxel_id for item in planned.evidence])
        context = build_public_context(self.ghost, self.request, planned=planned)
        self.assertIn(self.memory.id, [item.knoxel_id for item in context.evidence])

    def test_an_empty_tail_still_gets_the_stored_public_lines(self) -> None:
        for shard, kind in ((self.request.shards[0], FeatureType.Thought),
                            (self.request.shards[1], FeatureType.Dialogue)):
            blank = new_feature(self.ghost, " \n", kind, source="Kit")
            shard.shard.tail_ids = [blank.id]
        planned = self.plan()
        self.assertEqual([turn.knoxel_id for turn in planned.dialogue], [self.line.id, self.reply.id])
        self.assertEqual(planned.trace.transcript, 2)
        self.assertEqual(len(planned.trace.empty_transcript_ids), 2)


class ExchangeThoughtTests(unittest.TestCase):
    """Only the thoughts of the recent exchange reach the reply transcript."""

    def feature(self, minute: int, kind: FeatureType, number: int) -> Feature:
        return Feature(id=number, content=f"line {number}", feature_type=kind,
                       timestamp_world_begin=datetime(2026, 10, 1) + timedelta(minutes=minute))

    def test_thoughts_older_than_the_oldest_dialogue_line_are_left_out(self):
        dialogue = [self.feature(100, FeatureType.Dialogue, 1)]
        thoughts = [self.feature(10, FeatureType.Thought, 2), self.feature(150, FeatureType.Thought, 3)]
        self.assertEqual([item.id for item in exchange_thoughts(dialogue, thoughts)], [3])

    def test_only_the_newest_thoughts_remain(self):
        dialogue = [self.feature(0, FeatureType.Dialogue, 1)]
        thoughts = [self.feature(minute, FeatureType.Thought, 10 + minute) for minute in range(1, 40)]
        kept = exchange_thoughts(dialogue, thoughts)
        self.assertEqual(len(kept), shard_constants.DIALOGUE_THOUGHT_LIMIT)
        self.assertEqual(kept[-1].id, 10 + 39)
        self.assertEqual([item.id for item in kept], sorted(item.id for item in kept))


if __name__ == "__main__":
    unittest.main()
