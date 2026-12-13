"""Reply context planning against a real MemoryStore, without embeddings.

The planner uses its lexical score for these inputs. Spoken lines and private
history keep their source IDs and their prompt roles through final Story fitting.
"""
from __future__ import annotations

import asyncio
from datetime import timedelta
import unittest

from pm.memory.store import MemoryStore
from pm.context_render.turns import Role
from pm.context_render.window import ShardContextRequest
from pm.records.base import RecordBase
from pm.records.cycle_state import PersonaConfig
from pm.records.enums import EntityClass, FeatureType, InterlocusType, SourceKind
from pm.records.memory_records import Entity, new_feature
from workflows.dialogue_story.context import select_story_prompt
from workflows.dialogue_story.schemas import StoryRequest
from workflows.dialogue_story.steps import load_prompts
from workflows.main_cognition.schemas import ActionRequest, Stimulus
from workflows.public_speech.context_planning import FocusInput, PlannedContext, plan_reply_context
from workflows.public_speech.public_context import PublicContext, build_public_context


class ContextPlanningTests(unittest.TestCase):
    def setUp(self) -> None:
        self.ghost = MemoryStore(PersonaConfig(user_name="Jesse", companion_name="Spamuel"))
        self.older = self.say("my plant has one dark leaf")
        self.reply = self.say("then the leaf is filing a complaint", source="Spamuel")
        self.thought = self.say("he always comes back to the plant", source="Spamuel", kind=FeatureType.Thought)
        self.current = self.say("is the plant going to be ok?")

    def say(self, text: str, source: str = "Jesse", kind: FeatureType = FeatureType.Dialogue) -> RecordBase:
        return new_feature(self.ghost, text, kind, source=source)

    def plan(self, required_ids: tuple[int, ...] = ()) -> PlannedContext:
        focus = FocusInput(current_message=self.current.content, exclude_ids=[self.current.id],
                           current_ids=(self.current.id,), required_ids=list(required_ids))
        return asyncio.run(plan_reply_context(self.ghost.snapshot(), "story", focus))

    def test_scoped_retrieval_cannot_reintroduce_an_alternative_or_another_mind(self) -> None:
        proposal = new_feature(self.ghost, "A rejected interpretation of the leaf.", FeatureType.Thought,
            source="Spamuel", metadata={"inquiry_alternative": True})
        foreign = new_feature(self.ghost, "Frank's private interpretation.", FeatureType.InnerMonologue,
            source="Frank", source_kind=SourceKind.Agent)
        audience = ShardContextRequest(companion_name="Spamuel", user_name="Jesse", main_tick=None,
                                       as_of_utc=foreign.timestamp_world_begin + timedelta(seconds=1))
        focus = FocusInput(current_message=self.current.content, exclude_ids=[self.current.id],
                           current_ids=(self.current.id,), audience=audience)
        planned = asyncio.run(plan_reply_context(self.ghost.snapshot(), "story", focus))
        assert planned.temporal_history is not None
        retained = {item.record_id for item in planned.temporal_history.items}
        retained.update(item.knoxel_id for item in planned.evidence)
        self.assertIn(self.thought.id, retained)
        self.assertTrue(retained.isdisjoint({proposal.id, foreign.id}))

    def test_story_window_keeps_spoken_dialogue_and_private_thought_in_their_roles(self) -> None:
        planned = self.plan()
        self.assertEqual([(turn.speaker, turn.kind) for turn in planned.dialogue],
                         [("Jesse", "speech"), ("Spamuel", "speech")])
        self.assertNotIn(self.current.id, [turn.knoxel_id for turn in planned.dialogue])
        self.assertEqual(planned.trace.semantic.status, "disabled")
        context = PublicContext(companion_name="Spamuel", user_name="Jesse", temporal_history=planned.temporal_history)
        story = StoryRequest(companion_name="Spamuel", partner_name="Jesse", character_card_story="Spamuel.",
            prior_dialogue=planned.dialogue, current_user_message=self.current.content, current_message_id=self.current.id,
            input_budget_tokens=12000, public_context=context)
        selected = select_story_prompt(story, load_prompts())
        transcript = "\n".join(turn.content.text for turn in selected.selection.turns if turn.role is Role.Assistant)
        artifacts = "\n".join(turn.content.text for turn in selected.selection.turns if turn.role is Role.User)
        self.assertIn(self.reply.content, transcript)
        self.assertIn(self.thought.content, artifacts)
        self.assertNotIn(self.thought.content, transcript)

    def test_workspace_targets_reach_the_focus_lane_and_the_public_context(self) -> None:
        fact = new_feature(self.ghost, "Jesse waters the plant on Sundays", FeatureType.WorldEvent, source="Jesse")
        planned = self.plan(required_ids=(fact.id,))
        self.assertEqual([(item.knoxel_id, item.lane) for item in planned.evidence], [(fact.id, "focus")])
        context = build_public_context(self.ghost, ActionRequest(stimuli=[Stimulus(knoxel_id=self.current.id)]), planned=planned)
        lanes = {item.knoxel_id: item.lane for item in context.evidence}
        self.assertEqual(lanes[fact.id], "focus")
        self.assertIn(self.current.id, lanes)
        assert context.plan is not None
        self.assertEqual(context.plan.plan, "story")

    def test_only_public_entity_words_enter_recent_and_temporal_transcripts(self) -> None:
        jesse = self.ghost.store_knoxel(Entity(content="Jesse", entity_class=EntityClass.Human, aliases=[]))
        migrated = new_feature(self.ghost, "first line\n  second line", FeatureType.Dialogue, source="Jesse",
            entity_id=jesse.id, source_kind=SourceKind.Migration, interlocus=InterlocusType.Public)
        private = new_feature(self.ghost, "secret draft", FeatureType.Dialogue, source="Jesse",
                              interlocus=InterlocusType.PrivateInternal)
        reviewer = new_feature(self.ghost, "review finding", FeatureType.Dialogue, source="Jesse",
                               source_kind=SourceKind.Workflow, interlocus=InterlocusType.Public)
        mislabeled = new_feature(self.ghost, "generated paraphrase", FeatureType.WorldEvent, source="Jesse",
                                 metadata={"memory_kind": "utterance"})
        planned = self.plan(required_ids=(private.id, reviewer.id, mislabeled.id, migrated.id))
        selected = {row.knoxel_id: row.text for row in planned.dialogue}
        self.assertEqual(selected[migrated.id], migrated.content)
        for record in (private, reviewer, mislabeled):
            self.assertNotIn(record.id, selected)
        assert planned.temporal_history is not None
        temporal = {row.record_id: row for row in planned.temporal_history.items}
        self.assertTrue(temporal[migrated.id].public_utterance)
        self.assertFalse(temporal[private.id].public_utterance)
        self.assertFalse(temporal[reviewer.id].public_utterance)
        story = StoryRequest(companion_name="Spamuel", partner_name="Jesse", character_card_story="Dry.",
            current_user_message=self.current.content, current_message_id=self.current.id, input_budget_tokens=12000,
            public_context=PublicContext(companion_name="Spamuel", user_name="Jesse", temporal_history=planned.temporal_history))
        rendered = select_story_prompt(story, load_prompts())
        speech = "\n".join(turn.content.text for turn in rendered.selection.turns if turn.role is Role.Assistant)
        self.assertIn(migrated.content, speech)
        self.assertNotIn(private.content, speech)
        self.assertNotIn(reviewer.content, speech)
        self.assertNotIn(mislabeled.content, speech)

    def test_empty_history_does_not_enter_the_standalone_transcript(self) -> None:
        blanks = [self.say(text, source="Spamuel", kind=kind).id
                  for text in ("", " \t\r\n", "\u00a0\u2003")
                  for kind in (FeatureType.Dialogue, FeatureType.Thought, FeatureType.InnerMonologue)]
        planned = self.plan()
        self.assertEqual([turn.knoxel_id for turn in planned.dialogue],
                         [self.older.id, self.reply.id])
        self.assertTrue(set(blanks).isdisjoint(turn.knoxel_id for turn in planned.dialogue))
        self.assertTrue(all(turn.text.strip() for turn in planned.dialogue))


if __name__ == "__main__":
    unittest.main()
