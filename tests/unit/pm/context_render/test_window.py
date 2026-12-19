"""Deterministic window selection through real memory commits and read grants."""
from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
import tempfile
import unittest

from pm.context_render.budget import RequiredContextTooLarge
from pm.context_render.recent_experience import recent_experience
from pm.context_render.tokens import text_tokens
from pm.context_render.window import (
    ShardContextCandidates, ShardContextRequest, ShardContextWindow,
    capture_shard_context, private_thought_text, public_line,
)
from pm.memory.store import MemoryStore
from pm.records.base import Provenance, RecordScope
from pm.records.cycle_state import PersonaConfig
from pm.records.enums import EntityClass, FeatureType, FrameEnum, InterlocusType, SourceKind
from pm.records.memory_records import Entity, Feature, RealityRecord


NOW = datetime(2026, 6, 8, 22, 7)


class ShardWindowTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "ghost.db"
        self.store = MemoryStore(PersonaConfig(user_name="Jesse", companion_name="Spamuel"), checkpoint=self.path)
        people = self.store.begin_batch("people")
        self.spamuel = people.create(Entity(content="Spamuel", aliases=[], entity_class=EntityClass.Self)).id
        self.jesse = people.create(Entity(content="Jesse", aliases=[], entity_class=EntityClass.Human)).id
        self.frank = people.create(Entity(content="Frank", aliases=[], entity_class=EntityClass.Agent)).id
        self.store.commit(people)
        self.shared = ShardContextRequest(companion_name="Spamuel", user_name="Jesse", as_of_utc=NOW, main_tick=None)
        self.direct = ShardContextRequest(companion_name="Spamuel", user_name="Jesse", as_of_utc=NOW, main_tick=None,
                                          partner_entity_id=self.jesse, native_entity=True)

    def spoken(self, speaker: int, words: str, *, listener: int = 0, when: datetime = NOW,
               origin: SourceKind | None = None, scope: RecordScope = RecordScope(),
               visibility: InterlocusType = InterlocusType.Public) -> int:
        """Commit a dated line from a known participant."""
        if origin is None:
            origin = SourceKind.Self if speaker == self.spamuel else SourceKind.User
        line = Feature(content=words, feature_type=FeatureType.Dialogue, causal=True, scope=scope,
                       provenance=Provenance(source_kind=origin), entity_id=speaker, addressee_entity_id=listener,
                       interlocus=visibility, timestamp_world_begin=when)
        return self.store.store_knoxel(line).id

    def test_multiple_speakers_and_listeners_and_repeated_words(self) -> None:
        first = self.spoken(self.jesse, "hi")
        late = self.spoken(self.spamuel, "hey", listener=self.frank)
        early = self.spoken(self.frank, "from a minute ago", when=NOW - timedelta(minutes=1))
        second = self.spoken(self.jesse, "hi")
        last = self.spoken(self.spamuel, "hey", listener=self.jesse)
        private = self.spoken(self.frank, "to Jesse only", listener=self.jesse)
        view = self.store.snapshot()
        window = capture_shard_context(view, self.shared)
        self.assertEqual(window.source_ids, (early, first, late, second, last, private))
        rendered = window.render()
        self.assertEqual(rendered.count("Jesse to Spamuel: hi"), 2)
        self.assertIn("Spamuel to Jesse: hey", rendered)
        self.assertIn("Spamuel to Frank: hey", rendered)
        self.assertIn("Frank to Jesse:", rendered)
        direct = capture_shard_context(view, self.direct)
        self.assertEqual(direct.source_ids, (first, second, last))
        self.assertEqual(direct.render(), window.for_partner(self.jesse).render())
        self.assertNotIn(" to ", direct.render())
        self.assertNotIn(self.frank, direct.source_revisions())
        self.assertIn("Jesse to Spamuel: hi", direct.addressed().fitted(160, 200).render())
        self.assertEqual(capture_shard_context(view, ShardContextRequest(
            companion_name="Spamuel", user_name="Jesse", as_of_utc=NOW, main_tick=None,
            partner_entity_id=self.frank)).source_ids, (early, late))
        unresolved = ShardContextRequest(companion_name="Spamuel", user_name="Jesse", as_of_utc=NOW, main_tick=None,
                                         partner_name="Visitor")
        self.assertFalse(capture_shard_context(view, unresolved).dialogue)

    def test_passive_activity_shares_four_places_and_keeps_disclosure_under_pressure(self) -> None:
        batch = self.store.begin_batch("private", embed=False)
        thought = batch.create(Feature(
            content="I keep wondering. " * 900, feature_type=FeatureType.InnerMonologue,
            entity_id=self.spamuel, provenance=Provenance(source_kind=SourceKind.Self),
            timestamp_world_begin=NOW - timedelta(minutes=1),
            metadata={"loop": "inquiry", "disclosure": {"mode": "withhold"}},  # pm-lint: allow PM005 -- saved disclosure
        ))
        self.store.commit(batch)
        self.spoken(self.jesse, "Old line")
        self.spoken(self.frank, "Older remark")
        winners = [self.spoken(self.jesse, "How are you? " * 900),
                   self.spoken(self.spamuel, "At the lake.", listener=self.frank),
                   self.spoken(self.frank, "Thanks!")]
        self.spoken(self.frank, "Still in the future", when=NOW + timedelta(seconds=1))
        view = self.store.snapshot()
        update = recent_experience(view, self.shared)
        self.assertEqual(update.record_ids, (thought.id, *winners))
        self.assertLessEqual(text_tokens(update.text), 512)
        self.assertIn("would not want to say it out loud", update.text)
        self.assertIn("omitted", update.text)
        self.assertIn("Jesse to Spamuel", update.text)
        self.assertIn("Spamuel to Frank", update.text)
        self.assertNotIn("Still in the future", update.text)
        self.assertEqual(recent_experience(view, self.shared, excluded_ids=update.record_ids).text, "")

    def test_inner_activity_excludes_its_own_thoughts_and_respects_the_grant(self) -> None:
        batch = self.store.begin_batch("reflection", embed=False)
        body = batch.create(Feature(content="At the lake.", feature_type=FeatureType.WorldEvent,
                                    timestamp_world_begin=NOW - timedelta(seconds=2)))
        batch.create(Feature(content="My own thought.", feature_type=FeatureType.InnerMonologue,
            entity_id=self.spamuel, provenance=Provenance(source_kind=SourceKind.Self),
            timestamp_world_begin=NOW, metadata={"loop": "inner"}))  # pm-lint: allow PM005 -- saved operation
        self.store.commit(batch)
        heard = self.spoken(self.jesse, "Tell me about the afternoon.")
        self.spoken(self.frank, "In another chat.")
        duplicate = self.spoken(self.jesse, "Already in focus.")
        frozen = self.store.snapshot()
        self.spoken(self.jesse, "Outside the snapshot.")
        update = recent_experience(frozen, self.direct, include_thoughts=False,
            body_summary=body.content, body_record_id=body.id, excluded_ids=(duplicate,))
        self.assertEqual(update.record_ids, (body.id, heard))
        self.assertIn("At the lake.", update.text)
        self.assertNotIn("My own thought.", update.text)
        self.assertNotIn("In another chat.", update.text)
        self.assertNotIn("Already in focus.", update.text)
        self.assertNotIn("Outside the snapshot.", update.text)

    def test_listener_only_change_and_imported_history(self) -> None:
        legacy = self.spoken(self.spamuel, "an old reply", origin=SourceKind.Migration)
        user = self.spoken(self.spamuel, "same", listener=self.jesse)
        self.spoken(self.spamuel, "same", listener=self.frank)
        view = self.store.snapshot()
        rendered = capture_shard_context(view, self.shared).render()
        self.assertIn("Spamuel to unknown listener: an old reply", rendered)
        self.assertIn("Spamuel to Jesse: same", rendered)
        self.assertIn("Spamuel to Frank: same", rendered)
        self.assertEqual(capture_shard_context(view, self.direct).source_ids, (legacy, user))

    def test_pinned_capture_and_replacement_use_their_own_versions(self) -> None:
        original = self.spoken(self.jesse, "first")
        previous = self.store.snapshot()
        stored = previous.get(original)
        assert isinstance(stored, Feature)
        update = self.store.begin_batch("edit")
        replacement = stored.copy_for_edit()
        replacement.content = "revised"
        update.replace(replacement)
        self.store.commit(update)
        current = self.store.snapshot()
        request = ShardContextRequest(companion_name="Spamuel", user_name="Jesse",
                                      as_of_utc=max(NOW, replacement.timestamp_world_begin), main_tick=None)
        self.assertEqual(capture_shard_context(previous, request).source_ids, (original,))
        self.assertEqual(capture_shard_context(current, request).source_ids, (replacement.id,))
        self.assertIsNone(public_line(current, stored, request))

    def test_scope_acceptance_and_world_time_precede_fitting(self) -> None:
        common = self.spoken(self.jesse, "here")
        world = self.store.store_knoxel(RealityRecord(content="Another world"))
        other_scope = RecordScope(reality_id=world.id)
        other = self.spoken(self.jesse, "elsewhere", scope=other_scope)
        self.spoken(self.jesse, "meta", scope=RecordScope(frame=FrameEnum.Meta))
        self.spoken(self.jesse, "later", when=NOW + timedelta(seconds=1))
        self.spoken(self.jesse, "private", visibility=InterlocusType.PrivateInternal)
        self.spoken(self.jesse, "workflow summary", origin=SourceKind.Workflow)
        self.store.store_knoxel(Feature(content="pending", feature_type=FeatureType.Dialogue, causal=True,
            timestamp_world_begin=NOW, entity_id=self.spamuel, metadata={"publication_status": "pending"}))  # pm-lint: allow PM005 -- persisted publication fields
        self.store.store_knoxel(Feature(content="speaker mismatch", feature_type=FeatureType.Dialogue, causal=True,
            timestamp_world_begin=NOW, entity_id=self.frank, override_source="Jesse"))
        previous = self.store.snapshot()
        current = self.spoken(self.jesse, "do this")
        acknowledgment = self.spoken(self.spamuel, "on it", listener=self.jesse)
        self.spoken(self.jesse, "a different question")
        self.assertEqual(capture_shard_context(previous, self.shared).source_ids, (common,))
        view = self.store.snapshot()
        task = ShardContextRequest(companion_name="Spamuel", user_name="Jesse", as_of_utc=NOW,
            partner_entity_id=self.jesse, main_tick=5, dialogue_before_id=current,
            dialogue_after_ids=frozenset({acknowledgment, current}), excluded_ids=frozenset({current}))
        self.assertEqual(capture_shard_context(view, task).source_ids, (common, acknowledgment))
        historical = ShardContextRequest(companion_name="Spamuel", user_name="Jesse", as_of_utc=NOW,
            main_tick=None, scopes=(RecordScope(), other_scope),
            before_creation=view.get(current).timestamp_creation)
        self.assertEqual(capture_shard_context(view, historical).source_ids, (common, other))
        restricted = self.store.snapshot([self.jesse, self.spamuel, common])
        self.assertEqual(capture_shard_context(restricted, self.shared).source_ids, (common,))

    def test_commit_boundary_and_private_disclosure_follow_own_inner_operations(self) -> None:
        batch = self.store.begin_batch("inner")
        candid = batch.create(Feature(content="I counted blocks.", feature_type=FeatureType.InnerMonologue,
            provenance=Provenance(source_kind=SourceKind.Self), entity_id=self.spamuel,
            timestamp_world_begin=NOW - timedelta(days=2),
            metadata={"loop": "inner", "disclosure": {"mode": "candid", "shareable_summary": "I wanted to help."}}))  # pm-lint: allow PM005 -- persisted inner fields
        continuing = batch.create(Feature(content="Perhaps the view matters.", feature_type=FeatureType.InnerMonologue,
            provenance=Provenance(source_kind=SourceKind.Self), entity_id=self.spamuel, timestamp_world_begin=NOW,
            metadata={"loop": "inquiry", "inquiry_step": {"outcome": "continue"}}))  # pm-lint: allow PM005 -- persisted inquiry fields
        withheld = batch.create(Feature(content="I was so embarrassed.", feature_type=FeatureType.InnerMonologue,
            provenance=Provenance(source_kind=SourceKind.Self), entity_id=self.spamuel, timestamp_world_begin=NOW,
            metadata={"loop": "inquiry", "disclosure": {"mode": "withhold", "reason": "for my eyes only",  # pm-lint: allow PM005 -- persisted disclosure fields
                                                        "shareable_summary": "do not use"}}))
        batch.create(Feature(content="an unchosen alternative", feature_type=FeatureType.Thought,
            provenance=Provenance(source_kind=SourceKind.Self), entity_id=self.spamuel, timestamp_world_begin=NOW,
            metadata={"loop": "inquiry"}))  # pm-lint: allow PM005 -- persisted inquiry fields
        batch.create(Feature(content="someone else's thought", feature_type=FeatureType.InnerMonologue,
            provenance=Provenance(source_kind=SourceKind.Self), entity_id=self.frank, timestamp_world_begin=NOW,
            metadata={"loop": "inquiry"}))  # pm-lint: allow PM005 -- persisted inquiry fields
        self.assertFalse(capture_shard_context(batch.view(), self.shared).thoughts)
        historical = batch.create(Feature(content="Older private observation", feature_type=FeatureType.InnerMonologue,
            provenance=Provenance(source_kind=SourceKind.Self), entity_id=self.spamuel, timestamp_world_begin=NOW,
            metadata={"disclosure": {"mode": "withhold"}}))  # pm-lint: allow PM005 -- saved disclosure without loop
        self.store.commit(batch)
        self.assertIn("would not want to say it out loud", private_thought_text(historical, "Spamuel"))
        self.spoken(self.jesse, "what are you thinking?")
        view = MemoryStore.from_checkpoint(self.path, raw=True).snapshot()
        for request in (self.shared, self.direct):
            window = capture_shard_context(view, request)
            self.assertEqual(window.receipt().thought_ids, (candid.id, continuing.id, withheld.id))
            self.assertEqual([thought.mode for thought in window.thoughts], ["candid", "continuing", "withhold"])
            text = window.render_thoughts()
            self.assertIn("2 d earlier", text)
            self.assertIn("I wanted to help.", text)
            self.assertIn("without deciding", text)
            self.assertIn("would not want to say it out loud", text)
            self.assertIn(withheld.content, text)
            self.assertNotIn("do not use", text)
            self.assertNotIn("for my eyes only", text)
            self.assertIn(private_thought_text(withheld, "Spamuel"), text)
            self.assertEqual(ShardContextWindow.model_validate_json(window.model_dump_json()), window)  # pm-lint: allow PM007 -- archived request round trip
            self.assertNotIn(withheld.content, window.receipt().model_dump_json())  # pm-lint: allow PM007 -- inspect serialized diagnostic receipt

    def test_complete_suffix_separate_budgets_and_oversized_excerpts(self) -> None:
        for index in range(18):
            self.spoken(self.jesse, f"{index} " + ("blocks " * 200))
        view = self.store.snapshot()
        shared = ShardContextCandidates.read(view, self.shared).capture()
        direct = capture_shard_context(view, self.direct)
        self.assertGreater(len(direct.dialogue), len(shared.dialogue))
        self.assertEqual(direct.source_ids[-len(shared.dialogue):], shared.source_ids)
        self.assertLessEqual(shared.dialogue_tokens, 2_000)
        self.assertLessEqual(direct.dialogue_tokens, 6_000)
        newest = self.spoken(self.jesse, "Can we " + "talk " * 2_500 + "now?")
        mind = self.store.store_knoxel(Feature(content="I want " + "to think " * 1_000 + "again.",
            feature_type=FeatureType.InnerMonologue, provenance=Provenance(source_kind=SourceKind.Self),
            entity_id=self.spamuel, timestamp_world_begin=NOW,
            metadata={"loop": "inner", "disclosure": {"mode": "withhold"}}))  # pm-lint: allow PM005 -- persisted disclosure fields
        window = capture_shard_context(self.store.snapshot(), self.shared)
        self.assertEqual(window.source_ids, (newest, mind.id))
        self.assertEqual(window.receipt().excerpted_ids, (newest, mind.id))
        self.assertEqual(window.omitted_dialogue, 18)
        self.assertLessEqual(text_tokens(window.render_dialogue()), 2_000)
        self.assertLessEqual(text_tokens(window.render_thoughts()), 1_000)
        tight = window.fitted(96, 128)
        self.assertEqual(tight.source_ids, window.source_ids)
        self.assertIn("Jesse: Can we", tight.render())
        self.assertIn("would not want to say it out loud", tight.render())
        self.assertIn("source characters omitted", tight.render())
        self.assertLessEqual(tight.thought_tokens, 128)
        self.assertLessEqual(tight.dialogue_tokens, 96)
        with self.assertRaises(RequiredContextTooLarge):
            window.fitted(1, 1)
