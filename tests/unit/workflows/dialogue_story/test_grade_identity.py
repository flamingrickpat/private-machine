"""Regrade Story from the original speakers' frozen identity evidence."""
from __future__ import annotations

import unittest
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from pm.bus.bus import BusSystem
from pm.bus.envelopes import new_envelope
from pm.host.application import Application
from pm.memory.bash_view import MemoryBashTarget
from pm.memory.store import MemoryStore
from pm.records.base import Provenance, RecordScope
from pm.records.cycle_state import PersonaConfig
from pm.records.enums import (
    EntityClass,
    FeatureType,
    InterlocusType,
    NarrativeTypes,
    SourceKind,
)
from pm.records.memory_records import Entity, Feature, Narrative, new_feature
from tests.unit.workflows.dialogue_story.test_grade_images import fitted_grade
from workflows.dialogue_story.host import StoryDialogue, grade_identity
from workflows.dialogue_story.quality import StoryGradeRequest
from workflows.dialogue_story.schemas import StoryRequest
from workflows.dialogue_story.standalone import MANIFEST
from workflows.main_cognition.schemas import ActionRequest, RequestShard, Stimulus
from workflows.public_speech.public_dialogue import ReplyEvidence
from workflows.public_speech.shard_context import capture_reply_window


class StoryGradeIdentityTests(unittest.TestCase):
    def test_story_uses_the_captured_partner_and_latest_self_image_on_regrade(self) -> None:
        store = MemoryStore(PersonaConfig(companion_name="Rill", user_name="Ari", character_card_story="Rill collects maps."))
        companion = store.store_knoxel(Entity(content="Rill", aliases=[], entity_class=EntityClass.Self))
        ari = store.store_knoxel(Entity(content="Ari", aliases=[], entity_class=EntityClass.Human))
        lark = store.store_knoxel(Entity(content="Lark", aliases=[], entity_class=EntityClass.AI))
        store.store_knoxel(Narrative(entity_id=companion.id, narrative_type=NarrativeTypes.SelfImage,
            content="I prefer new places.", last_refined_with_tick=2))
        store.store_knoxel(Narrative(entity_id=companion.id, narrative_type=NarrativeTypes.SelfImage,
            content="I never leave home.", last_refined_with_tick=1))
        store.store_knoxel(Narrative(entity_id=companion.id, narrative_type=NarrativeTypes.Relations,
            content="Ari and I play chess."))
        store.store_knoxel(Narrative(entity_id=ari.id, narrative_type=NarrativeTypes.PsychologicalAnalysis,
            content="Ari enjoys quiet."))
        store.store_knoxel(Narrative(entity_id=lark.id, narrative_type=NarrativeTypes.PsychologicalAnalysis,
            content="Lark enjoys travelling."))
        line = new_feature(store, "Where to?", FeatureType.Dialogue, source="Lark",
                           source_kind=SourceKind.Agent, interlocus=InterlocusType.Public)
        action = ActionRequest(partner_name="Lark", shards=[RequestShard(name="self")],
                               stimuli=[Stimulus(knoxel_id=line.id, text=line.content)])
        request = new_envelope("main_cog", "data", "action.request", "partner-grade",
                               action.payload(), target="dialogue_story")
        with TemporaryDirectory() as folder:
            module = StoryDialogue("dialogue_story", Application(BusSystem(), []), None,
                working_target=MemoryBashTarget(store, "read"), workflow=MANIFEST, tools_factory=None,
                runtime_root=Path(folder), ghost=store)
            story = StoryRequest.model_validate(module.prepare_input([request]))
        assert story.identity is not None
        self.assertEqual([person.entity_id for person in story.identity.participants], [lark.id])
        self.assertIsNone(story.identity.participants[0].relationship)
        store.store_knoxel(Narrative(entity_id=lark.id, narrative_type=NarrativeTypes.PsychologicalAnalysis,
            content="Lark now avoids travelling.", last_refined_with_tick=3))
        saved = story.model_dump_json()  # pm-lint: allow PM007 -- recorded Story packet
        grade = StoryGradeRequest.capture(StoryRequest.model_validate_json(saved), "The mountains.")
        replay = StoryGradeRequest.model_validate_json(grade.model_dump_json())  # pm-lint: allow PM007 -- saved trial grade
        self.assertEqual(replay.snapshot(), grade.snapshot())
        frames = [turn.content.text for turn in fitted_grade(replay) if "Character being graded" in turn.content.text]
        self.assertEqual(len(frames), 1)
        self.assertEqual(frames[0].count("Rill collects maps."), 1)
        self.assertIn("I prefer new places.", frames[0])
        self.assertIn("Lark enjoys travelling.", frames[0])
        self.assertNotIn("Ari", frames[0])
        self.assertNotIn("I never leave home.", frames[0])
        self.assertNotIn("Lark now avoids travelling.", frames[0])

    def test_mixed_speakers_grant_only_their_own_scope_at_reply_time(self) -> None:
        store = MemoryStore(PersonaConfig(companion_name="Rill", user_name="Ari"))
        store.store_knoxel(Entity(content="Rill", aliases=[], entity_class=EntityClass.Self))
        ari = store.store_knoxel(Entity(content="Ari", aliases=[], entity_class=EntityClass.Human))
        lark = store.store_knoxel(Entity(content="Lark", aliases=[], entity_class=EntityClass.AI))
        one = RecordScope(reality_id=1)
        two = RecordScope(reality_id=2)
        earlier = datetime(2026, 1, 1)
        captured_at = datetime(2026, 1, 2)
        later = datetime(2026, 1, 3)
        stimuli: list[Stimulus] = []
        for speaker, scope in ((ari, one), (lark, two)):
            line = store.store_knoxel(Feature(content="Ready?", entity_id=speaker.id, scope=scope, causal=True,
                feature_type=FeatureType.Dialogue, interlocus=InterlocusType.Public,
                timestamp_world_begin=earlier, timestamp_world_end=earlier,
                provenance=Provenance(source_kind=SourceKind.Agent, source_ref=speaker.content)))
            stimuli.append(Stimulus(knoxel_id=line.id, text=line.content))
            store.store_knoxel(Narrative(entity_id=speaker.id, scope=scope, narrative_type=NarrativeTypes.PsychologicalAnalysis,
                content=f"Known to {speaker.content}.", timestamp_world_begin=earlier, timestamp_world_end=earlier))
        for scope, when in ((two, captured_at), (one, later)):
            store.store_knoxel(Narrative(entity_id=ari.id, scope=scope, narrative_type=NarrativeTypes.PsychologicalAnalysis,
                content="Other context.", timestamp_world_begin=when, timestamp_world_end=when))
        action = ActionRequest(partner_name="Ari", partner_entity_id=ari.id, stimuli=stimuli)
        view = store.snapshot()
        evidence = ReplyEvidence(view, captured_at, None, frozenset(), ())
        window = capture_reply_window(view, action, "Rill", "Ari", captured_at, None)
        frozen = grade_identity(action, evidence, window.request, "Rill collects maps.")
        self.assertEqual([(person.name, tuple(item.text for item in person.narratives)) for person in frozen.participants],
                         [("Ari", ("Known to Ari.",)), ("Lark", ("Known to Lark.",))])

    def test_old_grade_input_keeps_the_card_without_inventing_a_narrative(self) -> None:
        archive = StoryRequest(companion_name="Rill", partner_name="Ari", character_card_story="Rill likes maps.",
                               current_user_message="Where to?")
        grade = StoryGradeRequest.capture(archive, "The mountains.")
        frame = next(turn.content.text for turn in fitted_grade(grade) if "Character being graded" in turn.content.text)
        self.assertEqual(frame.count("Rill likes maps."), 1)
        self.assertNotIn("self-narrative", frame)
