"""The opening director frame uses selected, enduring records from the real store."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from pm.bus.bus import BusSystem
from pm.bus.envelopes import new_envelope
from pm.host.application import Application
from pm.memory.bash_view import MemoryBashTarget
from pm.memory.evidence import EvidenceItem
from pm.memory.store import MemoryStore
from pm.records.cycle_state import PersonaConfig
from pm.records.enums import EntityClass, FeatureType, InterlocusType, NarrativeTypes, SourceKind
from pm.records.memory_records import DeclarativeFactRecord, Entity, Narrative, SemanticRecord, new_feature
from pm.records.taxonomy import RecordStatus
from workflows.dialogue_story.guidance import opening_reference_ids
from workflows.dialogue_story.host import StoryDialogue
from workflows.dialogue_story.schemas import StoryRequest
from workflows.dialogue_story.standalone import MANIFEST
from workflows.dialogue_story.steps import build_story_messages, load_prompts
from workflows.main_cognition.schemas import ActionRequest, Stimulus


class OpeningReferenceTests(unittest.TestCase):
    def test_self_narrative_and_enduring_facts_survive_without_promoting_live_or_retracted_claims(self) -> None:
        store = MemoryStore(PersonaConfig(companion_name="Rill", user_name="Ari"))
        companion = store.store_knoxel(Entity(content="Rill", aliases=[], entity_class=EntityClass.AI))
        partner = store.store_knoxel(Entity(content="Ari", aliases=[], entity_class=EntityClass.Human))
        own = store.store_knoxel(Narrative(content="I enjoy keeping old maps.", entity_id=companion.id,
                                           narrative_type=NarrativeTypes.SelfImage))
        other = store.store_knoxel(Narrative(content="Ari enjoys the station.", entity_id=partner.id,
                                             narrative_type=NarrativeTypes.Relations))
        fact = store.store_knoxel(DeclarativeFactRecord(content="The two are siblings.", category=["kinship"],
                                  reason="Family relationship", importance=0.8, time_dependent=0))
        current = store.store_knoxel(DeclarativeFactRecord(content="Ari is at the station.", category=["location"],
                                     reason="Current location", importance=0.7, time_dependent=1))
        outdated = store.store_knoxel(SemanticRecord(content="An old address.", status=RecordStatus.Retracted))
        evidence = [EvidenceItem(knoxel_id=record.id) for record in (own, other, fact, current, outdated)]
        self.assertEqual(opening_reference_ids(store.snapshot(), evidence, "Rill"), (own.id, fact.id))

    def test_batch_keeps_actual_speaker_time_and_line_breaks_from_each_public_record(self) -> None:
        store = MemoryStore(PersonaConfig(companion_name="Rill", user_name="Ari"))
        first = new_feature(store, "The bell rang.\n\nTwice.", FeatureType.Dialogue, source="Ari",
                            source_kind=SourceKind.User, interlocus=InterlocusType.Public)
        private = new_feature(store, "A private rehearsal.", FeatureType.Dialogue, source="Ari",
                              source_kind=SourceKind.User, interlocus=InterlocusType.PrivateInternal)
        latest = new_feature(store, "Did you hear it?", FeatureType.Dialogue, source="Lark",
                             source_kind=SourceKind.Agent, interlocus=InterlocusType.Public)
        action = ActionRequest(partner_name="Ari", stimuli=[Stimulus(knoxel_id=record.id, text="summary")
                               for record in (first, private, latest)])
        request = new_envelope("main_cog", "data", "action.request", "mixed-speakers",
                               action.model_dump(mode="json"), target="dialogue_story")
        with TemporaryDirectory() as folder:
            module = StoryDialogue("dialogue_story", Application(BusSystem(), []), None,
                working_target=MemoryBashTarget(store, "read"), workflow=MANIFEST, tools_factory=None,
                runtime_root=Path(folder), ghost=store)
            captured = StoryRequest.model_validate(module.prepare_input([request]))
        self.assertEqual((captured.current_message_speaker, captured.current_user_message,
                          captured.current_message_timestamp), ("Lark", latest.content, latest.timestamp_world_begin.isoformat()))
        speech = "\n".join(turn.content.text for turn in build_story_messages(captured, load_prompts())
                           if turn.role.value == "assistant")
        self.assertIn(f'Ari says: "{first.content}"', speech)
        self.assertIn(f'Lark says: "{latest.content}"', speech)
        self.assertNotIn(private.content, speech)
