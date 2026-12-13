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
from pm.records.cycle_state import CycleState, PersonaConfig
from pm.records.global_workspace import GwtTurnRecord
from pm.records.mental_state import FullMentalState
from pm.records.workspace import ShardKey, WorkspaceItem, WorkspaceShard
from pm.context_render.turns import Role
from pm.context_render.prompt import RenderSettings
from pm.records.enums import EntityClass, FeatureType, InterlocusType, NarrativeTypes, SourceKind
from pm.records.memory_records import DeclarativeFactRecord, Entity, Narrative, SemanticRecord, new_feature
from pm.records.taxonomy import RecordStatus
from workflows.dialogue_story.guidance import opening_reference_ids
from workflows.dialogue_story.host import StoryDialogue
from workflows.dialogue_story.context import StoryRenderInput, render_story
from workflows.dialogue_story.steps import review_conversation
from workflows.dialogue_story.schemas import StoryRequest
from workflows.dialogue_story.standalone import MANIFEST
from workflows.dialogue_story.steps import build_story_messages, load_prompts
from workflows.main_cognition.schemas import ActionRequest, RequestShard, Stimulus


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
        action = ActionRequest(partner_name="Ari", shards=[RequestShard(name="self")], stimuli=[Stimulus(knoxel_id=record.id, text="summary")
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
        self.assertIn(f'Ari to Rill: "{first.content}"', speech)
        self.assertIn(f'Lark to Rill: "{latest.content}"', speech)
        self.assertNotIn(private.content, speech)

    def test_fast_writer_keeps_the_old_frame_and_current_private_thoughts_separate(self) -> None:
        store = MemoryStore(PersonaConfig(companion_name="Rill", user_name="Ari"))
        store.store_knoxel(Entity(content="Rill", aliases=[], entity_class=EntityClass.Self))
        partner = store.store_knoxel(Entity(content="Ari", aliases=[], entity_class=EntityClass.Human))
        group = ShardKey(kind="entity", ref=str(partner.id))
        before = new_feature(store, "What happened to the little boat?", FeatureType.Dialogue, source="Ari",
                             source_kind=SourceKind.User, interlocus=InterlocusType.Public)
        old = new_feature(store, "A story from the old lighthouse. " * 4900, FeatureType.WorldEvent,
                          source="Rill", causal=False, source_kind=SourceKind.Self)
        latest = new_feature(store, "I pictured the boat tied to our dock.", FeatureType.WorldEvent,
                             source="Rill", causal=False, source_kind=SourceKind.Self)
        main = store.begin_batch("main-before-private", new_tick=True, embed=False)
        state = CycleState(tick_id=main.tick_id, mental_state=FullMentalState(), interval_reviewed_through=latest.id)
        state.workspace.ensure_shard(group).tail_ids = [before.id]
        state.workspace.self_shard.items = [WorkspaceItem(record_id=old.id), WorkspaceItem(record_id=latest.id)]
        main.set_gwt(GwtTurnRecord(tick_id=main.tick_id, slot_id="main", knoxel_ids=[before.id]), state)
        store.commit(main)
        candid = new_feature(store, "I pictured growing roses on the bow.", FeatureType.InnerMonologue,
                             source="Rill", causal=False, source_kind=SourceKind.Self,
                             metadata={"loop": "inquiry", "disclosure": {"mode": "candid",
                                       "shareable_summary": "Decorating our boat with flowers."}})
        inner = store.begin_batch("later-private", new_tick=True, embed=False)
        secret = new_feature(store, "I'm embarrassed I chipped the paint.", FeatureType.InnerMonologue,
                             source="Rill", changes=inner, causal=False, source_kind=SourceKind.Self,
                             metadata={"loop": "inquiry", "disclosure": {"mode": "withhold"}})
        inner.set_gwt(GwtTurnRecord(tick_id=inner.tick_id, slot_id="inner", knoxel_ids=[secret.id]),
                      CycleState(tick_id=inner.tick_id, mental_state=FullMentalState()))
        store.commit(inner)
        current = new_feature(store, "What are you thinking about?", FeatureType.Dialogue, source="Ari",
                              source_kind=SourceKind.User, interlocus=InterlocusType.Public)
        action = ActionRequest(partner_name="Ari", partner_entity_id=partner.id, group=group, gwt_tick=main.tick_id,
            action_origin="interaction", stimuli=[Stimulus(knoxel_id=current.id, text=current.content)],
            shards=[RequestShard(name="self", shard=WorkspaceShard(items=[WorkspaceItem(record_id=secret.id)])),
                    RequestShard(name="Ari", shard=WorkspaceShard(key=group))])
        request = new_envelope("interaction", "data", "action.request", "fast-reply",
                               action.payload(), target="dialogue_story")
        with TemporaryDirectory() as folder:
            module = StoryDialogue("dialogue_story", Application(BusSystem(), []), None,
                working_target=MemoryBashTarget(store, "read"), workflow=MANIFEST, tools_factory=None,
                runtime_root=Path(folder), ghost=store)
            captured = StoryRequest.model_validate(module.prepare_input([request]))
        assert captured.guidance is not None and captured.public_context is not None
        self.assertEqual(captured.guidance.tick_id, main.tick_id)
        self.assertNotIn(secret.content, captured.guidance.shard_story)
        settings = RenderSettings(context_window=32000, input_fraction=0.8, reserved_output_tokens=4096)
        fitted = render_story(StoryRenderInput(captured, load_prompts()), settings)
        self.assertIn("compact Story workspace", fitted.selected_groups)
        self.assertNotIn(old.id, fitted.visible_source_ids)
        self.assertIn(latest.id, fitted.visible_source_ids)
        self.assertEqual(fitted.raw_text.count(latest.content), 1)
        self.assertEqual(fitted.raw_text.count(secret.content), 1)
        self.assertEqual(fitted.raw_text.count(before.content), 1)
        self.assertIn("would not want to say it out loud", fitted.turns[-1].content.text)
        self.assertIn("Decorating our boat with flowers.", fitted.turns[-1].content.text)
        self.assertTrue({candid.id, secret.id, before.id, current.id}.issubset(fitted.visible_source_ids))
        speech = "\n".join(turn.content.text for turn in fitted.turns if turn.role == Role.Assistant)
        self.assertNotIn(secret.content, speech)
        self.assertNotIn(candid.content, speech)
        self.assertEqual([turn.knoxel_id for turn in review_conversation(captured)], [before.id, current.id])
