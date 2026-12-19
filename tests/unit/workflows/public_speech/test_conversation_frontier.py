"""Exercise frozen conversation membership through the real store and speech host."""
from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from pm.bus.bus import BusSystem
from pm.bus.envelopes import Envelope, new_envelope
from pm.host.application import Application
from pm.llm.activation import ModelActivation
from pm.llm.config import Connection
from pm.llm.stage_model import LazyStageModel
from pm.memory.bash_view import MemoryBashTarget
from pm.memory.snapshot import Snapshot
from pm.memory.store import MemoryStore
from pm.paths import REPO_ROOT
from pm.records.base import Provenance, RecordScope
from pm.records.cycle_state import PersonaConfig
from pm.records.enums import (
    ActionType,
    EntityClass,
    FeatureType,
    InterlocusType,
    SourceKind,
)
from pm.records.memory_records import (
    ActionSchemaRecord,
    Entity,
    Feature,
    RealityRecord,
    new_feature,
)
from pm.records.workspace import WorkspaceShard
from workflows.cognitive_control.host import CognitiveControl
from workflows.dialogue_story.host import StoryDialogue
from workflows.main_cognition.host import MainCogLoop, MainCognitionOptions
from workflows.main_cognition.schemas import ActionRequest, RequestShard, Stimulus
from workflows.memory_consolidation.artifact_consolidation import Consolidator
from workflows.public_speech.dependencies import (
    ConversationFrontier,
    PartnerFrontierChanged,
    capture_conversation_frontier,
    capture_dependencies,
    latest_partner_input,
    validate_dependencies,
)
from workflows.public_speech.public_context import build_public_context
from workflows.public_speech.publication import commit_public_reply, exchange_record
from workflows.public_speech.user_input import UserInputProxy


class ConversationFrontierTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.db = self.root / "ghost.db"
        self.store = MemoryStore(PersonaConfig(user_name="Jesse", companion_name="Spamuel"), checkpoint=self.db)
        self.partner = self.store.store_knoxel(Entity(content="Jesse", aliases=[], entity_class=EntityClass.Human)).id
        self.store.store_knoxel(Entity(content="Spamuel", aliases=[], entity_class=EntityClass.Self))
        self.store.accept_import()
        self.app = Application(BusSystem(), [])
        self.proxy = UserInputProxy("user_input", self.app, self.store, print)
        self.story = StoryDialogue("dialogue_story", self.app, None, ghost=self.store,
            working_target=MemoryBashTarget(self.store), runtime_root=self.root,
            workflow=REPO_ROOT / "workflows/dialogue_story/dialogue_story.workflow.md", tools_factory=None)

    def submit(self, text: str, speaker: str = "Jesse") -> Feature:
        source = exchange_record(self.store, self.proxy.submit(text, speaker=speaker))
        assert isinstance(source, Feature)
        return source

    def capture(self, view: Snapshot) -> ConversationFrontier:
        return capture_conversation_frontier(view, partner_entity_id=self.partner,
                                             partner_name="Jesse", scopes=[RecordScope()])

    def choose(self, source: Feature, frontier: ConversationFrontier) -> ActionRequest:
        batch = self.store.begin_batch("selection", embed=False)
        batch.preserve_on_recovery()
        thought = batch.create(Feature(content="It was her sister.", feature_type=FeatureType.Thought))
        action = batch.create(ActionSchemaRecord(action_type=ActionType.Reply, content="Tell her who wrote it."))
        request = ActionRequest(knoxel_id=action.id, action_id="selected", workflow_name="dialogue_story",
            partner_name="Jesse", partner_entity_id=self.partner, content=action.content,
            stimuli=[Stimulus(source="user_input", knoxel_id=source.id, text=source.content)],
            shards=[RequestShard(name="self", shard=WorkspaceShard(tail_ids=[thought.id]))],
            conversation_frontier=frontier, answer_ids=[source.id])
        action.metadata.update(action_id=request.action_id, dispatch_status="pending",
                               dispatch_correlation=source.metadata["exchange_correlation"],
                               dispatch_payload=request.payload())
        self.store.commit(batch)
        return ActionRequest.model_validate(request.payload())

    def action_envelope(self, source: Feature, request: ActionRequest) -> Envelope:
        return new_envelope("main_cog", "data", "action.request", str(source.metadata["exchange_correlation"]),
                            request.payload(), target="dialogue_story")

    def test_lower_id_can_commit_later_and_remains_later_after_reopening(self) -> None:
        pending = self.store.begin_batch("held-delivery", embed=False)
        pending.preserve_on_recovery()
        slow = new_feature(self.store, "One more thing.", FeatureType.Dialogue, source="Jesse",
                           interlocus=InterlocusType.Public, changes=pending)
        self.assertIsNone(self.capture(pending.view()).latest_partner_input_id)
        first = self.submit("Who wrote it?")
        frozen = self.store.recovery_snapshot()
        frontier = self.capture(frozen)
        self.store.commit(pending)
        self.assertLess(slow.id, first.id)
        self.assertEqual((slow.tick_id, slow.sub_tick_id), (first.tick_id, first.sub_tick_id))
        with self.assertRaises(KeyError):
            frozen.commit_order(slow.id)
        self.store.save()
        restored = MemoryStore.from_checkpoint(self.db)
        for view in (self.store.snapshot(), self.store.recovery_snapshot(), restored.snapshot(),
                     restored.recovery_snapshot_at(restored.snapshot())):
            self.assertEqual(view.latest_committed([first.id, slow.id]), slow.id)
            self.assertEqual(frontier.late_partner_lines(view), [slow.id])
            self.assertEqual(latest_partner_input(view, partner_entity_id=self.partner, partner_name="Jesse",
                                                 scopes=[RecordScope()], before=slow.id), first.id)

    def test_private_output_cannot_hide_a_late_message_and_stale_speech_is_deferred_once(self) -> None:
        source = self.submit("Who wrote it?")
        frozen = self.store.snapshot()
        newer = self.submit("You can answer later.")
        request = self.choose(source, self.capture(frozen))
        self.assertGreater(request.shards[0].shard.tail_ids[0], newer.id)
        self.assertEqual(self.story.late_partner_lines(request), [newer.id])
        # A stale request must stop before it reaches any model.
        control = CognitiveControl("control", self.app, None, ghost=self.store)
        model = Connection(base_url="https://openrouter.ai/api/v1", model="qwen/qwen4-35b-a3b")
        main = MainCogLoop("main_cog", self.app, None, ghost=self.store, working_target=MemoryBashTarget(self.store),
            workflow=REPO_ROOT / "workflows/main_cognition/main_cognition.workflow.md", runtime_root=self.root,
            stage_model=LazyStageModel(model, ModelActivation()), options=MainCognitionOptions(),
            consolidator=Consolidator(self.store))
        main.interaction_enabled = True
        control.main_cognition = main
        self.story.cognitive_control = control
        envelope = self.action_envelope(source, request)
        self.story.handle_batch([envelope])
        self.story.handle_batch([envelope])
        view = self.store.snapshot()
        assert request.knoxel_id is not None
        self.assertEqual(view.get(request.knoxel_id).metadata["dispatch_status"], "deferred")
        marker, = [item for item in view.features() if "entity_action_reconsideration" in item.metadata]
        self.assertEqual(marker.metadata["entity_action_reconsideration"]["refresh_input_id"], newer.id)
        self.assertNotIn(request.content, marker.content)
        for key in (source.id, newer.id):
            self.assertEqual(view.get(key).metadata["exchange_status"], "pending")

    def test_an_earlier_grant_hole_requires_refresh_even_at_the_same_latest_input(self) -> None:
        hidden = self.submit("I said friend but it was my sister.")
        newest = self.submit("Who wrote it?")
        restricted = self.store.snapshot({self.partner, newest.id})
        dependencies = capture_dependencies(restricted, [newest.id], guidance_tick=1, critical_epoch=0,
            partner_entity_id=self.partner, scopes=[newest.scope], selected_through_id=newest.id)
        self.assertNotIn(hidden.id, restricted.revisions)
        self.assertEqual(dependencies.latest_partner_input_id, newest.id)
        with self.assertRaises(PartnerFrontierChanged):
            validate_dependencies(self.store, dependencies, current_partner_input=True)

    def test_selected_through_respects_a_replay_grant_that_excludes_the_later_reply(self) -> None:
        question = self.submit("Who wrote it?")
        next_question = self.submit("What should we do?")
        reply = commit_public_reply(self.store, "Nothing.", str(next_question.metadata["exchange_correlation"]),
                                    commit_id="independent-answer")
        restricted = self.store.snapshot({self.partner, question.id, next_question.id})
        dependencies = capture_dependencies(restricted, [question.id], guidance_tick=1,
            critical_epoch=0, partner_entity_id=self.partner, scopes=[question.scope], selected_through_id=question.id)
        self.assertIsNone(dependencies.later_reply_id)
        self.assertNotIn(reply, dependencies.source_ids)
        with self.assertRaises(PartnerFrontierChanged):
            validate_dependencies(self.store, dependencies, current_partner_input=True)
        current = capture_dependencies(self.store.snapshot(), [question.id], guidance_tick=1,
            critical_epoch=0, partner_entity_id=self.partner, scopes=[question.scope], selected_through_id=question.id)
        self.assertEqual(current.later_reply_id, reply)

    def test_other_partners_listeners_realities_and_private_work_do_not_advance_the_exchange(self) -> None:
        source = self.submit("Who wrote it?")
        frozen = self.capture(self.store.snapshot())
        other = self.submit("Are you around?", "Mara")
        self.store.store_knoxel(Feature(content="For Mara.", entity_id=self.partner,
            addressee_entity_id=other.entity_id, feature_type=FeatureType.Dialogue,
            causal=True, interlocus=InterlocusType.Public,
            provenance=Provenance(source_kind=SourceKind.User, source_ref="Jesse")))
        other_world = self.store.store_knoxel(RealityRecord(content="Other world."))
        self.store.store_knoxel(Feature(content="Another world.", entity_id=self.partner,
            feature_type=FeatureType.Dialogue, causal=True, interlocus=InterlocusType.Public,
            scope=RecordScope(reality_id=other_world.id), provenance=Provenance(source_kind=SourceKind.User, source_ref="Jesse")))
        request = self.choose(source, frozen)
        self.assertEqual(self.story.late_partner_lines(request), [])
        frozen.validate_current(self.store.snapshot())
        context = build_public_context(self.store, request)
        newer = self.submit("Wait.")
        with self.assertRaises(PartnerFrontierChanged):
            commit_public_reply(self.store, "Your sister.", str(source.metadata["exchange_correlation"]),
                                commit_id="stale", action_id=request.knoxel_id, context=context)
        for key in (source.id, newer.id):
            self.assertEqual(self.store.snapshot().get(key).metadata["exchange_status"], "pending")

    def test_retirement_considers_only_explicit_answer_targets(self) -> None:
        first = self.submit("Who wrote the note?")
        later = self.submit("What should we do?")
        request = self.choose(first, self.capture(self.store.snapshot()))
        correlation = str(later.metadata["exchange_correlation"])
        reply_id = commit_public_reply(self.store, "Nothing.", correlation, commit_id="unrelated")
        envelope = self.action_envelope(later, request)
        self.assertFalse(self.story.stale_reply_reason(envelope, request))
        request.answer_ids = []
        self.assertFalse(self.story.stale_reply_reason(envelope, request))
        request.answer_ids = [later.id]
        self.assertEqual(self.story.resolved_target_replies(envelope, request), {reply_id})
        self.assertTrue(self.story.stale_reply_reason(envelope, request, retire=True))
        assert request.knoxel_id is not None
        action = self.store.snapshot().get(request.knoxel_id)
        self.assertEqual(action.metadata["dispatch_status"], "cancelled")
