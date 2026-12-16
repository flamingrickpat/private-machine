"""Real-store selection, source, and restart checks without model substitution.

Receipts are explicit boundary inputs. These checks do not certify generated
choices. The live gate exercises the actual selection and speech kernels.
"""
from __future__ import annotations

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import monotonic
from types import FrameType
import unittest

from pm.bus.bus import BusSystem
from pm.bus.envelopes import Envelope, new_envelope
from pm.context_render.images import ImageCatalog
from pm.context_render.prompt import RenderSettings
from pm.context_render.turns import Role, Turn
from pm.host.application import Application
from pm.llm.activation import ModelActivation
from pm.llm.config import load_config, resolve_connection
from pm.llm.multimodal import resolve_turns
from pm.llm.stage_model import LazyStageModel
from pm.memory.bash_view import MemoryBashTarget
from pm.memory.dependencies import source_fingerprint
from pm.memory.snapshot import GhostConflict
from pm.memory.store import MemoryStore
from pm.records.conversation import ConversationChange
from pm.records.base import Provenance
from pm.records.cognitive_records import ExpectationRecord
from pm.records.lineage import RecordLineage
from pm.records.cycle_records import ActionDecision, ActionPlan, StimulusGroup
from pm.records.cycle_state import CycleState, PersonaConfig
from pm.records.enums import ActionType, EntityClass, FeatureType, InterlocusType, SourceKind
from pm.records.global_workspace import GwtTurnRecord
from pm.records.media import RecordImage, image_from_bytes
from pm.records.memory_records import ActionSchemaRecord, Entity, Feature
from pm.records.mental_state import StateRelationship
from pm.runs.supervisor import ManagedRunSupervisor
from tests.support import Recorder
from tests.unit.pm.records.test_media import png
from workflows.cognitive_control.host import CognitiveControl
from workflows.input_triage.schemas import EarlyTriageAssessment, InputSourcePayload, TriageEvidence
from workflows.interaction.host import Interaction
from workflows.interaction.records import interaction_owned_sources, interaction_receipts
from workflows.interaction.schemas import InteractionDecision, InteractionOutcome, InteractionReceipt, InteractionRequest
from workflows.interaction.steps import prepare_work, selection_messages
from workflows.main_cognition.host import MainCogLoop, MainCognitionOptions
from workflows.main_cognition.dispatch_recovery import replay_intents
from workflows.main_cognition.phases.decide import conversation_instruction, decision_check
from workflows.main_cognition.phases.route import group_of
from workflows.main_cognition.schemas import ActionDispatch, ActionRequest, PendingDispatch, RouteChoice, TriageItem, TriageResult
from workflows.dialogue_story.host import StoryDialogue
from workflows.dialogue_story.schemas import StoryRequest
from workflows.main_cognition.story_prefix import StoryPrefix
from workflows.memory_consolidation.artifact_consolidation import Consolidator
from workflows.public_speech.dependencies import InteractionContextChanged, PartnerFrontierChanged
from workflows.public_speech.public_context import build_public_context
from workflows.public_speech.publication import acknowledge_reply, commit_public_reply, validate_public_context
from workflows.public_speech.publication_control import ReplySuperseded
from workflows.public_speech.user_input import UserInputProxy


ROOT = Path(__file__).resolve().parents[4]


class InteractionBoundaryTests(unittest.TestCase):
    """Exercise actual store commits and checkpoint recovery at the host boundary."""

    def setUp(self) -> None:
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.store = MemoryStore(PersonaConfig(user_name="Jesse", companion_name="Spamuel"))
        identities = self.store.begin_batch("identities", embed=False)
        identities.preserve_on_recovery()
        for name, kind in (("Spamuel", EntityClass.Self), ("Jesse", EntityClass.Human)):
            identities.create(Entity(content=name, aliases=[], entity_class=kind))
        self.store.commit(identities)
        self.accept_main([], [])
        # Exercise the actual hosts without starting the app's embedding backfill.
        app = Application(BusSystem(), [])
        runtime = Path(self.directory.name)
        stage = LazyStageModel(resolve_connection(load_config(ROOT / "config.example.yaml")), ModelActivation())
        self.control = CognitiveControl("control", app, None, ghost=self.store)
        self.control.enable_input_triage()
        self.output: list[str] = []
        self.input = UserInputProxy("user_input", app, self.store, self.output.append)
        self.input.cognitive_control = self.control
        self.target = MemoryBashTarget(self.store, recovery_only=True)
        self.module = Interaction("interaction", app, None, working_target=self.target,
            workflow=ROOT / "workflows/interaction/interaction.workflow.md",
            runtime_root=runtime, ghost=self.store, stage_model=stage, tools_factory=None)
        self.module.cognitive_control = self.control
        self.module.main_cognition = MainCogLoop("main_cog", app, None, ghost=self.store,
            working_target=MemoryBashTarget(self.store), runtime_root=runtime, stage_model=stage,
            workflow=ROOT / "workflows/main_cognition/main_cognition.workflow.md",
            options=MainCognitionOptions(), consolidator=Consolidator(self.store))

    def accept_main(self, source_ids: list[int], interaction_ids: list[int]) -> None:
        """Commit a deterministic boundary state without claiming cognitive generation."""
        batch = self.store.begin_batch(f"main-{len(self.store.states)}", new_tick=True, embed=False)
        batch.depend_on(self.store.revisions)
        decision = batch.create(Feature(content="Boundary input ownership", feature_type=FeatureType.StateUpdate,
                                       metadata={"interaction_source_ids": interaction_ids}))
        state = CycleState(tick_id=batch.tick_id, interval_reviewed_through=decision.id,
                           stimulus_groups=[StimulusGroup(stimulus_ids=source_ids)])
        batch.set_gwt(GwtTurnRecord(tick_id=batch.tick_id, stimulus_ids=source_ids,
                                   decision_id=decision.id), state)
        self.store.commit(batch)

    def submit(self, text: str, category: str = "Moderate", *, images: tuple[RecordImage, ...] = ()) -> Envelope:
        """Use actual durable intake and supply classification as a named boundary input."""
        correlation = self.input.submit(text, images=images)
        return self.classify(correlation, category)

    def classify(self, correlation: str, category: str, *, question: str = "") -> Envelope:
        """Complete triage for an input that has already reached the store."""
        source = next(record for record in self.store.all_features
                      if record.metadata.get("exchange_correlation") == correlation)
        view = self.store.recovery_snapshot(capture=False)
        fingerprints = {source.id: source_fingerprint(source)}
        changes: tuple[ConversationChange, ...] = ()
        if question:
            partner = self.store.get_entity_id("Jesse")
            assert partner is not None
            changes = (ConversationChange(partner_entity_id=partner, scope=source.scope, source_id=source.id,
                action="open", matter_id=source.id, topic=question, weight=0.8),)
        self.control.accept_triage(EarlyTriageAssessment(source_ids=[source.id], source_fingerprints=fingerprints,
            conversation_changes=changes,
            guidance_tick=self.store.states[-1].tick_id,
            evidence=TriageEvidence(record_fingerprints=fingerprints, commit_ids=sorted(view.commit_ids),
                                    current_head_ids=[source.id]),
            result=TriageResult(items=[TriageItem(knoxel_id=source.id, category=category, reasoning="Boundary input.")])))
        return new_envelope("user_input", "data", "user.input", correlation, {"knoxel_id": source.id})

    def request(self, envelopes: list[Envelope]) -> InteractionRequest:
        """Open the real frozen Bash view, then use production context preparation."""
        self.module.last_environment = self.target.open("boundary-request")
        return InteractionRequest.model_validate(self.module.prepare_input(envelopes))

    def quiet_receipt(self, request: InteractionRequest) -> InteractionReceipt:
        """Construct an explicit valid host-boundary input, not a model result."""
        return InteractionReceipt(selection_id=request.selection_id,
            source_ids=[item.knoxel_id for item in request.cycle.stimuli], outcome=InteractionOutcome.Quiet,
            decision=InteractionDecision(variants=[]), dependencies=request.dependencies)

    def select_reply(self, message: Envelope) -> ActionRequest:
        selection = self.request([message])
        group, = prepare_work(selection).state.stimulus_groups
        receipt = InteractionReceipt(selection_id=selection.selection_id, source_ids=group.stimulus_ids,
            outcome=InteractionOutcome.Reply, decision=InteractionDecision(variants=["Answer the question."]),
            route=RouteChoice(action_type="Reply", workflow_name="dialogue_story"),
            dispatch=ActionDispatch(action_id="named", action_type="Reply", workflow_name="dialogue_story",
                group=group.key, stimulus_ids=group.stimulus_ids, answer_ids=group.stimulus_ids),
            dependencies=selection.dependencies)
        self.module.accept_selection(receipt)
        action = interaction_receipts(self.store.snapshot())[group.stimulus_ids[0]].action_request
        assert action is not None
        return action

    def test_story_retains_a_thoughts_ancestry_after_the_prediction_is_resolved(self) -> None:
        before = self.store.begin_batch("before", embed=False)
        before.preserve_on_recovery()
        forecast = before.create(ExpectationRecord(content="Jesse may ask about the handwriting."))
        note = before.create(Feature(content="Jesse corrected me. Her sister wrote the note.",
            feature_type=FeatureType.StateUpdate, causal=True, interlocus=InterlocusType.PrivateInternal,
            provenance=Provenance(source_kind=SourceKind.Self),
            lineage=RecordLineage(episode_id="private", operation="nomination", source_event_ids=[forecast.id])))
        self.store.commit(before)
        message = self.submit("Who wrote the note?")
        action = self.select_reply(message)
        assert action.interaction_dependencies and action.knoxel_id
        self.assertNotIn(forecast.id, action.interaction_dependencies.source_ids)
        changes = self.store.begin_batch("private-resolution", embed=False)
        resolved = forecast.copy_for_edit()
        resolved.status = "supported"
        successor = changes.replace(resolved)
        self.store.commit(changes)
        writer = StoryDialogue("story", Application(BusSystem(), []), None, working_target=self.target,
            workflow=ROOT / "workflows/dialogue_story/dialogue_story.workflow.md",
            runtime_root=Path(self.directory.name), tools_factory=None, ghost=self.store)
        envelope = new_envelope("interaction", "data", "action.request", message.correlation_id, action.payload())
        public = StoryRequest.model_validate(writer.prepare_input([envelope])).public_context
        assert public and public.interaction_dependencies
        self.assertIn(note.id, public.head_ids)
        self.assertIn(forecast.id, public.revisions)
        self.assertNotIn(forecast.id, public.head_ids)
        self.assertNotIn(successor.id, public.input_record_ids)
        self.assertFalse(next(d.current_head for d in public.interaction_dependencies.sources
                              if d.record_id == forecast.id))
        validate_public_context(self.store, public)
        reply = commit_public_reply(self.store, "Your sister.", message.correlation_id, commit_id="sister",
            action_origin="interaction", action_id=action.knoxel_id, context=public,
            addressee_entity_id=action.partner_entity_id)
        self.assertIsNotNone(reply)
        self.assertIsNone(commit_public_reply(self.store, "Your sister.", message.correlation_id,
            commit_id="duplicate", action_id=action.knoxel_id, context=public))
        self.module.refresh_selection(action.interaction_selection_id)
        self.assertEqual(self.module.mailbox.pending(), 0)

    def test_expanded_evidence_rejection_reopens_only_the_original_unsent_choice(self) -> None:
        message = self.submit("Who wrote the note?")
        action = self.select_reply(message)
        self.assertFalse(self.module.remaining_inputs([message]))
        self.module.refresh_selection(action.interaction_selection_id)
        queued = self.module.mailbox.take_batch(self.module.stop_event, 0)
        self.assertEqual(len(queued), 1)
        self.assertEqual(self.module.remaining_inputs(queued), queued)
        refreshed = self.request(queued)
        self.assertNotEqual(refreshed.selection_id, action.interaction_selection_id)
        self.module.accept_selection(self.quiet_receipt(refreshed))
        self.assertFalse(self.module.remaining_inputs(queued))
        assert action.knoxel_id is not None
        self.assertEqual(self.store.snapshot().get(action.knoxel_id).metadata["dispatch_status"], "cancelled")

    def test_quiet_root_survives_default_clean_restart_without_a_main_turn(self) -> None:
        path = Path(self.directory.name) / "ghost.pickle"
        self.store.checkpoint = path
        envelope = self.submit("Ordinary input.")
        request = self.request([envelope])
        tick = self.store.current_tick_id
        result = self.module.accept_selection(self.quiet_receipt(request))
        self.assertEqual(self.store.current_tick_id, tick)
        self.store.save()  # Clean shutdown explicitly saves the still-unanswered input roots.
        reopened = MemoryStore.from_checkpoint(path)
        receipts = interaction_receipts(reopened.recovery_snapshot(capture=False))
        self.assertEqual(receipts[request.cycle.stimuli[0].knoxel_id].outcome, InteractionOutcome.Quiet)
        self.assertEqual(reopened.applied_commits[result.commit_id], result)
        self.assertEqual(reopened.snapshot().get(result.added_ids[-1]).sub_tick_id, 1)

    def test_a_replaced_source_cannot_pass_as_current_during_preparation(self) -> None:
        selected = self.request([self.submit("Did the door open?")])
        request = ActionRequest(stimuli=selected.cycle.stimuli)
        frozen = self.store.snapshot()
        source = frozen.get(request.stimuli[0].knoxel_id)
        revised = source.model_copy(deep=True)
        revised.content = "Did the door close?"
        batch = self.store.begin_batch("corrected", embed=False)
        batch.replace(revised)
        self.store.commit(batch)
        with self.assertRaises(InteractionContextChanged):
            build_public_context(self.store, request, evidence_view=frozen)

    def test_story_uses_the_selected_thought_and_excludes_other_peoples_reports(self) -> None:
        batch = self.store.begin_batch("before", embed=False)
        batch.preserve_on_recovery()
        other = batch.create(Entity(content="Frank", aliases=[], entity_class=EntityClass.Human))
        authority = batch.create(ActionSchemaRecord(action_type=ActionType.Reply, content="Tell Frank.",
            metadata=PendingDispatch(dispatch_payload=ActionRequest(partner_entity_id=other.id)).model_dump(mode="json")))  # pm-lint: allow PM007 -- stored dispatch serialization
        report = batch.create(Feature(content="Only Frank asked about the orange.", feature_type=FeatureType.WorldEvent,
            interlocus=InterlocusType.PrivateInternal, causal=True,
            provenance=Provenance(source_kind=SourceKind.Workflow, source_ref="oranges"),
            metadata={"run_id": "oranges", "memory_kind": "artifact_report", "kind": "outcome"}))
        earlier = batch.create(Feature(content="I was thinking about autumn.", feature_type=FeatureType.InnerMonologue,
            interlocus=InterlocusType.PrivateInternal, causal=True, override_source="Spamuel",
            provenance=Provenance(source_kind=SourceKind.Self, source_ref="inner"), metadata={"loop": "inner"}))  # pm-lint: allow PM005 -- legacy thought metadata
        self.store.commit(batch)
        self.store.managed_runs["oranges"] = {"run_id": "oranges", "workflow_name": "local_task",
            "state": "completed", "arguments": {"_public_action_schema_id": authority.id}}
        selection = self.request([self.submit("What are you thinking about?")])
        self.assertFalse(selection.cycle.managed_runs)
        group = prepare_work(selection).state.stimulus_groups[0]
        plan = ActionPlan(situation=earlier.content, action="Tell her about autumn.",
                          intended_effect="Jesse knows what I was thinking of.", evidence_ids=())
        receipt = InteractionReceipt(selection_id=selection.selection_id, source_ids=group.stimulus_ids,
            outcome=InteractionOutcome.Reply, decision=InteractionDecision(plans=(plan,)),
            route=RouteChoice(action_type="Reply", workflow_name="dialogue_story"),
            dispatch=ActionDispatch(action_id="answer", action_type="Reply", workflow_name="dialogue_story",
                plan=plan, group=group.key, stimulus_ids=group.stimulus_ids), dependencies=selection.dependencies)
        accepted = self.module.accept_selection(receipt)
        action = self.store.snapshot().get(accepted.added_ids[0])
        dispatch = PendingDispatch.model_validate(action.metadata).dispatch_payload
        later = self.store.begin_batch("later", embed=False)
        later.preserve_on_recovery()
        winter = later.create(Feature(content="Winter now.", feature_type=FeatureType.InnerMonologue,
            interlocus=InterlocusType.PrivateInternal, causal=True, override_source="Spamuel",
            provenance=Provenance(source_kind=SourceKind.Self, source_ref="inner"), metadata={"loop": "inner"}))  # pm-lint: allow PM005 -- legacy thought metadata
        self.store.commit(later)
        writer = StoryDialogue("story", Application(BusSystem(), []), None, working_target=self.target,
            workflow=ROOT / "workflows/dialogue_story/dialogue_story.workflow.md",
            runtime_root=Path(self.directory.name), tools_factory=None, ghost=self.store)
        writer.context_budget = 49152
        envelope = new_envelope("interaction", "data", "action.request", "answer", dispatch.payload())
        public = StoryRequest.model_validate(writer.prepare_input([envelope])).public_context
        assert public and public.shard_window and public.temporal_history
        self.assertEqual(public.action_plan, plan)
        self.assertIn(earlier.id, public.shard_window.source_ids)
        self.assertNotIn(winter.id, public.input_record_ids)
        self.assertNotIn(report.id, public.revisions)
        self.assertFalse(public.recent_outcomes)
        self.assertNotIn(report.id, [row.record_id for row in public.temporal_history.items])
        with self.assertRaises(InteractionContextChanged):
            build_public_context(self.store, ActionRequest(knoxel_id=action.id, partner_entity_id=other.id))
        altered = dispatch.model_copy()
        altered.plan = None
        with self.assertRaises(InteractionContextChanged):
            build_public_context(self.store, altered)

    def test_reply_uses_the_turn_of_its_selection_after_another_turn(self) -> None:
        source = self.submit("The letter came from my sister.")
        selection = self.request([source])
        group = prepare_work(selection).state.stimulus_groups[0]
        receipt = InteractionReceipt(selection_id=selection.selection_id, source_ids=group.stimulus_ids,
            outcome=InteractionOutcome.Reply, decision=InteractionDecision(variants=["Acknowledge her sister."]),
            route=RouteChoice(action_type="Reply", workflow_name="dialogue_story"),
            dispatch=ActionDispatch(action_id="answer", action_type="Reply", workflow_name="dialogue_story",
                group=group.key, stimulus_ids=group.stimulus_ids), dependencies=selection.dependencies)
        accepted = self.module.accept_selection(receipt)
        action_id = accepted.added_ids[0]
        interim = self.store.begin_batch("separate-turn", embed=False)
        interim.start_subtick(selection.dependencies.guidance_tick)
        thought = interim.create(Feature(content="Another matter", feature_type=FeatureType.Thought))
        self.store.commit(interim)
        self.assertEqual(thought.sub_tick_id, 2)
        reply_id = commit_public_reply(self.store, "Your sister.", source.correlation_id,
            commit_id="delivered", action_origin="interaction", action_id=action_id)
        assert reply_id is not None
        view = self.store.snapshot()
        self.assertEqual(view.get(reply_id).logical_position, (selection.dependencies.guidance_tick, 1))
        self.assertEqual(view.get(action_id).logical_position, view.get(reply_id).logical_position)
        self.assertGreater(view.commit_order(reply_id), view.commit_order(thought.id))

    def test_delivered_choice_keeps_its_classification_after_abrupt_restart(self) -> None:
        path = Path(self.directory.name) / "abrupt.db"
        self.store.checkpoint = path
        self.store.save()
        first = self.classify(self.input.submit("Who wrote it?"), "Moderate", question="The author of the note")
        selection = self.request([first])
        group, = prepare_work(selection).state.stimulus_groups
        source_id, = group.stimulus_ids
        receipt = InteractionReceipt(selection_id=selection.selection_id, source_ids=group.stimulus_ids,
            outcome=InteractionOutcome.Reply, decision=InteractionDecision(variants=["Say who wrote it."], answer_ids=[source_id]),
            route=RouteChoice(action_type="Reply", workflow_name="dialogue_story"),
            dispatch=ActionDispatch(action_id="named", action_type="Reply", workflow_name="dialogue_story",
                group=group.key, stimulus_ids=group.stimulus_ids, answer_ids=[source_id]), dependencies=selection.dependencies)
        self.module.accept_selection(receipt)
        action = interaction_receipts(self.store.snapshot())[source_id].action_request
        assert action is not None and action.knoxel_id is not None
        context = build_public_context(self.store, action)
        reply_id = commit_public_reply(self.store, "Your sister wrote it.", first.correlation_id,
            commit_id="delivered-before-crash", action_id=action.knoxel_id, context=context,
            addressee_entity_id=action.partner_entity_id)
        assert reply_id is not None
        acknowledge_reply(self.store, reply_id)
        pending = self.submit("An unanswered follow-up.")
        # No clean shutdown or save after either input.
        reopened = MemoryStore.from_checkpoint(path)
        view = reopened.recovery_snapshot(capture=False)
        self.assertNotIn(InputSourcePayload.model_validate(pending.payload).knoxel_id, view.revisions)
        self.assertEqual(interaction_receipts(view)[source_id].selection_id, receipt.selection_id)
        self.assertEqual(view.get(action.knoxel_id).metadata["public_reply_id"], reply_id)
        self.assertEqual(view.get(reply_id).metadata["publication_status"], "published")
        self.assertEqual(view.get(reply_id).logical_position, view.get(action.knoxel_id).logical_position)

    def test_partial_answer_keeps_a_matter_without_reactivating_the_original_request(self) -> None:
        first = self.classify(self.input.submit("Who wrote it?"), "Moderate", question="The author of the note")
        second = self.classify(self.input.submit("What next?"), "Moderate", question="The next activity")
        selection = self.request([first, second])
        work = prepare_work(selection)
        group, = work.state.stimulus_groups
        older, newer = group.stimulus_ids
        self.assertEqual(decision_check(work, group).eligible_answer_ids, {older, newer})
        self.assertIn('"answer_ids"', conversation_instruction(work, group))
        receipt = InteractionReceipt(selection_id=selection.selection_id, source_ids=group.stimulus_ids,
            outcome=InteractionOutcome.Reply, decision=InteractionDecision(variants=["Say who wrote it."], answer_ids=[older]),
            route=RouteChoice(action_type="Reply", workflow_name="dialogue_story"),
            dispatch=ActionDispatch(action_id="partial", action_type="Reply", workflow_name="dialogue_story",
                group=group.key, stimulus_ids=group.stimulus_ids, answer_ids=[older]), dependencies=selection.dependencies)
        self.module.accept_selection(receipt)
        action = interaction_receipts(self.store.snapshot())[older].action_request
        assert action is not None and action.knoxel_id is not None
        context = build_public_context(self.store, action)
        reply_id = commit_public_reply(self.store, "Your sister wrote it.", second.correlation_id,
            commit_id="partial-delivered", action_id=action.knoxel_id, context=context,
            addressee_entity_id=action.partner_entity_id)
        assert reply_id is not None
        acknowledge_reply(self.store, reply_id)
        view = self.store.snapshot()
        self.assertEqual(view.get(reply_id).metadata["answered_matter_ids"], [older])
        self.assertEqual(view.get(older).metadata["exchange_status"], "resolved")
        self.assertEqual(view.get(newer).metadata["exchange_status"], "pending")
        followup = self.submit("I have a few more minutes.")
        self.assertEqual(self.module.remaining_inputs([first, second, followup]), [followup])
        self.assertEqual(self.module.coalesce_pending([followup]), [followup])
        work = prepare_work(self.request([followup]))
        conversation = work.state.workspace.shard(group.key).conversation
        assert conversation is not None
        self.assertEqual(list(conversation.matters), [newer])

    def joint_reply(self, selection: InteractionRequest) -> InteractionReceipt:
        """One proposed reply addressing both classified questions in a coalesced exchange."""
        group, = prepare_work(selection).state.stimulus_groups
        return InteractionReceipt(selection_id=selection.selection_id, source_ids=group.stimulus_ids,
            outcome=InteractionOutcome.Reply,
            decision=InteractionDecision(variants=["Acknowledge the correction and answer."], answer_ids=group.stimulus_ids),
            route=RouteChoice(action_type="Reply", workflow_name="dialogue_story"),
            dispatch=ActionDispatch(action_id="together", action_type="Reply", workflow_name="dialogue_story",
                group=group.key, stimulus_ids=group.stimulus_ids, answer_ids=group.stimulus_ids),
            dependencies=selection.dependencies)

    def test_delivery_during_coalesced_selection_keeps_only_the_followup(self) -> None:
        """The older action finishes while a second selection is considering both inputs."""
        correction = self.classify(self.input.submit("Mara is my sister. How was your morning?"), "Moderate",
                                   question="Your morning")
        followup = self.submit("I meant your actual morning, no punchline.")
        first = self.select_reply(correction)
        batch = self.module.coalesce_pending([followup])
        self.assertEqual(batch[0].correlation_id, correction.correlation_id)
        frozen = self.request(batch)
        proposed = self.joint_reply(frozen)
        older, newer = proposed.source_ids
        reply_id = commit_public_reply(self.store, "Sister. Okay. I spent the morning reading.",
            correction.correlation_id, commit_id="first-spoken", action_id=first.knoxel_id,
            context=build_public_context(self.store, first), addressee_entity_id=first.partner_entity_id)
        assert reply_id is not None
        acknowledge_reply(self.store, reply_id)
        with self.assertRaises(ReplySuperseded):
            self.module.accept_selection(proposed)
        self.assertNotIn(proposed.selection_id, self.store.applied_commits)
        pending = self.module.coalesce_pending(self.module.remaining_inputs(batch))
        self.assertEqual(pending, [followup])
        refreshed = self.request(pending)
        self.assertNotEqual(refreshed.selection_id, frozen.selection_id)
        self.assertEqual([item.knoxel_id for item in refreshed.cycle.stimuli], [newer])
        work = prepare_work(refreshed)
        group, = work.state.stimulus_groups
        self.assertNotIn(older, decision_check(work, group).eligible_answer_ids)
        assert frozen.cycle.shard_window is not None and refreshed.cycle.shard_window is not None
        self.assertNotIn(reply_id, frozen.cycle.shard_window.source_ids)
        self.assertIn(reply_id, refreshed.cycle.shard_window.source_ids)
        self.module.accept_selection(self.quiet_receipt(refreshed))
        self.assertEqual(self.store.snapshot().get(older).metadata["public_reply_id"], reply_id)

    def test_partial_delivery_during_writing_forces_fresh_selection_on_raw_replay(self) -> None:
        """The dispatch correlation can finish first while another explicit target remains open."""
        first = self.classify(self.input.submit("Who wrote the note?"), "Moderate", question="The author")
        second = self.classify(self.input.submit("How was your day?"), "Moderate", question="Your day")
        proposed = self.joint_reply(self.request([first, second]))
        older, newer = proposed.source_ids
        self.module.accept_selection(proposed)
        action = interaction_receipts(self.store.snapshot())[older].action_request
        assert action is not None and action.knoxel_id is not None
        context = build_public_context(self.store, action)
        reply_id = commit_public_reply(self.store, "I spent the morning reading.", second.correlation_id,
                                       commit_id="separate-answer")
        assert reply_id is not None
        acknowledge_reply(self.store, reply_id)
        with self.assertRaises(InteractionContextChanged):
            commit_public_reply(self.store, "Your sister. I spent the morning reading.", second.correlation_id,
                commit_id="overlap", action_id=action.knoxel_id, context=context,
                addressee_entity_id=action.partner_entity_id)
        view = self.store.snapshot()
        self.assertNotIn("overlap", self.store.applied_commits)
        self.assertEqual(view.get(older).metadata["exchange_status"], "pending")
        self.assertEqual(view.get(newer).metadata["public_reply_id"], reply_id)

        path = Path(self.directory.name) / "overlap.db"
        self.store.checkpoint = path
        self.store.save()
        # A normal clean start deliberately abandons unfinished work. Raw
        # replay retains the action and exercises the dispatch recovery path.
        reopened = MemoryStore.from_checkpoint(path, raw=True)
        bus = BusSystem()
        published = Recorder(bus, "action.request")
        supervisor = ManagedRunSupervisor(reopened, runtime_root=path.parent, clock=monotonic,
            workflows={})  # pm-lint: allow PM005 -- empty registry keyed by managed workflow name for speech-only replay
        replay_intents(reopened, bus, supervisor)
        replay, = published.events
        self.assertEqual(replay.correlation_id, second.correlation_id)
        self.assertEqual(ActionRequest.model_validate(replay.payload).answer_ids, [older, newer])
        self.control.interaction = self.module
        writer = StoryDialogue("story", Application(BusSystem(), []), None, working_target=self.target,
            ghost=self.store, workflow=ROOT / "workflows/dialogue_story/dialogue_story.workflow.md",
            runtime_root=path.parent, tools_factory=None)
        writer.cognitive_control = self.control
        writer.handle_batch([replay])
        pending = self.module.mailbox.take_batch(self.module.stop_event, 0)
        self.assertEqual([item.correlation_id for item in pending], [first.correlation_id])
        refreshed = self.request(self.module.remaining_inputs(pending))
        self.assertEqual(refreshed.later_reply, "I spent the morning reading.")
        self.module.accept_selection(self.quiet_receipt(refreshed))
        self.assertEqual(self.store.snapshot().get(action.knoxel_id).metadata["dispatch_status"], "cancelled")

    def test_reserved_question_is_neither_a_main_answer_target_nor_the_routed_exchange(self) -> None:
        marker = self.submit("A previous cause for reconsideration.")
        fresh = self.classify(self.input.submit("Who wrote it?"), "Moderate", question="The author of the note")
        selection = self.request([marker, fresh])
        earlier, reserved = selection.cycle.stimuli
        earlier.kind = "entity.action_reconsider"
        selection.cycle.interaction_source_ids = [reserved.knoxel_id]
        work = prepare_work(selection)
        group, = work.state.stimulus_groups
        self.assertEqual(group.correlation_id, fresh.correlation_id)
        check = decision_check(work, group)
        self.assertNotIn(reserved.knoxel_id, check.eligible_answer_ids)
        self.assertNotIn("author of the note", conversation_instruction(work, group))
        with self.assertRaisesRegex(ValueError, "listed answer_ids"):
            invalid = InteractionDecision(variants=["Answer."], answer_ids=[reserved.knoxel_id])
            InteractionDecision.model_validate_json(invalid.model_dump_json(), context=check)  # pm-lint: allow PM007 -- verify model answer on the wire
        decision = ActionDecision(group=group.key, stimulus_ids=[earlier.knoxel_id])
        self.assertEqual(group_of(work, decision).correlation_id, marker.correlation_id)

    def test_completed_main_appraisal_does_not_steal_ordinary_selection(self) -> None:
        envelope = self.submit("New ordinary input.")
        source_id = InputSourcePayload.model_validate(envelope.payload).knoxel_id
        self.accept_main([source_id], [source_id])
        self.assertEqual(self.module.remaining_inputs([envelope]), [envelope])
        self.assertIn(source_id, interaction_owned_sources(self.store.recovery_snapshot(capture=False)))

    def test_cold_start_main_selected_input_is_not_selected_again(self) -> None:
        envelope = self.submit("Cold-start input.")
        source_id = InputSourcePayload.model_validate(envelope.payload).knoxel_id
        self.accept_main([source_id], [])
        self.assertEqual(self.module.remaining_inputs([envelope]), [])

    def test_new_partner_input_rejects_old_selection_without_effects(self) -> None:
        first = self.submit("First ordinary input.")
        request = self.request([first])
        self.submit("Further input before selection acceptance.")
        with self.assertRaises(GhostConflict):
            self.module.accept_selection(self.quiet_receipt(request))
        self.assertEqual(interaction_receipts(self.store.recovery_snapshot(capture=False)), {})

    def test_answer_to_later_message_invalidates_deferred_reply_before_staging(self) -> None:
        older = self.submit("What are you hitting? Is there wood?")
        newer = self.submit("Any wood? What happened while you were quiet?")
        request = self.request([older])
        receipt = InteractionReceipt(selection_id=request.selection_id,
            source_ids=[item.knoxel_id for item in request.cycle.stimuli], outcome=InteractionOutcome.Reconsider,
            decision=InteractionDecision(variants=["Answer the question while considering the work."]),
            dependencies=request.dependencies, route=RouteChoice(action_type="ToolCallAndReply", workflow_name="self_management"))
        text = "I'm hitting stone. There's no wood in reach."
        reply_id = commit_public_reply(self.store, text, newer.correlation_id, commit_id="newer-report", action_origin="task_reply")
        assert reply_id is not None
        acknowledge_reply(self.store, reply_id)
        with self.assertRaisesRegex(PartnerFrontierChanged, "later partner input"):
            self.module.accept_selection(receipt)
        self.assertNotIn(request.selection_id, self.store.applied_commits)
        self.assertEqual(self.module.remaining_inputs([older, newer]), [older])
        refreshed = self.request([older])
        self.assertNotEqual(refreshed.selection_id, request.selection_id)
        self.assertEqual(refreshed.later_reply, text)
        self.assertIn(reply_id, refreshed.dependencies.source_ids)
        self.module.accept_selection(self.quiet_receipt(refreshed))
        self.assertFalse(self.module.remaining_inputs([older, newer]))

    def test_input_during_preparation_returns_both_messages_to_interaction(self) -> None:
        """Pause at the real preparation boundary after the view has frozen, before selection."""
        self.check_overlapping_messages(classified=False)

    def test_followup_already_classified_before_epoch_check_also_regroups(self) -> None:
        """A newer partner input invalidates the frozen view even after fast triage."""
        self.check_overlapping_messages(classified=True)

    def check_overlapping_messages(self, *, classified: bool) -> None:
        """Submit through the real intake path at a deterministic point in the selection."""
        self.module.bus.subscribe("interaction", self.module.accepts, self.module.deliver)
        self.module.bus.subscribe("user_input", self.input.accepts, self.input.deliver)
        first = self.submit("The oak tree is beside the lake.")
        arrivals: list[str] = []

        def submit_followup(frame: FrameType, event: str, arg: object) -> None:
            if event != "call":
                return
            if arrivals and frame.f_code is CognitiveControl.wait_for_reconsideration.__code__:
                self.fail("Interaction retried the stale batch before regrouping with the follow-up.")
            if frame.f_code is Interaction.prepare_input.__code__ and not arrivals:
                arrivals.append(self.input.submit("Wait, I meant the birch."))
                if classified:
                    self.classify(arrivals[0], "Moderate")

        previous = sys.getprofile()
        try:
            sys.setprofile(submit_followup)
            self.assertTrue(self.module.step())
        finally:
            sys.setprofile(previous)
        self.assertEqual(len(arrivals), 1)
        self.assertEqual(self.control.reconsideration_required(), not classified)
        self.assertFalse(self.module.stop_event.is_set())
        self.assertFalse(interaction_receipts(self.store.snapshot()))
        self.assertEqual(self.input.mailbox.pending(), 0)
        if not classified:
            self.classify(arrivals[0], "Moderate")
        pending = self.module.mailbox.take_batch(self.module.stop_event, 0)
        self.assertCountEqual([item.correlation_id for item in pending], [first.correlation_id, arrivals[0]])
        request = self.request(self.module.coalesce_pending(self.module.remaining_inputs(pending)))
        self.assertEqual([item.text for item in request.cycle.stimuli],
                         ["The oak tree is beside the lake.", "Wait, I meant the birch."])
        self.module.accept_selection(self.quiet_receipt(request))
        self.assertFalse(self.module.remaining_inputs(pending))

    def test_image_exchange_carries_pixels_and_text_description_into_selection(self) -> None:
        image = image_from_bytes(png(8, 8), alt_text="A gray square.")
        request = self.request([self.submit("What color?", images=(image,))])
        self.assertEqual(request.cycle.images, (image,))
        turn = Turn(Role.User, request.cycle.stimuli[0].text)
        text_only = resolve_turns([turn], ImageCatalog(request.cycle.images), limit=0)
        self.assertIn("[image: A gray square.]", text_only[0].content.text)

    def test_refresh_with_identical_evidence_stops_before_selection(self) -> None:
        from workflows.interaction.host import UnchangedSelectionConflict
        envelope = self.submit("Keep this request current.")
        self.request([envelope])
        self.module.reject_selection(GhostConflict("Governing intentions changed."))
        with self.assertRaises(UnchangedSelectionConflict):
            self.request([envelope])
        second = self.submit("More evidence.")
        self.assertEqual(len(self.request([envelope, second]).cycle.stimuli), 2)

    def test_unrelated_conflict_before_preparation_still_fails(self) -> None:
        """Only expected invalidation of the reply can defer an unprepared selection."""
        conflict = GhostConflict("Unexpected source conflict before selection.")
        with self.assertRaises(GhostConflict) as failure:
            self.module.reject_selection(conflict)
        self.assertIs(failure.exception, conflict)
        self.assertEqual(self.module.mailbox.pending(), 0)

    def test_critical_epoch_rejects_old_ordinary_choice(self) -> None:
        envelope = self.submit("An ordinary input.")
        request = self.request([envelope])
        self.submit("Consequential new evidence.", category="Critical")
        with self.assertRaises(ReplySuperseded):
            self.module.accept_selection(self.quiet_receipt(request))

    def test_prepare_work_preserves_accepted_state_without_appraisal(self) -> None:
        request = self.request([self.submit("Current actual event.")])
        previous = request.cycle.previous_state
        assert previous is not None
        work = prepare_work(request)
        self.assertEqual(work.state.mental_state, previous.mental_state)
        self.assertEqual(work.goals.changes, [])
        self.assertEqual(work.phases, [])
        self.assertEqual(work.request.stimuli[0].text, "Current actual event.")

    def test_selection_names_only_the_matching_relationship_and_shows_current_affect_once(self) -> None:
        batch = self.store.begin_batch("second-partner", embed=False)
        frank = batch.create(Entity(content="Frank", aliases=[], entity_class=EntityClass.Agent)).id
        self.store.commit(batch)
        selection_request = self.request([self.submit("How did it go?")])
        previous = selection_request.cycle.previous_state
        assert previous is not None
        jesse = selection_request.cycle.user_entity_id
        assert jesse is not None
        previous.mental_state.state_emotions.anger = 0.9
        settings = RenderSettings(context_window=32000, reserved_output_tokens=4096, input_fraction=0.8)
        for partner in (jesse, frank):
            with self.subTest(partner=partner):
                previous.mental_state.state_relationship = StateRelationship(
                    entity_id=partner, trust=0.9, affection=0.0, reliability_belief=0.0,
                    romantic_affection=0.0, privacy_trust=0.0, attachment_strength=0.0,
                    conflict_tension=0.0, communication_warmth=0.0, aversive_association=0.0)
                work = prepare_work(selection_request)
                group, = work.state.stimulus_groups
                prefix = StoryPrefix(work, group=group.key, settings=settings)
                turns = selection_messages(work, prefix, later_reply="We already picked the green one.")
                body = "\n".join(turn.content.text for turn in turns)
                self.assertEqual(body.count("Spamuel feels strong anger"), 1)
                self.assertIn(work.affect.felt, turns[1].content.text)
                if partner == jesse:
                    self.assertIn("Toward Jesse there is strong trust.", body)
                else:
                    self.assertNotIn("strong trust", body)
                self.assertIn("Spamuel is reactive:", turns[-1].content.text)
                self.assertEqual(body.count("We already picked the green one."), 1)

    def test_pending_work_keeps_one_speech_action_and_one_reconsideration_record(self) -> None:
        source = self.submit("Build a bench later. What colour cushion would you choose?")
        request = self.request([source])
        proposal = ActionPlan(situation="The garden is empty.", action="Build a bench under the pear tree.",
            intended_effect="Jesse can sit down.", evidence_ids=(request.cycle.stimuli[0].knoxel_id,))
        receipt = InteractionReceipt(selection_id=request.selection_id,
            source_ids=[item.knoxel_id for item in request.cycle.stimuli], outcome=InteractionOutcome.Reconsider,
            decision=InteractionDecision(plans=(proposal,)), dependencies=request.dependencies,
            route=RouteChoice(action_type="ToolCallAndReply", workflow_name="minecraft_project"))
        first = self.module.accept_selection(receipt)
        replay = self.module.accept_selection(receipt)
        self.assertEqual(first.added_ids, replay.added_ids)
        self.assertEqual(len(first.added_ids), 2)
        accepted = interaction_receipts(self.store.snapshot())[receipt.source_ids[0]]
        self.assertTrue(accepted.reconsider_after_reply)
        assert accepted.route is not None and accepted.action_request is not None
        self.assertEqual(accepted.route.workflow_name, "minecraft_project")
        self.assertEqual(accepted.action_request.workflow_name, "dialogue_story")
        self.assertTrue(accepted.action_request.workflow_deferred)
        self.assertEqual(accepted.action_request.deferred_action, proposal.action)
        public = build_public_context(self.store, accepted.action_request)
        self.assertEqual(public.deferred_action, proposal.action)
        self.assertIsNone(public.action_plan)
        self.assertNotIn(proposal.action, public.selected_action)
        altered = accepted.action_request.model_copy()
        altered.deferred_action = ""
        with self.assertRaises(InteractionContextChanged):
            build_public_context(self.store, altered)
        self.assertFalse(self.store.read_run_receipts())

    def test_new_exchange_coalesces_selected_but_unsent_reply(self) -> None:
        first = self.submit("First input still needs a reply.")
        request = self.request([first])
        group = prepare_work(request).state.stimulus_groups[0]
        receipt = InteractionReceipt(selection_id=request.selection_id,
            source_ids=[item.knoxel_id for item in request.cycle.stimuli], outcome=InteractionOutcome.Reply,
            decision=InteractionDecision(variants=[]), route=RouteChoice(action_type="Reply", workflow_name="dialogue_story"),
            dispatch=ActionDispatch(action_id="boundary-reply", action_type="Reply", workflow_name="dialogue_story",
                group=group.key, stimulus_ids=group.stimulus_ids), dependencies=request.dependencies)
        self.module.accept_selection(receipt)
        second = self.submit("Second input arrives before speech.")
        combined = self.module.coalesce_pending([second])
        self.assertEqual([InputSourcePayload.model_validate(item.payload).knoxel_id for item in combined],
                         [InputSourcePayload.model_validate(first.payload).knoxel_id, InputSourcePayload.model_validate(second.payload).knoxel_id])
        combined_request = self.request(combined)
        self.assertEqual(len(combined_request.dependencies.scopes), 1)
        previous = interaction_receipts(self.store.snapshot())[receipt.source_ids[0]].action_request
        assert previous is not None and previous.knoxel_id is not None
        replacement = self.quiet_receipt(combined_request)
        self.module.accept_selection(replacement)
        self.module.accept_selection(replacement)
        self.assertEqual(self.store.snapshot().get(previous.knoxel_id).metadata["dispatch_status"], "cancelled")
