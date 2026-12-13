"""Verify dispatch and capture boundaries on accepted memory, without running a model."""

from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from time import time
import unittest

from pm import vclock
from pm.bus.envelopes import Envelope, new_envelope
from pm.context_render.prompt import RenderSettings
from pm.memory.store import MemoryStore
from pm.paths import REPO_ROOT
from pm.records.base import Provenance
from pm.records.cycle_state import CycleState, PersonaConfig
from pm.records.enums import ActionType, EntityClass, FeatureType, InterlocusType, SourceKind
from pm.records.global_workspace import GwtTurnRecord
from pm.records.memory_records import ActionSchemaRecord, Entity, Feature
from pm.records.workspace import SELF_SHARD, ShardKey, WorkspaceItem
from pm.runs.supervisor import ManagedRunSupervisor
from pm.runs.workflow_spec import WorkflowSpec
from workflows.input_triage.host import build_input_request
from workflows.input_triage.projection import capture_triage
from workflows.input_triage.schemas import EarlyTriageAssessment
from workflows.input_triage.workflow_requests import stage_workflow_requests
from workflows.main_cognition.action_request import request_shards
from workflows.main_cognition.catalogue import WorkflowCatalogue
from workflows.main_cognition.schemas import ActionRequest, PendingDispatch, TriageItem, TriageResult
from workflows.minecraft.host import MinecraftContextOwner
from workflows.public_speech.reply_recovery import user_reply_request
from workflows.public_speech.task_receipts import TaskReceipt
from workflows.tool_call.host import ToolCallContextCapture, ToolContextSettings
from workflows.tool_call.rendering import ToolSessionRenderInput, render_tool_session
from workflows.tool_call.schemas import ToolCallRequest


class ShardDispatchTests(unittest.TestCase):
    """A main turn, a later private tick, and speech after both."""

    def setUp(self) -> None:
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.ghost = MemoryStore(PersonaConfig(user_name="Jesse", companion_name="Spamuel"),
                                 checkpoint=self.root / "ghost.db")
        batch = self.ghost.begin_batch("identities", embed=False)
        self.companion = batch.create(Entity(content="Spamuel", aliases=[], entity_class=EntityClass.Self))
        self.jesse = batch.create(Entity(content="Jesse", aliases=[], entity_class=EntityClass.Human))
        self.frank = batch.create(Entity(content="Frank", aliases=[], entity_class=EntityClass.Agent))
        self.ghost.commit(batch)
        self.partner = ShardKey(kind="entity", ref=str(self.jesse.id))
        self.workflow = ShardKey(kind="workflow", ref="minecraft")

    def speak(self, speaker: Entity, text: str, correlation: str) -> Feature:
        batch = self.ghost.begin_batch(correlation, embed=False)
        kind = SourceKind.User if speaker.id == self.jesse.id else SourceKind.Agent
        message = batch.create(Feature(content=text, feature_type=FeatureType.Dialogue, causal=True,
            entity_id=speaker.id, addressee_entity_id=self.companion.id, interlocus=InterlocusType.Public,
            provenance=Provenance(source_kind=kind, source_ref=speaker.content),
            metadata={"exchange_status": "pending", "exchange_correlation": correlation}))  # pm-lint: allow PM005 -- persisted exchange metadata
        self.ghost.commit(batch)
        return message

    def input(self, message: Feature) -> Envelope:
        return new_envelope("user_input", "data", "user.input", str(message.metadata["exchange_correlation"]),
                            {"knoxel_id": message.id})  # pm-lint: allow PM005 -- serialized bus event

    def accept_main_then_inner(self) -> CycleState:
        main = self.ghost.begin_batch("main", new_tick=True, embed=False)
        body = main.create(Feature(feature_type=FeatureType.WorldEvent, content="The roof is a work in progress."))
        state = CycleState(tick_id=main.tick_id)
        state.workspace.self_shard.items.append(WorkspaceItem(record_id=body.id))
        state.workspace.ensure_shard(self.partner)
        state.workspace.ensure_shard(self.workflow).tail_ids.append(body.id)
        main.set_gwt(GwtTurnRecord(tick_id=main.tick_id, knoxel_ids=[body.id]), state)
        self.ghost.commit(main)
        inner = self.ghost.begin_batch("inner", new_tick=True, embed=False)
        thought = inner.create(Feature(content="That roof is making me nervous.", entity_id=self.companion.id,
            feature_type=FeatureType.InnerMonologue, interlocus=InterlocusType.PrivateInternal, causal=False,
            provenance=Provenance(source_kind=SourceKind.Self),
            metadata={"loop": "inquiry", "disclosure": {"mode": "withhold"}}))  # pm-lint: allow PM005 -- persisted inquiry decision
        inner.set_gwt(GwtTurnRecord(tick_id=inner.tick_id, slot_id="inner", knoxel_ids=[thought.id]),
                      CycleState(tick_id=inner.tick_id))
        self.ghost.commit(inner)
        return state

    def test_idle_status_and_recovery_use_main_state_with_newer_inner_tick(self) -> None:
        main = self.accept_main_then_inner()
        self.speak(self.frank, "From a different exchange.", "unrelated")
        earlier = self.speak(self.jesse, "What about the roof?", "earlier")
        current = self.speak(self.jesse, "Where are you standing?", "status")
        view = self.ghost.snapshot()
        request = build_input_request(self.ghost, view, [self.input(current)], run_id="triage")
        snapshot = capture_triage(request)
        history = "\n".join(row.turn.content.text for row in snapshot.candidates)
        self.assertIn("would not want to say it out loud", history)
        self.assertEqual(history.count("making me nervous"), 1)
        self.assertIn(earlier.content, history)
        self.assertNotIn("From a different exchange.", history)
        self.assertEqual(history.count(current.content), 1)
        selection = EarlyTriageAssessment(source_ids=[current.id], source_fingerprints=request.source_fingerprints,
            evidence=request.evidence, guidance_tick=request.guidance_tick, allow_idle_status=True,
            result=TriageResult(items=[TriageItem(knoxel_id=current.id, category="Moderate", body_operation="status")]))
        supervisor = ManagedRunSupervisor(self.ghost, runtime_root=self.root, workflows={}, clock=time)  # pm-lint: allow PM005 -- empty workflow registry
        self.addCleanup(supervisor.shutdown)
        batch = self.ghost.begin_batch("direct-status", embed=False)
        with self.ghost.lock:
            stage_workflow_requests(self.ghost, view, batch, selection, WorkflowCatalogue(supervisor, None))
            receipt = self.ghost.commit(batch)
        action = self.ghost.snapshot().get(receipt.added_ids[0])
        direct = PendingDispatch.model_validate(action.metadata).dispatch_payload
        self.assertEqual(direct.arguments.minecraft_read, "state")
        recovered = user_reply_request(self.ghost, knoxel_id=action.id, action_id="task", exchange=current,
            task_receipt=TaskReceipt(workflow_name="minecraft", state="completed"))
        for dispatch in (direct, recovered):
            self.assertIsNone(dispatch.gwt_tick)
            captured = dispatch.workspace_receipt
            assert captured is not None
            self.assertEqual(captured.request.main_tick, main.tick_id)
            self.assertEqual(captured.dialogue_ids, (earlier.id,))
            self.assertEqual(len(captured.thought_ids), 1)
            self.assertEqual(dispatch.shards[1].shard.tail_ids, [earlier.id])
            self.assertIsNone(dispatch.shard_window)
            self.assertEqual([item.shard.key for item in dispatch.shards], [SELF_SHARD, self.partner])
            self.assertEqual(dispatch.shards[0].shard.item_ids(), main.workspace.self_shard.item_ids())

    def test_first_use_before_main_opens_the_required_partner(self) -> None:
        current = self.speak(self.jesse, "Where are you?", "first")
        reply = user_reply_request(self.ghost, knoxel_id=current.id, action_id="first", exchange=current,
            task_receipt=TaskReceipt(workflow_name="minecraft", state="idle"))
        self.assertIsNone(reply.gwt_tick)
        self.assertEqual([item.shard.key for item in reply.shards], [SELF_SHARD, self.partner])
        self.assertEqual(self.ghost.states, [])

    def test_self_history_does_not_restore_rejected_thoughts(self) -> None:
        main = self.ghost.begin_batch("main", new_tick=True, embed=False)
        future = vclock.utcnow() + timedelta(days=1)
        excluded = [
            main.create(Feature(content="Not yet.", entity_id=self.companion.id,
                feature_type=FeatureType.InnerMonologue, timestamp_world_begin=future, timestamp_world_end=future)),
            main.create(Feature(content="Someone else's thought.", entity_id=self.frank.id,
                feature_type=FeatureType.InnerMonologue)),
            main.create(Feature(content="An unchosen branch.", entity_id=self.companion.id,
                feature_type=FeatureType.Thought, metadata={"inquiry_alternative": {}})),  # pm-lint: allow PM005 -- persisted proposal marker
        ]
        state = CycleState(tick_id=main.tick_id)
        ids = [record.id for record in excluded]
        state.workspace.self_shard.tail_ids.extend(ids)
        state.workspace.self_shard.items.append(WorkspaceItem(record_id=ids[0]))
        main.set_gwt(GwtTurnRecord(tick_id=main.tick_id, knoxel_ids=ids), state)
        self.ghost.commit(main)
        current = self.speak(self.jesse, "What are you thinking?", "query")
        request = build_input_request(self.ghost, self.ghost.snapshot(), [self.input(current)], run_id="triage")
        self.assertTrue(set(ids).isdisjoint(request.evidence.record_fingerprints))
        self.assertEqual(request.cycle.streams[0].record_ids, [])
        previous = request.cycle.previous_state
        assert previous is not None
        self.assertEqual(previous.workspace.self_shard.tail_ids, [])
        self.assertEqual(previous.workspace.self_shard.item_ids(), [])

    def test_new_workflow_request_refreshes_both_speakers_and_preserves_old_capture(self) -> None:
        main = self.accept_main_then_inner()
        self.speak(self.jesse, "Have a look at the roof.", "earlier")
        owner = MinecraftContextOwner("minecraft")
        old = owner.capture(self.ghost, {}).persona_context  # pm-lint: allow PM005 -- empty launch arguments
        self.speak(self.frank, "What happened at the gate?", "later")
        fresh = owner.capture(self.ghost, {}).persona_context  # pm-lint: allow PM005 -- empty launch arguments
        self.assertNotIn("gate?", old.workspace)
        self.assertIn("Jesse to Spamuel", fresh.workspace)
        self.assertIn("Frank to Spamuel", fresh.workspace)
        self.assertIn("The roof is a work in progress.", fresh.workspace)
        self.assertIn("would not want to say it out loud", fresh.workspace)
        self.assertEqual(fresh.window.request.main_tick, main.tick_id)
        self.assertLess(old.window.frontier_id, fresh.window.frontier_id)

    def test_answer_to_parked_worker_refreshes_the_actual_inbox(self) -> None:
        self.accept_main_then_inner()
        workflow = WorkflowSpec(REPO_ROOT / "workflows/local_task/local_task_question.workflow.md",
            namespace="question", dispatch_context_owner=MinecraftContextOwner("minecraft"))
        supervisor = ManagedRunSupervisor(self.ghost, runtime_root=self.root, clock=time,
            workflows={"question": workflow})  # pm-lint: allow PM005 -- managed workflow registry
        self.addCleanup(supervisor.shutdown)
        launch = supervisor.start(action_id="question", workflow_name="question")
        run_id = launch["run_id"]
        supervisor.join(run_id, timeout=15)
        waiting = supervisor.status(run_id)
        self.assertEqual(waiting["state"], "waiting_for_input")
        inbox = Path(waiting["artifact_path"]) / "inbox/request.yaml"
        before = inbox.read_text(encoding="utf-8")
        self.assertIn("The roof is a work in progress.", before)
        fresh = self.speak(self.jesse, "Try the gate next.", "later")
        self.assertNotIn(fresh.content, before)
        supervisor.answer(run_id, waiting["question_id"], "the blue artifact")
        supervisor.join(run_id, timeout=15)
        self.assertEqual(supervisor.status(run_id)["state"], "completed")
        after = inbox.read_text(encoding="utf-8")
        self.assertIn("The roof is a work in progress.", after)
        self.assertEqual(after.count(fresh.content), 1)

    def test_pinned_tool_cannot_inherit_later_speech_or_lose_its_shards(self) -> None:
        main = self.accept_main_then_inner()
        old = self.speak(self.jesse, "The notes are on the top shelf.", "old")
        for i in range(6):
            self.speak(self.jesse, f"I was just thinking about that idea again. Part {i}.", f"detail-{i}")
        self.speak(self.jesse, "Can you check the notes?", "earlier")
        current = self.speak(self.jesse, "Please do it.", "now")
        cycle = build_input_request(self.ghost, self.ghost.snapshot(), [self.input(current)], run_id="tool").cycle
        assert cycle.shard_window is not None
        window = cycle.shard_window.fitted(130, 1000)
        self.assertNotIn(old.id, window.source_ids)
        labels = {SELF_SHARD: "self", self.partner: "Jesse"}
        request = ActionRequest(action_id="notes", workflow_name="tool_call", gwt_tick=main.tick_id,
            group=self.partner, partner_entity_id=self.jesse.id, partner_name="Jesse",
            stimuli=cycle.stimuli, shard_window=window,
            shards=request_shards(main.workspace, self.partner, self.partner, labels))  # pm-lint: allow PM005 -- labels keyed by shard
        request.shards[1].shard.tail_ids.append(old.id)
        owner = ToolCallContextCapture(ToolContextSettings(turn_limit=4))
        action = self.commit_tool(request, "requested")
        self.speak(self.jesse, "A new subject.", "later")
        dispatch = owner.capture(self.ghost, {"_public_action_schema_id": action.id})  # pm-lint: allow PM005 -- supervisor launch arguments
        session = ToolCallRequest(run_id="worker", instruction=action.content, tool_call_context=dispatch.tool_call_context)
        prompt = render_tool_session(ToolSessionRenderInput(session, action.content, ("notes",), "folder", "tool"),
            RenderSettings(context_window=32000, reserved_output_tokens=4096, input_fraction=.8))
        self.assertNotIn("A new subject.", prompt.raw_text)
        self.assertEqual(prompt.raw_text.count("Jesse: The notes are on the top shelf."), 1)
        self.assertEqual(prompt.raw_text.count("Can you check the notes?"), 1)
        self.assertIn("would not want to say it out loud", prompt.raw_text)
        self.assertEqual(prompt.raw_text.count("making me nervous"), 1)
        request.shards[0].shard.tail_ids.append(99000)
        missing_record = self.commit_tool(request, "dangling")
        with self.assertRaisesRegex(KeyError, "99000"):
            owner.capture(self.ghost, {"_public_action_schema_id": missing_record.id})  # pm-lint: allow PM005 -- supervisor launch arguments
        request.shards.clear()
        missing = self.commit_tool(request, "broken")
        with self.assertRaisesRegex(KeyError, "missing shards"):
            owner.capture(self.ghost, {"_public_action_schema_id": missing.id})  # pm-lint: allow PM005 -- supervisor launch arguments

    def commit_tool(self, request: ActionRequest, commit: str) -> ActionSchemaRecord:
        batch = self.ghost.begin_batch(commit, embed=False)
        action = batch.create(ActionSchemaRecord(content="Check the notes.", action_type=ActionType.ToolCall,
            metadata={"dispatch_payload": request.payload(), "action_id": request.action_id}))  # pm-lint: allow PM005 -- persisted action metadata
        self.ghost.commit(batch)
        return action
