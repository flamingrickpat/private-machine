"""Verify the publication contract with real prompt grants, accepted inputs and durable actions.

The classification choices are explicit test inputs. These tests run no model or body command.
"""
from __future__ import annotations

import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from pydantic import ValidationError

from pm.bus.bus import BusSystem
from pm.bus.envelopes import new_envelope
from pm.context_render.compiler import (
    BuiltPrompt,
    ExecutionBinding,
    PromptCompiler,
    PromptInputs,
    ResolvedSpec,
)
from pm.context_render.prompt import RenderSettings
from pm.host.application import Application
from pm.llm.generation import GenerationSettings
from pm.memory.bash_view import MemoryBashTarget
from pm.memory.snapshot import GhostConflict
from pm.memory.store import MemoryStore
from pm.paths import REPO_ROOT
from pm.records.base import Provenance, RecordScope
from pm.records.cycle_state import PersonaConfig
from pm.records.enums import (
    ActionType,
    EntityClass,
    FeatureType,
    FrameEnum,
    InterlocusType,
    SourceKind,
)
from pm.records.memory_records import ActionSchemaRecord, Entity, Feature
from pm.runs.supervisor import ManagedRunSupervisor
from workflows.cognitive_control.host import CognitiveControl
from workflows.input_triage.compiler import TRIAGE_SPEC, TriageTarget
from workflows.input_triage.host import InputTriage
from workflows.input_triage.projection import capture_triage
from workflows.input_triage.references import TriageReferences
from workflows.input_triage.schemas import (
    BodyRunTarget,
    EarlyTriageAssessment,
    InputClassification,
    InputTriageRequest,
)
from workflows.main_cognition.catalogue import WorkflowCatalogue
from workflows.main_cognition.schemas import PendingDispatch, TriageItem, TriageResult
from workflows.public_speech.public_context import PublicContext, build_public_context
from workflows.public_speech.publication import (
    commit_public_reply,
    exchange_record,
    retire_obsolete_minecraft_reply,
)
from workflows.public_speech.publication_control import ReplySuperseded
from workflows.public_speech.user_input import UserInputProxy


class ReportReminderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.store = MemoryStore(PersonaConfig(user_name="Jesse", companion_name="Spamuel"))
        self.player = self.store.store_knoxel(Entity(content="Jesse", aliases=[], entity_class=EntityClass.Human))
        self.store.store_knoxel(Entity(content="Spamuel", aliases=[], entity_class=EntityClass.Self))
        self.store.accept_import()
        self.attach_control()

    def attach_control(self) -> None:
        application = Application(BusSystem(), [])
        supervisor = ManagedRunSupervisor(self.store, runtime_root=self.root / "runtime",
            task_root=self.root / "tasks", clock=time.time,
            workflows={})  # pm-lint: allow PM005 -- registry by worker name is empty for speech-only dispatch
        catalogue = WorkflowCatalogue(supervisor, None)
        self.control = CognitiveControl("control", application, None, ghost=self.store)
        self.control.workflow_catalogue = catalogue
        self.control.enable_input_triage()
        self.proxy = UserInputProxy("user_input", application, self.store, print)
        self.proxy.cognitive_control = self.control
        self.target = MemoryBashTarget(self.store, "read", recovery_only=True)
        self.triage = InputTriage("input_triage", application, None, ghost=self.store,
            working_target=self.target, runtime_root=self.root,
            workflow=REPO_ROOT / "workflows/input_triage/input_triage.workflow.md", tools_factory=None)
        self.triage.workflow_catalogue = catalogue
        self.triage.cognitive_control = self.control

    def submit(self, text: str, *, speaker: str | None = None) -> Feature:
        source = exchange_record(self.store, self.proxy.submit(text, speaker=speaker))
        assert isinstance(source, Feature)
        return source

    def prepare(self, source: Feature, *, idle: bool = True) -> InputTriageRequest:
        invocation = f"triage-{source.id}"
        self.triage.invocation_id = invocation
        self.triage.last_environment = self.target.open(invocation)
        envelope = new_envelope("user_input", "data", "user.input", str(source.metadata["exchange_correlation"]),
                                {"knoxel_id": source.id})  # pm-lint: allow PM005 -- user.input bus payload
        request = InputTriageRequest.model_validate(self.triage.prepare_input([envelope]))
        # Explicit capability at the classification boundary. No endpoint or player session is needed.
        request.allow_idle_status = idle
        return request

    def prompt(self, request: InputTriageRequest) -> BuiltPrompt:
        spec = ResolvedSpec.load(TRIAGE_SPEC)
        snapshot = capture_triage(request, spec.projection)
        binding = ExecutionBinding(endpoint_id="deterministic", model_profile="test", bundle_id="local",
            render_settings=RenderSettings(context_window=32000, reserved_output_tokens=4096, input_fraction=.8),
            generation=GenerationSettings())
        plan = PromptCompiler().compile(TriageTarget.for_request(request).contract, spec, binding)
        return plan.build(snapshot, PromptInputs().capture(plan, snapshot))

    def classify(self, request: InputTriageRequest, item: TriageItem) -> EarlyTriageAssessment:
        references = TriageReferences.from_prompt(request, self.prompt(request))
        check = references.validation(request)
        alias, = check.stimulus_ids
        item.knoxel_id = alias
        wire = TriageResult(items=[item]).model_dump_json()  # pm-lint: allow PM007 -- actual triage wire validation
        validated = InputClassification.model_validate_json(wire, context=check)
        result = references.resolve_items(validated)
        return EarlyTriageAssessment(source_ids=[result.items[0].knoxel_id], result=result,
            guidance_tick=request.guidance_tick, source_fingerprints=request.source_fingerprints,
            evidence=request.evidence, body_target=request.body_target, allow_idle_status=request.allow_idle_status,
            reminded_source_id=request.pending_report_id if item.body_operation == "reminder" else None)

    def start_report(self, source: Feature) -> PendingDispatch:
        request = self.prepare(source)
        accepted = self.control.accept_triage(self.classify(request, TriageItem(category="Critical", body_operation="status")))
        action_id = accepted.routine_task_action_ids[source.id]
        action = self.store.snapshot().get(action_id)
        assert isinstance(action, ActionSchemaRecord)
        self.assertEqual(action.action_type, ActionType.Reply)
        return PendingDispatch.model_validate(action.metadata)

    def draft(self, pending: PendingDispatch) -> PublicContext:
        context = build_public_context(self.store, pending.dispatch_payload)
        assert context.task_receipt is not None
        context.reconsideration_epoch = self.control.publication_epoch(context.task_receipt.report_source_id)
        return context

    def publish(self, pending: PendingDispatch, context: PublicContext, *, commit: str = "body-report") -> int | None:
        return commit_public_reply(self.store, "I'm still at the first block.", pending.dispatch_correlation,
            commit_id=commit, action_id=pending.dispatch_payload.knoxel_id, context=context,
            cognitive_control=self.control.publication_control())

    def retirement_reason(self, pending: PendingDispatch) -> str:
        request = pending.dispatch_payload
        with self.store.lock:
            return retire_obsolete_minecraft_reply(self.store, request.task_receipt, action_id=request.knoxel_id,
                source_id=request.stimuli[0].knoxel_id, control=self.control.publication_control())

    def test_long_private_broadcast_cannot_displace_the_incoming_message(self) -> None:
        message = self.submit("Did you actually leave the room?")
        request = self.prepare(message)
        original = "At the window. " + "I kept waiting. " * 3300 + "Now at the beach."
        request.cycle.state_summary = original
        snapshot = capture_triage(request, "world-history-v3")
        broadcast = next(row for row in snapshot.candidates if row.key == "prior-broadcast")
        self.assertTrue(broadcast.required)
        excerpt = broadcast.turn.content.text
        self.assertIn(original[:2048], excerpt)
        self.assertIn(f"[{len(original) - 4096} source characters omitted]", excerpt)
        self.assertTrue(excerpt.endswith(original[-2048:]))
        self.assertLess(len(excerpt), 4300)
        self.assertEqual(request.cycle.state_summary, original)
        stimulus = next(row for row in snapshot.candidates if row.key == f"input:{message.id}")
        self.assertTrue(stimulus.required)
        self.assertIn(message.content, stimulus.turn.content.text)
        self.assertIn(message.content, self.prompt(request).rendered.raw_text)

        request.cycle.state_summary = "The doors are open."
        short = capture_triage(request, "world-history-v3")
        ordinary = next(row for row in short.candidates if row.key == "prior-broadcast")
        self.assertEqual(ordinary.turn.content.text, "Spamuel's last workspace broadcast (private): The doors are open.")

    def test_idle_status_grant_is_read_only_and_bypasses_only_its_own_critical_input(self) -> None:
        source = self.submit("Stay there. Where are you now?")
        disconnected = self.prepare(source, idle=False)
        with self.assertRaises(ValidationError):
            self.classify(disconnected, TriageItem(category="Critical", body_operation="status"))
        idle = self.prepare(source)
        self.assertIn("body_operation to status", self.prompt(idle).rendered.raw_text)
        for operation in ("resume", "stop", "reminder"):
            with self.subTest(operation=operation), self.assertRaises(ValidationError):
                self.classify(idle, TriageItem(category="Critical", body_operation=operation))
        pending = self.start_report(source)
        self.assertEqual(pending.dispatch_target, "dialogue_assistant")
        self.assertEqual(pending.dispatch_payload.action_origin, "task_reply")
        self.assertEqual(pending.dispatch_payload.arguments.minecraft_read, "state")
        self.assertFalse(self.store.read_run_receipts())
        self.assertTrue(self.control.reconsideration_required())
        context = self.draft(pending)
        newer = self.submit("Wait. I meant the inventory, forget the location.")
        with self.assertRaises(ReplySuperseded):
            self.publish(pending, context)
        self.control.accept_triage(self.classify(self.prepare(newer), TriageItem(category="Critical")))
        with self.assertRaises(ReplySuperseded):
            self.control.publication_epoch(source.id)
        self.assertTrue(self.retirement_reason(pending))
        self.assertEqual(self.store.snapshot().get(newer.id).metadata["exchange_status"], "pending")

    def test_reminders_during_composition_share_one_atomic_publication(self) -> None:
        source = self.submit("Hold still and give me your position.")
        pending = self.start_report(source)
        context = self.draft(pending)
        reminder_ids: list[int] = []
        for line in ("Still waiting.", "Same request. Keep holding."):
            nudge = self.submit(line)
            reminder_ids.append(nudge.id)
            self.assertTrue(self.control.classification_pending())
            self.assertFalse(self.retirement_reason(pending))
            with self.assertRaises(ReplySuperseded):
                self.publish(pending, context)
            request = self.prepare(nudge)
            self.assertEqual(request.pending_report_id, source.id)
            self.assertIn("pending Minecraft report", self.prompt(request).rendered.raw_text)
            assessment = self.classify(request, TriageItem(category="Critical", body_operation="reminder"))
            accepted = self.control.accept_triage(assessment)
            self.assertFalse(accepted.routine_task_action_ids)
            self.assertEqual(accepted.reconsideration_epoch, context.reconsideration_epoch)
            self.assertEqual(self.control.report_reminders(source.id), set(reminder_ids))
            self.assertFalse(self.retirement_reason(pending))
        covered = [source.id, *reminder_ids]
        self.assertEqual(self.control.routine_task_sources(covered), set(covered))
        self.assertEqual([row.id for row in self.store.all_knoxels.values() if isinstance(row, ActionSchemaRecord)],
                         [pending.dispatch_payload.knoxel_id])
        self.assertFalse(self.store.read_run_receipts())
        before = set(self.store.applied_commits)
        reply_id = self.publish(pending, context)
        assert reply_id is not None
        self.assertEqual(set(self.store.applied_commits) - before, {"body-report"})
        view = self.store.snapshot()
        action_id = pending.dispatch_payload.knoxel_id
        assert action_id is not None
        self.assertEqual(view.get(action_id).metadata["public_reply_id"], reply_id)
        self.assertEqual(view.get(reply_id).metadata["responding_to_ids"], covered)
        for key in covered:
            self.assertEqual(view.get(key).metadata["exchange_status"], "resolved")
            self.assertEqual(view.get(key).metadata["public_reply_id"], reply_id)
        self.assertIsNone(self.publish(pending, context, commit="another-delivery"))
        self.assertNotIn("another-delivery", self.store.applied_commits)
        self.assertIsNone(self.prepare(self.submit("What now?")).pending_report_id)

    def test_checkpoint_retains_links_but_only_raw_recovery_keeps_pending_work(self) -> None:
        source = self.submit("Tell me what you see.")
        pending = self.start_report(source)
        nudge = self.submit("I'm still waiting on that.")
        assessment = self.classify(self.prepare(nudge), TriageItem(category="Critical", body_operation="reminder"))
        self.control.accept_triage(assessment)
        action_id = pending.dispatch_payload.knoxel_id
        assert action_id is not None
        checkpoint = self.root / "body-report.db"
        self.store.checkpoint = checkpoint
        self.store.save()
        clean = MemoryStore.from_checkpoint(checkpoint)
        reopened = CognitiveControl("control", Application(BusSystem(), []), None, ghost=clean)
        reopened.enable_input_triage()
        self.assertEqual(reopened.report_reminders(source.id), {nudge.id})
        self.assertFalse(reopened.reconsideration_required())
        self.assertEqual(clean.snapshot().get(action_id).metadata["recovery_outcome"], "discarded_on_restart")

        self.store = MemoryStore.from_checkpoint(checkpoint, raw=True)
        self.attach_control()
        self.assertEqual(self.control.report_reminders(source.id), {nudge.id})
        self.assertTrue(self.control.reconsideration_required())
        self.assertFalse(self.control.reconsideration_required(source.id))
        restored = PendingDispatch.model_validate(self.store.snapshot().get(action_id).metadata)
        self.assertEqual(restored.dispatch_payload.action_id, pending.dispatch_payload.action_id)
        reply_id = self.publish(restored, self.draft(restored))
        self.assertIsNotNone(reply_id)
        self.assertEqual(self.store.snapshot().get(nudge.id).metadata["public_reply_id"], reply_id)

    def test_unrelated_same_player_topic_retires_report_after_classification(self) -> None:
        source = self.submit("What's in your inventory?")
        pending = self.start_report(source)
        unrelated = self.submit("Did I tell you about my sister?")
        self.assertFalse(self.retirement_reason(pending))
        self.control.accept_triage(self.classify(self.prepare(unrelated), TriageItem(category="Moderate")))
        self.assertTrue(self.retirement_reason(pending))
        self.assertEqual(self.store.snapshot().get(unrelated.id).metadata["exchange_status"], "pending")
        self.assertIsNone(self.prepare(self.submit("Any news?")).pending_report_id)

    def test_report_retired_during_triage_cannot_absorb_the_followup(self) -> None:
        source = self.submit("What's in your inventory?")
        pending = self.start_report(source)
        nudge = self.submit("Still waiting.")
        assessment = self.classify(self.prepare(nudge), TriageItem(category="Moderate", body_operation="reminder"))
        action_id = pending.dispatch_payload.knoxel_id
        assert action_id is not None
        changes = self.store.begin_batch("report-failed", embed=False)
        changes.set_lifecycle(action_id, dispatch_status="admitted", execution_status="failed",
                              recovery_outcome="speech_validation_exhausted")
        self.store.commit(changes)
        with self.assertRaises(GhostConflict):
            self.control.accept_triage(assessment)
        self.assertFalse(self.control.has_assessment(nudge.id))
        self.assertTrue(self.control.classification_pending())
        self.assertFalse(self.control.report_reminders(source.id))
        self.assertIsNone(self.prepare(nudge).pending_report_id)

    def test_intervening_directive_breaks_chain_even_if_later_line_repeats_request(self) -> None:
        source = self.submit("Tell me your position.")
        pending = self.start_report(source)
        context = self.draft(pending)
        nudge = self.submit("Still waiting.")
        self.control.accept_triage(self.classify(self.prepare(nudge), TriageItem(category="Moderate", body_operation="reminder")))
        replacement = self.submit("Skip that. Only tell me what you're carrying.")
        self.control.accept_triage(self.classify(self.prepare(replacement), TriageItem(category="Significant", body_operation="status")))
        next_line = self.submit("Still waiting.")
        request = self.prepare(next_line)
        self.assertEqual(request.pending_report_id, replacement.id)
        valid = self.classify(request, TriageItem(category="Moderate", body_operation="reminder"))
        forged = valid.model_copy()
        forged.reminded_source_id = source.id
        with self.assertRaises(GhostConflict):
            self.control.accept_triage(forged)
        self.control.accept_triage(valid)
        self.assertIsNone(self.publish(pending, context))
        action_id = pending.dispatch_payload.knoxel_id
        assert action_id is not None
        view = self.store.snapshot()
        self.assertEqual(view.get(action_id).metadata["dispatch_status"], "cancelled")
        self.assertEqual(view.get(action_id).metadata["recovery_outcome"], "superseded_task_reply")
        self.assertEqual(view.get(replacement.id).metadata["exchange_status"], "pending")
        self.assertEqual(view.get(next_line.id).metadata["exchange_status"], "pending")

    def test_other_speaker_or_frame_cannot_claim_or_supersede_this_report(self) -> None:
        source = self.submit("Where are you?")
        pending = self.start_report(source)
        other = self.submit("Still waiting.", speaker="Mara")
        request = self.prepare(other)
        self.assertIsNone(request.pending_report_id)
        self.control.accept_triage(self.classify(request, TriageItem(category="Moderate")))
        batch = self.store.begin_batch("other-frame", embed=False)
        batch.preserve_on_recovery()
        meta = batch.create(Feature(content="Still waiting.", feature_type=FeatureType.Dialogue, causal=True,
            entity_id=self.player.id, override_source="Jesse", interlocus=InterlocusType.Public,
            provenance=Provenance(source_kind=SourceKind.User), scope=RecordScope(frame=FrameEnum.Meta),
            metadata={"exchange_correlation": "meta", "exchange_status": "pending"}))  # pm-lint: allow PM005 -- persisted exchange metadata
        self.store.commit(batch)
        self.control.register_input(meta.id)
        self.assertIsNone(self.control.pending_body_report(self.store.snapshot(), meta.id))
        self.control.accept_triage(self.classify(self.prepare(meta), TriageItem(category="Moderate")))
        self.assertFalse(self.retirement_reason(pending))
        reply_id = self.publish(pending, self.draft(pending))
        assert reply_id is not None
        view = self.store.snapshot()
        self.assertEqual(view.get(reply_id).metadata["responding_to_ids"], [source.id])
        self.assertEqual(view.get(other.id).metadata["exchange_status"], "pending")
        self.assertEqual(view.get(meta.id).metadata["exchange_status"], "pending")

    def test_reminding_a_pending_stop_never_dispatches_a_second_termination(self) -> None:
        source = self.submit("Pause now and tell me where you stop.")
        request = self.prepare(source, idle=False)
        request.body_target = BodyRunTarget(run_id="walk", execution_epoch=3, state="running")
        accepted = self.control.accept_triage(self.classify(request, TriageItem(category="Critical", body_operation="stop")))
        action_id = accepted.routine_task_action_ids[source.id]
        pending = PendingDispatch.model_validate(self.store.snapshot().get(action_id).metadata)
        self.assertEqual(pending.dispatch_target, "self_management")
        self.assertEqual(pending.dispatch_payload.arguments.operation, "terminate")
        nudge = self.submit("Keep that hold. Still waiting on your position.")
        reminder = self.prepare(nudge, idle=False)
        self.assertEqual(reminder.pending_report_id, source.id)
        result = self.control.accept_triage(self.classify(reminder, TriageItem(category="Critical", body_operation="reminder")))
        self.assertFalse(result.routine_task_action_ids)
        self.assertFalse(self.control.reconsideration_required(source.id))
        self.assertEqual(self.control.report_reminders(source.id), {nudge.id})
        self.assertEqual([row.id for row in self.store.all_knoxels.values() if isinstance(row, ActionSchemaRecord)], [action_id])
