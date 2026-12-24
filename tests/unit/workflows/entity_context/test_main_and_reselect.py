"""Actual main commit and ordinary reselect boundaries without model substitution.

The CycleWork values are explicit host-boundary inputs. The separate live gate
exercises model extraction; these checks establish atomic state and recovery.
"""
from __future__ import annotations

import asyncio

from workflows.memory_consolidation.artifact_consolidation import Consolidator
from pm.host.application import Application

from pathlib import Path
from datetime import datetime, timedelta
from typing import Literal
from tempfile import TemporaryDirectory
import unittest

from pm import vclock
from pm.bus.bus import BusSystem
from pm.bus.envelopes import Envelope, new_envelope
from pm.context_render.story import record_view
from pm.context_render.window import ShardContextCandidates, ShardContextRequest
from pm.memory.bash_view import MemoryBashEnvironment, MemoryBashTarget
from pm.memory.dependencies import capture_source
from pm.memory.store import MemoryStore
from pm.memory.retrieval import RecallPolicy
from pm.records.base import Provenance, RecordScope
from pm.llm.activation import ModelActivation
from pm.llm.config import load_config, resolve_connection
from pm.llm.stage_model import LazyStageModel
from pm.records.cycle_records import StimulusGroup
from pm.records.cycle_state import CycleState, PersonaConfig
from pm.records.enums import ActionType, EntityClass, FeatureType, SourceKind
from pm.records.global_workspace import GwtTurnRecord
from pm.records.memory_records import ActionSchemaRecord, Entity, Feature, RealityRecord
from pm.records.workspace import ShardKey
from workflows.main_cognition.interval_review import build_interval_review
from workflows.cognitive_control.host import CognitiveControl
from workflows.entity_context.owner import EntityContextOwner, active_claims
from workflows.entity_context.schemas import EntityClaimDraft, EntityExtractionDraft, InteractionClaim
from workflows.input_triage.entity_updates import capture_entity_extraction, hydrate_entity_extraction
from workflows.input_triage.schemas import EarlyTriageAssessment, InputSourcePayload, TriageEvidence
from workflows.interaction.host import Interaction
from workflows.interaction.schemas import InteractionDecision, InteractionOutcome, InteractionReceipt, InteractionRequest
from workflows.main_cognition.cycle_work import CycleRequest, CycleWork
from workflows.main_cognition.entity_updates import EntityActionMetadata, prepare_entity_beliefs
from workflows.main_cognition.host import MainCogLoop, MainCognitionOptions
from workflows.main_cognition.phases.decide import conversation_instruction, decision_check
from workflows.main_cognition.phases.intake import start
from workflows.main_cognition.phases.appraise import apply_needs, before_appraisal
from workflows.main_cognition.needs_contract import NeedsAnswer
from workflows.main_cognition.needs_evidence import build_packet
from workflows.main_cognition.schemas import ActionDispatch, ActionRequest, BeliefUpdate, CorrectionCheck, PendingDispatch, RouteChoice, Stimulus, TriageItem, TriageResult
from workflows.public_speech.public_context import build_public_context
from workflows.public_speech.publication import commit_public_reply
from workflows.public_speech.situational_guidance import build_situational_guidance
from workflows.public_speech.task_receipts import TaskReceipt
from workflows.public_speech.user_input import UserInputProxy
from pm.memory.dependencies import source_fingerprint


ROOT = Path(__file__).resolve().parents[4]


class MainBoundary(MainCogLoop):
    """Expose the real host's deterministic finished-kernel acceptance boundary."""

    ghost: MemoryStore

    def accept_boundary(self, work: CycleWork, envelope: Envelope, environment: MemoryBashEnvironment) -> None:
        """Set the exact frozen invocation evidence, then call production publication."""
        assert environment.ghost_view is not None
        self.last_environment = environment
        self._memory_view = environment.ghost_view
        self._stimulus_ids = [item.knoxel_id for item in work.request.stimuli]
        self._stimulus_dependencies = {key: capture_source(environment.ghost_view, key, current_head=True)
                                       for key in self._stimulus_ids}
        work.request.memory_trace = self._retrieve(work.request.stimuli, environment.ghost_view,
            [environment.ghost_view.get(key) for key in self._stimulus_ids]).trace
        audience = ShardContextRequest(companion_name=work.request.companion_name, user_name=work.request.user_name,
            main_tick=self.ghost.current_tick_id, as_of_utc=work.request.cycle_time,
            excluded_ids=frozenset(self._stimulus_ids))
        work.request.shard_window = ShardContextCandidates.read(environment.ghost_view, audience).capture()
        self.invocation_id = "main-boundary-" + str(len(self.ghost.states))
        self.publish_output(work.model_dump(mode="json"), [envelope])


class MainAndReselectTests(unittest.TestCase):
    """Exercise the accepted owner and real memory batches at concurrency boundaries."""

    def setUp(self) -> None:
        previous_clock = vclock.active()
        self.clock = vclock.VirtualClock(datetime(2026, 11, 12, 10, 0))
        vclock.install(self.clock)
        self.addCleanup(vclock.install, previous_clock)
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.store = MemoryStore(PersonaConfig(user_name="Jesse", companion_name="Spamuel"))
        for name, kind in (("Spamuel", EntityClass.Self), ("Jesse", EntityClass.Human)):
            self.store.store_knoxel(Entity(content=name, aliases=[], entity_class=kind))
        self.self_id = self.store.get_entity_id("Spamuel")
        self.partner_id = self.store.get_entity_id("Jesse")
        assert self.self_id is not None and self.partner_id is not None
        initial = self.store.begin_batch("foundation", new_tick=True, embed=False)
        initial.depend_on(self.store.revisions)
        initial.set_gwt(GwtTurnRecord(tick_id=initial.tick_id), CycleState(tick_id=initial.tick_id))
        self.store.commit(initial)
        self.bus = BusSystem()
        self.events: list[Envelope] = []
        self.bus.subscribe("evidence", lambda envelope: True, self.events.append)
        self.owner = EntityContextOwner(self.store)
        self.input = UserInputProxy("user_input", Application(self.bus, []), self.store, lambda text: None)
        self.target = MemoryBashTarget(self.store, recovery_only=True)
        self.main = MainBoundary("main_cog", self.input.application, None, consolidator=Consolidator(self.store),
            ghost=self.store, working_target=self.target, options=MainCognitionOptions(),
            stage_model=LazyStageModel(resolve_connection(load_config(ROOT / "config.yaml.example")), ModelActivation()),
            workflow=ROOT / "workflows/main_cognition/main_cognition.workflow.md", runtime_root=Path(self.directory.name))
        self.main.entity_context_owner = self.owner

    def submit(self, text: str) -> Envelope:
        correlation = self.input.submit(text)
        source = next(item for item in self.store.all_features if item.metadata.get("exchange_correlation") == correlation)
        return new_envelope("user_input", "data", "user.input", correlation, {"knoxel_id": source.id})

    def maintain(self, envelope: Envelope, statement: str, ability: Literal["can", "cannot", "unknown"], *,
                 review_after_utc: datetime | None = None, claim_key: str = "availability.respond",
                 replace: bool = True) -> int:
        """Apply an explicit semantic boundary input through real capture and owner staging."""
        source_id = InputSourcePayload.model_validate(envelope.payload).knoxel_id
        view = self.store.recovery_snapshot(capture=False)
        assert self.partner_id is not None and self.self_id is not None
        extraction = capture_entity_extraction(self.owner, view, subject_ids=[self.partner_id],
            observer_entity_id=self.self_id, source_ids=[source_id], evidence_ids=[source_id],
            as_of_utc=vclock.utcnow(), token_budget=4096)
        previous = active_claims(view, key=extraction.families[0].key)
        draft = EntityClaimDraft(subject_entity_id=self.partner_id, source_ids=[source_id], exact_quote=statement,
            layer="situation", claim_key=claim_key, statement=statement, epistemic_kind="report",
            confidence=1.0, interaction=InteractionClaim(dimension="respond", ability=ability)
            if claim_key == "availability.respond" else None, review_after_utc=review_after_utc,
            correction_target_ids=[item.claim_id for item in previous if replace and item.claim_key == claim_key])
        proposal = hydrate_entity_extraction(extraction, EntityExtractionDraft(claims=[draft]), producer="immediate")[0]
        batch = self.store.begin_batch("maintain-" + str(source_id), embed=False)
        batch.preserve_on_recovery()
        result = self.owner.stage_update(batch, proposal)
        self.assertEqual(result.disposition, "staged")
        self.store.commit(batch)
        assert result.staged_receipt_id is not None
        return result.staged_receipt_id

    def work(self, envelope: Envelope, environment: MemoryBashEnvironment, *, reply: bool = False) -> CycleWork:
        """Build a typed finished-kernel boundary input without claiming model generation."""
        view = environment.ghost_view
        assert view is not None and self.partner_id is not None
        source_id = InputSourcePayload.model_validate(envelope.payload).knoxel_id
        source = view.get(source_id)
        key = ShardKey(kind="entity", ref=str(self.partner_id))
        state = CycleState(tick_id=0, stimulus_groups=[StimulusGroup(key=key, stimulus_ids=[source_id],
                                                                  correlation_id=envelope.correlation_id)])
        state.workspace.ensure_shard(key)
        request = CycleRequest(companion_name="Spamuel", user_name="Jesse", self_entity_id=self.self_id,
            user_entity_id=self.partner_id, entity_names={self.partner_id: "Jesse"},
            stimuli=[Stimulus(knoxel_id=source_id, source="user_input", text=source.content,
                              correlation_id=envelope.correlation_id, entity_id=self.partner_id)],
            records={source_id: record_view(source)}, situational_guidance=[build_situational_guidance(view,
                as_of_utc=vclock.utcnow(), companion_name="Spamuel", user_name="Jesse")],
            interval_review=build_interval_review(view, after_record_id=None))
        work = CycleWork(request=request, state=state)
        work.affect.felt = "The report matters."
        work.experience.text = "The character considers the new report."
        work.experience.record_id = -2
        if reply:
            work.dispatches = [ActionDispatch(action_id="boundary-public-choice", workflow_name="dialogue_story",
                action_type="Reply", content="The character answers the report.", group=key, stimulus_ids=[source_id],
                correlation_id=envelope.correlation_id, status="dispatched")]
        return work

    def test_stale_entity_proposal_preserves_actual_main_appraisal(self) -> None:
        source = self.submit("I cannot answer for now.")
        frozen = self.target.open("before-direct-update")
        work = self.work(source, frozen)
        source_id = work.request.stimuli[0].knoxel_id
        work.context.belief_updates = [BeliefUpdate(source_id=source_id, quote="I cannot answer for now.",
                                                  belief_key="availability.respond", entity_layer="situation")]
        self.maintain(source, "I cannot answer for now.", "cannot")
        self.main.accept_boundary(work, source, frozen)
        selection = next(item for item in reversed(self.store.all_features) if item.metadata.get("operation") == "action_selection")
        self.assertEqual(selection.metadata["entity_update_outcomes"][0]["disposition"], "deferred")
        self.assertEqual(selection.metadata["entity_update_outcomes"][0]["reason"], "stale_parent")
        self.assertEqual(sum(source_id in state.claimed_ids() for state in self.store.states), 1)
        self.assertTrue(any(item.metadata.get("origin") == "appraisal" for item in self.store.all_features))

    def test_only_verified_target_survives_unrelated_append_and_public_reply_is_reconsidered(self) -> None:
        self.maintain(self.submit("I cannot answer for now."), "I cannot answer for now.", "cannot")
        self.maintain(self.submit("I left the desk."), "I left the desk.", "unknown", claim_key="location")
        returned = self.submit("I can answer now.")
        frozen = self.target.open("correction-before-unrelated-append")
        cycle = self.work(returned, frozen, reply=True)
        partner = cycle.request.situational_guidance[0].partner
        assert partner is not None and frozen.ghost_view is not None
        key = partner.entity_contexts[0].key
        before = {item.claim_key: item.claim_id for item in active_claims(frozen.ghost_view, key=key)}
        source_id = cycle.request.stimuli[0].knoxel_id
        cycle.context.belief_updates = [BeliefUpdate(source_id=source_id, quote="I can answer now.",
            belief_key="respond_now", correction=True, correction_target_ids=list(before.values()))]
        cycle.context.correction_checks = [CorrectionCheck(source_id=source_id, speaker_entity_id=key.subject_entity_id,
            subject_entity_id=key.subject_entity_id, target_id=target, quote="I can answer now.",
            belief_key="respond_now", verdict="replace" if name == "availability.respond" else "unrelated")
            for name, target in before.items()]
        intervening = self.maintain(self.submit("I found my keys."), "I found my keys.", "unknown", claim_key="keys")
        self.main.accept_boundary(cycle, returned, frozen)
        selection = next(item for item in reversed(self.store.all_features) if item.metadata.get("operation") == "action_selection")
        deferred, accepted = selection.metadata["entity_update_outcomes"]
        self.assertEqual(deferred["reason"], "stale_parent")
        self.assertEqual(accepted["disposition"], "staged")
        self.assertEqual(accepted["current_parent_receipt_id"], intervening)
        self.assertEqual(selection.metadata["entity_correction_origins"][accepted["proposal_id"]], deferred["proposal_id"])
        current = active_claims(self.store.snapshot(capture=False), key=key)
        self.assertEqual({row.claim_key for row in current}, {"keys", "location", "respond_now"})
        self.assertTrue(selection.metadata["entity_deferred_actions"])
        self.assertFalse(any(event.topic == "action.request" for event in self.events))
        # A repeated acceptance points back to the same committed child.
        original, = prepare_entity_beliefs(self.owner, frozen.ghost_view, cycle.context.belief_updates,
            observer_entity_id=key.observer_entity_id, permitted_source_ids={source_id},
            checks=cycle.context.correction_checks).proposals
        retry = self.store.begin_batch("repeated-correction", embed=False)
        previous = self.owner.stage_update(retry, original)
        child = self.owner.fresh_correction(retry, original, previous)
        assert child is not None
        self.assertEqual(self.owner.stage_update(retry, child).staged_receipt_id, accepted["staged_receipt_id"])
        self.assertFalse(retry.created_ids)

    def test_conflicting_append_prevents_reissuing_a_stale_correction(self) -> None:
        self.maintain(self.submit("I cannot answer."), "I cannot answer.", "cannot")
        returned = self.submit("I can answer now.")
        frozen = self.target.open("before-conflict")
        cycle = self.work(returned, frozen)
        partner = cycle.request.situational_guidance[0].partner
        assert partner is not None
        prior = partner.entity_contexts[0]
        cycle.context.belief_updates = [BeliefUpdate(source_id=cycle.request.stimuli[0].knoxel_id,
            quote="I can answer now.", belief_key="availability.respond", correction=True,
            correction_target_ids=[item.claim.claim_id for item in prior.claims])]
        self.maintain(self.submit("I am unavailable again."), "I am unavailable again.", "cannot", replace=False)
        self.main.accept_boundary(cycle, returned, frozen)
        selection = next(item for item in reversed(self.store.all_features) if item.metadata.get("operation") == "action_selection")
        outcome, = selection.metadata["entity_update_outcomes"]
        self.assertEqual(outcome["reason"], "stale_parent")
        self.assertFalse(selection.metadata["entity_correction_origins"])
        self.assertEqual(len(active_claims(self.store.snapshot(capture=False), key=prior.key)), 2)

    def test_scoped_recall_refills_with_original_correction_and_execution_before_fitting(self) -> None:
        original = self.submit("The handwritten letter came from a friend.")
        self.maintain(original, "The handwritten letter came from a friend.", "unknown", claim_key="sender")
        advance = self.store.begin_batch("next-tick", new_tick=True, embed=False)
        advance.depend_on(self.store.revisions)
        advance.set_gwt(GwtTurnRecord(tick_id=advance.tick_id), CycleState(tick_id=advance.tick_id))
        self.store.commit(advance)
        correction = self.submit("It came from my sibling instead.")
        self.maintain(correction, "It came from my sibling instead.", "unknown", claim_key="sender")
        workflow = self.store.store_knoxel(Feature(content="Filed the letter.", feature_type=FeatureType.WorldEvent,
            causal=True, metadata={"memory_kind": "executed_event"},  # pm-lint: allow PM005 -- execution metadata on the stored event
            provenance=Provenance(source_kind=SourceKind.Workflow, source_ref="filing")))
        other = self.store.store_knoxel(RealityRecord(content="Other reality"))
        hidden = self.store.store_knoxel(Feature(content="Filed a handwritten letter.", scope=RecordScope(reality_id=other.id),
            feature_type=FeatureType.WorldEvent, causal=True, metadata={"memory_kind": "executed_event"},  # pm-lint: allow PM005 -- execution metadata on the stored event
            provenance=Provenance(source_kind=SourceKind.Workflow, source_ref="filing")))
        assert self.self_id is not None
        echoes = [self.store.store_knoxel(Feature(content="I filed the handwritten letter.",
            feature_type=FeatureType.Dialogue, entity_id=self.self_id, causal=True)) for _ in range(5)]
        current = self.submit("Who sent the handwritten letter and was it filed?")
        current_id = InputSourcePayload.model_validate(current.payload).knoxel_id
        original_id = InputSourcePayload.model_validate(original.payload).knoxel_id
        correction_id = InputSourcePayload.model_validate(correction.payload).knoxel_id
        scope = workflow.scope
        view = self.store.snapshot(capture=False)
        recall = asyncio.run(self.store.retrieve_experiences("filed handwritten letter", view=view, limit=3,
            scopes={(scope.reality_id, scope.frame.value)}, recall=RecallPolicy(
                current_event_ids=frozenset({current_id}), observer_entity_id=self.self_id, event_evidence=True)))
        self.assertEqual(set(recall.trace.selected_ids), {original_id, correction_id, workflow.id})
        self.assertEqual(set(recall.trace.speech_only_excluded_ids).intersection(row.id for row in echoes),
                         {row.id for row in echoes})
        self.assertNotIn(hidden.id, recall.trace.selected_ids)
        reasons = {row.knoxel_id: row.reasons for row in recall.matches}
        self.assertIn("correction_source", reasons[correction_id])
        self.assertIn("contains_corrected_claim", reasons[original_id])
        self.assertIn("workflow_outcome", reasons[workflow.id])
        first = view.get(original_id)
        before = asyncio.run(self.store.retrieve_experiences("handwritten letter", view=view, limit=3,
            frontier=(first.tick_id, first.sub_tick_id), recall=RecallPolicy(
                current_event_ids=frozenset(), observer_entity_id=self.self_id, event_evidence=True)))
        self.assertNotIn(correction_id, before.trace.selected_ids)
        self.assertFalse(any("contains_corrected_claim" in item.reasons for item in before.matches))

    def test_corrected_note_author_reaches_next_host_recall_after_stale_commit(self) -> None:
        original = "a friend hand-wrote me a note and left it on my keyboard this morning"
        first = self.submit(original)
        self.maintain(first, original, "unknown", claim_key="friend_handwritten_note_received")
        quote = "that note wasn't from a friend. it was from my sister."
        replacement = self.submit(quote)
        frozen = self.target.open("before-author-update")
        cycle = self.work(replacement, frozen)
        partner = cycle.request.situational_guidance[0].partner
        assert partner is not None and frozen.ghost_view is not None
        key = partner.entity_contexts[0].key
        previous, = active_claims(frozen.ghost_view, key=key)
        source_id = cycle.request.stimuli[0].knoxel_id
        # A controlled review verdict enters the production host boundary.
        cycle.context.belief_updates = [BeliefUpdate(source_id=source_id, quote=quote, correction=True,
            subject_entity_id=key.subject_entity_id, entity_layer="situation", belief_key="handwritten_note_provenance",
            correction_target_ids=[previous.claim_id])]
        cycle.context.correction_checks = [CorrectionCheck(source_id=source_id, speaker_entity_id=key.subject_entity_id,
            subject_entity_id=key.subject_entity_id, target_id=previous.claim_id, quote=quote,
            belief_key="handwritten_note_provenance", verdict="replace")]
        self.maintain(self.submit("The star is bent."), "The star is bent.", "unknown", claim_key="star_shape")
        self.main.accept_boundary(cycle, replacement, frozen)
        selection = next(item for item in reversed(self.store.all_features) if item.metadata.get("operation") == "action_selection")
        self.assertEqual([item["reason"] for item in selection.metadata["entity_update_outcomes"]],
                         ["stale_parent", "accepted"])
        current = active_claims(self.store.snapshot(capture=False), key=key)
        self.assertEqual({row.statement for row in current}, {quote, "The star is bent."})
        question = self.submit("Who left the handwritten note on my keyboard?")
        self.main.last_environment = self.target.open("after-author-correction")
        request = CycleRequest.model_validate(self.main.prepare_input([question]))
        by_id = {row.knoxel_id: row for row in request.memory_candidates}
        self.assertNotIn(request.stimuli[0].knoxel_id, by_id.keys())
        self.assertIn("correction_source", by_id[source_id].reasons)
        self.assertIn(quote, by_id[source_id].text)
        self.assertIn("contains_corrected_claim", by_id[InputSourcePayload.model_validate(first.payload).knoxel_id].reasons)

    def defer_task_reply(self, receipt: TaskReceipt) -> Envelope:
        original = self.submit("Please check the sand.")
        source_id = InputSourcePayload.model_validate(original.payload).knoxel_id
        action = self.store.store_knoxel(ActionSchemaRecord(action_type=ActionType.Reply,
            content="Report what happened.", metadata={"action_id": receipt.run_id,
                "dispatch_correlation": original.correlation_id, "dispatch_status": "pending"}))
        self.main.defer_public_action(ActionRequest(action_id=receipt.run_id, knoxel_id=action.id,
            action_origin="task_reply", task_receipt=receipt, partner_entity_id=self.partner_id,
            stimuli=[Stimulus(knoxel_id=source_id, source="user_input", correlation_id=original.correlation_id)]))
        self.assertEqual(self.events[-1].topic, "entity.action_reconsider")
        return self.events[-1]

    def reconsider(self, batch: list[Envelope], *, action_type: Literal["Reply", "ToolCallAndReply"] = "Reply",
                   answer_ids: list[int] | None = None) -> None:
        self.main.invocation_id = "reconsider-" + str(len(self.store.states))
        self.main.last_environment = MemoryBashTarget(self.store).open(self.main.invocation_id)
        cycle = start(CycleRequest.model_validate(self.main.prepare_input(batch)))
        # A finished cycle carries an explicit appraisal even when no axis moved.
        current = before_appraisal(cycle)
        packet = build_packet(cycle, current.state_needs)
        apply_needs(cycle, cycle.appraisal, packet, NeedsAnswer(changes=[]), prestate=current)
        group, = cycle.state.stimulus_groups
        if answer_ids:
            offered = decision_check(cycle, group).eligible_answer_ids
            self.assertTrue(offered.issuperset(answer_ids))
            self.assertIn("Earlier turn awaiting a reply", conversation_instruction(cycle, group))
        cycle.experience.text = "Considering what Jesse asked."
        cycle.experience.record_id = -2
        cycle.dispatches = [ActionDispatch(action_id="reconsidered", action_type=action_type,
            answer_ids=answer_ids,
            workflow_name="dialogue_story" if action_type == "Reply" else "minecraft",
            content="Answer Jesse." if action_type == "Reply" else "Check the path to the bridge.",
            group=group.key, stimulus_ids=group.stimulus_ids,
            correlation_id=group.correlation_id, status="dispatched")]
        self.main.publish_output(cycle.model_dump(mode="json"), batch)  # pm-lint: allow PM007 -- finished-kernel wire contract

    def test_fresh_dialogue_keeps_old_admission_in_history_only(self) -> None:
        marker = self.defer_task_reply(TaskReceipt(workflow_name="minecraft", run_id="dig",
            state="running", admission_only=True))
        question = self.submit("Which block broke first?")
        current = self.submit("I'm having a quiet morning. How are you?")
        self.reconsider([marker, question, current])
        event, = [item for item in self.events if item.topic == "action.request"]
        reply = ActionRequest.model_validate(event.payload)
        self.assertEqual(event.correlation_id, current.correlation_id)
        self.assertEqual(reply.action_origin, "main")
        self.assertIsNone(reply.task_receipt)
        self.assertEqual([item.correlation_id for item in reply.stimuli],
                         [question.correlation_id, current.correlation_id])
        assert reply.knoxel_id is not None
        action = self.store.get_knoxel_by_id(reply.knoxel_id)
        assert isinstance(action, ActionSchemaRecord)
        stored = PendingDispatch.model_validate(action.metadata).dispatch_payload
        self.assertEqual(stored.action_origin, "main")
        self.assertIsNone(stored.task_receipt)
        self.assertEqual(stored.stimuli, reply.stimuli)
        marker_id = InputSourcePayload.model_validate(marker.payload).knoxel_id
        self.assertIn(marker_id, self.store.states[-1].claimed_ids())
        public = build_public_context(self.store, reply)
        self.assertNotIn(marker_id, [item.knoxel_id for item in public.evidence])

    def test_terminal_marker_alone_retains_the_exact_task_receipt(self) -> None:
        receipt = TaskReceipt(workflow_name="minecraft", run_id="dig", state="cancelled")
        marker = self.defer_task_reply(receipt)
        self.reconsider([marker])
        event, = [item for item in self.events if item.topic == "action.request"]
        reply = ActionRequest.model_validate(event.payload)
        self.assertEqual(event.correlation_id, marker.correlation_id)
        self.assertEqual(reply.action_origin, "task_reply")
        self.assertEqual(reply.task_receipt, receipt)

    def test_terminal_marker_alone_cannot_restart_a_worker(self) -> None:
        marker = self.defer_task_reply(TaskReceipt(workflow_name="minecraft", run_id="dig", state="cancelled"))
        self.reconsider([marker], action_type="ToolCallAndReply")
        self.assertFalse(any(item.topic == "action.request" for item in self.events))
        refusal, = [item for item in self.events if item.topic == "action.receipt"]
        self.assertEqual(refusal.payload["status"], "rejected")

    def test_replaying_the_original_input_does_not_authorize_a_restart(self) -> None:
        marker = self.defer_task_reply(TaskReceipt(workflow_name="minecraft", run_id="dig", state="cancelled"))
        original, = [item for item in self.events if item.topic == "user.input"]
        self.reconsider([original, marker], action_type="ToolCallAndReply")
        self.assertFalse(any(item.topic == "action.request" for item in self.events))
        refusal, = [item for item in self.events if item.topic == "action.receipt"]
        self.assertEqual(refusal.payload["status"], "rejected")

    def test_new_direction_dispatches_with_only_its_own_input(self) -> None:
        marker = self.defer_task_reply(TaskReceipt(workflow_name="minecraft", run_id="dig", state="cancelled"))
        current = self.submit("Please check the path to the bridge instead.")
        self.reconsider([current, marker], action_type="ToolCallAndReply")
        event, = [item for item in self.events if item.topic == "action.request"]
        new_task = ActionRequest.model_validate(event.payload)
        self.assertEqual(event.correlation_id, current.correlation_id)
        self.assertEqual(new_task.action_origin, "main")
        self.assertIsNone(new_task.task_receipt)
        self.assertEqual([item.correlation_id for item in new_task.stimuli], [current.correlation_id])

    def test_stale_selected_direction_records_new_reconsideration_cause(self) -> None:
        source = self.submit("I cannot answer for now.")
        self.maintain(source, "I cannot answer for now.", "cannot")
        frozen = self.target.open("old-direction")
        work = self.work(source, frozen, reply=True)
        returned = self.submit("I can answer now.")
        self.maintain(returned, "I can answer now.", "can")
        self.main.accept_boundary(work, source, frozen)
        self.assertFalse(any(event.topic == "action.request" for event in self.events))
        markers = [item for item in self.store.all_features if "entity_action_reconsideration" in item.metadata]
        self.assertEqual(len(markers), 1)
        marker = EntityActionMetadata.model_validate(markers[0].metadata).entity_action_reconsideration
        action = self.store.snapshot({marker.action_record_id}).get(marker.action_record_id)
        self.assertIsInstance(action, ActionSchemaRecord)
        self.assertEqual(action.metadata["dispatch_status"], "deferred")
        self.assertEqual(PendingDispatch.model_validate(action.metadata).dispatch_payload.gwt_tick, self.store.states[-1].tick_id)
        self.assertEqual(sum(event.topic == "entity.action_reconsider" for event in self.events), 1)
        self.assertEqual(sum(work.request.stimuli[0].knoxel_id in state.claimed_ids() for state in self.store.states), 1)

    def test_followup_during_triage_belongs_to_the_next_main_cycle(self) -> None:
        first = self.submit("Who wrote the note?")
        followup = self.submit("That can wait. What next?")
        frozen = self.target.open("both-visible-first-admitted")
        cycle = self.work(first, frozen, reply=True)
        self.events.clear()
        self.main.accept_boundary(cycle, first, frozen)
        self.assertFalse(any(item.topic in {"user.input", "action.request"} for item in self.events))
        marker, = [item for item in self.events if item.topic == "entity.action_reconsider"]
        self.assertTrue(self.main.accepts(marker))
        saved, = [item for item in self.store.all_features if "entity_action_reconsideration" in item.metadata]
        cause = EntityActionMetadata.model_validate(saved.metadata).entity_action_reconsideration
        self.assertIsNone(cause.refresh_input_id)
        followup_id = InputSourcePayload.model_validate(followup.payload).knoxel_id
        self.assertIn(f"Partner input {followup_id}", cause.reason)
        self.assertNotIn(followup_id, self.store.states[-1].claimed_ids())

    def test_same_reply_can_cover_both_untracked_turns_without_reappraisal(self) -> None:
        first = self.submit("Give the new sandwich a name.")
        followup = self.submit("And what goes in it?")
        frozen = self.target.open("both-visible-first-admitted")
        cycle = self.work(first, frozen, reply=True)
        cycle.request.stimuli[0].kind = "user.input"
        self.events.clear()
        self.main.accept_boundary(cycle, first, frozen)
        marker, = [item for item in self.events if item.topic == "entity.action_reconsider"]
        first_id = InputSourcePayload.model_validate(first.payload).knoxel_id
        followup_id = InputSourcePayload.model_validate(followup.payload).knoxel_id
        self.reconsider([followup, marker], answer_ids=[first_id, followup_id])
        self.assertNotIn(first_id, self.store.states[-1].claimed_ids())
        event, = [item for item in self.events if item.topic == "action.request"]
        request = ActionRequest.model_validate(event.payload)
        draft = build_public_context(self.store, request)
        self.assertEqual(draft.stimulus_user_ids, [first_id, followup_id])
        self.assertFalse(draft.answered_matter_ids)
        reply_id = commit_public_reply(self.store, "Brie Mine. Brie and cranberry.", event.correlation_id,
            commit_id="two-part-answer", action_id=request.knoxel_id, context=draft,
            addressee_entity_id=request.partner_entity_id)
        self.assertIsNotNone(reply_id)
        saved = self.store.snapshot()
        for key in (first_id, followup_id):
            self.assertEqual(saved.get(key).metadata["exchange_status"], "resolved")
            self.assertEqual(saved.get(key).metadata["public_reply_id"], reply_id)

    def test_overtaken_speech_wakes_only_the_newer_local_exchange(self) -> None:
        self.main.interaction_enabled = True
        first = self.submit("Who wrote the note?")
        frozen = self.target.open("question")
        cycle = self.work(first, frozen, reply=True)
        followup = self.submit("That can wait. What next?")
        self.events.clear()
        self.main.accept_boundary(cycle, first, frozen)
        self.assertFalse(any(item.topic in {"entity.action_reconsider", "action.request"} for item in self.events))
        wake, = [item for item in self.events if item.topic == "user.input"]
        self.assertEqual(wake.correlation_id, followup.correlation_id)
        self.assertEqual(wake.target, "interaction")
        self.assertFalse(self.main.accepts(wake))
        self.assertEqual(wake.payload, followup.payload)
        marker, = [item for item in self.store.all_features if "entity_action_reconsideration" in item.metadata]
        saved = EntityActionMetadata.model_validate(marker.metadata).entity_action_reconsideration
        self.assertEqual(saved.refresh_input_id, InputSourcePayload.model_validate(followup.payload).knoxel_id)
        self.assertNotIn(saved.request.content, marker.content)

    def test_own_staged_entity_correction_defers_old_direction_and_updates_shard(self) -> None:
        first = self.submit("I cannot answer for now.")
        self.maintain(first, "I cannot answer for now.", "cannot")
        returned = self.submit("I can answer now.")
        frozen = self.target.open("before-main-correction")
        work = self.work(returned, frozen, reply=True)
        context = work.request.situational_guidance[0].partner
        assert context is not None
        prior = context.entity_contexts[0]
        work.context.belief_updates = [BeliefUpdate(source_id=work.request.stimuli[0].knoxel_id,
            quote="I can answer now.", belief_key="availability.respond", correction=True,
            correction_target_ids=[item.claim.claim_id for item in prior.claims], entity_layer="situation")]
        self.main.accept_boundary(work, returned, frozen)
        selection = next(item for item in reversed(self.store.all_features) if item.metadata.get("operation") == "action_selection")
        self.assertEqual(selection.metadata["entity_update_outcomes"][0]["disposition"], "staged")
        self.assertTrue(selection.metadata["entity_deferred_actions"])
        self.assertFalse(any(event.topic == "action.request" for event in self.events))
        staged_id = selection.metadata["entity_update_outcomes"][0]["staged_receipt_id"]
        assert self.partner_id is not None
        shard = self.store.states[-1].workspace.entity_shards[self.partner_id]
        self.assertIn(staged_id, shard.item_ids())

    def test_stale_ordinary_reply_gets_new_semantic_selection_identity(self) -> None:
        source = self.submit("I cannot answer for now.")
        self.maintain(source, "I cannot answer for now.", "cannot", review_after_utc=vclock.utcnow() + timedelta(minutes=1))
        control = CognitiveControl("control", Application(self.bus, []), None, ghost=self.store)
        control.enable_input_triage()
        source_id = InputSourcePayload.model_validate(source.payload).knoxel_id
        view = self.store.recovery_snapshot(capture=False)
        fingerprints = {source_id: source_fingerprint(view.get(source_id))}
        control.accept_triage(EarlyTriageAssessment(source_ids=[source_id], source_fingerprints=fingerprints,
            guidance_tick=self.store.states[-1].tick_id,
            evidence=TriageEvidence(record_fingerprints=fingerprints, commit_ids=sorted(view.commit_ids), current_head_ids=[source_id]),
            result=TriageResult(items=[TriageItem(knoxel_id=source_id, category="Moderate", reasoning="Boundary input.")])))
        module = Interaction("interaction", Application(self.bus, []), None, ghost=self.store,
            working_target=self.target, tools_factory=None, runtime_root=Path(self.directory.name),
            workflow=ROOT / "workflows/interaction/interaction.workflow.md")
        module.cognitive_control = control
        module.main_cognition = self.main
        module.last_environment = self.target.open("ordinary-old")
        request = InteractionRequest.model_validate(module.prepare_input([source]))
        key = ShardKey(kind="entity", ref=str(self.partner_id))
        receipt = InteractionReceipt(selection_id=request.selection_id, source_ids=[source_id], outcome=InteractionOutcome.Reply,
            decision=InteractionDecision(variants=[]), route=RouteChoice(action_type="Reply", workflow_name="dialogue_story"),
            dispatch=ActionDispatch(action_type="Reply", workflow_name="dialogue_story", group=key, stimulus_ids=[source_id]),
            dependencies=request.dependencies)
        module.accept_selection(receipt)
        self.clock.set(vclock.utcnow() + timedelta(minutes=2))
        self.assertEqual(module.remaining_inputs([source]), [source])
        module.refresh_selection(request.selection_id)
        self.assertEqual(module.mailbox.pending(), 1)
        module.last_environment = self.target.open("ordinary-new")
        refreshed = InteractionRequest.model_validate(module.prepare_input([source]))
        self.assertNotEqual(request.selection_id, refreshed.selection_id)
