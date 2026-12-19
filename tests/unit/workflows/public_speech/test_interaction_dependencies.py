"""Actual-store checks for ordinary interaction evidence and publication races."""
from __future__ import annotations

from tests.support import ManualClock

from pm.host.application import Application

import unittest
from typing import Literal
from uuid import uuid4

from pm import vclock
from pm.bus.bus import BusSystem
from pm.memory.snapshot import GhostConflict
from pm.memory.store import MemoryStore
from pm.records.base import RecordScope
from pm.records.cycle_state import PersonaConfig
from pm.records.enums import ActionType, EntityClass
from pm.records.memory_records import ActionSchemaRecord, Entity, Feature
from workflows.main_cognition.schemas import ActionRequest, Stimulus
from workflows.cognitive_control.host import CognitiveControl
from pm.memory.dependencies import capture_source
from pm.memory.agent_tools import MemoryReadSession, MemoryToolConfig, MemoryView
from workflows.entity_context.owner import EntityContextOwner
from workflows.entity_context.projection import project_entity_context
from workflows.entity_context.schemas import (
    EntityClaimEvidence, EntityContextClaim, EntityContextKey, EntityContextProposal,
    EntityContextView, EntityProjectionQuery, InteractionClaim,
)
from workflows.public_speech.dependencies import (
    InteractionContextChanged, PartnerFrontierChanged, capture_dependencies, validate_dependencies,
)
from workflows.public_speech.public_context import build_public_context
from workflows.public_speech.publication import commit_public_reply, exchange_record, validate_public_context
from workflows.public_speech.task_receipts import TaskReceipt
from workflows.public_speech.user_input import UserInputProxy


class InteractionDependencyTests(unittest.TestCase):
    """Exercise real evidence, lifecycle commits, and competing speech actions."""

    def setUp(self) -> None:
        self.store = MemoryStore(PersonaConfig(user_name="Jesse", companion_name="Spamuel"))
        self.partner_id = self.store.store_knoxel(Entity(content="Jesse", aliases=[], entity_class=EntityClass.Human)).id
        self.observer_id = self.store.store_knoxel(Entity(content="Spamuel", aliases=[], entity_class=EntityClass.Self)).id
        self.store.accept_import()
        self.proxy = UserInputProxy("user_input", Application(BusSystem(), [], clock=ManualClock(0)),
                                    self.store, lambda text: None)

    def action(self, text: str) -> int:
        """Persist an actual selected action for publication-boundary checks."""
        batch = self.store.begin_batch("local-selection-" + uuid4().hex)
        batch.preserve_on_recovery()
        action = batch.create(ActionSchemaRecord(content=text, action_type=ActionType.Reply,
                                                metadata={"dispatch_status": "pending"}))
        self.store.commit(batch)
        return action.id

    def test_missing_selection_owner_fails_before_publication(self) -> None:
        control = CognitiveControl("control", Application(BusSystem(), [], clock=ManualClock(0)), None, ghost=self.store)
        publication_control = control.publication_control()
        publication_control.validate_selection("")
        with self.assertRaisesRegex(RuntimeError, "injected selection owner"):
            publication_control.validate_selection("ordinary-choice-without-owner")

    def test_lifecycle_does_not_change_source_meaning_or_main_frontier(self) -> None:
        correlation = self.proxy.submit("Keep this in mind.")
        source = exchange_record(self.store, correlation)
        assert source is not None
        dependencies = capture_dependencies(self.store.snapshot(), [source.id], guidance_tick=1,
            critical_epoch=0, partner_entity_id=self.partner_id, scopes=[RecordScope()])
        commit_public_reply(self.store, "I heard you.", correlation, commit_id="first")
        validate_dependencies(self.store, dependencies, current_partner_input=True)
        self.proxy.submit("Here is another ordinary detail.")
        validate_dependencies(self.store, dependencies, current_partner_input=False)
        with self.assertRaises(GhostConflict):
            validate_dependencies(self.store, dependencies, current_partner_input=True)

    def test_planner_keeps_read_evidence_through_reply_and_detects_successor(self) -> None:
        correlation = self.proxy.submit("Please collect birch wood.")
        source = exchange_record(self.store, correlation)
        assert source is not None
        grant = MemoryView(frozenset(self.store.revisions), frozenset({(source.scope.reality_id, source.scope.frame.value)}))
        with MemoryReadSession(MemoryToolConfig(self.store, grant)) as memory:
            memory.get(source.id)
            previous_revision = self.store.revisions[source.id]
            commit_public_reply(self.store, "I heard you.", correlation, commit_id="reply-during-planning")
            self.assertGreater(self.store.revisions[source.id], previous_revision)
            with memory.guard():
                self.assertIn(source.id, {item.record_id for item in memory.inspected_sources()})
            changed = self.store.begin_batch("material-correction", embed=False)
            edited = self.store.snapshot().get(source.id).copy_for_edit()
            edited.content = "Please collect oak."
            changed.replace(edited)
            self.store.commit(changed)
            with self.assertRaises(GhostConflict), memory.guard():
                self.fail("A successor invalidates a plan that required the current head.")

    def test_another_partner_does_not_invalidate_this_exchange(self) -> None:
        correlation = self.proxy.submit("A message to this conversation.")
        source = exchange_record(self.store, correlation)
        assert source is not None
        dependencies = capture_dependencies(self.store.snapshot(), [source.id], guidance_tick=1,
            critical_epoch=0, partner_entity_id=self.partner_id, scopes=[RecordScope()])
        self.proxy.submit("A separate peer conversation.", speaker="Mara", entity_ref="peer-mara")
        validate_dependencies(self.store, dependencies, current_partner_input=True)

    def test_only_answers_to_later_inputs_from_this_partner_require_refresh(self) -> None:
        original = self.proxy.submit("What do you think?")
        source = exchange_record(self.store, original)
        assert source is not None
        other = self.proxy.submit("How are you?", speaker="Mara", entity_ref="peer-mara")
        later = self.proxy.submit("And what did you see?")
        self.proxy.submit("Tell me when you're ready.")
        dependencies = capture_dependencies(self.store.snapshot(), [source.id], guidance_tick=1,
            critical_epoch=0, partner_entity_id=self.partner_id, scopes=[RecordScope()], selected_through_id=source.id)
        commit_public_reply(self.store, "Well, thanks.", other, commit_id="unrelated")
        validate_dependencies(self.store, dependencies, current_partner_input=True)
        commit_public_reply(self.store, "Just the sea.", later, commit_id="same-partner")
        validate_dependencies(self.store, dependencies, current_partner_input=False)
        with self.assertRaises(PartnerFrontierChanged):
            validate_dependencies(self.store, dependencies, current_partner_input=True)

    def test_later_answer_during_story_composition_requires_a_fresh_choice(self) -> None:
        original = self.proxy.submit("What do you see? What do you do with a long day?")
        source = exchange_record(self.store, original)
        assert source is not None
        later = self.proxy.submit("What did you hit?")
        dependencies = capture_dependencies(self.store.snapshot(), [source.id], guidance_tick=1,
            critical_epoch=0, partner_entity_id=self.partner_id, scopes=[RecordScope()], selected_through_id=source.id)
        request = ActionRequest(partner_entity_id=self.partner_id, partner_name="Jesse", action_origin="interaction",
            interaction_dependencies=dependencies, stimuli=[Stimulus(knoxel_id=source.id)])
        draft = build_public_context(self.store, request)
        reply_id = commit_public_reply(self.store, "Gravel.", later, commit_id="newer", action_origin="task_reply")
        self.assertIsNotNone(reply_id)
        with self.assertRaises(PartnerFrontierChanged):
            build_public_context(self.store, request)
        with self.assertRaises(PartnerFrontierChanged):
            commit_public_reply(self.store, "Gravel again.", original, commit_id="duplicate", context=draft)
        self.assertNotIn("duplicate", self.store.applied_commits)
        self.assertEqual(self.store.snapshot().get(source.id).metadata["exchange_status"], "pending")
        refreshed = capture_dependencies(self.store.snapshot(), [source.id], guidance_tick=1,
            critical_epoch=0, partner_entity_id=self.partner_id, scopes=[RecordScope()], selected_through_id=source.id)
        self.assertEqual(refreshed.later_reply_id, reply_id)
        request.interaction_dependencies = refreshed
        answer = build_public_context(self.store, request)
        self.assertIsNotNone(commit_public_reply(self.store, "I sit and listen to the rain.", original,
                                                commit_id="distinct-question", context=answer))

    def test_speech_freezes_new_frontier_and_resolves_peer_input(self) -> None:
        correlation = self.proxy.submit("The peer's first line.", speaker="Mara", entity_ref="peer-mara")
        source = exchange_record(self.store, correlation)
        assert isinstance(source, Feature)
        peer_id = source.entity_id
        dependencies = capture_dependencies(self.store.snapshot(), [source.id], guidance_tick=1,
            critical_epoch=0, partner_entity_id=peer_id, scopes=[RecordScope()])
        request = ActionRequest(partner_entity_id=peer_id, partner_name="Mara", action_origin="interaction",
            interaction_dependencies=dependencies, stimuli=[Stimulus(knoxel_id=source.id)])
        original = build_public_context(self.store, request)
        later_correlation = self.proxy.submit("One more detail.", speaker="Mara", entity_ref="peer-mara")
        later = exchange_record(self.store, later_correlation)
        assert later is not None
        with self.assertRaises(PartnerFrontierChanged):
            validate_public_context(self.store, original)
        with self.assertRaises(PartnerFrontierChanged):
            build_public_context(self.store, request, late_ids=[later.id])
        refreshed_dependencies = capture_dependencies(self.store.snapshot(), [source.id, later.id], guidance_tick=1,
            critical_epoch=0, partner_entity_id=peer_id, scopes=[RecordScope(), RecordScope()])
        self.assertEqual(refreshed_dependencies.scopes, [RecordScope()])
        refreshed_request = request.model_copy(update={"interaction_dependencies": refreshed_dependencies})
        refreshed = build_public_context(self.store, refreshed_request, late_ids=[later.id])
        validate_public_context(self.store, refreshed)
        self.assertEqual(set(refreshed.stimulus_user_ids), {source.id, later.id})
        reply_id = commit_public_reply(self.store, "I heard both lines.", later_correlation,
                                      commit_id="peer-answer", context=refreshed)
        self.assertIsNotNone(reply_id)
        for correlation_id in (correlation, later_correlation):
            resolved = exchange_record(self.store, correlation_id)
            assert resolved is not None
            self.assertEqual(resolved.metadata["public_reply_id"], reply_id)

    def test_a_successor_rejects_current_authority(self) -> None:
        correlation = self.proxy.submit("An original statement.")
        source = exchange_record(self.store, correlation)
        assert source is not None
        dependencies = capture_dependencies(self.store.snapshot(), [source.id], guidance_tick=1,
            critical_epoch=0, partner_entity_id=self.partner_id, scopes=[RecordScope()])
        batch = self.store.begin_batch("correct-source")
        corrected = source.copy_for_edit()
        corrected.content = "The corrected statement."
        batch.replace(corrected)
        self.store.commit(batch)
        with self.assertRaises(GhostConflict):
            validate_dependencies(self.store, dependencies, current_partner_input=False)
        with self.assertRaises(InteractionContextChanged):
            validate_dependencies(self.store, dependencies, current_partner_input=True)

    def entity_estimate(self, correlation: str, *, ability: Literal["can", "cannot", "unknown"]) -> EntityContextView:
        """Accept an explicit boundary proposal in the actual entity owner and store."""
        source = exchange_record(self.store, correlation)
        assert source is not None
        owner = EntityContextOwner(self.store)
        key = EntityContextKey(subject_entity_id=self.partner_id, observer_entity_id=self.observer_id,
                               scope=source.scope)
        now = vclock.utcnow()
        with self.store.lock:
            view = self.store.snapshot(capture=False)
            claim = EntityContextClaim(layer="situation", claim_key="interaction.respond",
                statement=source.content, epistemic_kind="report", confidence=0.9,
                observed_at_utc=source.timestamp_world_begin, applicable_from_utc=source.timestamp_world_begin,
                interaction=InteractionClaim(dimension="respond", ability=ability),
                evidence=[EntityClaimEvidence(source=capture_source(view, source.id, current_head=True),
                                               exact_quote=source.content)])
            proposal = EntityContextProposal(proposal_id=uuid4().hex, key=key,
                parent_receipt_id=owner.current_head(view, key), producer="immediate",
                input_commit_ids=sorted(view.commit_ids), claims=[claim])
            batch = self.store.begin_batch("entity-" + proposal.proposal_id, embed=False)
            self.assertEqual(owner.stage_update(batch, proposal).disposition, "staged")
            batch.preserve_on_recovery()
            self.store.commit(batch)
        return project_entity_context(self.store.snapshot(capture=False),
            query=EntityProjectionQuery(key=key, claim_keys=["interaction.respond"], token_budget=3000),
            as_of_utc=now)

    def test_changed_entity_direction_requires_reselection_but_not_historical_main_rejection(self) -> None:
        correlation = self.proxy.submit("I cannot respond right now.")
        captured = self.entity_estimate(correlation, ability="cannot")
        dependencies = capture_dependencies(self.store.snapshot(), [], guidance_tick=1,
            critical_epoch=0, partner_entity_id=self.partner_id, scopes=[RecordScope()],
            entity_contexts=[captured])
        returned = self.proxy.submit("I can respond now.")
        self.entity_estimate(returned, ability="can")
        validate_dependencies(self.store, dependencies, current_partner_input=False)
        with self.assertRaises(InteractionContextChanged):
            validate_dependencies(self.store, dependencies, current_partner_input=True)

    def test_main_action_preserves_original_entity_direction_before_speech_refresh(self) -> None:
        correlation = self.proxy.submit("I cannot respond right now.")
        captured = self.entity_estimate(correlation, ability="cannot")
        request = ActionRequest(partner_entity_id=self.partner_id, entity_contexts=[captured])
        context = build_public_context(self.store, request)
        returned = self.proxy.submit("I can respond now.")
        self.entity_estimate(returned, ability="can")
        with self.assertRaises(InteractionContextChanged):
            build_public_context(self.store, request)
        with self.assertRaises(InteractionContextChanged):
            validate_public_context(self.store, context)

    def test_different_actions_cannot_answer_the_same_resolved_exchange_twice(self) -> None:
        correlation = self.proxy.submit("One current question.")
        source = exchange_record(self.store, correlation)
        assert source is not None
        first = self.action("Answer the question.")
        second = self.action("A competing answer to the same question.")
        request = ActionRequest(knoxel_id=first, partner_entity_id=self.partner_id,
                                stimuli=[Stimulus(knoxel_id=source.id)])
        context = build_public_context(self.store, request)
        reply_id = commit_public_reply(self.store, "One answer.", correlation,
                                       commit_id="first", action_id=first, context=context)
        duplicate = commit_public_reply(self.store, "Competing answer.", correlation,
                                        commit_id="second", action_id=second, context=context)
        self.assertIsNotNone(reply_id)
        self.assertIsNone(duplicate)
        self.assertEqual(self.store.snapshot().get(second).metadata["dispatch_status"], "cancelled")

    def test_deferred_action_cannot_resurrect_when_its_evidence_still_matches(self) -> None:
        correlation = self.proxy.submit("One still pending question.")
        action_id = self.action("A move that now awaits reconsideration.")
        context = build_public_context(self.store, ActionRequest(knoxel_id=action_id))
        batch = self.store.begin_batch("withhold-selected-action")
        batch.set_lifecycle(action_id, dispatch_status="deferred", execution_status="awaiting_reconsideration")
        self.store.commit(batch)
        with self.assertRaises(InteractionContextChanged):
            validate_public_context(self.store, context)
        with self.assertRaises(InteractionContextChanged):
            commit_public_reply(self.store, "Obsolete move.", correlation, commit_id="obsolete-move",
                                action_id=action_id, context=context)
        self.assertFalse(any(record.content == "Obsolete move." for record in self.store.all_features))

    def test_minecraft_result_cannot_answer_a_superseded_exchange(self) -> None:
        correlation = self.proxy.submit("Sweep the horizon.")
        original = exchange_record(self.store, correlation)
        assert original is not None
        action_id = self.action("Send the sweep results.")
        request = ActionRequest(knoxel_id=action_id, action_origin="task_reply",
            task_receipt=TaskReceipt(workflow_name="minecraft", run_id="sweep", state="completed"),
            partner_entity_id=self.partner_id, stimuli=[Stimulus(knoxel_id=original.id)])
        newer = self.proxy.submit("Skip the sweep. Just the inventory.")
        context = build_public_context(self.store, request)
        self.assertIsNone(commit_public_reply(self.store, "Three bushes.", correlation,
            commit_id="old-sweep", action_id=action_id, context=context))
        latest = exchange_record(self.store, newer)
        assert latest is not None
        self.assertEqual(latest.metadata["exchange_status"], "pending")
        self.assertEqual(self.store.snapshot().get(action_id).metadata["recovery_outcome"], "superseded_task_reply")

    def test_minecraft_receipt_race_uses_the_same_speaker_and_scope(self) -> None:
        correlation = self.proxy.submit("Walk south.")
        original = exchange_record(self.store, correlation)
        assert original is not None
        action_id = self.action("Acknowledge the walk.")
        request = ActionRequest(knoxel_id=action_id, action_origin="task_reply",
            task_receipt=TaskReceipt(workflow_name="minecraft", run_id="walk", state="running", admission_only=True),
            partner_entity_id=self.partner_id, stimuli=[Stimulus(knoxel_id=original.id)])
        context = build_public_context(self.store, request)
        self.proxy.submit("Stopping by to say hello.", speaker="Mara", entity_ref="peer-mara")
        self.assertIsNotNone(commit_public_reply(self.store, "Heading south.", correlation,
            commit_id="admission", action_id=action_id, context=context))
        terminal = self.action("Report the end of the walk.")
        request.knoxel_id = terminal
        request.task_receipt = TaskReceipt(workflow_name="minecraft", run_id="walk", state="completed")
        context = build_public_context(self.store, request)
        self.proxy.submit("Stop there and tell me where you are.")
        self.assertIsNone(commit_public_reply(self.store, "Still walking.", correlation,
            commit_id="stale-walk", action_id=terminal, context=context))

    def test_only_accepted_player_redirects_receive_the_terminal_report(self) -> None:
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from pm.runs.run_receipt import ManagedRunReceipt
        from pm.runs.supervisor import ManagedRunSupervisor
        from tests.support import Recorder
        from workflows.main_cognition.schemas import ActionArguments
        from workflows.public_speech.reply_recovery import ReplyRecovery

        original = self.proxy.submit("Walk south.")
        batch = self.store.begin_batch("walk", embed=False)
        start = batch.create(ActionSchemaRecord(action_type=ActionType.ToolCallAndReply, content="Walk south."))
        self.store.commit(batch)
        redirect = self.proxy.submit("Resume here and place the logs.")
        player = exchange_record(self.store, redirect)
        assert player is not None
        command = ActionRequest(action_id="redirect", workflow_name="self_management",
            arguments=ActionArguments(operation="resume", run_id="body", instructions=player.content),
            stimuli=[Stimulus(source="user_input", knoxel_id=player.id, correlation_id=redirect)])
        batch = self.store.begin_batch("change", embed=False)
        revision = batch.create(ActionSchemaRecord(action_type=ActionType.ToolCallAndReply, content=player.content,
            metadata={"action_id": "redirect", "dispatch_correlation": redirect, "dispatch_payload": command.payload()}))  # pm-lint: allow PM005 -- committed dispatch record metadata
        self.store.commit(batch)
        self.proxy.submit("Hello!", speaker="Mara", entity_ref="peer-mara")
        receipt = ManagedRunReceipt(run_id="body", workflow_name="minecraft", action_id="walk",
            parent_correlation=original, state="completed", latest_event="completed", artifact_path="",
            arguments={"_public_action_schema_id": start.id, "_public_reply_requested": True})  # pm-lint: allow PM005 -- run arguments persisted in the receipt
        with TemporaryDirectory() as tmp:
            app = Application(BusSystem(), [], clock=ManualClock(0))
            supervisor = ManagedRunSupervisor(self.store, runtime_root=Path(tmp), workflows={}, clock=app.clock.monotonic)  # pm-lint: allow PM005 -- no workflow registered for receipt publication
            recovery = ReplyRecovery("recovery", app, None, ghost=self.store, supervisor=supervisor)
            requests = Recorder(app.bus, "action.request")
            self.assertEqual(recovery.reply_to_task(receipt.to_dict()), original)
            receipt.resume_requests.append("redirect")
            receipt.revision = 1
            self.assertEqual(recovery.reply_to_task(receipt.to_dict()), redirect)
            selected = ActionRequest.model_validate(requests.events[-1].payload)
            self.assertEqual(selected.stimuli[0].knoxel_id, player.id)
            assert selected.knoxel_id is not None
            self.assertEqual(self.store.snapshot().get(selected.knoxel_id).metadata["source_action_schema_id"], revision.id)
            context = build_public_context(self.store, selected)
            self.assertIsNotNone(commit_public_reply(self.store, "I placed those logs.", redirect, commit_id="done",
                action_id=selected.knoxel_id, context=context))
            recovery.reply_to_task(receipt.to_dict())
            repeated = ActionRequest.model_validate(requests.events[-1].payload)
            self.assertEqual(repeated.knoxel_id, selected.knoxel_id)

    def test_ordinary_update_matches_the_accepted_player_source(self) -> None:
        from workflows.main_cognition.schemas import ActionArguments
        from workflows.public_speech.reply_recovery import (
            TaskReplyRouting,
            latest_public_redirect,
        )

        original = exchange_record(self.store, self.proxy.submit("Gather wood."))
        redirect = self.proxy.submit("Use those logs to make a door.")
        player = exchange_record(self.store, redirect)
        assert isinstance(original, Feature) and isinstance(player, Feature)
        command = ActionRequest(action_id="turn", workflow_name="self_management",
            arguments=ActionArguments(operation="update", run_id="body", change_source_id=player.id,
                                      instructions=player.content))
        batch = self.store.begin_batch("door", embed=False)
        batch.create(ActionSchemaRecord(action_type=ActionType.ToolCallAndReply, content=player.content,
            metadata={"action_id": "turn", "dispatch_correlation": redirect, "dispatch_payload": command.payload()}))  # pm-lint: allow PM005 -- committed dispatch record metadata
        self.store.commit(batch)
        history = TaskReplyRouting(request_ids=[f"change:body:{original.id}"])
        self.assertIsNone(latest_public_redirect(self.store, original, "body", history))
        history.request_ids.append(f"change:body:{player.id}")
        target = latest_public_redirect(self.store, original, "body", history)
        self.assertIsNotNone(target)
        assert target is not None
        self.assertEqual(target.correlation, redirect)

    def test_terminal_game_result_supersedes_its_unsent_admission(self) -> None:
        correlation = self.proxy.submit("Find a tree.")
        original = exchange_record(self.store, correlation)
        assert original is not None
        admission = self.action("Acknowledge the search.")
        request = ActionRequest(knoxel_id=admission, action_origin="task_reply",
            task_receipt=TaskReceipt(workflow_name="minecraft", run_id="tree", state="running", admission_only=True),
            partner_entity_id=self.partner_id, stimuli=[Stimulus(knoxel_id=original.id)])
        context = build_public_context(self.store, request)
        batch = self.store.begin_batch("terminal-action", embed=False)
        terminal = batch.create(ActionSchemaRecord(content="Report the search.", action_type=ActionType.Reply))
        terminal.metadata["task_run_id"] = "tree"
        terminal.metadata["dispatch_correlation"] = correlation
        terminal.metadata["dispatch_status"] = "pending"
        self.store.commit(batch)
        self.assertIsNone(commit_public_reply(self.store, "I'm still looking.", correlation,
            commit_id="late-admission", action_id=admission, context=context))
        self.assertEqual(self.store.snapshot().get(admission).metadata["dispatch_status"], "cancelled")
        request.knoxel_id = terminal.id
        request.task_receipt = TaskReceipt(workflow_name="minecraft", run_id="tree", state="completed")
        context = build_public_context(self.store, request)
        self.assertIsNotNone(commit_public_reply(self.store, "I found an oak.", correlation,
            commit_id="tree-result", action_id=terminal.id, context=context))

    def test_terminal_task_outcome_can_follow_an_interim_answer(self) -> None:
        correlation = self.proxy.submit("Please do the task and report the result.")
        commit_public_reply(self.store, "I will get back to you.", correlation, commit_id="interim")
        task_action = self.action("Report the actual completed task.")
        reply_id = commit_public_reply(self.store, "The task finished.", correlation,
            commit_id="task-result", action_id=task_action, action_origin="task_reply")
        self.assertIsNotNone(reply_id)
        self.assertIsNone(commit_public_reply(self.store, "Repeated result.", correlation,
            commit_id="duplicate-task-result", action_id=task_action, action_origin="task_reply"))

    def test_new_pending_input_is_not_dropped_with_resolved_prior_input(self) -> None:
        first_correlation = self.proxy.submit("The first message.")
        first = exchange_record(self.store, first_correlation)
        assert first is not None
        commit_public_reply(self.store, "First answer.", first_correlation, commit_id="first-answer")
        current_correlation = self.proxy.submit("A new question.")
        current = exchange_record(self.store, current_correlation)
        assert current is not None
        action_id = self.action("Answer the new question using the existing conversation.")
        context = build_public_context(self.store, ActionRequest(knoxel_id=action_id,
            partner_entity_id=self.partner_id,
            stimuli=[Stimulus(knoxel_id=first.id), Stimulus(knoxel_id=current.id)]))
        reply_id = commit_public_reply(self.store, "The new answer.", current_correlation,
                                      commit_id="current-answer", action_id=action_id, context=context)
        assert reply_id is not None
        self.assertEqual(self.store.snapshot().get(reply_id).metadata["responding_to_ids"], [current.id])
        resolved = exchange_record(self.store, current_correlation)
        assert resolved is not None
        self.assertEqual(resolved.metadata["public_reply_id"], reply_id)


if __name__ == "__main__":
    unittest.main()
