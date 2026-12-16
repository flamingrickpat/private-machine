from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import time
import unittest

from pydantic import JsonValue

from pm.memory.snapshot import GhostConflict
from pm.memory.store import MemoryStore
from pm.paths import REPO_ROOT
from pm.records.cycle_state import PersonaConfig
from pm.records.enums import ActionType
from pm.records.global_workspace import GwtTurnRecord
from pm.records.memory_records import ActionSchemaRecord
from pm.runs.supervisor import ManagedRunSupervisor
from pm.runs.workflow_spec import WorkflowSpec


class TerminalReceiptTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        self.checkpoint = root / "ghost.db"
        self.runtime = root / "runtime"
        self.ghost = MemoryStore(PersonaConfig(user_name="Jesse", companion_name="Spamuel"),
                                 checkpoint=self.checkpoint)
        selection = self.ghost.begin_batch("selection", new_tick=True)
        action = selection.create(ActionSchemaRecord(
            content="Write a local note", action_type=ActionType.ToolCall,
            metadata={"action_id": "note", "dispatch_status": "pending"}))  # pm-lint: allow PM005 -- persisted action metadata
        selection.set_gwt(GwtTurnRecord(tick_id=selection.tick_id, knoxel_ids=[action.id]))
        self.ghost.commit(selection)
        self.action_id = action.id
        self.initial_revision = self.ghost.revisions[action.id]
        local = REPO_ROOT / "workflows/local_task"
        self.workflows = {
            "note": WorkflowSpec(local / "local_task.workflow.md"),
            "ask": WorkflowSpec(local / "local_task_question.workflow.md", resumable=True),
        }
        self.supervisor = ManagedRunSupervisor(
            self.ghost, runtime_root=self.runtime, workflows=self.workflows, clock=time)
        self.addCleanup(self.supervisor.shutdown)

    def test_completion_and_replayed_acknowledgements_advance_the_action_once(self) -> None:
        run_id = self.supervisor.start(action_id="note", workflow_name="note")["run_id"]
        self.supervisor.join(run_id, timeout=10)
        result = self.supervisor.status(run_id)
        self.assertEqual(result["state"], "completed")
        self.assertEqual(self.ghost.revisions[self.action_id], self.initial_revision + 1)
        action = self.ghost.get_knoxel_by_id(self.action_id)
        assert isinstance(action, ActionSchemaRecord)
        self.assertEqual(action.metadata["run_id"], run_id)
        events: list[dict[str, JsonValue]] = []  # pm-lint: allow PM004 -- replayed event wire messages
        restored = MemoryStore.from_checkpoint(self.checkpoint, raw=True)
        replay = ManagedRunSupervisor(restored, runtime_root=self.runtime, workflows=self.workflows,
                                      clock=time, event_sink=events.append)
        self.addCleanup(replay.shutdown)
        replay.replay_events()
        self.assertEqual([event["event"] for event in events], ["started", "completed"])
        reader = restored.begin_batch("reading-terminal-action")
        reader.expect_revision(self.action_id, restored.revisions[self.action_id])
        with ThreadPoolExecutor(max_workers=3) as pool:
            acknowledgements = [pool.submit(replay.acknowledge_event, run_id, str(event["event_id"]))
                                for event in (events[1], events[0], events[1])]
            for acknowledgement in acknowledgements:
                acknowledgement.result(timeout=10)
        restored.commit(reader)
        events.clear()
        replay.replay_events()
        self.assertEqual(events, [])
        durable = MemoryStore.from_checkpoint(self.checkpoint)
        accepted = durable.managed_runs[run_id]
        self.assertEqual(accepted["control_version"], result["control_version"] + 2)
        self.assertTrue(all(row["published"] for row in accepted["events"]))
        restored_action = durable.get_knoxel_by_id(self.action_id)
        assert isinstance(restored_action, ActionSchemaRecord)
        self.assertEqual(restored_action.metadata["execution_status"], "completed")
        self.assertEqual(durable.revisions[self.action_id], self.initial_revision + 1)
        history = durable.causal_history
        assert history is not None
        outcome_sequence = durable.snapshot().lifecycle_sequence(self.action_id)
        completed = [transaction for transaction in history.transactions.values()
                     if transaction.authority_record_id == self.action_id and transaction.sequence >= outcome_sequence]
        self.assertEqual(len(completed), 4)
        self.assertEqual(completed[0].sequence, outcome_sequence)
        self.assertEqual(completed[1].commit_id, result["causal_commit_id"])
        self.assertEqual(completed[-1].commit_id, accepted["causal_commit_id"])
        for previous, current in zip(completed, completed[1:]):
            self.assertIn(previous.commit_id, current.dependencies)

    def test_each_cancelled_epoch_is_a_real_transition(self) -> None:
        run_id = self.supervisor.start(action_id="note", workflow_name="ask")["run_id"]
        for epoch in (1, 2):
            if epoch == 2:
                self.supervisor.resume(run_id, expected_epoch=1, request_id="retry")
            self.supervisor.join(run_id, timeout=10)
            self.assertEqual(self.supervisor.status(run_id)["state"], "waiting_for_input")
            reader = self.ghost.begin_batch(f"before-cancel-{epoch}")
            reader.expect_revision(self.action_id, self.ghost.revisions[self.action_id])
            self.supervisor.terminate(run_id, expected_epoch=epoch, request_id=f"cancel-{epoch}")
            with self.assertRaises(GhostConflict):
                self.ghost.commit(reader)
            self.assertEqual(self.ghost.revisions[self.action_id], self.initial_revision + epoch)
            action = self.ghost.get_knoxel_by_id(self.action_id)
            assert isinstance(action, ActionSchemaRecord)
            self.assertEqual(action.metadata["execution_status"], "cancelled")

    def test_immediate_failure_survives_late_control_requests(self) -> None:
        result = self.supervisor.start(action_id="note", workflow_name="unavailable")
        self.assertEqual(result["state"], "failed")
        updated = self.supervisor.terminate(result["run_id"], request_id="late-stop")
        self.assertIn("late-stop", updated["request_ids"])
        self.assertEqual(self.ghost.revisions[self.action_id], self.initial_revision + 1)
        action = self.ghost.get_knoxel_by_id(self.action_id)
        assert isinstance(action, ActionSchemaRecord)
        self.assertEqual(action.metadata["execution_status"], "failed")
