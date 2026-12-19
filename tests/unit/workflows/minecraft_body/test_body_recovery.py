"""Exercise real process locks, MemoryStore receipts and recovery."""
from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import unittest

from pm.host.durable_files import ProcessLock, atomic_json
from pm.runs.run_receipt import ManagedRunError, ManagedRunReceipt
from pm.runs.supervisor import ManagedRunSupervisor
from pm.runs.workflow_spec import WorkflowSpec
from pm.memory.store import MemoryStore
from tests.unit.test_design_contracts import small_ghost
from pm.runs.workflow_module import PROJECT_ROOT


class RecoveryTests(unittest.TestCase):
    # TODO: Check negative block coordinates and partial harvest targets against observed cells and known air.

    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_two_resume_attempts_cannot_pass_the_live_worker_lock(self):
        ghost = small_ghost()
        supervisor = ManagedRunSupervisor(ghost, runtime_root=self.root / "runtime", clock=lambda: 1,
            workflows={"minecraft": WorkflowSpec(PROJECT_ROOT / "workflows/minecraft/minecraft.workflow.md", resumable=True)})
        receipt = ManagedRunReceipt("body-run", "accepted-action", "minecraft", "exchange", "interrupted",
                                    "process exited", str(self.root / "task"))
        supervisor._persist(receipt)
        with ProcessLock(self.root / "task/worker.lock"):
            for request in ("first", "second"):
                with self.assertRaises(ManagedRunError):
                    supervisor.resume("body-run", request_id=request)
        self.assertEqual(supervisor.status("body-run")["execution_epoch"], 1)
        self.assertEqual(supervisor.status("body-run")["state"], "interrupted")

    def test_superseded_revision_cannot_obtain_a_dispatch_marker(self):
        ghost = small_ghost()
        supervisor = ManagedRunSupervisor(ghost, runtime_root=self.root, clock=lambda: 1, workflows={})
        receipt = ManagedRunReceipt("run", "action", "minecraft", "exchange", "running", "active",
                                    str(self.root / "task"), instructions="first", applied_revision=0)
        supervisor._persist(receipt)
        supervisor.update("run", "second", request_id="update")
        path = self.root / "dispatch.json"
        self.assertFalse(supervisor.authorize_dispatch("run", 1, 0, lambda: atomic_json(path, {"sent": True})))
        self.assertFalse(path.exists())
        self.assertTrue(supervisor.authorize_dispatch("run", 1, 1, lambda: atomic_json(path, {"authorized": True})))

    def test_checkpoint_commit_survives_a_crash_before_its_control_mirror(self):
        ghost = small_ghost()
        ghost.checkpoint = self.root / "ghost.pickle"
        supervisor = ManagedRunSupervisor(ghost, runtime_root=self.root, clock=lambda: 1, workflows={})
        original = ManagedRunReceipt("run", "action", "minecraft", "exchange", "running", "active",
                                     str(self.root / "task"), instructions="original", applied_revision=0)
        supervisor._persist(original)
        # Populate the survivor's cache before the other process commits.
        supervisor.get("run")
        other = MemoryStore.from_checkpoint(ghost.checkpoint)
        accepted = dict(other.managed_runs["run"])
        accepted.update(state="running", revision=1, instructions="accepted replacement",
                        control_version=accepted["control_version"] + 1)
        changes = other.begin_batch("accepted-before-mirror-crash")
        changes.set_run_receipt("run", accepted)
        other.commit(changes)
        # The old file deliberately remains. Only the actual Ghost commit
        # survives this injected boundary; no workflow response is substituted.
        marker = self.root / "dispatch.json"
        self.assertFalse(supervisor.authorize_dispatch("run", 1, 0, lambda: atomic_json(marker, {"sent": True})))
        self.assertFalse(marker.exists())
        self.assertEqual(supervisor.get("run")["instructions"], "accepted replacement")
        with self.assertRaises(ManagedRunError):
            supervisor._persist(original)

    def test_pending_progress_replays_its_identity_without_starting_a_worker(self):
        ghost = small_ghost()
        ghost.checkpoint = self.root / "ghost.pickle"
        supervisor = ManagedRunSupervisor(ghost, runtime_root=self.root, clock=lambda: 1, workflows={})
        receipt = ManagedRunReceipt("run", "action", "minecraft", "exchange", "interrupted", "effect uncertain",
                                    str(self.root / "task"))
        supervisor._persist(receipt)
        supervisor._emit("run", "interrupted", evidence=["scratch/actor-journal.jsonl"])
        restored = MemoryStore.from_checkpoint(ghost.checkpoint)
        events = []
        next_supervisor = ManagedRunSupervisor(restored, runtime_root=self.root, clock=lambda: 1,
                                              workflows={}, event_sink=events.append)
        next_supervisor.replay_events()
        identity = events[0]["event_id"]
        next_supervisor.replay_events()
        self.assertEqual(events[1]["event_id"], identity)
        next_supervisor.acknowledge_event("run", identity)
        next_supervisor.replay_events()
        self.assertEqual(len(events), 2)
        self.assertEqual(next_supervisor._threads, {})

    def test_an_old_cancel_request_cannot_cancel_a_replacement_epoch(self):
        supervisor = ManagedRunSupervisor(small_ghost(), runtime_root=self.root, clock=lambda: 1, workflows={})
        receipt = ManagedRunReceipt("run", "action", "minecraft", "exchange", "running", "active",
                                    str(self.root / "task"))
        supervisor._persist(receipt)
        cancelled = supervisor.terminate("run", request_id="accepted-cancel")
        self.assertEqual(cancelled["state"], "cancelled")
        replacement = ManagedRunReceipt.from_dict(supervisor.status("run"))
        replacement.state, replacement.execution_epoch = "running", 2
        supervisor._persist(replacement)
        supervisor._cancels["run"] = threading.Event()
        replayed = supervisor.terminate("run", request_id="accepted-cancel")
        self.assertEqual(replayed["state"], "running")
        self.assertFalse(supervisor._cancels["run"].is_set())
        self.assertEqual(supervisor.terminate("run", request_id="new-cancel")["state"], "cancelled")

    def test_closed_instruction_boundary_stays_closed_after_a_read(self):
        ghost = small_ghost()
        supervisor = ManagedRunSupervisor(ghost, runtime_root=self.root, clock=lambda: 1, workflows={})
        receipt = ManagedRunReceipt("run", "action", "minecraft", "exchange", "running", "active", str(self.root / "task"))
        supervisor._persist(receipt)
        supervisor._cancels["run"] = threading.Event()
        supervisor.instructions_at_boundary("run", close=True)
        supervisor.instructions_at_boundary("run")
        with self.assertRaises(ManagedRunError):
            supervisor.update("run", "late")

    # TODO: Replay an interrupted journal. A torn final append must preserve earlier reads and uncertain effects.
