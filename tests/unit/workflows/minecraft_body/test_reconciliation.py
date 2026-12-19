"""Exercise the local managed worker through the bus, supervisor and workflow kernel."""
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from pm.bus.envelopes import Envelope
from workflows.companion import build_app
from pm.runs.supervisor import ManagedRunSupervisor
from pm.runs.workflow_spec import WorkflowSpec
from tests.unit.test_design_contracts import small_ghost
from pm.runs.workflow_module import PROJECT_ROOT


def wait_for(predicate):
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        result = predicate()
        if result:
            return result
        time.sleep(0.01)
    raise AssertionError("The worker did not reach its expected boundary.")


class ReconciliationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.ghost = small_ghost()
        self.supervisors = []

    def tearDown(self):
        for supervisor in self.supervisors:
            for run_id in supervisor.receipts():
                supervisor.terminate(run_id)
            supervisor.join_all()
        self.tmp.cleanup()

    def supervisor(self, **workflows):
        supervisor = ManagedRunSupervisor(
            self.ghost, runtime_root=self.root, workflows=workflows, clock=time.monotonic,
        )
        self.supervisors.append(supervisor)
        return supervisor

    def local(self):
        return self.supervisor(local_task=WorkflowSpec(
            PROJECT_ROOT / "workflows/local_task/local_task.workflow.md",
        ))

    # TODO: Check idle private opportunities run without commits through the current model runner.

    def test_managed_target_reaches_management_through_bus(self):
        app = build_app(None, self.root, ghost=self.ghost, cognition="real")
        self.supervisors.append(app.supervisor)
        app.bus.put(Envelope("req", "test", "data", "action.request", "corr", {
            "action_id": "managed-direct", "content": "write the bus note", "arguments": {},
        }, target="local_task"))
        self.assertTrue(app.self_management.step())
        app.supervisor.join_all()
        receipt = next(iter(app.supervisor.receipts().values()))
        self.assertEqual(receipt["state"], "completed")
        report = yaml.safe_load((Path(receipt["artifact_path"]) / "outbox/report.yaml").read_text())
        self.assertEqual(report["instruction"], "write the bus note")

    def test_update_changes_the_worker_output_and_applied_revision(self):
        supervisor = self.local()
        run = supervisor.start(action_id="update", workflow_name="local_task", instructions="old",
                               arguments={"wait_for_update": True, "instruction": "cannot override identity"})
        wait_for(lambda: (Path(run["artifact_path"]) / "scratch/started.md").exists())
        queued = supervisor.update(run["run_id"], "new instruction", request_id="revision-1")
        self.assertEqual(queued["revision"], 1)
        self.assertEqual(queued["applied_revision"], 0)
        supervisor.join_all()
        status = supervisor.status(run["run_id"])
        self.assertEqual(status["applied_revision"], 1)
        self.assertEqual(status["state"], "completed")
        report = yaml.safe_load((Path(run["artifact_path"]) / "outbox/report.yaml").read_text())
        self.assertEqual(report["instruction"], "new instruction")

    def test_duplicate_concurrent_starts_launch_one_run(self):
        supervisor = self.local()
        with ThreadPoolExecutor(max_workers=2) as pool:
            receipts = list(pool.map(lambda _: supervisor.start(
                action_id="same", workflow_name="local_task", instructions="once",
            ), range(2)))
        supervisor.join_all()
        self.assertEqual(receipts[0]["run_id"], receipts[1]["run_id"])
        self.assertEqual(len(supervisor.receipts()), 1)

    # TODO: Verify a real MCP domain failure produces a failed receipt even when the transport succeeds.
    # TODO: Change instructions during a Minecraft run and check replanning and rejection after the final boundary.
