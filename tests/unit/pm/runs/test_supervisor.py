"""Managed-run table, worker, and lifecycle operation tests.

Real MemoryStore checkpoints, real kernel invocations, and real local task files.
No module thread, bus, or model endpoint is required.
"""
from __future__ import annotations

import time
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from threading import Event

from pydantic import JsonValue

from pm.records.cycle_state import PersonaConfig
from pm.memory.store import MemoryStore
from pm.host.cognition_profiler import CognitionProfiler, ProfileEvent, SpanKind
from pm.runs.run_receipt import ManagedRunError
from pm.runs.supervisor import ManagedRunSupervisor
from pm.runs.workflow_spec import WorkflowSpec
from pm.runs.workflow_module import PROJECT_ROOT

LOCAL_TASK = PROJECT_ROOT / "workflows" / "local_task"


def _wait_for(predicate, timeout: float = 15.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return False


class ManagedRunTests(unittest.TestCase):
    def test_application_shutdown_cancels_and_joins_owned_workers(self):
        from pm.bus.bus import BusSystem
        from pm.host.application import Application
        app = Application(BusSystem(), [])
        app.stop_workers = self.supervisor.stop
        app.join_workers = self.supervisor.shutdown
        receipt = self.supervisor.start(action_id="shutdown-held-run", workflow_name="local_task",
            instructions="Wait for cancellation.", arguments={"wait_for_cancel": True})
        run_id = receipt["run_id"]
        self.assertTrue(_wait_for(lambda: self.supervisor.get(run_id)["state"] == "running"))
        app.shutdown()
        app.join()
        self.assertEqual(self.supervisor.get(run_id)["state"], "interrupted")
        self.assertFalse(self.supervisor._threads[run_id].is_alive())
        self.assertTrue(Path(receipt["artifact_path"]).is_dir())
        later = self.supervisor.start(action_id="after-stop", workflow_name="local_task", instructions="Do not launch.")
        self.assertEqual(self.supervisor.get(later["run_id"])["state"], "cancelled")
        self.assertNotIn(later["run_id"], self.supervisor._threads)

    def test_terminal_hook_failure_keeps_the_outcome_and_reaches_the_owner(self):
        errors = []
        self.supervisor.on_error = errors.append

        def broken_hook(receipt):
            raise RuntimeError("terminal consolidation failed")

        self.supervisor.on_terminal = broken_hook
        receipt = self.supervisor.start(action_id="hook-failure", workflow_name="local_task", instructions="Complete this control task.")
        self.supervisor.join(receipt["run_id"], timeout=10)
        self.assertEqual(self.supervisor.get(receipt["run_id"])["state"], "completed")
        self.assertEqual(len(errors), 1)
        self.assertIn("terminal consolidation", str(errors[0]))

    def test_worker_memory_factory_reads_authoritative_owner_through_mcp(self):
        import yaml
        from workflows.minecraft.host import ProjectMemoryOwner
        from pm.records.memory_records import new_feature
        from pm.records.enums import FeatureType

        source = new_feature(self.ghost, "A copper lantern marks home.", FeatureType.Dialogue, source="Jesse")
        role = self.root / "memory_role.py"
        role.write_text(
            "def run(context):\n"
            "    import asyncio, yaml\n"
            "    from fastmcp import Client\n"
            "    from pm.memory.agent_tools import MemoryReadSession\n"
            "    from pm.host.mcp_listeners import serve_services\n"
            "    config = context.runtime.memory_context.create()\n"
            "    with MemoryReadSession(config) as memory:\n"
            "        async def read(url):\n"
            "            async with Client(url) as client:\n"
            "                return (await client.call_tool('memory_search', {'query': 'copper lantern'})).data\n"
            "        with serve_services({'memory': memory.server()}) as endpoints:\n"
            "            result = asyncio.run(read(endpoints['memory']['url']))\n"
            "        with context.runtime.managed_boundary.memory_guard(memory.inspected_sources()):\n"
            "            report = {'search_text': result, 'read_ids': list(memory.accessed)}\n"
            "            context.runtime.environment.write_text('outbox/report.yaml', yaml.safe_dump(report))\n"
            "    return {'status': 'done', 'summary': 'Read the accepted owner.'}\n", encoding="utf-8")
        manifest = self.root / "memory.workflow.md"
        manifest.write_text("---\n" + yaml.safe_dump({
            "name": "memory_probe", "driver": {"kind": "python"}, "human_resolver": {"mode": "forbid"},
            "roles": {"read": {"skill": str(role), "result_contract": {"schema": {
                "status": {"enum": ["done"]}, "summary": "string"}}}},
            "phases": [{"name": "read", "kind": "role", "role": "read", "on_status": {"done": "stop"},
                        "on_invalid": {"action": "stop"}}]}) + "---\n", encoding="utf-8")
        self.supervisor.workflows["memory_probe"] = WorkflowSpec(manifest,
            memory_config_owner=ProjectMemoryOwner(embeddings=None))
        receipt = self.supervisor.start(action_id="memory-probe", workflow_name="memory_probe",
                                        instructions="Inspect the original record.")
        self.assertTrue(_wait_for(lambda: self.supervisor.get(receipt['run_id'])['state'] == 'completed'))
        report = yaml.safe_load((Path(receipt["artifact_path"]) / "outbox/report.yaml").read_text(encoding="utf-8"))
        self.assertIn("A copper lantern marks home.", report["search_text"])
        self.assertIn(source.id, report["read_ids"])
        self.assertEqual(set(self.ghost.revisions), {source.id})

    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.ghost = MemoryStore(
            PersonaConfig(user_name="Jesse", companion_name="Spamuel"),
            checkpoint=self.root / "ghost.pickle",
        )
        self.clock_value = 1000.0
        self.events: list[dict] = []
        self.checkpoint = Event()
        self.supervisor = ManagedRunSupervisor(
            self.ghost, checkpoint=self.checkpoint,
            runtime_root=self.root / "runtime",
            workflows={
                "local_task": WorkflowSpec(
                    LOCAL_TASK / "local_task.workflow.md", namespace="local_task",
                ),
                "local_task_question": WorkflowSpec(
                    LOCAL_TASK / "local_task_question.workflow.md",
                    namespace="local_task_question",
                ),
            },
            clock=self._clock,
            event_sink=self.events.append,
        )

    def tearDown(self):
        for run_id in self.supervisor.receipts():
            self.supervisor.terminate(run_id)
        self.supervisor.join_all(timeout=10)
        self._tmp.cleanup()

    def _clock(self) -> float:
        return self.clock_value

    def test_start_status_and_completed_artifacts(self) -> None:
        profiler = CognitionProfiler(self.root / "runtime")
        self.supervisor.profiler = profiler
        receipt = self.supervisor.start(
            action_id="action-0", workflow_name="local_task",
            parent_correlation="corr", instructions="write a note",
        )
        self.assertEqual(receipt["state"], "accepted")
        self.assertEqual(self.ghost.managed_runs[receipt["run_id"]]["state"], "accepted")
        self.assertTrue(
            _wait_for(lambda: self.supervisor.status(receipt["run_id"])["state"] == "completed"),
            "local task did not complete",
        )
        status = self.supervisor.status(receipt["run_id"])
        self.assertIn("outbox/report.yaml", status["evidence"])
        report = (Path(status["artifact_path"]) / "outbox" / "report.yaml").read_text(encoding="utf-8")
        self.assertIn("write a note", report)
        events = [ProfileEvent.model_validate_json(line)
                  for line in profiler.path.read_bytes().splitlines()]
        workflow = events[0]
        self.assertEqual(workflow.invocation_id, receipt["run_id"])
        self.assertEqual(events[-1].span_id, workflow.span_id)
        phase_starts = [event for event in events if event.evidence.kind == SpanKind.Phase and event.outcome == "started"]
        self.assertTrue(phase_starts)
        self.assertTrue(all(event.evidence.parent == workflow.span_id for event in phase_starts))
        self.assertEqual(
            [event["event"] for event in self.events],
            ["started", "completed"],
        )

    def test_duplicate_start_returns_the_original_receipt(self):
        first = self.supervisor.start(
            action_id="action-7", workflow_name="local_task", instructions="one",
        )
        second = self.supervisor.start(
            action_id="action-7", workflow_name="local_task", instructions="two",
        )
        self.assertEqual(first["run_id"], second["run_id"])
        self.assertEqual(second["instructions"], "one")
        self.assertEqual(len(self.ghost.managed_runs), 1)

    def test_real_task_service_loss_keeps_the_supervisor_available(self):
        from workflows.minecraft_body.mcp_client import MinecraftTransport, MinecraftTransportSettings
        errors = []
        self.supervisor.on_error = errors.append
        def unavailable_tools(run_id, environment):
            transport = MinecraftTransport(MinecraftTransportSettings(endpoint="http://127.0.0.1:1/mcp"), None)
            transport.call("minecraft_observe", {})
        self.supervisor.workflows["unavailable_service"] = WorkflowSpec(
            LOCAL_TASK / "local_task.workflow.md", tools_factory=unavailable_tools)
        receipt = self.supervisor.start(action_id="offline-service", workflow_name="unavailable_service")
        self.assertTrue(_wait_for(lambda: self.supervisor.status(receipt["run_id"])["state"] == "failed"))
        self.supervisor.join_all(timeout=10)
        self.assertEqual(errors, [])
        self.assertIn("TaskServiceError", self.supervisor.status(receipt["run_id"])["latest_event"])
        next_run = self.supervisor.start(action_id="after-service-loss", workflow_name="local_task", instructions="still available")
        self.assertTrue(_wait_for(lambda: self.supervisor.status(next_run["run_id"])["state"] == "completed"))
        self.assertTrue((Path(next_run["artifact_path"]) / "outbox/report.yaml").is_file())

    def test_a_missing_manifest_still_reaches_the_application_error_handler(self):
        errors = []
        self.supervisor.on_error = errors.append
        self.supervisor.workflows["bad_manifest"] = WorkflowSpec(self.root / "missing.workflow.md")
        receipt = self.supervisor.start(action_id="manifest-fault", workflow_name="bad_manifest")
        self.assertTrue(_wait_for(lambda: self.supervisor.status(receipt["run_id"])["state"] == "interrupted"))
        self.supervisor.join_all(timeout=10)
        self.assertEqual(len(errors), 1)
        self.assertIsInstance(errors[0], FileNotFoundError)

    def test_unavailable_workflow_is_an_explicit_failure(self):
        receipt = self.supervisor.start(
            action_id="action-9", workflow_name="minecraft",
        )
        self.assertEqual(receipt["state"], "failed")
        self.assertIn("not managed", receipt["latest_event"])

    def test_update_reaches_the_same_run_and_is_idempotent(self):
        receipt = self.supervisor.start(
            action_id="action-1", workflow_name="local_task",
            instructions="draft", arguments={"wait_for_cancel": True},
        )
        run_id = receipt["run_id"]
        self.assertTrue(_wait_for(lambda: self.supervisor.status(run_id)["state"] == "running"))
        updated = self.supervisor.update(run_id, "final instructions", request_id="req-1")
        self.assertEqual(updated["revision"], 1)
        self.assertEqual(updated["instructions"], "final instructions")
        # A duplicate request id does not bump the revision.
        again = self.supervisor.update(run_id, "final instructions", request_id="req-1")
        self.assertEqual(again["revision"], 1)
        self.assertEqual(self.supervisor.status(run_id)["instructions"], "final instructions")

    def test_terminate_cancels_and_preserves_artifacts(self):
        receipt = self.supervisor.start(
            action_id="action-2", workflow_name="local_task",
            instructions="long job", arguments={"wait_for_cancel": True},
        )
        run_id = receipt["run_id"]
        artifact = Path(receipt["artifact_path"])
        self.assertTrue(
            _wait_for(lambda: (artifact / "scratch" / "started.md").is_file()),
            "local task never wrote its first artifact",
        )
        cancelled = self.supervisor.terminate(run_id)
        self.assertEqual(cancelled["state"], "cancelled")
        self.assertTrue((artifact / "scratch" / "started.md").is_file())
        self.assertFalse((artifact / "outbox" / "report.yaml").exists())

    def test_unchanged_boundaries_do_not_write_checkpoint(self):
        receipt = self.supervisor.start(action_id="boundary-read", workflow_name="local_task",
            instructions="hold", arguments={"wait_for_cancel": True})
        run_id = receipt["run_id"]
        artifact = Path(receipt["artifact_path"]) / "scratch/started.md"
        self.assertTrue(_wait_for(artifact.is_file))
        self.supervisor.instructions_at_boundary(run_id)
        checkpoint = self.root / "ghost.pickle"
        self.ghost.save()
        before = checkpoint.stat().st_mtime_ns
        for _ in range(5):
            self.supervisor.instructions_at_boundary(run_id)
        self.assertEqual(checkpoint.stat().st_mtime_ns, before)
        self.supervisor.instructions_at_boundary(run_id, close=True)
        self.assertFalse(self.supervisor.status(run_id)["updates_open"])
        self.supervisor.terminate(run_id)

    def test_nested_children_keep_configuration_and_separate_folders(self):
        from threading import Event
        from pm_workflows.runtime import WorkflowRuntime
        from pm.runs.workflow_spec import scoped_children
        from pm.host.folder_target import FolderEnvironment

        runtime = scoped_children(WorkflowRuntime(FolderEnvironment(self.root / "scope", "bash"),
            Event(), {}, mcp_servers={"minecraft": {"url": "http://127.0.0.1:6767/mcp"}}), self.root / "scope")
        child = runtime.child_factory("gather")
        nested = child.child_factory("return")
        nested.environment.write_text("scratch/position.txt", "retained")
        self.assertTrue((self.root / "scope/children/gather/children/return/scratch/position.txt").is_file())
        self.assertIs(child.stop_event, runtime.stop_event)
        self.assertIs(nested.tools, runtime.tools)
        self.assertEqual(nested.mcp_servers, runtime.mcp_servers)
        with self.assertRaises(ValueError):
            runtime.child_factory("../escape")

    def test_blocking_question_is_answered_and_resumed(self):
        receipt = self.supervisor.start(
            action_id="action-3", workflow_name="local_task_question",
            instructions="answer me",
        )
        run_id = receipt["run_id"]
        self.assertTrue(
            _wait_for(lambda: self.supervisor.status(run_id)["state"] == "waiting_for_input"),
            "run did not suspend on its question",
        )
        waiting = self.supervisor.status(run_id)
        self.assertTrue(waiting["question_id"])
        self.supervisor.answer(run_id, waiting["question_id"], "the blue artifact")
        self.assertTrue(
            _wait_for(lambda: self.supervisor.status(run_id)["state"] == "completed"),
            "answered run did not complete",
        )
        observations = (Path(waiting["artifact_path"]) / "scratch" / "observations.md").read_text(
            encoding="utf-8"
        )
        self.assertIn("the blue artifact", observations)
        self.assertEqual(self.supervisor.status(run_id)["answer"], "the blue artifact")

    def test_pre_freeze_revision_that_parks_late_continues_once_on_thaw(self) -> None:
        self.supervisor.workflows["late_question"] = WorkflowSpec(
            LOCAL_TASK / "local_task_question.workflow.md", namespace="late_question", resumable=True,
        )

        def redirect_at_start(message: dict[str, JsonValue]) -> None:  # pm-lint: allow PM004 -- workflow event wire format
            if message["event"] == "started":
                self.supervisor.update(str(message["run_id"]), "New direction", request_id="redirect")
                self.checkpoint.set()

        self.supervisor.event_sink = redirect_at_start  # pm-lint: allow PM003 -- deterministic interleaving via supervisor event sink
        receipt = self.supervisor.start(action_id="late", workflow_name="late_question", instructions="First",
                                        arguments={"wait_for_cancel": True})  # pm-lint: allow PM005 -- local task request
        run_id = receipt["run_id"]
        self.supervisor.join(run_id, timeout=5)
        self.assertEqual(self.supervisor.status(run_id)["state"], "waiting_for_input")
        self.assertTrue(self.supervisor.idle())
        self.checkpoint.clear()
        self.supervisor.resume_checkpoint_answers()
        self.supervisor.resume_checkpoint_answers()
        self.assertFalse(self.supervisor.idle())
        self.assertEqual(self.supervisor.status(run_id)["answer"], "New direction")
        recorded = self.supervisor.status(run_id)["events"]
        self.assertEqual(sum(event["message"]["event"] == "answered" for event in recorded), 1)
        self.supervisor.terminate(run_id)
        self.supervisor.join(run_id, timeout=5)
        self.assertTrue(self.supervisor.idle())

    def test_instruction_update_resumes_a_parked_resumable_workflow(self) -> None:
        self.supervisor.workflows["resumable_question"] = WorkflowSpec(
            LOCAL_TASK / "local_task_question.workflow.md", namespace="resumable_question", resumable=True,
        )
        receipt = self.supervisor.start(action_id="revised-question", workflow_name="resumable_question")
        run_id = receipt["run_id"]
        self.assertTrue(_wait_for(lambda: self.supervisor.status(run_id)["state"] == "waiting_for_input"))
        self.checkpoint.set()
        with self.assertRaisesRegex(ManagedRunError, "saving"):
            self.supervisor.update(run_id, "late update", request_id="revision-one")
        with self.assertRaisesRegex(ManagedRunError, "saving"):
            self.supervisor.answer(run_id, self.supervisor.status(run_id)["question_id"], "late answer")
        self.assertEqual(self.supervisor.status(run_id)["state"], "waiting_for_input")
        self.assertEqual(self.supervisor.status(run_id)["revision"], 0)
        self.checkpoint.clear()
        self.supervisor.update(run_id, "the revised artifact", request_id="revision-one")
        repeated = self.supervisor.update(run_id, "the revised artifact", request_id="revision-one")
        self.assertEqual(repeated["revision"], 1)
        self.assertTrue(_wait_for(lambda: self.supervisor.status(run_id)["state"] == "completed"))
        observations = Path(receipt["artifact_path"]) / "scratch" / "observations.md"
        self.assertIn("the revised artifact", observations.read_text(encoding="utf-8"))

    def test_terminate_is_refused_after_a_terminal_state(self):
        receipt = self.supervisor.start(
            action_id="action-4", workflow_name="local_task", instructions="quick",
        )
        run_id = receipt["run_id"]
        self.assertTrue(_wait_for(lambda: self.supervisor.status(run_id)["state"] == "completed"))
        # Terminating a completed run returns its unchanged receipt.
        same = self.supervisor.terminate(run_id)
        self.assertEqual(same["state"], "completed")

    def test_update_is_refused_for_a_terminal_run(self):
        receipt = self.supervisor.start(
            action_id="action-5", workflow_name="local_task", instructions="quick",
        )
        run_id = receipt["run_id"]
        self.assertTrue(_wait_for(lambda: self.supervisor.status(run_id)["state"] == "completed"))
        with self.assertRaises(ManagedRunError):
            self.supervisor.update(run_id, "too late")

    def test_table_survives_a_checkpoint_reopen(self):
        receipt = self.supervisor.start(
            action_id="action-6", workflow_name="local_task", instructions="persist",
        )
        run_id = receipt["run_id"]
        self.assertTrue(_wait_for(lambda: self.supervisor.status(run_id)["state"] == "completed"))
        self.ghost.save()
        reopened = MemoryStore.from_checkpoint(self.root / "ghost.pickle", raw=True)
        self.assertEqual(reopened.managed_runs[run_id]["state"], "completed")
        self.assertEqual(reopened.managed_runs[run_id]["action_id"], "action-6")


if __name__ == "__main__":
    unittest.main()
