"""Check real kernel effects for complete specifications that need no selector."""
from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest

from pydantic import BaseModel, TypeAdapter

from pm.host.folder_target import FolderEnvironment
from pm.runs.role_runtime import PMWorkflowRuntime
from pm.runs.workflow_runner import PROJECT_ROOT, WorkflowRequest, WorkflowRunner, WorkflowStatus
from workflows.note_task.contracts import NOTE_REPORT
from workflows.note_task.steps import NoteRejectionReport, NoteVerificationReport


class SuppliedNote(BaseModel):
    """Untrusted task input, including jobs persisted before path validation."""

    path: str
    text: str


class SavedStart(BaseModel):
    instruction: str
    note_spec: SuppliedNote


class NoteWriteContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = TemporaryDirectory()
        root = Path(self.directory.name)
        self.environment = FolderEnvironment(root / "task", "bash")
        self.runtime = PMWorkflowRuntime(environment=self.environment, stop_event=Event(), tools={},  # pm-lint: allow PM005 -- empty external pm-workflows tool map
                                         propagate_python_errors=True)
        manifest = PROJECT_ROOT / "workflows/note_task/note_task.workflow.md"
        self.runner = WorkflowRunner(manifest, root / "runtime")

    def tearDown(self) -> None:
        self.directory.cleanup()

    def test_saved_invalid_start_cannot_write_or_abort_the_host(self) -> None:
        request = SavedStart(instruction="Save the line.", note_spec=SuppliedNote(
            path="archive/2026-06-08.txt", text="Thursday"))
        payload = request.model_dump()  # pm-lint: allow PM007 -- serialize a saved worker start for the real kernel
        result = self.runner.invoke(WorkflowRequest("old-start", payload), self.runtime)
        self.assertEqual(result.status, WorkflowStatus.Completed)
        self.assertEqual(self.environment.list_files("outbox"), [NOTE_REPORT])
        self.assertFalse((self.environment.root / request.note_spec.path).exists())
        report = TypeAdapter(NoteRejectionReport).validate_python(result.report)
        self.assertFalse(report["accepted"])
        self.assertFalse(report["verified"])
        self.assertIn("Invalid note specification", report["rejection_reason"])

    def test_valid_nested_target_preserves_requested_bytes(self) -> None:
        request = SavedStart(instruction="Save the line.", note_spec=SuppliedNote(
            path="outbox/archive/2026-06-08.txt", text="  à la carte\r\n📝  "))
        payload = request.model_dump()  # pm-lint: allow PM007 -- serialize the exact note request for the real kernel
        result = self.runner.invoke(WorkflowRequest("valid-start", payload), self.runtime)
        self.assertEqual(result.status, WorkflowStatus.Completed)
        report = NoteVerificationReport.model_validate(result.report)
        self.assertTrue(report.accepted)
        self.assertTrue(report.verified)
        self.assertEqual(report.note_spec.path, request.note_spec.path)
        self.assertEqual((self.environment.root / report.note_spec.path).read_bytes(),
                         request.note_spec.text.encode("utf-8"))
