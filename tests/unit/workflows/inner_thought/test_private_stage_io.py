from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from pydantic import ValidationError

from pm.context_render.correction import CorrectionHistory
from pm.llm.generation import GenerationSettings
from pm.runs.role_io import PythonRoleFiles, read_request, write_report
from workflows.inner_thought.pipeline import InquiryCorrectionRejected, ModelProposalError
from workflows.inner_thought.schemas import InnerRequest, ThoughtResult
from workflows.inner_thought.stages.thought.rendering import inquiry_correction


class PrivateStageIOTests(unittest.TestCase):
    def test_report_survives_more_writes_than_the_former_shell_limit(self) -> None:
        environment = PythonRoleFiles()
        request = InnerRequest(companion_name="Scale")
        environment.write_text("inbox/request.yaml", request.model_dump_json())  # pm-lint: allow PM007 -- serialized kernel request fixture
        self.assertEqual(read_request(environment, InnerRequest), request)
        for attempt in range(6000):
            environment.write_text(f"scratch/rejected-{attempt}.txt", "exact\n`quoted`\n")
        write_report(environment, request)
        self.assertEqual(environment.list_files("outbox"), ["outbox/report.yaml"])
        self.assertEqual(len(environment.list_files("scratch")), 6000)
        self.assertEqual(environment.read_text("scratch/rejected-5999.txt"), "exact\n`quoted`\n")
        self.assertIn("Scale", environment.read_text("outbox/report.yaml"))
        with self.assertRaises(FileNotFoundError):
            PythonRoleFiles().read_text("inbox/request.yaml")

    def test_second_invalid_answer_retains_receipts_and_raises_proposal_error(self) -> None:
        repairs = CorrectionHistory()
        error = ModelProposalError("Use an exact operation name.")
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.assertIn(str(error), inquiry_correction(root, repairs, "first answer", error))
            with self.assertRaises(InquiryCorrectionRejected) as rejected:
                inquiry_correction(root, repairs, "second answer", error)
            self.assertIs(rejected.exception.__cause__, error)
            self.assertIn(str(error), rejected.exception.feedback)
            self.assertNotIn(str(root), rejected.exception.feedback)
            self.assertEqual((root / "inquiry-rejected-001.txt").read_text(), "first answer\n" + str(error))
            self.assertEqual((root / "inquiry-rejected-002.txt").read_text(), "second answer\n" + str(error))

    def test_private_inquiry_repair_names_the_invalid_array_item(self) -> None:
        raw = '{"evidence_ids":["wrong"]}'
        with self.assertRaises(ValidationError) as rejected:
            ThoughtResult.model_validate_json(raw)
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            correction = inquiry_correction(root, CorrectionHistory(), raw, rejected.exception)
            self.assertIn("$.evidence_ids[0]", correction)
            self.assertIn("integer", correction)
            self.assertNotIn("errors.pydantic.dev", correction)
            self.assertTrue((root / "inquiry-rejected-001.txt").read_text().startswith(raw + "\n"))

    def test_fresh_sample_stays_local_across_transport_retries(self) -> None:
        retry = GenerationSettings(fresh_sample=True).for_request(disable_reasoning=True)
        self.assertTrue(retry.fresh_sample)
        self.assertNotIn("fresh_sample", retry.model_dump(mode="json"))  # pm-lint: allow PM007 -- verify the wire serialization boundary
