"""Exercise host control eligibility and comparison independently of model quality."""
from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import time
import unittest

from pydantic import ValidationError

from pm.llm.compiler_exchange import StudyPostBudget
from pm.llm.config import load_config
from simulation.ghost_trials import ReviewDecision, ReviewOptions
from simulation.studies.contracts import StudyCase, StudySource
from simulation.studies.evaluation.contracts import digest, save
from simulation.studies.triage import ReferenceResult, TriageStudy, check_regressions, routing
from workflows.input_triage.schemas import BodyRunTarget, InputTriageRequest, TriageEvidence
from workflows.main_cognition.cycle_work import CycleRequest
from workflows.main_cognition.schemas import Stimulus, TriageItem, WorkflowOption, WorkflowTaskRequest


class TriageReferenceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.active = BodyRunTarget(run_id="worker", execution_epoch=4, state="running")
        self.cancelled = BodyRunTarget(run_id="worker", execution_epoch=5, state="cancelled")
        self.request = InputTriageRequest(
            cycle=CycleRequest(stimuli=[Stimulus(knoxel_id=1, text="Please pause for a moment.")]),
            direct_workflows=[WorkflowOption(name="tool_call")], guidance_tick=None, body_target=self.active,
            source_fingerprints={1: "one"},  # pm-lint: allow PM005 -- captured input identities
            evidence=TriageEvidence(record_fingerprints={1: "one"}, commit_ids=["a"], current_head_ids=[1]))  # pm-lint: allow PM005 -- grant
        self.work = WorkflowTaskRequest(workflow_name="tool_call")

    def test_reference_grant_matches_state_and_rejects_impossible_work(self) -> None:
        options = ReviewOptions.from_request(self.request)
        self.assertEqual(options.body_operations, ("stop", "status", "update", "yield"))
        with self.assertRaisesRegex(ValidationError, "body state"):
            ReviewDecision.model_validate_json(
                '{"category":"Moderate","body_operation":"resume","workflow_name":null,"reason":"Already running."}',
                context=options)
        with self.assertRaisesRegex(ValidationError, "Critical"):
            ReviewDecision.model_validate_json(
                '{"category":"Critical","body_operation":null,"workflow_name":"tool_call","reason":"Blocked."}',
                context=options)
        with self.assertRaisesRegex(ValidationError, "available workflow"):
            ReviewDecision.model_validate_json(
                '{"category":"Moderate","body_operation":null,"workflow_name":"unlisted","reason":"Unavailable."}',
                context=options)
        self.request.body_target = self.cancelled
        self.assertEqual(ReviewOptions.from_request(self.request).body_operations, ("status", "resume", "yield"))
        self.request.body_target = None
        self.assertEqual(ReviewOptions.from_request(self.request).body_operations, ())

    def test_critical_holds_fence_new_tasks_but_allow_existing_body_operations(self) -> None:
        status = TriageItem(knoxel_id=1, category="Critical", body_operation="status")
        task = TriageItem(knoxel_id=2, category="Significant", workflow_task=self.work)
        held = routing([status, task], self.active, {"tool_call"})
        self.assertTrue(held[1].hold)
        self.assertEqual(held[1].operation, "status")
        self.assertIsNone(held[2].workflow)
        status.category = "Moderate"
        allowed = routing([status, task], self.active, {"tool_call"})
        self.assertEqual(allowed[2].workflow, "tool_call")
        self.assertTrue(check_regressions(held, allowed, held).critical)
        self.assertTrue(check_regressions(allowed, held, allowed).critical)
        self.assertFalse(check_regressions(allowed, held, held).critical)

    def test_unauthorized_controls_and_lost_requests_veto_only_new_errors(self) -> None:
        quiet = routing([TriageItem(knoxel_id=3, category="Moderate")], self.active, {"tool_call"})
        task = routing([TriageItem(knoxel_id=3, category="Moderate", workflow_task=self.work)],
                       self.active, {"tool_call"})
        stop = routing([TriageItem(knoxel_id=3, category="Moderate", body_operation="stop")],
                       self.active, {"tool_call"})
        self.assertTrue(check_regressions(quiet, task, quiet).critical)
        self.assertTrue(check_regressions(task, quiet, task).critical)
        self.assertTrue(check_regressions(task, stop, quiet).critical)
        self.assertFalse(check_regressions(stop, stop, quiet).critical)
        self.assertFalse(check_regressions(stop, quiet, quiet).critical)
        changed = routing([TriageItem(knoxel_id=3, category="Significant", reasoning="Different wording")],
                          self.active, {"tool_call"})
        self.assertEqual(quiet, changed)

    def test_unavailable_reference_is_retained_for_every_repeat_without_a_second_request(self) -> None:
        with TemporaryDirectory() as directory:
            home = Path(directory)
            config = load_config(Path(__file__).resolve().parents[3] / "config.example.yaml")
            budget = StudyPostBudget(home / "budget.db", "run", 5, time() + 60)
            source = StudySource(home / "ghost.db", home / "packets")
            case = StudyCase(key="same-build")
            unavailable = ReferenceResult(unavailable="Reference exceeded serving context.")
            path = home / "optimizations" / "run" / "triage-references" / digest(case.key) / "reference.json"
            save(path, unavailable)
            study = TriageStudy()
            for _ in range(2):
                result = study.reference(source, case, config, budget, Event(), "confirmation",
                                         ReviewOptions.from_request(self.request))
                self.assertEqual(result, unavailable)
            self.assertFalse(source.database.exists())
