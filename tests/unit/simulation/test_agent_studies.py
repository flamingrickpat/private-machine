"""Deterministic checks on authored search domains, scene boundaries and admission settings."""
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

from pydantic import ValidationError

from pm.context_render.compiler import ResolvedSpec
from pm.context_render.turns import Content, Media, MediaKind, Text
from pm.llm.config import InferenceIO
from simulation.ghost_optimization import OptimizationSettings
from simulation.studies.contracts import Delivery, Product, SceneTimeline
from simulation.studies.gepa_search import StudyLogger
from simulation.studies.targets import StudyAgent


class StudyContractTests(unittest.TestCase):
    def test_interleaved_gepa_logs_leave_process_streams_alone(self) -> None:
        stdout, stderr = sys.stdout, sys.stderr
        with TemporaryDirectory() as directory:
            first = StudyLogger(Path(directory) / "first")
            second = StudyLogger(Path(directory) / "second")
            first.log("proposal")
            second.log("score")
            first.log("result")
            self.assertIs(sys.stdout, stdout)
            self.assertIs(sys.stderr, stderr)
            self.assertEqual(first.path.read_text(encoding="utf-8"), "proposal\nresult\n")
            self.assertEqual(second.path.read_text(encoding="utf-8"), "score\n")

    def test_receipt_preserves_binary_evidence_between_labels(self) -> None:
        attachment = Media(MediaKind.File, "application/octet-stream", data=b"\xff\x00")
        evidence = Content((Text("M1"), attachment, Text("M2")))
        product = Product(evidence=evidence, outcome="M1", rubric="Recall", valid=True)
        encoded = product.model_dump_json()  # pm-lint: allow PM007 -- replay receipt serialization
        restored = Product.model_validate_json(encoded)
        self.assertEqual(restored.evidence, evidence)

    def test_authored_alternatives_are_distinct_and_compiled_exports_round_trip(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "recipe.yaml"
            for agent in StudyAgent:
                if agent == StudyAgent.Triage:
                    continue
                with self.subTest(agent=agent):
                    recipes = agent.target().recipes()
                    self.assertGreaterEqual(len(recipes), 2)
                    fingerprints = {recipe.fingerprint() for recipe in recipes}
                    self.assertEqual(len(fingerprints), len(recipes))
                    for recipe in recipes:
                        if recipe.resolved is None:
                            continue
                        self.assertEqual(recipe.spec().prompt_id, agent.value)
                        path.write_text(recipe.yaml_text, encoding="utf-8")
                        self.assertEqual(ResolvedSpec.load(path), recipe.spec())

    def test_reaction_does_not_open_a_new_scene(self) -> None:
        start = datetime(2026, 12, 11, tzinfo=timezone.utc)
        later = start + timedelta(hours=1)
        timeline = SceneTimeline(timeline=[
            Delivery(delivery_id="run:stage:first:turn:0", wall_at=start),
            Delivery(delivery_id="run:reaction:primary:123", wall_at=start + timedelta(minutes=5)),
            Delivery(delivery_id="run:stage:second:turn:1", wall_at=later),
        ])
        self.assertEqual(timeline.scene(start - timedelta(seconds=1)), "")
        self.assertEqual(timeline.scene(later - timedelta(seconds=1)), "first")
        self.assertEqual(timeline.scene(later), "second")

    def test_default_sample_can_clear_the_gate_and_serial_settings_are_explicit(self) -> None:
        settings = OptimizationSettings()
        self.assertEqual(settings.min_replay_cases_for_optimization, 12)
        self.assertGreaterEqual(settings.max_cases, settings.min_replay_cases_for_optimization)
        self.assertEqual(settings.max_concurrent_agent_optimizers, 8)
        serial = OptimizationSettings(max_concurrent_agent_optimizers=1, max_concurrent_cases=1)
        self.assertEqual(serial.max_concurrent_cases, 1)
        self.assertIsNone(InferenceIO().transient_retries)
        self.assertEqual(InferenceIO(transient_retries=0).transient_retries, 0)
        with self.assertRaises(ValidationError):
            OptimizationSettings(max_concurrent_cases=0)
        with self.assertRaises(ValidationError):
            OptimizationSettings(min_replay_cases_for_optimization=0)
