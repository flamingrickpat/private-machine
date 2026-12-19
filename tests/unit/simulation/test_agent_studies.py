"""Deterministic checks on authored search domains, scene boundaries and admission settings."""
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

from pydantic import ValidationError

from pm.context_render.compiler import ResolvedSpec
from pm.context_render.turns import Content, Media, MediaKind, Text
from pm.llm.config import CompilerRoute, InferenceIO, OptimizerConfig, compiler_route, load_config, resolve_connection
from pm.records.media import image_from_bytes
from simulation.ghost_optimization import OptimizationSettings
from simulation.studies.binder import binder_evidence
from simulation.studies.contracts import Delivery, Product, SceneTimeline
from simulation.studies.gepa_search import StudyLogger
from simulation.studies.targets import StudyAgent
from tests.unit.pm.llm.test_multimodal import png
from workflows.main_cognition.phases.structure_binder import BinderInput


class StudyContractTests(unittest.TestCase):
    def test_optimizer_limits_leave_the_normal_model_and_embeddings_alone(self) -> None:
        normal = load_config("config.yaml.example")
        study = load_config("config.yaml.example", for_optimizer=True)
        endpoint = resolve_connection(study)
        self.assertEqual(endpoint.model, resolve_connection(normal).model)
        self.assertEqual(study.embedding, normal.embedding)
        self.assertEqual(endpoint.override_context, 131072)
        self.assertEqual(endpoint.completion_token_limit, 32768)
        self.assertEqual(endpoint.max_concurrent_requests, 2)
        self.assertTrue(endpoint.require_reasoning)
        self.assertEqual(endpoint.io.reasoning_effort, "high")
        self.assertEqual(resolve_connection(normal).io.reasoning_effort, "low")
        self.assertEqual(resolve_connection(normal).max_concurrent_requests, 4)
        self.assertEqual(resolve_connection(normal).completion_token_limit, 8192)
        self.assertFalse(resolve_connection(normal).require_reasoning)

    def test_optimizer_defaults_inherit_slots_and_null_disables_overrides(self) -> None:
        example = Path("config.yaml.example").read_text(encoding="utf-8")
        before, section = example.split("\noptimizer:\n", 1)
        _, after = section.split("\nchat:\n", 1)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "config.yaml"
            path.write_text(before + "\nchat:\n" + after, encoding="utf-8")
            endpoint = resolve_connection(load_config(path, for_optimizer=True))
            self.assertEqual(endpoint.max_concurrent_requests, 4)
            self.assertEqual(endpoint.override_context, 262144)
            self.assertEqual(endpoint.completion_token_limit, 65536)
            self.assertIsNone(endpoint.io.reasoning_effort)
            path.write_text(before + "\noptimizer: null\nchat:\n" + after, encoding="utf-8")
            self.assertEqual(load_config(path, for_optimizer=True), load_config(path))
        with self.assertRaises(ValidationError):
            OptimizerConfig(override_context=65536, completion_token_limit=65536)

    def test_character_route_precedes_general_compiler_route(self) -> None:
        general = CompilerRoute(prompt_id="input_triage", endpoint_id="shared")
        specific = CompilerRoute(prompt_id="input_triage", ghost_name="Spamuel", endpoint_id="local")
        routes = (general, specific)
        self.assertEqual(compiler_route(routes, "input_triage", "Spamuel"), specific)
        self.assertEqual(compiler_route(routes, "input_triage", "Other"), general)
        self.assertIsNone(compiler_route(routes, "stage_director", "Spamuel"))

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

    def test_binder_study_retains_the_frozen_picture_and_following_broadcast(self) -> None:
        image = image_from_bytes(png(3))
        request = BinderInput(invocation="picture", ghost="companion", tick=1, frame="Before the image",
            stimuli=image.tag, broadcasts=("After the image",), members=(), targets={}, images=(image,))
        evidence = binder_evidence(request.snapshot())
        before, picture, after = evidence.parts
        assert isinstance(before, Text) and isinstance(picture, Media) and isinstance(after, Text)
        self.assertIn("Before the image", before.text)
        self.assertEqual(picture.data, image.data())
        self.assertIn("After the image", after.text)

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
