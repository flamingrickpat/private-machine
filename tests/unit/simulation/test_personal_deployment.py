"""Exercise actual workflow plans and SQLite pointers. These checks never ask a model to generate."""
from __future__ import annotations

from contextlib import closing
from hashlib import sha256
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from threading import Event
from time import time
import unittest

from pm.context_render.compiler import ExecutionBinding, ResolvedSpec
from pm.context_render.compiler_deployment import ActivationConflict, BundleService, ReviewedLayout
from pm.context_render.prompt import RenderSettings
from pm.llm.compiler_exchange import StudyPostBudget
from pm.llm.config import load_config, resolve_connection
from pm.llm.prompt_compiler import schema_digest
from simulation.studies.contracts import Product, StudyCase, StudyServing, StudySource, Trial
from simulation.studies.deployment import Incumbent, ServingRoute, WorkflowRole, optimizer_config
from simulation.studies.targets import StudyAgent
from simulation.studies.triage import TriageStudy
from workflows.input_triage.compiler import TRIAGE_SPEC
from workflows.input_triage.inspection import layout_recipe
from workflows.tool_call.terminal_report import TerminalReportCase


CONFIG = Path(__file__).resolve().parents[3] / "config.yaml.example"


class PersonalDeploymentTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.database = self.root / "ghost.db"
        self.database.touch()
        self.report = TerminalReportCase(run_id="worker-1", companion="Jesse", revision=1,
            instruction="Report what was completed.", tool_goal="Inspect the project.",
            worker_return="No files were changed.", calls=(), outbox=())
        packet = self.root / "worker.json"
        packet.write_text(self.report.model_dump_json(), encoding="utf-8")  # pm-lint: allow PM007 -- actual worker packet
        self.case = StudyCase(key=sha256(packet.read_bytes()).hexdigest(), packet=packet, group="worker-1")
        self.role = WorkflowRole.from_case(StudyAgent.Terminal, self.database, self.case)
        config = load_config(CONFIG)
        connection = resolve_connection(config)
        self.source = ResolvedSpec.load(self.role.source)
        self.reader = BundleService(self.database, read_only=True)
        self.baseline = self.role.lookup(self.reader, "profile", self.source)
        binding = ExecutionBinding(endpoint_id=connection.base_url, model_profile="profile", bundle_id="unresolved",
            prompt_id=self.role.contract.prompt_id, generation=self.role.generation,
            render_settings=RenderSettings(context_window=65536, input_fraction=0.8, reserved_output_tokens=8192),
            response_schema_hash=schema_digest(self.role.response))
        self.serving = StudyServing(config, connection, binding, self.role.contract)
        self.incumbent = Incumbent(StudyAgent.Terminal, self.database, self.case, self.role, self.serving,
                                    self.source, self.baseline)

    def test_preparing_and_exporting_do_not_install_a_pointer(self) -> None:
        from simulation.ghost_optimization import SCHEMA

        with closing(sqlite3.connect(self.database)) as connection:
            connection.executescript(SCHEMA)
        with closing(self.reader.connect()) as db:
            self.assertIsNone(db.execute("SELECT 1 FROM sqlite_master WHERE name='active_bundles'").fetchone())
        recipes = self.incumbent.recipes(StudyAgent.Terminal.target().recipes())
        self.assertEqual(len(recipes), 2)
        selection = self.incumbent.propose(recipes[1], "first", "selected.yaml")
        with closing(self.reader.connect()) as db:
            self.assertEqual(db.execute("SELECT count(*) FROM active_bundles").fetchone()[0], 0)
        self.assertFalse(selection.status(self.database, CONFIG, "first").can_adopt)
        with closing(sqlite3.connect(self.database)) as db, db:
            saved = selection.model_dump_json()  # pm-lint: allow PM007 -- persisted optimization selection
            db.execute("""INSERT INTO ghost_optimizations
                (run_id,created_utc,state,message,completed,total,captures,settings,heartbeat,selection,agent)
                VALUES ('first','','completed','',2,2,2,'{}',0,?,?)""", (saved, StudyAgent.Terminal))
        self.assertTrue(selection.status(self.database, CONFIG, "first").can_adopt)
        self.assertFalse(selection.status(self.database, CONFIG, "other").can_adopt)
        self.assertFalse(selection.status(self.database, None, "first").can_adopt)
        with self.assertRaisesRegex(ValueError, "no longer the active generation"):
            selection.rollback(self.database, CONFIG, "first")
        service = BundleService(self.database)
        with self.assertRaisesRegex(ValueError, "not a selection"):
            service.adopt_on_ghost(selection.baseline_bundle, 0, selection.candidate_bundle, "other")
        first = service.adopt_on_ghost(selection.baseline_bundle, 0, selection.candidate_bundle, "first")
        self.assertEqual(first.generation, 1)
        self.assertEqual(first.spec, recipes[1].spec())
        self.assertTrue(selection.status(self.database, CONFIG, "first").can_rollback)
        self.assertEqual(self.role.lookup(self.reader, "profile", self.source), first)
        other = self.role.lookup(self.reader, "different model", self.source)
        self.assertEqual(self.reader.other_overlays(other.scope), (first.bundle_id,))
        self.assertEqual(other.spec, self.source)
        second = Incumbent(StudyAgent.Terminal, self.database, self.case, self.role, self.serving, self.source, first)
        choices = second.recipes(StudyAgent.Terminal.target().recipes())
        self.assertEqual([r.spec() for r in choices], [first.spec, self.source])
        replacement = second.propose(choices[1], "second", "selected.yaml")
        active = service.adopt_on_ghost(first.bundle_id, 1, replacement.candidate_bundle, "second")
        self.assertEqual(active.spec, self.source)
        self.assertFalse(selection.status(self.database, CONFIG, "first").can_rollback)
        restored = service.rollback(active.bundle_id, active.generation, first.bundle_id)
        self.assertEqual(restored.spec, first.spec)
        self.assertEqual(restored.generation, 3)
        self.assertFalse(selection.status(self.database, CONFIG, "first").can_rollback)
        with self.assertRaises(ActivationConflict):
            service.rollback(first.bundle_id, 1, self.baseline.bundle_id)

    def test_actual_compiler_build_verifies_candidate_and_serving_identity(self) -> None:
        budget = StudyPostBudget(self.root / "budget.db", "build", 1, time() + 60)
        recipe = StudyAgent.Terminal.target().recipes()[1]
        trial = Trial(StudySource(self.database, self.root), self.case, recipe, self.root, 123,
                      self.serving.config, Event(), budget, CONFIG, serving=self.serving)
        runtime = trial.runtime()
        plan = runtime.candidate_plan(self.role.contract, recipe.spec(), self.serving.binding)
        built = runtime.build(plan, self.report.snapshot())
        trial.verify_serving(Product(evidence="Worker record", outcome="Compiled", rubric="Build check",
                                     valid=True, build_id=built.build_id))
        with self.assertRaisesRegex(ValueError, "isolated replay"):
            self.serving.verify(StudyAgent.Terminal.target().recipes()[0], plan)
        other = self.serving.binding.model_copy(update={"model_profile": "other"})  # pm-lint: allow PM005 -- profile drift
        with self.assertRaisesRegex(ValueError, "changed model"):
            self.serving.verify(recipe, runtime.candidate_plan(self.role.contract, recipe.spec(), other))
        route = ServingRoute.observed(self.role, self.serving.connection)
        self.assertTrue(route.configured(self.role, load_config(CONFIG)))
        self.assertFalse(route.configured(self.role, load_config(CONFIG, for_optimizer=True)))

    def test_reselected_source_can_replace_a_reviewed_triage_layout(self) -> None:
        service = BundleService(self.database)
        source = ResolvedSpec.load(TRIAGE_SPEC)
        first = service.pin(source.prompt_id, "profile", "Jesse", source)
        layout = ReviewedLayout.from_repository(layout_recipe("world-history-v2"), TRIAGE_SPEC.parents[2])
        alternate = TriageStudy().alternatives(source, self.serving.config)[0]
        changed = service.propose_reviewed_layout(first.bundle_id, alternate.spec(), "layout", layout)
        service.adopt_on_ghost(first.bundle_id, 0, changed, "layout")
        with self.assertRaisesRegex(ValueError, "repository baseline"):
            service.propose_repository(changed, alternate.spec(), "bad")
        reset = service.propose_repository(changed, source, "source")
        self.assertEqual(service.adopt_on_ghost(changed, 1, reset, "source").spec, source)
        self.assertEqual(service.rollback(reset, 2, changed).spec, alternate.spec())

    def test_five_non_pm_roles_do_not_lookup_a_model_or_a_live_pointer(self) -> None:
        for agent in (StudyAgent.Actor, StudyAgent.Story, StudyAgent.History, StudyAgent.Draft, StudyAgent.Stage):
            with self.subTest(agent=agent):
                self.assertIsNone(Incumbent.resolve(agent, self.database, CONFIG, [], Event()))

    def test_reviewer_does_not_reconfigure_a_shared_serving_pool(self) -> None:
        normal = self.serving.connection
        review = optimizer_config(CONFIG)
        endpoint = resolve_connection(review)
        self.assertEqual(endpoint.max_concurrent_requests, normal.max_concurrent_requests)
        self.assertEqual(endpoint.shared_context_tokens, normal.shared_context_tokens)
        self.assertIsNotNone(review.optimizer)
        assert review.optimizer is not None
        self.assertEqual(review.optimizer.max_concurrent_requests, 2)
        self.assertEqual(endpoint.completion_token_limit, review.optimizer.completion_token_limit)
        self.assertNotEqual(endpoint.completion_token_limit, normal.completion_token_limit)
