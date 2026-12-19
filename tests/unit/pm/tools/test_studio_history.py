"""A candidate diff must resolve the exact recipe written by that study."""

from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from pm.context_render.compiler import ResolvedSpec
from pm.context_render.compiler_deployment import fingerprint
from pm.context_render.compiler_history import StudyEvent, StudyHistory
from pm.context_render.compiler_trace import TraceStore
from pm.paths import REPO_ROOT
from pm.tools.timeline.studio_history import StudyIndex


class StudyIndexTests(unittest.TestCase):
    def test_agent_replays_keep_validation_separate_from_agreement(self) -> None:
        spec = ResolvedSpec.load(REPO_ROOT / "workflows/input_triage/compiler.yaml")
        with TemporaryDirectory() as output:
            path = Path(output) / "ghost.db"
            store = TraceStore(path)
            journal = StudyHistory(path, "paired")
            journal.append(StudyEvent(run_id="paired", kind="agent recipe", title="Baseline", candidate=spec.fingerprint()),
                           spec.model_dump_json())  # pm-lint: allow PM007 -- stored resolved recipe
            event = StudyEvent(run_id="paired", kind="agent replay", title="Baseline", candidate=spec.fingerprint())
            journal.append(event, '{"case":{"key":"decision"},"split":"confirmation","product":{"valid":true},"generation":{"calls":3}}')
            journal.append(event, '{"case":{"key":"other"},"split":"development","product":{"valid":false},"generation":null}')
            with closing(store.connect()) as db:
                tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                index = StudyIndex(db, store, tables)
                self.assertEqual(index.summaries()[0].agents, ("input_triage",))
                recipe, passed, failed = index.events("paired")
                self.assertEqual(recipe.agent, "input_triage")
                self.assertEqual(index.recipe("paired", spec.fingerprint()), spec)
                self.assertEqual((passed.source_build, passed.split, passed.retry_count), ("decision", "confirmation", 2))
                self.assertTrue(passed.replay_valid)
                self.assertIsNone(passed.quality)
                self.assertFalse(failed.replay_valid)
                self.assertIsNone(failed.retry_count)

    def test_registered_run_visible_before_worker_starts(self) -> None:
        with TemporaryDirectory() as output:
            path = Path(output) / "ghost.db"
            store = TraceStore(path)
            with closing(store.connect()) as db:
                # Exercise the legacy registration and its upgrade without a worker or event journal.
                db.execute("CREATE TABLE ghost_optimizations(run_id TEXT PRIMARY KEY, created_utc TEXT NOT NULL)")
                db.execute("INSERT INTO ghost_optimizations VALUES('starting','2026-12-10T09:00:00Z')")
                tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                index = StudyIndex(db, store, tables)
                self.assertEqual(index.summaries()[0].agents, ("input_triage",))
                db.execute("ALTER TABLE ghost_optimizations ADD COLUMN agent TEXT NOT NULL DEFAULT 'input_triage'")
                db.execute("UPDATE ghost_optimizations SET agent='named-by-launcher'")
                run, = index.summaries()
                self.assertTrue(run.ghost_run)
                self.assertEqual(run.agents, ("named-by-launcher",))
                self.assertEqual(run.events, 0)
                self.assertEqual(index.events(run.run_id), [])

    def test_new_and_earlier_recipe_identities_and_incomplete_study(self) -> None:
        spec = ResolvedSpec.load(REPO_ROOT / "workflows/input_triage/compiler.yaml")
        with TemporaryDirectory() as output:
            path = Path(output) / "ghost.db"
            store = TraceStore(path)
            for identifier in (spec.fingerprint(), fingerprint(spec)):
                journal = StudyHistory(path, identifier)
                journal.append(StudyEvent(run_id=identifier, kind="baseline", title="Active recipe",
                                          candidate=identifier), spec.model_dump_json())  # pm-lint: allow PM007 -- actual SQLite study artifact
            with closing(store.connect()) as db:
                tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                index = StudyIndex(db, store, tables)
                runs = index.summaries()
                self.assertEqual(len(runs), 2)
                for run in runs:
                    self.assertEqual(run.agents, ("input_triage",))
                    self.assertIsNone(index.events(run.run_id)[0].quality)
                    self.assertEqual(index.recipe(run.run_id, run.run_id), spec)
                    self.assertIsNone(index.recipe(run.run_id, "missing"))

    def test_mislabeled_proposal_cannot_be_compared(self) -> None:
        spec = ResolvedSpec.load(REPO_ROOT / "workflows/input_triage/compiler.yaml")
        with TemporaryDirectory() as output:
            path = Path(output) / "ghost.db"
            store = TraceStore(path)
            journal = StudyHistory(path, "broken")
            journal.append(StudyEvent(run_id="broken", kind="context proposal", title="Trial", candidate="wrong"),
                           spec.model_dump_json())  # pm-lint: allow PM007 -- intentionally mislabeled SQLite artifact
            with closing(store.connect()) as db:
                index = StudyIndex(db, store, set())
                with self.assertRaisesRegex(ValueError, "does not match the retained recipe"):
                    index.recipe("broken", "wrong")
