"""Exercise real SQLite activation, generation conflicts, rollback and sealed-case ownership."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import time
import unittest

from pm.context_render.compiler import ResolvedSpec, SelectionParameters, SourcePolicy
from pm.context_render.compiler.overlay import PackingEdits, SparseOverlay
from pm.context_render.compiler.specification import ParameterOverride, SpecificationLoader
from pm.context_render.compiler_deployment import ActivationConflict, BundleService, GateStatus, ReleaseDecision, ReviewedLayout
from pm.llm.compiler_exchange import BillingReconciliation, StudyMoneyLimit, StudyPostBudget, reconcile_charge


class BundlePersistenceTests(unittest.TestCase):
    def test_authored_tunables_match_full_resolution_and_export(self) -> None:
        recipe = Path(__file__).resolve().parents[4] / "workflows/input_triage/compiler.yaml"
        base = ResolvedSpec.load(recipe)
        overrides = (ParameterOverride(name="candidate_cap", value=7),
                     ParameterOverride(name="lexical_weight", value=0.8),
                     ParameterOverride(name="salience_weight", value=0.2))
        expected = SpecificationLoader(overrides=overrides).load(recipe)
        with TemporaryDirectory() as directory:
            service = BundleService(Path(directory) / "ghost.db")
            root = service.pin(base.prompt_id, "profile", "one", base)
            cap = service.propose_patch(root.bundle_id, SparseOverlay(params=PackingEdits(candidate_cap=7)), "cap")
            mix = SparseOverlay(params=PackingEdits(lexical_weight=0.8, salience_weight=0.2))
            stored = service.load_bundle(service.propose_patch(cap, mix, "mix")).spec
            export = Path(directory) / "candidate.yaml"
            export.write_text(stored.export_yaml(), encoding="utf-8")
            self.assertEqual(ResolvedSpec.load(export), expected)
            self.assertEqual(service.load_bundle(root.bundle_id).spec, base)

            stale = stored.model_copy(update={"declarations": base.declarations})  # pm-lint: allow PM005 -- inject inconsistent external proposal
            with self.assertRaisesRegex(ValueError, "declarations"):
                service.propose(root.bundle_id, stale, "stale receipts")
            BundleService.validate_overlay(stale, stale)
            self.assertEqual(mix.apply(stale), expected)
            altered_cap = stored.declarations[0].model_copy(update={"domain_max": 50})  # pm-lint: allow PM005 -- verify bound tampering is rejected
            altered = stored.model_copy(update={"declarations": (altered_cap, *stored.declarations[1:])})  # pm-lint: allow PM005 -- preserve other declarations
            with self.assertRaisesRegex(ValueError, "declarations"):
                service.propose(cap, altered, "altered bounds")
            with self.assertRaisesRegex(ValueError, "domain"):
                service.propose_patch(cap, SparseOverlay(params=PackingEdits(candidate_cap=31)), "outside bounds")

    def test_only_reviewed_layout_can_move_sections_on_this_ghost(self) -> None:
        repository = Path(__file__).resolve().parents[4]
        triage = repository / "workflows" / "input_triage"
        base = ResolvedSpec.load(triage / "compiler.yaml")
        layout = ReviewedLayout.from_repository(triage / "chronological.yaml", repository)
        with TemporaryDirectory() as directory:
            service = BundleService(Path(directory) / "ghost.db")
            current = service.pin("input_triage", "profile", "one", base)
            compact = SparseOverlay(params=PackingEdits(candidate_cap=4)).apply(layout.apply(base))
            with self.assertRaisesRegex(ValueError, "layout"):
                service.propose(current.bundle_id, compact, "measured")
            other_projection = compact.model_copy(update={"projection": "unreviewed"})  # pm-lint: allow PM005 -- test a forged projection in the deployment contract
            with self.assertRaisesRegex(ValueError, "rendering"):
                service.propose_reviewed_layout(current.bundle_id, other_projection, "measured", layout)
            target = service.propose_reviewed_layout(current.bundle_id, compact, "measured", layout)
            service.adopt_on_ghost(current.bundle_id, current.generation, target, "measured")
            active = service.pin("input_triage", "profile", "one", base)
            self.assertEqual(active.spec, compact)
            self.assertEqual(active.generation, 1)

    def test_sparse_overlay_reopens_with_exact_edits_and_rejects_protected_paths(self) -> None:
        with TemporaryDirectory() as directory:
            service = BundleService(Path(directory) / "configuration.sqlite")
            spec = ResolvedSpec(prompt_id="case", contract_version="1", layout=("incoming", "history"),
                sources=(SourcePolicy(source="history", cap=5),), tunables=("candidate_cap",))
            root = service.pin("case", "profile", "one", spec)
            patch = SparseOverlay(params=PackingEdits(candidate_cap=8), remove_paths=("/sources/history/cap",))
            candidate_id = service.propose_patch(root.bundle_id, patch, "evaluate a larger pool")
            candidate = service.load_bundle(candidate_id)
            assert candidate.patch is not None
            self.assertEqual(candidate.patch.apply(spec), candidate.spec)
            self.assertEqual(candidate.spec.params.candidate_cap, 8)
            self.assertIsNone(candidate.spec.sources[0].cap)
            self.assertEqual(service.pin("case", "profile", "one", spec), root)
            with self.assertRaisesRegex(ValueError, "Missing"):
                service.propose_patch(candidate_id, patch, "remove a missing cap")
            with self.assertRaisesRegex(ValueError, "protected"):
                service.propose_patch(root.bundle_id, SparseOverlay(remove_paths=("/sources/history/predicate",)),
                                      "remove eligibility")

    def test_compare_and_swap_pinned_generation_and_rollback(self) -> None:
        with TemporaryDirectory() as directory:
            database = Path(directory) / "configuration.sqlite"
            service = BundleService(database)
            base = ResolvedSpec(prompt_id="case", contract_version="1", layout=("incoming",), tunables=("candidate_cap",))
            first = service.pin("case", "profile-a", "one", base)
            candidate = base.model_copy(update={"params": SelectionParameters(candidate_cap=5)})  # pm-lint: allow PM005 -- deterministic fixture
            target = service.propose(first.bundle_id, candidate, "storage conformance")
            # This input tests concurrent storage semantics. It is not model-quality evidence.
            decision = ReleaseDecision(run_id="storage-test", manifest_hash="manifest", case_set_hash="cases",
                expected_bundle=first.bundle_id, expected_generation=0, candidate_bundle=target,
                status=GateStatus.Eligible, reasons=(), independent_groups=8, paired_quality_lower=0,
                mean_input_saving=2)
            receipt = service.record_decision(decision)
            with ThreadPoolExecutor(max_workers=2) as workers:
                attempts = [workers.submit(service.promote, first.bundle_id, 0, target, receipt) for _ in range(2)]  # pm-lint: allow PM003 -- standard executor submits the real storage operation concurrently
            successful = [attempt.result() for attempt in attempts if attempt.exception() is None]
            failures = [attempt.exception() for attempt in attempts if attempt.exception() is not None]
            self.assertEqual(len(successful), 1)
            self.assertEqual(len(failures), 1)
            self.assertIsInstance(failures[0], ActivationConflict)
            self.assertEqual(first.spec, base)
            self.assertEqual(BundleService(database).pin("case", "profile-a", "one", base), successful[0])
            self.assertEqual(service.pin("case", "profile-b", "one", base).generation, 0)
            restored = service.rollback(target, 1, first.bundle_id)
            self.assertEqual(restored.generation, 2)
            self.assertEqual(restored.bundle_id, first.bundle_id)
            self.assertEqual(restored.spec, first.spec)
            with self.assertRaises(ActivationConflict):
                service.promote(first.bundle_id, 0, target, receipt)

    def test_consumed_release_case_and_scope(self) -> None:
        with TemporaryDirectory() as directory:
            service = BundleService(Path(directory) / "configuration.sqlite")
            base = ResolvedSpec(prompt_id="case", contract_version="1", layout=("incoming",))
            active = service.pin("case", "profile", "one", base)
            service.reserve_release(active.scope, ["a", "b"], "first")
            service.reserve_release(active.scope, ["a", "b"], "first")
            with self.assertRaisesRegex(ValueError, "already consumed"):
                service.reserve_release(active.scope, ["c", "a"], "second")
            service.reserve_release(active.scope, ["c"], "third")
            service.expose_development_cases(active.scope, ("session:prior",))
            with self.assertRaisesRegex(ValueError, "sealed for release"):
                service.expose_development_cases(active.scope, ("b",))
            with self.assertRaisesRegex(ValueError, "development"):
                service.reserve_release(active.scope, ["session:prior"], "fourth")

    def test_unknown_billing_blocks_more_posts_through_restart(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "study.sqlite"
            limit = StudyMoneyLimit(maximum_usd=1, quoted_maximum_usd_per_post=0.6)
            budget = StudyPostBudget(path, "experiment", 4, time()+60, limit)
            original = budget.reserve("chat/completions", None)
            with self.assertRaisesRegex(TimeoutError, "USD"):
                budget.reserve("rerank", None)
            reopened = StudyPostBudget(path, "experiment", 4, time()+300, limit)
            self.assertEqual(reopened.deadline_utc, budget.deadline_utc)
            with self.assertRaisesRegex(TimeoutError, "reconciliation"):
                reopened.reserve("rerank", None)
            reconcile_charge(path, BillingReconciliation(reservation=original, actual_usd=0.3,
                                                         provider_receipt="deterministic accounting fixture"))
            second = reopened.reserve("rerank", None)
            reopened.settle(second, b'{"usage":{"cost":0.1}}')
            self.assertTrue(reopened.reserve("chat/completions", None))
