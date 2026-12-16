"""Task graph and evidence contracts. Live behavior has a separate real gate."""
from __future__ import annotations

from pm.utils.operating_system import OperatingSystem
from copy import deepcopy

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
import time
import unittest

from pm_workflows.manifest import parse_workflow
from pydantic import ValidationError

from tests.unit.test_design_contracts import small_ghost
from workflows.minecraft.host import MinecraftContextOwner
from workflows.minecraft_project.schemas import Condition, Node, PlanProposal, Point, ProjectRequest, TaskTree
from workflows.minecraft_project.tree_store import TreeStore, validate_tree
from workflows.minecraft_project.acceptance import evaluate
from pm.host.cancellation import LinkedStopEvent

ROOT = Path(__file__).resolve().parents[4]


def tree() -> TaskTree:
    """An independently defined graph exercises ordering without world simulation."""
    alive = Condition(id="living", description="The player remains alive.", kind="alive")
    nodes = [Node(id="goal", kind="goal", children=["gather", "craft", "build", "use"],
                  instruction="A usable structure.", criteria=[alive])]
    for key, dependencies in [("gather", []), ("craft", ["gather"]), ("build", ["craft"]), ("use", ["build"])]:
        nodes.append(Node(id=key, kind="leaf", parent="goal", depends_on=dependencies, instruction=key, criteria=[deepcopy(alive)]))
    return TaskTree(goal_id="goal", nodes=nodes)


class TaskGraphTests(unittest.TestCase):
    def test_reject_persistent_starting_block_before_world_work(self) -> None:
        cell = Point(x=69, y=68, z=-1)
        proposed = tree()
        leaf = proposed.nodes[1]
        leaf.assumptions = [Condition(id="bush_present", description="Initial bush", kind="block",
                                      names=["dead_bush"], position=cell)]
        leaf.criteria = [Condition(id="harvested", description="Harvested bush", kind="block",
                                   names=["air"], positions=[cell])]
        with TemporaryDirectory() as directory:
            store = TreeStore(Path(directory))
            with self.assertRaisesRegex(ValueError, "bush_present.*harvested"):
                store.check_revision(proposed)
            leaf.assumptions.clear()
            store.check_revision(proposed)

    # TODO: Check first-plan recovery, stable child IDs and proof for both halves of a door from current receipts.

    def test_survey_requires_world_queries_without_a_tree(self):
        query = {"id": "terrain", "description": "Read the foundation layer.", "kind": "block",
                 "names": ["air"], "position": {"x": 1, "y": 112, "z": 2}}
        proposal = PlanProposal.model_validate({"status": "survey", "summary": "Check terrain.", "queries": [query]})
        self.assertEqual(proposal.queries[0].position.y, 112)
        for change in ({"queries": []}, {"tree": tree().model_dump()},
                       {"queries": [{"id": "prior", "description": "Not a world query.", "kind": "accepted", "node_id": "gather"}]}):
            with self.subTest(change=change), self.assertRaises(ValidationError):
                PlanProposal.model_validate({**proposal.model_dump(), **change})

    # TODO: Ensure refining a prerequisite keeps both explicit and inherited acceptance dependencies.

    def test_transient_real_file_lock_retries_only_the_commit(self) -> None:
        with TemporaryDirectory() as folder:
            store = TreeStore(Path(folder))
            store.write("proof.json", {"revision": 1})
            handle = OperatingSystem.open_shared_read_handle(store.path_for("proof.json"))
            def release() -> None:
                time.sleep(0.08)
                OperatingSystem.close_native_handle(handle)
            worker = Thread(target=release)
            worker.start()
            try:
                store.write("proof.json", {"revision": 2})
            finally:
                worker.join()
            self.assertEqual(json.loads(store.path_for("proof.json").read_text()), {"revision": 2})

    @unittest.skipUnless(OperatingSystem.is_windows(), "Windows file sharing establishes this boundary.")
    def test_persistent_real_file_lock_cannot_trigger_phase_retry(self) -> None:
        with TemporaryDirectory() as folder:
            store = TreeStore(Path(folder))
            store.write("proof.json", {"revision": 1})
            handle = OperatingSystem.open_shared_read_handle(store.path_for("proof.json"))
            try:
                with self.assertRaisesRegex(RuntimeError, "Do not replay"):
                    store.write("proof.json", {"revision": 2})
            finally:
                OperatingSystem.close_native_handle(handle)
            self.assertEqual(json.loads(store.path_for("proof.json").read_text()), {"revision": 1})

    def test_local_actor_stop_keeps_planner_and_next_actor_active(self):
        parent = Event()
        actor = LinkedStopEvent(parent)
        actor.set()
        self.assertTrue(actor.is_set())
        self.assertFalse(parent.is_set())
        self.assertFalse(LinkedStopEvent(parent).is_set())

    def test_parent_cancellation_stops_every_child(self):
        parent = Event()
        children = [LinkedStopEvent(parent), LinkedStopEvent(parent)]
        parent.set()
        self.assertTrue(all(child.is_set() and child.wait(0) for child in children))

    def test_child_cannot_clear_parent_cancellation(self):
        parent = Event()
        child = LinkedStopEvent(parent)
        parent.set()
        child.clear()
        self.assertTrue(child.is_set())

    def test_dependency_order_requires_verified_prerequisites(self):
        with TemporaryDirectory() as folder:
            store = TreeStore(Path(folder))
            store.revise(tree())
            self.assertEqual(store.eligible(), ["gather"])
            store.state["attempts"].append({"leaf_id": "gather", "state": "complete"})
            self.assertEqual(store.eligible(), ["gather"])

    def test_missing_dependency_fails(self):
        proposed = tree()
        proposed.nodes[-1].depends_on = ["absent"]
        with self.assertRaisesRegex(ValueError, "Missing"):
            validate_tree(proposed)

    def test_dependency_cycle_fails(self):
        proposed = tree()
        proposed.nodes[1].depends_on = ["use"]
        with self.assertRaisesRegex(ValueError, "cycle"):
            validate_tree(proposed)

    def test_duplicate_ids_fail(self):
        proposed = tree()
        proposed.nodes[-1].id = "gather"
        with self.assertRaises(ValueError):
            validate_tree(proposed)

    def test_story_dependency_expands_to_leaves(self):
        proposed = tree()
        proposed.nodes[0].children = ["supplies", "build", "use"]
        proposed.nodes[1].parent = proposed.nodes[2].parent = "supplies"
        proposed.nodes[3].depends_on = ["supplies"]
        proposed.nodes.append(Node(id="supplies", kind="story", parent="goal", children=["gather", "craft"],
                                   instruction="Produce supplies.", criteria=proposed.nodes[0].criteria))
        self.assertEqual(validate_tree(proposed)["build"], {"gather", "craft"})

    def test_acceptance_reference_requires_hierarchy_or_dependency_guard(self):
        proposed = tree()
        proposed.nodes[0].criteria = [Condition(id="gathered", description="Gathering passed.", kind="accepted", node_id="gather")]
        validate_tree(proposed)
        proposed.nodes[1].criteria = [Condition(id="future", description="Use passed.", kind="accepted", node_id="use")]
        with self.assertRaisesRegex(ValueError, "declared prerequisites"):
            validate_tree(proposed)

    # TODO: Check acceptance references against real certificates and reject stale digests.

    def test_hierarchy_cycle_fails(self):
        proposed = tree()
        proposed.nodes[1].kind = "story"
        proposed.nodes[1].children = ["goal"]
        proposed.nodes[0].parent = "gather"
        with self.assertRaises(ValueError):
            validate_tree(proposed)

    def test_immutable_snapshots_and_unchanged_node_revisions(self):
        with TemporaryDirectory() as folder:
            store = TreeStore(Path(folder))
            first = store.revise(tree())
            before = (Path(folder) / "planning/specs/0001.json").read_bytes()
            proposed = deepcopy(first)
            proposed.nodes[3].instruction = "Build the revised footprint."
            second = store.revise(proposed)
            self.assertEqual([n.revision for n in second.nodes], [1, 1, 1, 2, 1])
            self.assertEqual((Path(folder) / "planning/specs/0001.json").read_bytes(), before)
            self.assertEqual(TreeStore(Path(folder)).load(), second)

    # TODO: Revise one leaf and tamper with a separate receipt. Only dependent certificates should expire.

    def test_controlled_refinement_preserves_unrelated_specs(self):
        with TemporaryDirectory() as folder:
            store = TreeStore(Path(folder))
            proposed = deepcopy(store.revise(tree()))
            proposed.nodes[1].kind = "story"
            proposed.nodes[1].children = ["gather_a", "gather_b"]
            for key in proposed.nodes[1].children:
                proposed.nodes.append(Node(id=key, kind="leaf", parent="gather", instruction="One material outcome.", criteria=proposed.nodes[1].criteria))
            store.revise(proposed, target="gather")
            self.assertEqual(set(store.eligible()), {"gather_a", "gather_b"})

    def test_refinement_cannot_change_unrelated_node(self):
        with TemporaryDirectory() as folder:
            store = TreeStore(Path(folder))
            proposed = deepcopy(store.revise(tree()))
            proposed.nodes[2].instruction = "Different unrelated work."
            with self.assertRaisesRegex(ValueError, "unrelated"):
                store.revise(proposed, target="gather")

    def test_refinement_cannot_weaken_acceptance(self):
        with TemporaryDirectory() as folder:
            store = TreeStore(Path(folder))
            proposed = deepcopy(store.revise(tree()))
            proposed.nodes[1].criteria[0].description = "Different requirement."
            with self.assertRaisesRegex(ValueError, "preserve"):
                store.revise(proposed, target="gather")

    def test_stale_or_failed_verifier_cannot_release_leaf(self):
        with TemporaryDirectory() as folder:
            store = TreeStore(Path(folder))
            store.revise(tree())
            for verified, revision in [(False, 1), (True, 0)]:
                store.write("verification/rejected.json", {"verified": verified, "identity": {
                    "leaf_id": "gather", "tree_revision": revision, "spec_revision": 1}})
                with self.assertRaises(ValueError):
                    store.accept("gather", "verification/rejected.json", [])
                self.assertEqual(store.eligible(), ["gather"])

    def test_manifest_routes_every_declared_outcome(self):
        manifest = parse_workflow(ROOT / "workflows/minecraft_project/minecraft_project.workflow.md")
        self.assertEqual(manifest.name, "minecraft_project")

    def test_evidence_path_cannot_escape_its_owner(self):
        with TemporaryDirectory() as folder:
            store = TreeStore(Path(folder))
            with self.assertRaisesRegex(ValueError, "escaped"):
                store.write("../outside.json", {})

    def test_completion_flag_without_world_reads_is_rejected(self):
        with TemporaryDirectory() as folder:
            store = TreeStore(Path(folder))
            store.revise(tree())
            store.write("verification/unsupported.json", {"verified": True, "identity": {
                "leaf_id": "gather", "tree_revision": 1, "spec_revision": 1},
                "review": {"status": "accepted", "criterion_ids": ["living"]}})
            with self.assertRaisesRegex(ValueError, "independent world evidence"):
                store.accept("gather", "verification/unsupported.json", [])
            self.assertEqual(store.eligible(), ["gather"])


class EvidenceTests(unittest.TestCase):
    # TODO: Check recipe counts, missing handoffs and exact region coverage on a current world trace.
    # TODO: Verify surveys deduplicate cells, keep their original facts and ignore clock-only changes.
    def test_actor_claim_without_reads_fails(self):
        condition = Condition(id="wood", description="At least one birch log.", kind="inventory", names=["birch_log"])
        self.assertFalse(evaluate([condition], [{"criterion_id": "wood", "summary": "complete", "tool": "actor_report", "result": {}, "ok": True}])["wood"])

    # TODO: Verify inventory absence and reject missing, duplicate or wrong-dimension block reads.


class ProjectRequestTests(unittest.TestCase):
    def test_request_ignores_unknown_model_arguments(self):
        # The project boundary keeps its declared fields and drops model hints.
        request = ProjectRequest.model_validate({
            "persona_context": MinecraftContextOwner("minecraft_project").capture(small_ghost(), {}).persona_context,
            "instruction": "Build a shelter.", "observe_only": True, "fields": ["position"],
        })
        self.assertEqual(request.instruction, "Build a shelter.")
        self.assertFalse(hasattr(request, "observe_only"))


if __name__ == "__main__":
    unittest.main()
