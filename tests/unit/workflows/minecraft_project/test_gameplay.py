"""Check gameplay rules and publication boundaries independently of world captures."""
from __future__ import annotations

from copy import deepcopy

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import threading

from workflows.minecraft_body.call_outcomes import GameplayEvidence
from workflows.minecraft_project.schemas import Node
from workflows.minecraft_project.tree_store import TreeStore


class GameplayTests(unittest.TestCase):
    # TODO: Retain and restore valid material certificates after recovery. Reject changed or revoked dependencies.
    # TODO: Verify partial smelting, mining and construction retain measured progress without certifying completion.
    # TODO: Check stalled navigation and repeated equipment calls stay paused until fresh evidence changes the plan.
    # TODO: Replay death, hunger and suffocation through recovery. Respawn alone must not certify safety.
    def test_food_condition_rejects_item_geometry_and_out_of_range_thresholds(self):
        from workflows.minecraft_project.schemas import Condition
        base = {"id": "food", "description": "Enough food for normal work.", "kind": "food", "minimum": 7}
        self.assertEqual(Condition.model_validate(base).minimum, 7)
        for operands in ({"minimum": 21}, {"minimum": -1}, {"names": ["bread"]},
                         {"position": {"x": 32, "y": 100, "z": 2}}, {"node_id": "recover"}):
            with self.assertRaises(ValueError):
                Condition.model_validate({**base, **operands})

    # TODO: Check planner repairs preserve leaf operands, failed attempts, scoped geometry and prior search coverage.
    # TODO: Replay a real refinement without weakening acceptance conditions or deleting accepted work.
    # TODO: Verify partial travel and rejected actions remain distinct from service interruptions.

    def test_deferral_retains_stable_leaf_and_never_accepts_it(self):
        from tests.unit.workflows.minecraft_project.test_task_tree import tree
        with TemporaryDirectory() as directory:
            store = TreeStore(Path(directory))
            original = tree()
            store.revise(original)
            revised = deepcopy(original)
            leaf = next(node for node in revised.nodes if node.kind == "leaf")
            leaf.deferred, leaf.defer_reason = True, "The observed local route lacks support."
            store.revise(revised)
            self.assertNotIn(leaf.id, store.eligible())
            self.assertFalse(store.valid(leaf.id))
            self.assertEqual(store.load().nodes[1].id, original.nodes[1].id)

    def test_deferral_requires_a_leaf_and_reason(self):
        with self.assertRaisesRegex(ValueError, "explicit reason"):
            Node(id="leaf", kind="leaf", instruction="Keep the route.", deferred=True,
                 criteria=[{"id": "alive", "description": "Living body.", "kind": "alive"}])

    def test_milestone_commits_once_and_preserves_publication_identity(self):
        from pm.runs.run_receipt import ManagedRunReceipt
        from pm.runs.supervisor import ManagedRunSupervisor
        from tests.unit.test_design_contracts import small_ghost
        with TemporaryDirectory() as directory:
            events = []
            supervisor = ManagedRunSupervisor(small_ghost(), runtime_root=Path(directory),
                                              workflows={}, event_sink=events.append, clock=lambda: 1)
            supervisor._persist(ManagedRunReceipt("run", "action", "minecraft_project", "exchange", "running",
                                                 "working", str(Path(directory) / "task")))
            supervisor.milestone("run", 1, "actor-0001", "Three wall cells remain retained.", "attempts/actor-0001/scratch/actor-journal.jsonl")
            supervisor.milestone("run", 1, "actor-0001", "Duplicate publication.", "same-journal")
            self.assertEqual(len(events), 1)
            original = events[0]["event_id"]
            supervisor.replay_events()
            self.assertEqual(events[-1]["event_id"], original)
            supervisor.acknowledge_event("run", original)
            supervisor.replay_events()
            self.assertEqual(len(events), 2)
            with self.assertRaisesRegex(Exception, "no longer owns"):
                supervisor.milestone("run", 2, "actor-0002", "Stale progress.", "other-journal")

    def test_milestone_sink_can_inspect_receipt_from_another_thread(self):
        from pm.runs.run_receipt import ManagedRunReceipt
        from pm.runs.supervisor import ManagedRunSupervisor
        from tests.unit.test_design_contracts import small_ghost
        with TemporaryDirectory() as directory:
            supervisor = ManagedRunSupervisor(small_ghost(), runtime_root=Path(directory), workflows={}, clock=lambda: 1)
            supervisor._persist(ManagedRunReceipt("run", "action", "minecraft_project", "exchange", "running",
                                                 "working", str(Path(directory) / "task")))
            completed = threading.Event()
            def sink(message):
                reader = threading.Thread(target=lambda: (supervisor.status("run"), completed.set()))
                reader.start()
                reader.join(1)
                self.assertTrue(completed.is_set())
            supervisor.event_sink = sink
            supervisor.milestone("run", 1, "actor-0001", "Observed progress.", "original-journal")

    # TODO: Recheck low air and escape geometry with fresh body observations after a failed route.

    def test_missing_geometry_and_liquid_cannot_establish_safe_landing(self):
        from workflows.minecraft_body.call_outcomes import safe_landing
        self.assertFalse(safe_landing({"is_solid": True, "block_name": "stone"}, {}, {}))
        self.assertFalse(safe_landing({"is_solid": True, "block_name": "stone"},
                                      {"is_solid": False, "block_name": "water"},
                                      {"is_solid": False, "block_name": "air"}))

    def test_typed_service_failure_waits_without_pausing_observation(self):
        evidence = GameplayEvidence()
        row = {"event": "result", "tool": "minecraft_observe", "arguments": {}, "seq": 1,
               "time": 1, "ok": False, "result": {"reason": "not_connected"}}
        for _ in range(3):
            evidence.consume(row, "service-journal")
        self.assertEqual(evidence.outcomes[-1]["kind"], "transport_failure")
        self.assertIsNotNone(evidence.service_wait)
        self.assertIsNone(evidence.guard("minecraft_observe", {}))
        self.assertEqual(evidence.guard("minecraft_mine_block", {})["reason"], "service_wait")
        # TODO: Replay a stale observation and a fresh one. Only the fresh observation should clear service_wait.

    def test_exact_block_contract_rejects_inventory_globs(self):
        from workflows.minecraft_project.schemas import Condition
        with self.assertRaisesRegex(ValueError, "exact block names"):
            Condition(id="floor", description="A known floor cell.", kind="block", names=["*_planks"],
                      position={"x": 0, "y": 0, "z": 0})
        condition = Condition(id="stock", description="Retained wood stock.", kind="inventory", names=["*_planks"])
        self.assertEqual(condition.names, ["*_planks"])


if __name__ == "__main__":
    unittest.main()
