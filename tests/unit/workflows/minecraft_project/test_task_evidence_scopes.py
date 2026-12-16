"""Check task dependency scopes and original evidence hashes."""
from __future__ import annotations

from copy import deepcopy

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tests.unit.workflows.minecraft_project.test_task_tree import tree
from workflows.minecraft_project.planning.context_contracts import SourceBinding
from workflows.minecraft_project.evidence_selection import dependency_scope, read_source
from workflows.minecraft_project.schemas import EvidenceRead


class EvidenceScopeTests(unittest.TestCase):
    # TODO: Check publication requirements and recursive proof survive retention from a current project.
    # TODO: Reject incomplete dependencies and retain accepted history without accepting current recovery.
    # TODO: Keep valid historical nodes out of renewed work and re-review changed evidence.

    def test_dependency_selection_is_independent_of_scenario_node_names(self):
        original_tree = tree()
        target = "build"
        original = dependency_scope(original_tree, [target])
        self.assertEqual(original, {"gather", "craft", "build"})
        names = {node.id: "arbitrary_" + str(index) for index, node in enumerate(original_tree.nodes)}
        changed = deepcopy(original_tree)
        changed.goal_id = names[original_tree.goal_id]
        for node in changed.nodes:
            node.id = names[node.id]
            node.parent = names[node.parent] if node.parent else None
            node.children = [names[key] for key in node.children]
            node.depends_on = [names[key] for key in node.depends_on]
        self.assertEqual(dependency_scope(changed, [names[target]]), {names[key] for key in original})
        self.assertNotIn(original_tree.goal_id, original)

    def test_retrieval_rejects_changed_original_evidence(self):
        import hashlib
        with TemporaryDirectory() as folder:
            path = Path(folder) / "tree.json"
            path.write_text(tree().model_dump_json(indent=2), encoding="utf-8")
            binding = SourceBinding(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            sources = {"original": binding}
            result = read_source(sources, EvidenceRead(source="original", query="goal_id", line_count=5))
            self.assertTrue(result.lines)
            path.write_bytes(path.read_bytes() + b"\n")
            with self.assertRaisesRegex(ValueError, "changed"):
                read_source(sources, EvidenceRead(source="original"))
