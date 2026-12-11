"""Verify the debugger's static Python branch selection against the workflow's source."""
import unittest

from pm.paths import REPO_ROOT
from pm.tools.timeline.projection_source import ProjectionComparison, ProjectionFile, ProjectionSource, find_symbols, recipe_declarations


class ProjectionSourceTests(unittest.TestCase):
    def test_only_top_level_matching_yaml_declaration_is_shown_verbatim(self) -> None:
        body = '# Café\nother:\n  projection: alternate\nprojection: "world-history-v2" # chosen\n'
        declaration, = recipe_declarations(body, "world-history-v2")
        self.assertEqual(declaration.line, 4)
        self.assertEqual(declaration.code, 'projection: "world-history-v2"')
        self.assertEqual(recipe_declarations(body, "alternate"), [])

    def test_attributed_memory_selector_and_observed_helpers_are_distinct(self) -> None:
        body = (REPO_ROOT / "workflows/input_triage/projection.py").read_text(encoding="utf-8-sig")
        before = find_symbols(body, "world-history-v2", {"claim_text"})
        after = find_symbols(body, "world-history-v3", {"attributed_claim"})
        before_choices = [part.code for part in before if part.kind == "selected branch"]
        after_choices = [part.code for part in after if part.kind == "selected branch"]
        self.assertIn("claim_text(key, claim_view)", before_choices)
        self.assertNotIn("attributed_claim(cycle, key, claim_view)", before_choices)
        self.assertIn("attributed_claim(cycle, key, claim_view)", after_choices)
        self.assertNotIn("claim_text(key, claim_view)", after_choices)
        self.assertEqual(["claim_text"], [part.symbol for part in before if part.kind == "observed renderer"])
        self.assertEqual(["attributed_claim"], [part.symbol for part in after if part.kind == "observed renderer"])
        self.assertEqual(next(part.code for part in before if part.kind == "selector"),
                         next(part.code for part in after if part.kind == "selector"))
        depends_on_state = "refined and kind == 'StateUpdate' · depends on input"
        self.assertIn(depends_on_state, [part.condition for part in after])
        self.assertNotIn(depends_on_state, [part.condition for part in before])

    def test_reverse_and_identical_diff(self) -> None:
        path = "workflows/input_triage/projection.py"
        body = (REPO_ROOT / path).read_text(encoding="utf-8-sig")
        versions: list[ProjectionSource] = []
        for projection in ("world-history-v2", "world-history-v3"):
            file = ProjectionFile(path=path, digest="", origin="working copy", commit="", state="current checkout",
                                  symbols=find_symbols(body, projection, set()))
            versions.append(ProjectionSource(projection=projection, build="", observation=None, files=[file], warning=""))
        before, after = versions
        self.assertEqual(ProjectionComparison.compare(before, before).lines, [])
        self.assertIn("+attributed_claim(cycle, key, claim_view)", ProjectionComparison.compare(before, after).lines)
        self.assertIn("-attributed_claim(cycle, key, claim_view)", ProjectionComparison.compare(after, before).lines)
