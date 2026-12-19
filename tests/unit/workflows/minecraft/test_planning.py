"""Ordinary play can mix independently authored skills at every effort level."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from pydantic import ValidationError

from workflows.minecraft.advice import repair_feedback
from workflows.minecraft.planning import PlayBrief, PlayPlan, Strategy
from workflows.minecraft.skill_catalog import SkillCatalog
from workflows.shared_skills.skill_library import LibraryId, skill_library
from workflows.minecraft_project.acceptance import GoalEvidence


class GameplaySkillTests(unittest.IsolatedAsyncioTestCase):
    def test_repair_explains_the_failed_measurement_instead_of_just_its_id(self) -> None:
        evidence = GoalEvidence.model_validate_json("""
        {"goal":"Check the shelter", "revision":0,
         "outcome":{"revision":0,"status":"complete","summary":"Walls intact.",
           "conditions":[{"kind":"block","id":"roof","description":"Plank above the nook",
              "position":{"x":-27,"y":65,"z":25},"names":["oak_planks"]}]},
         "reads":[{"criterion_id":"roof","observed_dimension":"overworld","tool":"minecraft_inspect_block",
            "arguments":{"position":{"x":-27,"y":65,"z":25}},"time":1,"ok":false,
            "result":{"reason":"not_found","position":{"x":-27,"y":65,"z":25},"block_name":"air"}}]}
        """)
        instructions = repair_feedback(evidence, SkillCatalog.discover())
        self.assertIn("name: verification", instructions)
        self.assertIn("oak_planks", instructions)
        self.assertIn("'y': 65", instructions)
        self.assertIn(": air", instructions)

    def test_native_library_lists_and_loads_a_new_skill_without_host_discovery(self) -> None:
        with TemporaryDirectory() as tmp:
            directory = Path(tmp) / "skills" / "gardens"
            directory.mkdir(parents=True)
            source = directory / "SKILL.md"
            source.write_text("---\nname: gardens\ndescription: Grow flowers.\n---\nPlant blue orchids.", encoding="utf-8")
            outside = Path(tmp) / "SKILL.md"
            outside.write_text("Outside the catalog", encoding="utf-8")
            catalog = SkillCatalog.discover(directory.parent)
            library = skill_library(LibraryId.GAMEPLAY, gameplay=catalog.entries)
            self.assertIn("gardens: Grow flowers.", library.listing())
            self.assertIn("Plant blue orchids.", library.load("gardens"))
            with self.assertRaises(ValueError):
                library.load(str(outside))

    def test_planner_gets_default_and_every_description_but_only_requested_bodies(self) -> None:
        catalog = SkillCatalog.discover()
        initial = catalog.for_planner()
        self.assertIn("Worked decisions", initial)
        for skill in catalog.entries:
            self.assertIn(skill.description, initial)
        selected = catalog.selected(["forestry", "houses"])
        self.assertLess(selected.index("name: forestry"), selected.index("name: houses"))
        self.assertNotIn("name: bridges", selected)
        self.assertNotIn("name: determine-complexity", selected)

    def test_same_skill_can_be_used_at_all_three_levels(self) -> None:
        brief = PlayBrief(approach="adhoc", skills=["builder"], objective="Check the wall.",
                          steps=["Observe the missing block."], success="Report the opening.")
        plan = PlayPlan(revision=1, goal=brief.objective, brief=brief)
        self.assertFalse(plan.needs_strategy())
        brief.approach = "short"
        self.assertFalse(plan.needs_strategy())
        brief.approach = "complex"
        self.assertTrue(plan.needs_strategy())
        with self.assertRaisesRegex(ValueError, "missing"):
            plan.instructions()
        plan.strategy = Strategy(prerequisites="Check stock", milestones=["Measure", "Repair"],
                                 adaptation="Protect existing work", proof="Inspect the wall")
        self.assertIn("Protect existing work", plan.instructions())
        self.assertNotIn(brief.steps[0], plan.instructions())
        self.assertIn(brief.success, plan.instructions())

    def test_no_selection_is_valid_for_a_look_and_invalid_ids_fail_early(self) -> None:
        look = PlayBrief(approach="adhoc", skills=[], objective="Watch.", steps=["Look."], success="Stay here.")
        self.assertEqual(look.skills, [])
        for skills in ([], ["builder", "builder"], ["determine-complexity"], ["../other"], ["missing"]):
            with self.assertRaises(ValidationError):
                PlayBrief(approach="short", skills=skills, objective="Check.", steps=["Observe."], success="Check.")
