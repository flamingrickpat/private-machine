"""Exercise the actual shipped guides, including distinct library grants and defaults."""
from unittest import TestCase

from pm_coder import SkillLibrary, SkillText, skill_instructions
from workflows.main_cognition.codelet_registry import load_definitions
from workflows.minecraft.skill_catalog import SkillCatalog
from workflows.shared_skills.skill_library import (
    CODELETS, MEMORY_GUIDES, SPECIALTIES, LibraryId, codelet_library, skill_library,
)


class CompanionLibraries(TestCase):
    def test_native_skill_activity_is_never_an_external_effect(self) -> None:
        from workflows.tool_call.steps import split_tool_name
        for action in ("list_skills", "load_skill"):
            self.assertEqual(split_tool_name(action, ["list", "load"]).server, "")
        self.assertEqual(split_tool_name("list_files", ["list"]).server, "list")

    def test_each_agentic_codelet_has_a_dedicated_library_and_one_shared_default(self) -> None:
        agents = {job.name for job in load_definitions().definitions.codelets if job.execution == "agent"}
        self.assertEqual(agents, set(CODELETS))
        for name in agents:
            library = codelet_library(name)
            specialty = SPECIALTIES[CODELETS[name]]
            self.assertEqual({guide.name for guide in library.skills}, {*MEMORY_GUIDES, specialty})
            self.assertEqual([guide.name for guide in library.skills if guide.default], ["memory-investigation"])
            self.assertIn("memory_memory_neighbors", library.load("memory-graph"))
            self.assertIn("memory_memory_get", library.load("memory-investigation"))
            self.assertNotIn(library.load(specialty), skill_instructions(library))
        self.assertEqual(codelet_library("AnotherCodelet").identifier, LibraryId.MEMORY.value)

    def test_advice_and_operator_read_the_same_selected_skill(self) -> None:
        catalog = SkillCatalog.discover()
        operator = skill_library(LibraryId.GAMEPLAY, gameplay=catalog.entries, selected=["forestry"])
        self.assertIn(catalog.load_skill("forestry"), skill_instructions(operator))
        self.assertNotIn(catalog.load_skill("houses"), skill_instructions(operator))
        self.assertEqual(operator.load("houses"), catalog.load_skill("houses"))
        with self.assertRaises(ValueError):
            skill_library(LibraryId.SPECIALIST, gameplay=catalog.entries, selected=["unknown"])
        with self.assertRaises(ValueError):
            operator.load("memory-investigation")

    def test_project_planner_receives_memory_guides_only_with_a_memory_grant(self) -> None:
        catalog = SkillCatalog.discover()
        project = skill_library(LibraryId.PROJECT, gameplay=catalog.entries)
        self.assertIn(project.load("project-planning"), skill_instructions(project))
        with self.assertRaises(ValueError):
            project.load("memory-graph")
        granted = skill_library(LibraryId.PROJECT, gameplay=catalog.entries, memory_available=True)
        self.assertIn("memory_memory_sources", granted.load("memory-graph"))

    def test_private_tools_get_no_artifact_instructions(self) -> None:
        private = skill_library(LibraryId.PRIVATE)
        public = skill_library(LibraryId.TOOLS)
        self.assertIn("outbox", public.load("artifact-handoff"))
        self.assertEqual(private.load("check-effects"), public.load("check-effects"))
        with self.assertRaises(ValueError):
            private.load("artifact-handoff")

    def test_learned_guides_cannot_leak_to_another_role_or_invocation(self) -> None:
        replacement = SkillText("private-observation", "Check prior observation", "Compare with yesterday.")
        extra = SkillText("landmarks", "Orient a view", "Find the clock tower.")
        learned = SkillLibrary(LibraryId.PRIVATE.value, (replacement, extra))
        adapted = skill_library(LibraryId.PRIVATE, learned=learned)
        self.assertIn(replacement.content, skill_instructions(adapted))
        self.assertEqual(adapted.load(extra.name), extra.content)
        with self.assertRaises(ValueError):
            skill_library(LibraryId.TOOLS, learned=learned)
        baseline = skill_library(LibraryId.PRIVATE)
        self.assertNotIn(replacement.content, skill_instructions(baseline))
        with self.assertRaises(ValueError):
            baseline.load(extra.name)
