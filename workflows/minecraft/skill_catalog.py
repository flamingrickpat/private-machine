"""Discover PM's Minecraft SKILL.md files with pm-coder's own metadata parser.

Managed runs intentionally skip machine-wide workspace discovery. Only paths
chosen by the host reach find_skill. A model can request a catalog name only.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

from fastmcp import FastMCP
from fastmcp.tools import Tool
from pm_coder import Skill, find_skill

SKILLS = Path(__file__).with_name("skills")
DEFAULT_SKILL = "determine-complexity"


@dataclass(frozen=True)
class SkillCatalog:
    """One local index shared by the read-only planner and the body tools."""

    entries: tuple[Skill, ...]

    @classmethod
    def discover(cls, folder: Path = SKILLS) -> SkillCatalog:
        """Read metadata from exactly one directory per skill, in stable order."""
        root = folder.resolve()
        entries: list[Skill] = []
        for source in sorted(root.glob("*/SKILL.md")):
            if source.resolve().parent.parent != root:
                raise ValueError(f"Skill outside the gameplay catalog: {source}")
            skill = find_skill([], str(source))
            if skill.name != source.parent.name or not re.fullmatch(r"[a-z][a-z0-9-]*", skill.name):
                raise ValueError(f"Use the directory name as a lowercase skill id in {source}")
            entries.append(skill)
        return cls(tuple(entries))

    def names(self) -> tuple[str, ...]:
        return tuple(skill.name for skill in self.entries)

    def list_skills(self) -> str:
        """List every available Minecraft skill with its exact name and when to use it."""
        return "\n".join(f"- {skill.name}: {skill.description}" for skill in self.entries)

    def load_skill(self, name: str) -> str:
        """Read one Minecraft skill by name. Use actor_list_skills to choose the next one."""
        for skill in self.entries:
            if skill.name == name:
                return skill.skill_file.read_text(encoding="utf-8")
        raise ValueError(f"Unknown gameplay skill. Choose from {', '.join(self.names())}.")

    def for_planner(self) -> str:
        return self.load_skill(DEFAULT_SKILL) + "\nAvailable gameplay skills\n" + self.list_skills()

    def selected(self, names: list[str]) -> str:
        """Read just the requested skills in the order chosen by the planner."""
        return "\n\n".join(self.load_skill(name) for name in names)

    def register(self, server: FastMCP) -> None:
        """FastMCP exposes the two scoped operations without enabling file discovery."""
        server.add_tool(Tool.from_function(self.list_skills, name="actor_list_skills", output_schema=None))  # pm-lint: allow PM003 -- FastMCP tool registration
        server.add_tool(Tool.from_function(self.load_skill, name="actor_load_skill", output_schema=None))  # pm-lint: allow PM003 -- FastMCP tool registration
