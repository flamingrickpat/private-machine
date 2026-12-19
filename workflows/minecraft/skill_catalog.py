"""Discover PM's Minecraft SKILL.md files with pm-coder's own metadata parser.

Managed runs intentionally skip machine-wide workspace discovery. Only paths
chosen by the host reach find_skill. A model can request a catalog name only.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from pm_coder import SkillText
from workflows.shared_skills.skill_library import read_guide

SKILLS = Path(__file__).with_name("skills")
DEFAULT_SKILL = "determine-complexity"


@dataclass(frozen=True)
class SkillCatalog:
    """One local index shared by the read-only planner and the body tools."""

    entries: tuple[SkillText, ...]

    @classmethod
    def discover(cls, folder: Path = SKILLS) -> SkillCatalog:
        """Read metadata from exactly one directory per skill, in stable order."""
        root = folder.resolve()
        return cls(tuple(read_guide(root, source) for source in sorted(root.glob("*/SKILL.md"))))

    def names(self) -> tuple[str, ...]:
        return tuple(skill.name for skill in self.entries)

    def list_skills(self) -> str:
        """List every available Minecraft skill with its exact name and when to use it."""
        return "\n".join(f"- {skill.name}: {skill.description}" for skill in self.entries)

    def load_skill(self, name: str) -> str:
        """Read one Minecraft skill by name. Use list_skills to choose the next one."""
        for skill in self.entries:
            if skill.name == name:
                return skill.content
        raise ValueError(f"Unknown gameplay skill. Choose from {', '.join(self.names())}.")

    def for_planner(self) -> str:
        return self.load_skill(DEFAULT_SKILL) + "\nAvailable gameplay skills\n" + self.list_skills()

    def selected(self, names: list[str]) -> str:
        """Read just the requested skills in the order chosen by the planner."""
        return "\n\n".join(self.load_skill(name) for name in names)
