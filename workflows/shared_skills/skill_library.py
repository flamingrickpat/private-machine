"""Resolve one explicit companion skill library before opening a native session.

A role owns its identifier. Guides can be shared, but visibility, defaults and
any learned replacements belong to one invocation. Pass the resolved snapshot
to pm-coder. No session searches a user's home directory for these skills.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from enum import StrEnum
from pathlib import Path

from pm_coder import SkillLibrary, SkillText, find_skill, skill_instructions

from pm.context_render.budget import TokenEstimator
from pm.context_render.prompt import RenderSettings
from pm.context_render.turns import Role, Turn


class LibraryId(StrEnum):
    ANALOGOUS_EPISODES = "codelet.analogous-episode-recall"
    IDENTITY = "codelet.identity-special-narrative"
    RELATIONSHIP = "codelet.abandonment-fear-appraisal"
    MEMORY = "codelet.memory"
    PRIVATE = "assistant.private"
    TOOLS = "tool-call.operator"
    GAMEPLAY = "minecraft.operator"
    SPECIALIST = "minecraft.specialist"
    PROJECT = "minecraft.project-planner"


SHARED = Path(__file__).with_name("skills")
MEMORY_GUIDES = ("memory-investigation", "memory-retrieval", "memory-graph", "memory-timeline")
CODELETS = {
    "AnalogousEpisodeRecall": LibraryId.ANALOGOUS_EPISODES,
    "IdentitySpecialNarrative": LibraryId.IDENTITY,
    "AbandonmentFearAppraisal": LibraryId.RELATIONSHIP,
}
SPECIALTIES = {
    LibraryId.ANALOGOUS_EPISODES: "analogous-episodes",
    LibraryId.IDENTITY: "identity-narratives",
    LibraryId.RELATIONSHIP: "relationship-appraisal",
}


def read_guide(root: Path, source: Path) -> SkillText:
    """Only host-selected, single-directory Markdown skills enter a snapshot."""
    resolved = source.resolve(strict=True)
    if resolved != root.resolve() / source.parent.name / "SKILL.md":
        raise ValueError(f"Skill outside its library: {source}")
    metadata = find_skill([], str(resolved))
    if metadata.name != source.parent.name:
        raise ValueError(f"Use the directory name as the skill id in {source}")
    return SkillText(metadata.name, metadata.description, resolved.read_text(encoding="utf-8"))


def shared(name: str) -> SkillText:
    return read_guide(SHARED, SHARED / name / "SKILL.md")


def codelet_library(name: str) -> SkillLibrary:
    """Any new agentic codelet starts with the shared memory investigation guides."""
    return skill_library(CODELETS.get(name, LibraryId.MEMORY))


def reserve_skill_context(settings: RenderSettings, library: SkillLibrary) -> RenderSettings:
    """Reserve the native instructions and opening catalog before fitting task evidence."""
    estimator = TokenEstimator(estimate_factor=settings.estimate_factor)
    catalog = (Turn(Role.System, skill_instructions(library)),
               Turn(Role.Assistant, "list_skills()"),
               Turn(Role.Tool, library.listing(), tool_call_id="pmcatalog", name="list_skills"))
    allowance = estimator.estimate(catalog) - estimator.estimate(()) + 1
    return RenderSettings(context_window=settings.context_window, input_fraction=settings.input_fraction,
        reserved_output_tokens=settings.reserved_output_tokens, protocol_tokens=settings.protocol_tokens + allowance,
        correction_tokens=settings.correction_tokens, estimate_factor=settings.estimate_factor)


def skill_library(role: LibraryId, *, gameplay: Sequence[SkillText] = (), selected: Sequence[str] = (),
                  memory_available: bool = False, learned: SkillLibrary | None = None) -> SkillLibrary:
    """Build the agent's snapshot. Only the host can supply a role-matched learned library."""
    guides: list[SkillText] = []
    defaults: list[str] = []
    if role in SPECIALTIES or role == LibraryId.MEMORY:
        guides.extend(shared(name) for name in MEMORY_GUIDES)
        defaults.append("memory-investigation")
        if role in SPECIALTIES:
            guides.append(shared(SPECIALTIES[role]))
    elif role == LibraryId.PRIVATE:
        guides.extend((shared("private-observation"), shared("check-effects")))
        defaults.append("private-observation")
    elif role == LibraryId.TOOLS:
        guides.extend((shared("tool-execution"), shared("check-effects"), shared("artifact-handoff")))
        defaults.append("tool-execution")
    elif role in (LibraryId.GAMEPLAY, LibraryId.SPECIALIST, LibraryId.PROJECT):
        if not gameplay:
            raise ValueError(f"{role} needs its gameplay catalog")
        guides.extend(gameplay)
        defaults.extend(selected)
        if role == LibraryId.PROJECT:
            guides.append(shared("project-planning"))
            defaults.append("project-planning")
            if memory_available:
                guides.extend(shared(name) for name in MEMORY_GUIDES)
    else:
        raise ValueError(f"No skill library configured for {role}")
    if len({guide.name for guide in guides}) != len(guides):
        raise ValueError(f"Conflicting skill names for {role}")
    by_name = {guide.name: guide for guide in guides}
    if learned is not None:
        if learned.identifier != role.value:
            raise ValueError(f"Cannot apply {learned.identifier} skills to {role}")
        for guide in learned.skills:
            by_name[guide.name] = guide
    missing = set(defaults) - by_name.keys()
    if missing:
        raise ValueError(f"Unknown default skills for {role}: {sorted(missing)}")
    return SkillLibrary(role.value, tuple(replace(guide, default=guide.default or guide.name in defaults)
                                         for guide in by_name.values()))
