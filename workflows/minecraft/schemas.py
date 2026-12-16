"""Typed request and report for the Minecraft body workflow."""
from __future__ import annotations

from typing import Literal, TypedDict

from pydantic import BaseModel, ConfigDict, Field, JsonValue
from workflows.minecraft.execution_contracts import ActorAcceptance
from workflows.minecraft.persona import MinecraftPersona
from workflows.minecraft_project.planning.context_contracts import DecisionIdentity, ProjectIntent


class MinecraftRequest(BaseModel):
    # A model action can add a helpful argument that the schema does not know
    # (for example ``observe_only``). This is a boundary object, so ignore those
    # hints instead of stopping the whole application. Other contracts stay strict.
    model_config = ConfigDict(extra="ignore")

    schema_version: Literal["pm.minecraft-request.v1"] = "pm.minecraft-request.v1"
    run_id: str = ""
    instruction: str = ""
    original_request: str = Field(default="", validation_alias="_public_original_request")
    artifact_path: str = ""
    answer: str = ""
    goal: str = ""
    constraints: list[str] = Field(default_factory=list)
    body_id: str = "body"
    action_tool: str = ""
    action_arguments: dict[str, JsonValue] = Field(default_factory=dict[str, JsonValue])
    allowed_tools: list[str] = Field(default_factory=list)
    mode: Literal["whole_goal", "actor", "boundary_check"] = "whole_goal"
    specialist: Literal["gatherer", "navigator", "recovery", "builder", "miner"] = "gatherer"
    persona_context: MinecraftPersona
    acceptance: ActorAcceptance = Field(default_factory=ActorAcceptance)
    task_reference: DecisionIdentity | None = None
    project_intent: ProjectIntent | None = None
    include_image: bool = True
    wait_for_cancel: bool = False
    wait_for_update: bool = False


def render_goal(goal: str, revision: int, original_request: str) -> str:
    """Disambiguate the delegated action without expanding it or reviving an old order."""
    if not original_request.strip():
        return f"Current task (revision {revision})\n{goal}"
    if revision or original_request.strip() == goal.strip():
        return f"Current player request (revision {revision})\n{goal}"
    return (f"Companion's delegated task (revision 0)\n{goal}\n"
            f"Player's exact wording for this task\n{original_request}\n"
            "Use the player's wording to resolve ambiguity in the delegation. Keep the requested scope. "
            "Do not turn a figure of speech into an extra world action or a condition for success.")


class PlanningResult(TypedDict):
    """Kernel transition after preparing a read-only gameplay plan."""

    status: Literal["strategize", "play"]
    summary: str


class BodyRoleResult(TypedDict):
    """Terminal body phase result passed back to the workflow kernel."""

    status: Literal["done"]
    summary: str


class MinecraftReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["pm.minecraft-report.v1"] = "pm.minecraft-report.v1"
    goal: str
    body_id: str
    observations: list[str] = Field(default_factory=list)
    action: dict | None = None
    images: list[dict] = Field(default_factory=list)
    world: dict = Field(default_factory=dict)
    accepted: bool
    rejection_reason: str = ""


__all__ = ["BodyRoleResult", "MinecraftReport", "MinecraftRequest"]
