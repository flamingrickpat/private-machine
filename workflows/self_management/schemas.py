"""Typed request and report for the SelfManagement workflow.

Self-management is deterministic. No model call and no prompt are involved.
Model output never enters this boundary.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue

from workflows.main_cognition.schemas import ActionArguments, Stimulus
from workflows.public_speech.public_context import ActionOrigin


class ManagementArguments(ActionArguments):
    request_id: str = ""
    action_id: str = ""
    parent_correlation: str = ""
    answer: str = ""
    question_id: str = ""
    arguments: dict[str, JsonValue] = Field(default_factory=dict)


class ManagementAction(BaseModel):
    knoxel_id: int | None = None
    action_id: str = ""
    content: str = ""
    arguments: ManagementArguments = Field(default_factory=ManagementArguments)
    action_origin: ActionOrigin | None = None
    stimuli: list[Stimulus] = Field(default_factory=list[Stimulus])

    def inherits_workflow_correlation(self, workflow: str, correlation: str) -> bool:
        """A new main-cycle order triggered solely by that workflow's own events."""
        return (
            self.action_origin == "main"
            and not self.arguments.run_id
            and not self.arguments.related_run_id
            and self.arguments.change_source_id is None
            and any(item.correlation_id == correlation for item in self.stimuli)
            and all(item.kind == "workflow.event" and item.source == workflow for item in self.stimuli)
        )


class SelfManagementRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["pm.self-management-request.v1"] = "pm.self-management-request.v1"
    operation: str
    action_id: str = ""
    run_id: str = ""
    workflow_name: str = ""
    instructions: str = ""
    parent_correlation: str = ""
    request_id: str = ""
    question_id: str = ""
    answer: str = ""
    arguments: dict[str, JsonValue] = Field(default_factory=dict)


class SelfManagementReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["pm.self-management-report.v1"] = "pm.self-management-report.v1"
    operation: str
    accepted: bool
    summary: str
    receipt: dict[str, JsonValue] = Field(default_factory=dict[str, JsonValue])
    receipts: list[dict[str, JsonValue]] = Field(default_factory=list[dict[str, JsonValue]])


__all__ = ["SelfManagementRequest", "SelfManagementReport"]
