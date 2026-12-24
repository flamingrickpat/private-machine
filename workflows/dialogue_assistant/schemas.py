"""Typed request and report for Assistant dialogue.

This is a separate message contract from Story dialogue. Normal user,
assistant, and tool messages preserve tool-call structure. Tool receipts
record what actually ran; a dialogue claim about a tool is supported by its
receipt, not by the model's memory.
"""
from __future__ import annotations

from typing import Literal

from pm.records.media import IMAGE_TAG, RecordImage
from pm.records.world_records import BodyEpisodeRecord
from pm.context_render.turns import Role, ProviderState
from pm.context_render.budget import SelectionReceipt
from pydantic import BaseModel, ConfigDict, Field, JsonValue
from workflows.public_speech.public_context import PublicContext, ToolEvidence
from workflows.public_speech.speech_review import SpeechReview


class AssistantFunctionCall(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    arguments: str


class AssistantToolCall(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    type: Literal["function"] = "function"
    function: AssistantFunctionCall


class AssistantMessage(BaseModel):
    """One message in the tool-calling transcript. Tool structure is kept."""

    model_config = ConfigDict(extra="forbid")

    role: Role
    # Retain attribution for the fitted dialogue on the host. These fields
    # are never transmitted as tool protocol or inserted in the prose.
    knoxel_id: int | None = None
    timestamp: str | None = None
    content: str = ""
    tool_calls: list[AssistantToolCall] = Field(default_factory=list[AssistantToolCall])
    tool_call_id: str = ""
    name: str = ""
    provider_state: ProviderState | None = None


class ToolDescriptor(BaseModel):
    """A granted tool. Read-only tools cannot change external or managed state."""
    model_config = ConfigDict(extra="forbid")

    name: str
    description: str = ""
    parameters: dict[str, JsonValue] = Field(default_factory=dict[str, JsonValue])
    read_only: bool = False


class ObservationMetadata(BaseModel):
    """Private MCP metadata. Only this record's words may enter a tool message."""

    episode: BodyEpisodeRecord

    @property
    def text(self) -> str:
        return IMAGE_TAG.sub("", self.episode.content).strip()


class ObservationFailure(BaseModel):
    """Translate a private observation failure into public evidence without relaying MCP errors."""

    observation_failure: Literal["busy", "timeout"] | None = None

    @property
    def text(self) -> str:
        if self.observation_failure == "busy":
            return ("My body was busy with another command locally. No new reading was taken. "
                    "This says nothing about the outside world or any change to earlier observations.")
        if self.observation_failure == "timeout":
            return "The live observation timed out. Current conditions and the reason for the delay are unconfirmed."
        return "The live observation failed. Current conditions are unconfirmed."


class ToolReceipt(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tool_call_id: str
    name: str
    arguments_json: str = "{}"
    executed: bool
    result_text: str = ""
    succeeded: bool = False
    error: str = ""
    transport: str = "python"
    observation: BodyEpisodeRecord | None = None

    def evidence(self) -> ToolEvidence:
        episode = self.observation
        return ToolEvidence(self.name, self.executed and self.succeeded, self.result_text, self.error,
                            observed_at=episode.timestamp_world_end.isoformat() if episode is not None else "",
                            source="observation" if episode is not None else "")


class McpEndpoint(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    url: str
    type: Literal["http"] = "http"
    provides_observations: bool = False


class AssistantRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["pm.assistant-request.v1"] = "pm.assistant-request.v1"
    images: tuple[RecordImage, ...] = Field(default_factory=tuple)
    task_result_supplied: bool = False
    companion_name: str = Field(min_length=1)
    partner_name: str = Field(min_length=1)
    character_card: str = ""
    # Ability lines: configured, unavailable, and notes, one "- " line each.
    abilities: str = ""
    # The current time and the gap since the last exchange, in words.
    time: str = ""
    # Accepted feelings in words.
    feelings: str = ""
    prior_dialogue: list[AssistantMessage] = Field(default_factory=list[AssistantMessage])
    current_user_message: str
    current_message_id: int | None = None
    current_message_timestamp: str | None = None
    acknowledged_task: bool = False
    memories: list[str] = Field(default_factory=list)
    workspace: str = ""
    tools: list[ToolDescriptor] = Field(default_factory=list[ToolDescriptor])
    tool_grant: list[str] = Field(default_factory=list)
    max_tool_turns: int = 8
    selected_action: str = ""
    public_context: PublicContext | None = None
    initial_observation: AssistantToolCall | None = None


class AssistantReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["pm.assistant-report.v1"] = "pm.assistant-report.v1"
    companion_name: str
    context_selection: SelectionReceipt | None = None
    message_roles: list[str]
    messages: list[AssistantMessage]
    final_text: str
    tool_receipts: list[ToolReceipt]
    accepted: bool
    rejection_reason: str = ""
    speech_review: SpeechReview | None = None
    review_reason: str = ""


__all__ = [
    "AssistantMessage",
    "AssistantReport",
    "AssistantRequest",
    "ToolDescriptor",
    "ToolReceipt",
]
