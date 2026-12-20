"""Frozen requests and durable outcomes for ordinary character choices.

See :mod:`workflows.interaction.host` for selection authority and recovery.
"""
from __future__ import annotations

from enum import StrEnum
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from workflows.main_cognition.cycle_work import CycleRequest
from workflows.main_cognition.schemas import (
    ActionDispatch, ActionRequest, DecisionAnswer, DecisionInhibition, InhibitionVerdict, RouteChoice,
)
from workflows.public_speech.dependencies import WorkDependencies
from workflows.public_speech.situational_guidance import GuidanceDisposition


class InteractionOutcome(StrEnum):
    """The local outcome or explicit request for main reconsideration."""

    Reply = "reply"
    Quiet = "quiet"
    Reconsider = "reconsider"
    WorkflowAction = "workflow_action"


class InteractionDecision(DecisionAnswer):
    """The existing character decision plus its use of accepted guidance."""

    guidance_disposition: GuidanceDisposition = GuidanceDisposition.Follow
    guidance_reason: str = Field(default="", description="Why the local exchange declines or suspends prior direction.")
    explicit_workflow_request: bool = Field(default=False,
        description="The latest partner turn directly requests the proposed task or an operation on an existing run.")

    @model_validator(mode="after")
    def explain_mismatch(self) -> Self:
        """Require an explicit reason when the character declines accepted direction."""
        if self.guidance_disposition != GuidanceDisposition.Follow and not self.guidance_reason.strip():
            raise ValueError("Declining or suspending guidance requires the situational reason.")
        return self


class InteractionRequest(BaseModel):
    """The exact evidence supplied to one ordinary selection kernel."""

    model_config = ConfigDict(extra="forbid")
    selection_id: str
    cycle: CycleRequest
    dependencies: WorkDependencies
    later_reply: str | None = Field(default=None, description="What I already said in answer to a later partner turn.")
    intention_ids: list[int] = Field(default_factory=list[int])


class InteractionReceipt(BaseModel):
    """An accepted local choice, with evidence and a replayable speech action."""

    model_config = ConfigDict(extra="forbid")
    selection_id: str
    source_ids: list[int] = Field(min_length=1)
    outcome: InteractionOutcome
    decision: InteractionDecision
    intent: str = Field(default="", description="Compact accepted move, absent when silent or replaying older receipts.")
    inhibition: DecisionInhibition | None = Field(default=None,
        description="Gate judgment on the original proposal; an inhibited move remains recorded but is not dispatched.")
    route: RouteChoice | None = None
    dispatch: ActionDispatch | None = None
    dependencies: WorkDependencies
    action_request: ActionRequest | None = None
    classified_minecraft_source_id: int | None = Field(default=None,
        description="Original player message that early triage classified as an explicit Minecraft start.")
    reconsider_after_reply: bool = Field(default=False, description="Main cognition still owns the proposed work while Story owns the conversational answer.")
    replaced_reply_ids: tuple[int, ...] = Field(default=(), description="Older reply actions displaced by this selection.")

    @property
    def needs_reconsideration(self) -> bool:
        return (self.reconsider_after_reply or self.outcome == InteractionOutcome.Reconsider
                or self.decision.guidance_disposition != GuidanceDisposition.Follow)

    @model_validator(mode="after")
    def coherent_outcome(self) -> Self:
        """Reject contradictory internal results before the host writes them."""
        classified_start = self.classified_minecraft_source_id is not None
        if classified_start and (
            self.outcome != InteractionOutcome.WorkflowAction or self.source_ids != [self.classified_minecraft_source_id]
            or self.decision.guidance_disposition != GuidanceDisposition.Follow
            or self.route is None or self.route.workflow_name != "minecraft" or self.route.action_type != "ToolCallAndReply"
            or self.dispatch is None or self.dispatch.workflow_name != "minecraft"
        ):
            raise ValueError("A classified Minecraft start must dispatch the task for its original player message.")
        if self.reconsider_after_reply and (self.outcome != InteractionOutcome.Reply or self.route is None
                                            or self.route.action_type != "ToolCallAndReply"):
            raise ValueError("A deferred task needs a local reply and the original combined route.")
        if self.inhibition is not None:
            if not self.decision.variants:
                raise ValueError("An inhibition judgment requires its original nonempty proposal.")
            if self.inhibition.verdict is InhibitionVerdict.SILENCE and (
                    self.outcome == InteractionOutcome.Reply or self.dispatch is not None):
                raise ValueError("A silenced proposal cannot dispatch a reply.")
        if self.outcome == InteractionOutcome.Reply:
            if self.dispatch is None or self.route is None:
                raise ValueError("An ordinary reply requires its selected route and dispatch.")
            if self.dispatch.action_type != "Reply" or self.dispatch.workflow_name != "dialogue_story":
                raise ValueError("An ordinary reply must use the existing Story speech owner.")
        elif self.outcome == InteractionOutcome.WorkflowAction:
            if self.dispatch is None or self.route is None:
                raise ValueError("A routine workflow action requires a selected dispatch and explicit partner request.")
            private = self.dispatch.workflow_name == "assistant" and self.dispatch.action_type == "ToolCall"
            explicit_request = self.decision.explicit_workflow_request or classified_start
            if not private and (not explicit_request or self.dispatch.action_type != "ToolCallAndReply" or not self.dispatch.workflow_name):
                raise ValueError("A routine workflow action requires a named managed action with public reporting.")
            if self.inhibition is None or self.inhibition.verdict is InhibitionVerdict.SILENCE:
                raise ValueError("A routine workflow action requires an allowed move.")
        elif self.dispatch is not None:
            raise ValueError("Only a reply or admitted workflow start can carry a dispatch.")
        return self


class InteractionMetadata(BaseModel):
    """Validated view of the open record metadata at its storage boundary."""

    model_config = ConfigDict(extra="ignore")
    interaction_receipt: InteractionReceipt
