"""Recorded cognition spans shared by the runtime writer and inspection tools."""

from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, Field


class SpanKind(StrEnum):
    Workflow = "workflow"
    Phase = "phase"
    Codelet = "codelet"
    Minecraft = "minecraft"
    Commit = "commit"


class SpanEvidence(BaseModel):
    """Evidence selected by the operation owner for the debugger."""
    kind: SpanKind = SpanKind.Workflow
    parent: str = ""
    knoxel_ids: list[int] = Field(default_factory=list[int])
    wave: int | None = None
    score: float | None = None
    outputs: list[int] = Field(default_factory=list[int])
    retrieved_record_ids: list[int] = Field(default_factory=list[int])
    journal_sequence: int | None = None
    instruction_revision: int | None = None
    tool_succeeded: bool | None = None
    commit_id: str | None = None
    control_generation: int | None = None
    private_only: bool | None = None
    tick: int | None = None


class ProfileEvent(BaseModel):
    """One process-local event. The invocation ID joins it to kernel and model receipts."""

    evidence: SpanEvidence = Field(default_factory=SpanEvidence)
    span_id: str
    invocation_id: str
    operation: str
    wall_at: datetime
    monotonic_ns: int
    thread_id: int
    thread_name: str
    outcome: str
    input_envelope_ids: list[str]
    input_topics: list[str]
    correlation_ids: list[str]
