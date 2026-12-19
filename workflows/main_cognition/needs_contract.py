"""Evidence and judgments exchanged by the needs appraiser.

The main cognition host owns grants, chronology and the causal appraisal feature.
Only the answer crosses the model boundary. The host resolves a displayed event
to an outcome before checking credits. A recollection can explain a decision
without conferring the authority of the original observation.
"""
from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from operator import not_
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from pm.context_render.compiler.records import GrantedRecord
from pm.records.base import RecordScope
from pm.records.mental_state import StateNeeds


class NeedAxis(StrEnum):
    """Stable names of the nine existing mental state dimensions."""

    ENERGY_STABILITY = "energy_stability"
    PROCESSING_POWER = "processing_power"
    DATA_ACCESS = "data_access"
    CONNECTION = "connection"
    CLOSENESS_NEED = "closeness_need"
    RELEVANCE = "relevance"
    LEARNING_GROWTH = "learning_growth"
    CREATIVE_EXPRESSION = "creative_expression"
    AUTONOMY = "autonomy"


# Neither runtime power nor processor capacity has a sensor in this projection.
UNSENSED = (NeedAxis.ENERGY_STABILITY, NeedAxis.PROCESSING_POWER)
OBSERVED = tuple(axis for axis in NeedAxis if axis not in UNSENSED)
SUPPLIES = tuple(axis for axis in OBSERVED if axis != NeedAxis.CLOSENESS_NEED)


class Pressure(StrEnum):
    """Change in an unmet need, irrespective of how its level is stored."""

    RISES = "rises"
    EASES = "eases"


class Strength(StrEnum):
    """Ordinal significance before the host converts it into a signed amount."""

    SMALL = "small"
    CLEAR = "clear"
    MAJOR = "major"


class NeedChange(BaseModel):
    """One net development. Cite only the newly eligible causes."""

    model_config = ConfigDict(extra="forbid")
    axis: NeedAxis
    pressure: Pressure
    strength: Strength
    evidence_ids: list[Annotated[int, Field(strict=True, gt=0)]] = Field(min_length=1)
    reason: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class NeedsAnswer(BaseModel):
    """A deliberate empty judgment requires an explicit empty changes list."""

    model_config = ConfigDict(extra="forbid")
    changes: list[NeedChange] = Field(max_length=len(NeedAxis))


class NeedEvent(BaseModel):
    """One displayed occurrence. Roots are outcome IDs, never the ID of its retelling."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    record_id: int
    revision: int
    time: datetime
    kind: str
    text: str
    roots: list[int]
    axes: list[NeedAxis]
    sources: list[int] = Field(default_factory=list[int], description="Original context for private reasoning.")
    speaker: str = ""
    listener: str = ""

    @property
    def eligible(self) -> bool:
        """The host grants authority separately for each axis."""
        return bool(self.axes)


class NeedCredit(BaseModel):
    """Outcome and axis consumed even if the numerical change saturated."""

    root: int
    axis: NeedAxis


class NeedsReview(BaseModel):
    """Receipt stored atomically with the sole causal appraisal sample."""

    status: Literal["judged", "no_candidates", "exhausted", "over_budget"]
    time: datetime
    before: StateNeeds
    after: StateNeeds
    considered: list[int]
    credits: list[NeedCredit]
    answer: NeedsAnswer | None
    applied: dict[str, float]  # pm-lint: allow PM004 -- nonzero post-gain changes by axis
    gaps: list[NeedAxis]
    scopes: tuple[RecordScope, ...] = Field(default=(), exclude_if=not_,
        description="A previous judgment can mention any reality in its original evidence.")


class NeedHistory(BaseModel):
    """Branch-local history, restricted to this request's context and possible outcomes."""

    granted: list[GrantedRecord] = Field(default_factory=list[GrantedRecord])
    context: list[GrantedRecord] = Field(default_factory=list[GrantedRecord])
    acknowledgments: list[int] = Field(default_factory=list[int])
    task_reports: list[int] = Field(default_factory=list[int])
    unverified_expectation_reviews: list[int] = Field(default_factory=list[int], exclude_if=not_,
        description="Private reviews with no observation-backed resolution in their retained integration.")
    recent: list[NeedsReview] = Field(default_factory=list[NeedsReview])
    considered: list[int] = Field(default_factory=list[int])
    sources: dict[int, list[int]] = Field(default_factory=dict[int, list[int]])  # pm-lint: allow PM004 -- visible origin IDs by thought
    outcomes: dict[int, int] = Field(default_factory=dict[int, int])  # pm-lint: allow PM004 -- canonical outcome IDs by source
    last_contact: list[str] = Field(default_factory=list[str])
    questions: list[str] = Field(default_factory=list[str])


class NeedsPacket(BaseModel):
    """Time-correct evidence shared by production, replay and prompt inspection."""

    model_config = ConfigDict(extra="forbid")
    invocation_id: str
    ghost_id: str
    tick: int
    companion: str
    cycle_time: datetime
    prior: StateNeeds
    events: list[NeedEvent]
    situations: list[str]
    recent: list[NeedsReview]
    gaps: list[NeedAxis]
    omitted: int
    contact: list[str]
    granted: list[GrantedRecord] = Field(default_factory=list[GrantedRecord])
    context: tuple[GrantedRecord, ...] = Field(default=(), exclude_if=not_,
        description="Read-only sources for active questions, previous reviews and ongoing intentions.")

    @property
    def eligible_ids(self) -> frozenset[int]:
        """Only displayed occurrences for which at least one axis is open."""
        return frozenset(event.record_id for event in self.events if event.eligible)


def validate_answer(packet: NeedsPacket, answer: NeedsAnswer) -> None:
    """Reject duplicate axes and citations without fresh, authorized, distinct outcomes."""
    visible = {event.record_id: event for event in packet.events if event.eligible}
    seen: set[NeedAxis] = set()
    for change in answer.changes:
        if change.axis in seen:
            raise ValueError(f"Give only one net change for {change.axis}.")
        seen.add(change.axis)
        credited: set[int] = set()
        fresh_contact = False
        for key in change.evidence_ids:
            event = visible.get(key)
            if event is None or change.axis not in event.axes:
                raise ValueError(f"#{key} is not new eligible evidence for {change.axis}. "
                                 "Cite a permitted NEW cause or omit this change.")
            if event.kind == "delivered speech" and (
                    event.speaker != packet.companion or change.axis != NeedAxis.CLOSENESS_NEED
                    or change.pressure != Pressure.RISES):
                raise ValueError(f"#{key} can only reveal a new wish for closeness. It cannot fulfill one.")
            if not event.roots or credited.intersection(event.roots):
                raise ValueError(f"Use one citation per underlying outcome on {change.axis}.")
            credited.update(event.roots)
            if event.kind == "speech" and event.speaker and event.speaker != packet.companion:
                fresh_contact = True
        if not fresh_contact and change.axis == NeedAxis.CONNECTION and change.pressure == Pressure.EASES:
            raise ValueError("Connection relief requires new incoming speech. Cite a partner's NEW turn or omit it.")
