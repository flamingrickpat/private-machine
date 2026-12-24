"""Partner-specific conversation state carried alongside an entity shard.

The original partner turn identifies a matter. Private interpretations of it
are brief reminders. Evidence and actual speech remain separate memory records.
"""
from __future__ import annotations

from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from pm import shard_constants
from pm.records.base import RecordScope

ConversationAction = Literal["open", "revise", "defer", "withdraw", "quiet", "resume"]
ActionEffect = Literal["notes", "minecraft", "speech", "work"]
MATTER_TOPIC_CHARACTERS = 160


class ActionLimit(BaseModel):
    """A partner's explicit restriction or permission to lift one earlier restriction.

    The source is always their current message. Only a release carries an
    earlier source ID. Its effect and topic come from the displayed limit.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)
    source_id: int = Field(gt=0, description="Partner message setting or lifting the limit.")
    partner_entity_id: int = Field(gt=0)
    scope: RecordScope
    effect: ActionEffect = Field(description="Kind of action covered by the instruction.")
    topic: str = Field(default="", max_length=MATTER_TOPIC_CHARACTERS,
                       description="Resolved subject of the restriction. Empty covers the whole effect.")
    quote: str = Field(min_length=1, description="Verbatim clause from the current partner turn.")
    evidence_ids: tuple[int, ...] = Field(default=(), description="Earlier partner lines identifying the subject.")
    release_source_id: int | None = Field(default=None, gt=0,
                                          description="Source of the limit explicitly lifted by this turn.")


class ConversationChange(BaseModel):
    """One validated interpretation of a new partner message in an accepted triage receipt."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    partner_entity_id: int = Field(gt=0)
    scope: RecordScope
    source_id: int = Field(gt=0, description="Message that made this change.")
    action: ConversationAction
    matter_id: int | None = Field(gt=0, description="Opening message. Quiet and resume apply to the conversation.")
    topic: str = Field(default="", max_length=MATTER_TOPIC_CHARACTERS)
    weight: float = Field(ge=0, le=1, description="Relevance assigned by the input classifier.")
    evidence_ids: tuple[int, ...] = ()

    @model_validator(mode="after")
    def check_target(self) -> Self:
        if self.action in ("quiet", "resume"):
            if self.matter_id is not None:
                raise ValueError("A conversation boundary cannot target one question.")
        elif self.matter_id is None:
            raise ValueError("A matter needs its original partner turn.")
        if self.action == "open" and (self.matter_id != self.source_id or not self.topic.strip()):
            raise ValueError("Open a new matter at its own message with a short topic.")
        return self


class ConversationMatter(BaseModel):
    """One turn the companion can return to, including the latest reported correction."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    source_id: int = Field(gt=0, description="Opening partner message. Later changes retain this identity.")
    topic: str = Field(min_length=1, max_length=MATTER_TOPIC_CHARACTERS)
    state: Literal["open", "deferred"]
    weight: float = Field(ge=0, le=1)
    evidence_ids: tuple[int, ...] = Field(min_length=1, description="Opening, supporting and revising turns.")


class ConversationContext(BaseModel):
    """One observed partner in one reality and frame. No automatic obligation to answer."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    partner_entity_id: int = Field(gt=0)
    scope: RecordScope
    matters: dict[int, ConversationMatter] = Field(default_factory=dict[int, ConversationMatter])  # pm-lint: allow PM004 -- keyed by opening message ID
    action_limits: tuple[ActionLimit, ...] = Field(default=(),
        description="Active restrictions for private action selection. Answering a question never clears them.")
    unclassified_input_ids: tuple[int, ...] = Field(default=(),
        description="Pending partner inputs still awaiting an accepted classification at this snapshot.")
    quiet_source_id: int | None = Field(default=None, gt=0, description="Explicit request to stay quiet until invited again.")
    recent_dialogue_ids: tuple[int, ...] = Field(default=(), description="Public turns in commit order, oldest first.")
    reconsidered_turn_ids: tuple[int, ...] = Field(default=(),
        description="Still-pending turns from a deferred reply, eligible for this selection only.")

    @model_validator(mode="after")
    def check_keys(self) -> Self:
        for key, matter in self.matters.items():
            if key != matter.source_id or key not in matter.evidence_ids:
                raise ValueError(f"Question {key} must name its opening turn as evidence.")
        for limit in self.action_limits:
            if limit.partner_entity_id != self.partner_entity_id or limit.scope != self.scope:
                raise ValueError(f"Action limit {limit.source_id} belongs to another conversation.")
            if limit.release_source_id is not None:
                raise ValueError(f"A release cannot be an active action limit at {limit.source_id}.")
        return self

    def source_ids(self) -> list[int]:
        """Return the partner messages grounding this projection for acceptance checks."""
        ids = list(self.reconsidered_turn_ids)
        if self.quiet_source_id is not None:
            ids.append(self.quiet_source_id)
        for matter in self.matters.values():
            ids.extend(matter.evidence_ids)
        for limit in self.action_limits:
            ids.append(limit.source_id)
            ids.extend(limit.evidence_ids)
        return list(dict.fromkeys(ids))

    def render(self, *, exclude: set[int] | None = None) -> str:
        """Render private reminders. Callers independently fit the public transcript."""
        lines: list[str] = []
        if self.quiet_source_id is not None:
            lines.append(f"Partner explicitly asked for quiet [#{self.quiet_source_id}].")
        for matter in self.matters.values():
            if exclude and matter.source_id in exclude:
                continue
            supporting = [key for key in matter.evidence_ids if key != matter.source_id]
            latest = supporting[-shard_constants.CONVERSATION_RECENT_EVIDENCE:]
            evidence = " ".join(f"#{key}" for key in [matter.source_id, *latest])
            lines.append(f"[question #{matter.source_id}, {matter.state}, evidence {evidence}] {matter.topic}")
        return "\n".join(lines)
