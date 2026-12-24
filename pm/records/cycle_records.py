"""Per-cycle references: stimulus groups, decisions, dispatches, and broadcasts.

The cycle state owns these models and saves them with each cycle. They hold
ids and short text only. The memory store owns the records that they name.

The routed action contract itself is ``ActionDispatch`` in
``workflows/main_cognition/schemas.py``. The runtime cannot import
workflows, so ``ActionDispatchRef`` keeps only the fields that the cycle
state needs to connect a dispatch to its group.
"""
from __future__ import annotations

from enum import StrEnum
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, PositiveInt, StringConstraints

from pm.constants import DECISION_VARIANTS
from pm.records.workspace import ShardKey


class StimulusGroup(BaseModel):
    """The stimuli of one cycle that belong to one entity, workflow, or the self.

    ``key`` is the shard key of the group. ``correlation_id`` connects the
    group to its routed action and the later reply. Triage sets
    ``insignificant`` and ``category``. Every group reaches main selection.
    The category controls how many competing actions it considers.
    """

    key: ShardKey = Field(default_factory=ShardKey)
    stimulus_ids: list[int] = Field(default_factory=list[int])
    correlation_id: str = ""
    insignificant: bool = False
    category: str = ""

    @property
    def option_count(self) -> int:
        """Allocate one option for noise, two for ordinary input and the full set for consequential events."""
        match self.category:
            case "Insignificant":
                return 1
            case "" | "Moderate":
                return min(2, DECISION_VARIANTS)
            case "Significant" | "Critical":
                return DECISION_VARIANTS
            case _:
                raise ValueError(f"Unknown stimulus group category {self.category!r}.")


class IntendedDeception(BaseModel):
    """The specific false impression the companion chose to give one recipient."""

    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)

    recipient: str = Field(min_length=1)
    false_impression: str = Field(min_length=1)
    known_fact_ids: tuple[PositiveInt, ...] = Field(min_length=1)


class SelfExpression(StrEnum):
    """Which parts of the companion's experience the selected speech act draws on."""

    THOUGHT = "thought"
    FEELING = "feeling"
    ACTIVITY = "activity"
    IDENTITY = "identity"


class ActionPlan(BaseModel):
    """One private option with separate directions for speech and independent physical work.

    The writer can use the speech purpose, attributed facts and permitted sources of
    self-expression. The arguments for and against the option remain private.
    A desired effect or an activity chosen here establishes no completed event.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)

    situation: str = Field(min_length=1)
    action: str = Field(min_length=1)
    intended_effect: str = Field(min_length=1)
    evidence_ids: tuple[PositiveInt, ...]
    deception: IntendedDeception | None = None
    why_now: str = ""
    objection: str = ""
    speech_purpose: str = Field(default="", max_length=320)
    shareable_facts: tuple[Annotated[str, StringConstraints(min_length=1, max_length=400)], ...] = ()
    self_expression: tuple[SelfExpression, ...] = ()
    parallel_activity: str = Field(default="", max_length=600,
        description="A self-chosen Minecraft goal to pursue independently of this immediate reply.")

    def private_description(self, *, include_deception: bool = True) -> str:
        """Keep the choice and its grounds together for private review and routing."""
        lines = [f"Situation: {self.situation}", f"Action: {self.action}", f"Intended effect: {self.intended_effect}",
                 f"Evidence IDs: {list(self.evidence_ids)}"]
        if self.speech_purpose:
            lines.append(f"Speech purpose: {self.speech_purpose}")
        if self.parallel_activity:
            lines.append(f"Independent activity alongside speech: {self.parallel_activity}")
        if include_deception and self.deception is not None:
            lines.append(f"Chosen false impression for {self.deception.recipient}: {self.deception.false_impression}")
            lines.append(f"Known fact IDs: {list(self.deception.known_fact_ids)}")
        return "\n".join(lines)

    def permits_deception(self, recipient: str, original_ids: frozenset[int]) -> bool:
        """A recipient or evidence change invalidates the previously chosen exception."""
        intent = self.deception
        return (intent is not None and intent.recipient.casefold() == recipient.casefold()
                and original_ids.issuperset(intent.known_fact_ids)
                and set(self.evidence_ids).issuperset(intent.known_fact_ids))


class ActionDecision(BaseModel):
    """The in-character decision of one cycle for one stimulus group.

    ``selected`` is a one-based option number in the original proposal order.
    ``text`` records its action, while ``intent`` carries the concise direction
    for speech. Earlier cycles always chose option one.
    """

    group: ShardKey = Field(default_factory=ShardKey)
    text: str = ""
    intent: str = Field(default="", description="Compact private intent. Earlier cycles only stored the chosen text.")
    variants: list[str] = Field(default_factory=list[str])
    plans: tuple[ActionPlan, ...] = ()
    selected: PositiveInt = 1
    selection_reason: str = ""
    answer_ids: list[int] | None = None
    stimulus_ids: list[int] = Field(default_factory=list[int])

    @property
    def plan(self) -> ActionPlan | None:
        """Return the chosen option. Older cycles may contain only text."""
        if not self.plans:
            return None
        if self.selected > len(self.plans) or self.plans[self.selected - 1].action != self.text:
            raise ValueError("The chosen action no longer matches its private plan.")
        return self.plans[self.selected - 1]


class ActionDispatchRef(BaseModel):
    """A reference to one routed action of the cycle.

    ``action_id`` is the record id of the stored action, or None before the
    commit assigns it. ``group`` and ``correlation_id`` come from the
    stimulus group of the decision.
    """

    action_id: int | None = None
    group: ShardKey = Field(default_factory=ShardKey)
    correlation_id: str = ""
    workflow: str = ""
    action_type: str = ""


class BroadcastRef(BaseModel):
    """One entry of the conscious contents queue: a past workspace turn.

    ``tick_id`` names the GWT turn record. ``experience_id`` is the record id
    of the subjective experience of that turn, or None.
    """

    tick_id: int = 0
    summary: str = ""
    experience_id: int | None = None
