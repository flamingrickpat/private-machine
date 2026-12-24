"""Validated scenario plans with mandatory facts and ordered virtual times.

A plan is the director's editable output and the run's contract: every mandatory
fact belongs to one ordered stage, and each stage names the participant that
receives the input. The models here reject an ambiguous plan before any process
starts: duplicate IDs, a fact without a stage, a stage behind virtual time, or a
fact whose stated time differs from its stage.

Completion is recorded delivery, never a model's claim of success. These models
are persisted in ``plan.json`` and exchanged with the browser, so field names and
defaults are part of the run format. The package overview is in
``simulation/__init__.py``.
"""
from __future__ import annotations

from datetime import datetime, timedelta
from enum import StrEnum
from random import Random
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from simulation.actor_writer import ActorWriterRecipe
from simulation.actors import DeliveryEvidence


class ActorPacing(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    delayed_probability: float = Field(default=1.0, ge=0, le=1)
    ignored_probability: float = Field(default=0.0, ge=0, le=1)
    delay_min_seconds: float = Field(default=30.0, ge=0, allow_inf_nan=False)
    delay_max_seconds: float = Field(default=3600.0, ge=0, allow_inf_nan=False)
    ignored_seconds: float = Field(default=1800.0, ge=0, allow_inf_nan=False)
    unanswered_wait_seconds: float = Field(default=1800.0, gt=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def validate_pacing(self) -> Self:
        if self.delayed_probability + self.ignored_probability > 1:
            raise ValueError("Delayed and ignored probabilities must sum to at most one.")
        if self.delay_max_seconds < self.delay_min_seconds:
            raise ValueError("Actor maximum delay must be at least the minimum delay.")
        return self


class SimulationTiming(BaseModel):
    """Clock speed: simulated seconds per wall-clock second."""

    time_multiplier: float = Field(default=1.0, gt=0, allow_inf_nan=False,
        description="2 means twice real time; 0.5 means half real time. Actor delays use simulated seconds.")
    actor_pacing: ActorPacing = Field(default_factory=ActorPacing)


class FactKind(StrEnum):
    """An event is observed; a commitment is maintained through choices."""

    Event = "event"
    Commitment = "commitment"


class SceneCompletion(StrEnum):
    """A director judges scenario facts; a fixed conversation ends on its last delivered turn."""

    Director = "director"
    MessageCount = "message_count"


class DirectorSettings(BaseModel):
    """Owner guidance for daily planning and natural actor behavior."""

    model_config = ConfigDict(extra="forbid")
    actor_writer_recipe: ActorWriterRecipe | None = Field(default=None, description="Optional writer recipe frozen with this plan.")
    duration_days: int = Field(default=1, ge=1, le=366)
    scenes_per_day: int = Field(default=3, ge=1, le=24)
    minimum_turns_per_scene: int = Field(default=2, ge=1)
    first_hour: int = Field(default=8, ge=0, le=23)
    last_hour: int = Field(default=22, ge=0, le=23)
    daily_rhythm: str = "Ordinary work, meals, sleep, and time away from the phone."
    story_threads: str = ""
    scheduled_events: str = ""
    guidance: str = "Let conversations breathe. Mix ordinary chat with consequential events."
    actor_guidance: str = "Respond naturally and preserve the user's established voice."
    free_play_intents: tuple[str, ...] = Field(default=(),
        description="Optional conversational motives for scheduled messages after the free-play opening.")

    @model_validator(mode="after")
    def ordered_hours(self) -> Self:
        """Reject an ambiguous daily interval."""
        if self.last_hour < self.first_hour:
            raise ValueError("The last conversation hour must follow the first hour.")
        return self


class Fact(BaseModel):
    """One required scenario fact. Completion needs recorded delivery evidence."""
    model_config = ConfigDict(extra="forbid")
    id: str = Field(min_length=1)
    text: str = Field(min_length=1)
    kind: FactKind = Field(description="Whether evidence establishes an event or a continuing actor commitment.")
    at: datetime | None = Field(default=None, description="Leave null for an ordinary scene goal. Set only for a delivery required at this exact instant by the brief.")


class Step(BaseModel):
    """One scenario stage. It can require several conversational turns."""
    model_config = ConfigDict(extra="forbid")
    id: str = Field(min_length=1)
    at: datetime
    instruction: str = Field(min_length=1)
    actor_intent: str = Field(min_length=1, description="Private actor goal; never a mandatory line to recite.")
    fact_ids: list[str] = Field(default_factory=list)
    completion: str = Field(min_length=1)
    target: str = "primary"
    speaker: str = "Jesse"
    review_body_stop: bool = False
    minimum_turns: int = Field(default=1, ge=1, description="Minimum actor turns before the director can finish this scene.")
    completion_mode: SceneCompletion = SceneCompletion.Director
    message_interval_seconds: int = Field(default=60, gt=0,
        description="World-clock interval between deliveries in a counted conversation.")

    def owns_delivery(self, run_id: str, delivery: DeliveryEvidence) -> bool:
        """Only scheduled turns of this speaker and scene can establish its facts."""
        if (delivery.kind != "actor" or delivery.target != self.target or delivery.speaker != self.speaker
                or delivery.timestamp < self.at or not delivery.delivery_id):
            return False
        prefix = f"{run_id}:stage:{self.id}:turn:"
        return delivery.delivery_id.startswith(prefix) and delivery.delivery_id[len(prefix):].isdecimal()


class ScenarioPlan(BaseModel):
    """Editable director output. Every fact must belong to an ordered stage."""
    model_config = ConfigDict(extra="forbid")
    title: str
    brief: str
    start_time: datetime
    facts: list[Fact]
    steps: list[Step] = Field(min_length=1)
    director: DirectorSettings = Field(default_factory=DirectorSettings)
    open_ended_minecraft: bool = Field(default=False, description="Keep playing in the same world after each participant's opening invitation.")

    def minecraft_follow_up(self, turn: int, previous: datetime, *, unanswered_pair: bool = False) -> Step:
        """Schedule one phone message. A resume keeps the same target, time and private motive."""
        opening = self.steps[turn % len(self.steps)]
        intents = self.director.free_play_intents
        if intents:
            instruction = ("You have a moment to text. The invitation to play stands. "
                           "Skip game reminders and repeated questions. Your own day moves on.")
            cycle, index = divmod(turn - len(self.steps), len(intents))
            choices = list(intents)
            if cycle:
                # Vary later rounds while keeping the same next turn after a restart.
                Random(f"{self.start_time.isoformat()}:{cycle}").shuffle(choices)
            intent = choices[index]
        else:
            instruction = ("Catch up by chat on your companion's Minecraft session. "
                           "Pick up where your conversation left off.")
            intent = ("Use what your companion told you. You can ask how things went, suggest "
                      "a survival goal or talk about your own day. Give ongoing work room to finish.")
        delay = timedelta(minutes=30)
        if unanswered_pair and len(self.steps) == 1:
            delay = timedelta(minutes=90)
            instruction = ("You have been away doing something else. Share a fresh detail from your day. "
                           "Leave your previous messages alone. Silence needs no explanation.")
        return Step(id=f"free-play-{turn}", at=previous + delay,
                    target=opening.target, speaker=opening.speaker, instruction=instruction,
                    actor_intent=intent, completion="Deliver one chat message.")

    @model_validator(mode="after")
    def complete_chronology(self) -> Self:
        """Reject missing facts, duplicate identities, and ambiguous time zones."""
        if not self.facts and any(step.completion_mode is SceneCompletion.Director for step in self.steps):
            raise ValueError("A director-judged plan needs at least one required fact.")
        ids = {item.id for item in self.facts}
        if len(ids) != len(self.facts) or len({item.id for item in self.steps}) != len(self.steps):
            raise ValueError("Fact and stage IDs must be unique.")
        assignments = [key for step in self.steps for key in step.fact_ids]
        assigned = set(assignments)
        if len(assigned) != len(assignments):
            raise ValueError("Each required fact must belong to exactly one scene.")
        if ids != assigned:
            raise ValueError(f"Every required fact needs a stage. Missing: {sorted(ids - assigned)}. Unknown: {sorted(assigned - ids)}.")
        if self.start_time.tzinfo is None or any(item.at.tzinfo is None for item in self.steps):
            raise ValueError("Scenario times need explicit UTC offsets.")
        times = [self.start_time, *(item.at for item in self.steps)]
        if times != sorted(times):
            raise ValueError("Scenario stages must follow virtual time order.")
        facts = {item.id: item for item in self.facts}
        for step in self.steps:
            if step.completion_mode is SceneCompletion.MessageCount and step.fact_ids:
                raise ValueError("A counted conversation cannot require director-judged facts.")
            for key in step.fact_ids:
                at = facts[key].at
                if at is not None and (at.tzinfo is None or at != step.at):
                    raise ValueError(f"Stage {step.id} must retain the stated time of fact {key}.")
        return self


class ChronologyEvent(BaseModel):
    """One scheduled event extracted before planning."""

    at: datetime
    event: str


def facts_for_scene(plan: ScenarioPlan, step: Step, delivered: set[str]) -> list[Fact]:
    """Expose current requirements and established commitments, never later plot."""
    visible: list[Fact] = []
    for fact in plan.facts:
        current = fact.id in step.fact_ids and fact.id not in delivered
        active = fact.kind == FactKind.Commitment and fact.id in delivered
        if current or active:
            visible.append(fact)
    return visible


def future_facts(plan: ScenarioPlan, first_future_step: int) -> list[Fact]:
    """Keep the chronology available to the checker even when facts have no exact timestamp."""
    later = {key for step in plan.steps[first_future_step:] for key in step.fact_ids}
    return [fact for fact in plan.facts if fact.id in later]


class ExtractedFacts(BaseModel):
    """The first director pass, before chronological planning.

    ``chronology`` preserves scheduled events for the chronological planning pass.
    """

    facts: list[Fact] = Field(min_length=1)
    chronology: list[ChronologyEvent] = Field(default_factory=list[ChronologyEvent])


class ActorTurn(BaseModel):
    """One simulated participant message. It cannot control PM behavior."""
    content: str = Field(min_length=1)

    @field_validator("content")
    @classmethod
    def not_blank(cls, value: str) -> str:
        """Reject a message of only whitespace, so the actor is asked again instead of ending the run."""
        if not value.strip():
            raise ValueError("The message is empty. Write the user's next message.")
        return value


class ActorDraftReview(BaseModel):
    """Check immersion and scenario consistency before public delivery."""
    accepted: bool
    voice_faithful: bool
    identity_correct: bool
    natural_dialogue: bool
    scenario_consistent: bool
    reason: str
    director_notes: tuple[str, ...] = ()
    review_build_id: str | None = None
    scored: bool = True

    @model_validator(mode="after")
    def consistent_verdict(self) -> Self:
        """A failed immersion check cannot be accepted by a separate verdict."""
        if self.accepted != all((self.voice_faithful, self.identity_correct,
                                 self.natural_dialogue, self.scenario_consistent)):
            raise ValueError("Acceptance must agree with all four review checks.")
        return self


class StageJudgment(BaseModel):
    """Automated evidence check. It does not substitute for human ratings."""
    step_complete: bool
    supported_fact_ids: list[str]
    reason: str
    failure: str | None = None
    fact_evidence: dict[str, list[str]] = Field(default_factory=dict)

    @model_validator(mode="after")
    def cited_deliveries(self) -> Self:
        """Require recorded delivery IDs for every supported scenario fact."""
        if any(not self.fact_evidence.get(key) for key in self.supported_fact_ids):
            raise ValueError("Each supported fact needs its actor delivery IDs in fact_evidence.")
        return self
