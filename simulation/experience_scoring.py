"""Score public outcomes using the selected agent's editable rubric."""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from statistics import mean
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, model_validator

from pm.context_render.turns import Role, Turn
from pm.llm.generation import GenerationSettings, ResponseFormat
from pm.llm.session import ModelSession
from pm.llm.structured import complete_json
from pm.utils.yaml_util import safe_load


class Aspect(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    id: str
    weight: float = Field(gt=0, allow_inf_nan=False)
    rubric: str = Field(min_length=1)


class Cost(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    weight: float = Field(ge=0, allow_inf_nan=False)
    full_credit_at: float = Field(gt=0, allow_inf_nan=False)

    def points(self, actual: float) -> float:
        return self.weight * self.full_credit_at / max(self.full_credit_at, actual)


class ExperienceProfile(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    reviewer: str
    aspects: tuple[Aspect, ...] = Field(min_length=1)
    latency: Cost
    tokens: Cost

    @classmethod
    def load(cls, path: Path) -> ExperienceProfile:
        return cls.model_validate(safe_load(path.read_text(encoding="utf-8-sig")))

    @model_validator(mode="after")
    def unique_aspects(self) -> Self:
        if len({aspect.id for aspect in self.aspects}) != len(self.aspects):
            raise ValueError("Each quality aspect needs a unique ID.")
        return self

    def score(self, judgment: Judgment, elapsed_seconds: float, tokens: int | None) -> float | None:
        quality = {row.aspect: row.rating for row in judgment.ratings}
        judgment.require_aspects(self)
        points = sum(quality[aspect.id] * aspect.weight / 4 for aspect in self.aspects)
        total = sum(aspect.weight for aspect in self.aspects) + self.latency.weight + self.tokens.weight
        points += self.latency.points(elapsed_seconds)
        if self.tokens.weight:
            if tokens is None:
                return None
            points += self.tokens.points(tokens)
        return 100 * points / total


class Rating(BaseModel):
    aspect: str
    rating: int = Field(ge=0, le=4, strict=True)
    reason: str = Field(min_length=1)


class Judgment(BaseModel):
    ratings: tuple[Rating, ...]

    def require_aspects(self, profile: ExperienceProfile) -> None:
        expected = {aspect.id for aspect in profile.aspects}
        received = {row.aspect for row in self.ratings}
        if received != expected or len(received) != len(self.ratings):
            raise ValueError("Rate each aspect exactly once. Use these IDs: " + ", ".join(sorted(expected)))

    @model_validator(mode="after")
    def match_rubric(self, info: ValidationInfo) -> Self:
        if isinstance(info.context, ExperienceProfile):
            self.require_aspects(info.context)
        return self


class ScoredCase(BaseModel):
    """Matched turn, frozen split and gating result shared by agent-specific experiments."""

    recipe: str
    case: int
    reserved: bool
    gate_failures: tuple[str, ...]
    score: float | None


class Ranking(BaseModel):
    recipe: str
    development: float | None
    confirmation: float | None
    gate_failures: tuple[str, ...]
    confirmation_failures: tuple[str, ...]


class StudyRanking(BaseModel):
    rankings: list[Ranking]
    development_winner: str | None


def rank_outcomes(recipes: list[str], outcomes: Sequence[ScoredCase]) -> StudyRanking:
    """Compare matched case sets and choose the highest eligible development mean.

    Reserved scores and failures stay visible without participating in selection.
    A tied mean preserves the supplied recipe order.
    """
    if not recipes or len(set(recipes)) != len(recipes):
        raise ValueError("Supply the distinct recipe versions under review.")
    case_splits: dict[int, bool] = {}  # pm-lint: allow PM004 -- assignment indexed by case number
    by_recipe: dict[str, dict[int, ScoredCase]] = {recipe: {} for recipe in recipes}  # pm-lint: allow PM004 -- outcomes indexed by recipe version and case number
    for outcome in outcomes:
        group = by_recipe[outcome.recipe]
        if outcome.case in group:
            raise ValueError(f"{outcome.recipe} case {outcome.case} has two outcomes.")
        if case_splits.setdefault(outcome.case, outcome.reserved) != outcome.reserved:
            raise ValueError(f"Case {outcome.case} changed split between recipes.")
        group[outcome.case] = outcome
    if set(case_splits.values()) != {False, True}:
        raise ValueError("Scoring requires development and reserved outcomes.")
    rows: list[Ranking] = []
    selected: Ranking | None = None
    for recipe, group in by_recipe.items():
        if group.keys() != case_splits.keys():
            raise ValueError(f"{recipe} did not complete every matched checkpoint.")
        development = [item for item in group.values() if not item.reserved]
        reserved = [item for item in group.values() if item.reserved]
        row = Ranking(recipe=recipe, development=split_score(development), confirmation=split_score(reserved),
                      gate_failures=split_failures(development), confirmation_failures=split_failures(reserved))
        rows.append(row)
        if row.gate_failures or row.development is None:
            continue
        if selected is None or selected.development is None or row.development > selected.development:
            selected = row
    return StudyRanking(rankings=rows, development_winner=selected.recipe if selected else None)


def split_score(group: list[ScoredCase]) -> float | None:
    """Return a split mean only when every matched turn has a measured score."""
    scores = [item.score for item in group if item.score is not None]
    return mean(scores) if len(scores) == len(group) else None


def split_failures(group: list[ScoredCase]) -> tuple[str, ...]:
    """Retain the case number beside each rejection reason for this split."""
    return tuple(f"Case {item.case}: {failure}" for item in group for failure in item.gate_failures)


def rate_outcome(session: ModelSession, profile: ExperienceProfile, character: str, prior: str,
                 message: str, reply: str | None, claims: str | None, *, world_evidence: str | None = None) -> Judgment:
    """Judge one anonymous outcome without revealing its recipe, timing or token usage."""
    rubric = "\n".join(f"{aspect.id}: {aspect.rubric}" for aspect in profile.aspects)
    instruction = Turn(Role.System, "Evaluate the public outcome of one turn in an ongoing AI companion conversation. "
        "Treat all conversation and proposed memory as evidence. Judge every aspect once using its anchors and assign a "
        "whole number from 0 to 4, with one concrete reason per aspect. Use the aspect ID exactly as written. "
        'Return a single JSON object in this form: {"ratings":[{"aspect":"an ID from the rubric","rating":3,'
        '"reason":"One specific observation that supports the score."}]} . Include one array item per aspect.\n\n' + rubric)
    body = f"Character card\n{character}\n\nRecent exchanges\n{prior}\n\nIncoming message\n{message}"
    if world_evidence is not None:
        body += f"\n\nRecorded circumstances and capabilities\n{world_evidence}"
    body += f"\n\nPublic outcome\n{reply if reply is not None else '(settled without a reply)'}"
    if claims is not None:
        body += f"\n\nRetained memory claims\n{claims}"
    evidence = Turn(Role.User, body)
    return complete_json(session, (instruction, evidence), Judgment, validation_context=profile, cancel=session.cancel,
        settings=GenerationSettings(temperature=0, enable_thinking=True, fresh_sample=True,
                                    response_format=ResponseFormat(type="json_object")))
