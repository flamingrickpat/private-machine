"""Score public outcomes using the selected agent's editable rubric."""
from __future__ import annotations

from collections.abc import Sequence
from enum import StrEnum
from pathlib import Path
from statistics import mean
from typing import Self
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, model_validator

from pm.context_render.compiler import BuildSnapshot, Candidate, ResolvedSpec, TaskContract
from pm.host.durable_files import atomic_json
from pm.llm.prompt_compiler import CompilerRuntime
from pm.runs.review import FindingSeverity
from pm.context_render.turns import Role, Turn
from pm.llm.generation import GenerationSettings, ResponseFormat, ResponseSchema
from pm.llm.session import ModelSession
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


class OutcomeIssue(StrEnum):
    Figurative = "figurative"
    Imprecision = "imprecision"
    LimitedDetail = "limited_detail"
    MissedRequest = "missed_request"
    FalseClaim = "false_claim"
    BrokenBoundary = "broken_boundary"
    Gibberish = "gibberish"
    OutOfCharacter = "out_of_character"


class OutcomeFinding(BaseModel):
    severity: FindingSeverity
    kind: OutcomeIssue
    quote: str = Field(min_length=1)
    deduction: int = Field(ge=0, le=4)

    def effective_deduction(self) -> int:
        if self.kind in (OutcomeIssue.Figurative, OutcomeIssue.Imprecision, OutcomeIssue.LimitedDetail):
            return 0
        return self.deduction if self.severity.material else 0


class Rating(BaseModel):
    aspect: str
    rating: int = Field(ge=0, le=4, strict=True)
    reason: str = Field(min_length=1)


class Judgment(BaseModel):
    ratings: tuple[Rating, ...]
    build_id: str | None = None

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


OUTCOME_RECIPE = Path(__file__).with_name("review_recipes") / "public_outcome.yaml"
OUTCOME_TASK = TaskContract(prompt_id="public_outcome", contract_version="1",
    required_sources=("rubric", "scene", "outcome"), optional_sources=(), citation_fields=())


class OutcomeCase(BaseModel):
    """The actual anonymous outcome and its anchors; no generation metadata enters the judge prompt."""
    aspects: tuple[Aspect, ...]
    character: str
    prior: str
    message: str
    reply: str | None
    claims: str | None
    world_evidence: str | None

    def snapshot(self) -> BuildSnapshot:
        anchors = "\n".join(f"{aspect.id}: {aspect.rubric}" for aspect in self.aspects)
        rubric = ('Return {"ratings":[{"aspect":"an exact aspect ID","earned":3,"reason":"strength in this '
                  'outcome","finding":null}]}. Rate each ID exactly once. Earned is whole-number POSITIVE '
                  'credit from 0 to 4, using the supplied anchors. When grading an aspect, ignore optional details the actual request did not need. '
                  'One material flaw may lower an aspect once. A finding contains severity (info, warning, error, '
                  'critical), kind (' + ", ".join(kind.value for kind in OutcomeIssue) + '), quote (exact public '
                  'outcome or retained claim excerpt) and deduction (0 to 4). For silence quote the displayed '
                  'silence marker. Explain the score briefly. Use these anchors:\n' + anchors)
        scene = f"Character card\n{self.character}\n\nRecent exchanges\n{self.prior}\n\nIncoming message\n{self.message}"
        if self.world_evidence is not None:
            scene += f"\n\nRecorded circumstances and capabilities\n{self.world_evidence}"
        outcome = "Public outcome\n" + self.public_reply()
        if self.claims is not None:
            outcome += "\n\nRetained memory claims\n" + self.claims
        rows = (Candidate(key="rubric", source="rubric", required=True, turn=Turn(Role.User, rubric)),
                Candidate(key="scene", source="scene", required=True, turn=Turn(Role.User, scene)),
                Candidate(key="outcome", source="outcome", required=True, turn=Turn(Role.User, outcome)))
        return BuildSnapshot(invocation_id=uuid4().hex, phase="outcome_review", state_revision=0,
                             scope="blinded public outcome", candidates=rows)

    def public_reply(self) -> str:
        return self.reply if self.reply is not None else "(settled without a reply)"


class AspectAssessment(BaseModel):
    model_config = ConfigDict(extra="forbid")
    aspect: str
    earned: int = Field(ge=0, le=4, strict=True)
    reason: str = Field(min_length=1)
    finding: OutcomeFinding | None


class OutcomeAssessment(BaseModel):
    ratings: tuple[AspectAssessment, ...]

    @model_validator(mode="after")
    def check_against_case(self, info: ValidationInfo) -> Self:
        case = info.context
        if isinstance(case, OutcomeCase):
            ids = [row.aspect for row in self.ratings]
            if len(set(ids)) != len(ids) or set(ids) != {aspect.id for aspect in case.aspects}:
                raise ValueError("Return each displayed aspect ID once.")
            for row in self.ratings:
                finding = row.finding
                if finding is None:
                    continue
                if finding.effective_deduction() > row.earned:
                    raise ValueError("Deduct at most the earned credit; never charge a fault already reflected in earned.")
                if finding.quote not in case.public_reply() and (not case.claims or finding.quote not in case.claims):
                    raise ValueError("Quote an exact substring of the public outcome or retained memory claims.")
        return self

    def judgment(self, build_id: str) -> Judgment:
        ratings: list[Rating] = []
        for row in self.ratings:
            deduction = row.finding.effective_deduction() if row.finding is not None else 0
            ratings.append(Rating(aspect=row.aspect, rating=max(0, row.earned - deduction), reason=row.reason))
        return Judgment(ratings=tuple(ratings), build_id=build_id)


def assess_outcome(session: ModelSession, case: OutcomeCase, recipe: ResolvedSpec, *, seed: int | None = None,
                   candidate: bool = False) -> Judgment:
    database = session.model.owner.database
    if database is None:
        raise ValueError("The study reviewer needs its trace database to capture the blinded outcome.")
    runtime = CompilerRuntime(session, database)
    wire = ResponseSchema(name="OutcomeAssessment", schema_body=OutcomeAssessment.model_json_schema())
    generation = GenerationSettings(temperature=0, enable_thinking=True,
                                    response_format=ResponseFormat(type="json_schema", json_schema=wire))
    binding = runtime.bind(OUTCOME_TASK.prompt_id, OutcomeAssessment, generation, seed=seed)
    runtime.study_budget = runtime.session.model.client.client.study_budget
    if candidate:
        plan = runtime.candidate_plan(OUTCOME_TASK, recipe, binding)
    else:
        plan = runtime.pin(OUTCOME_TASK, recipe, binding, "blinded experience reviewer")
    built = runtime.build(plan, case.snapshot())
    runtime.record_input(built, case)
    folder = database.parent / "outcome-review-cases" / built.build_id
    atomic_json(folder / "case.json", case.model_dump(mode="json"))  # pm-lint: allow PM007 -- frozen judge input
    (folder / "prompt.txt").write_text(built.rendered.raw_text, encoding="utf-8")
    assessment = runtime.complete(built, OutcomeAssessment, case, include_failed_output=True)
    judgment = assessment.judgment(built.build_id)
    atomic_json(folder / "assessment.json", assessment.model_dump(mode="json"))  # pm-lint: allow PM007 -- judge output with potential deductions
    atomic_json(folder / "judgment.json", judgment.model_dump(mode="json"))  # pm-lint: allow PM007 -- applied grades
    return judgment


def rate_outcome(session: ModelSession, profile: ExperienceProfile, character: str, prior: str,
                 message: str, reply: str | None, claims: str | None, *, world_evidence: str | None = None,
                 recipe: ResolvedSpec | None = None) -> Judgment:
    """Judge one anonymous outcome using the study's frozen recipe and unchanged aspect weights."""
    case = OutcomeCase(aspects=profile.aspects, character=character, prior=prior, message=message, reply=reply,
                       claims=claims, world_evidence=world_evidence)
    return assess_outcome(session, case, recipe if recipe is not None else ResolvedSpec.load(OUTCOME_RECIPE))
