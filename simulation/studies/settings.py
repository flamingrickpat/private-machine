"""One settings contract for the CLI, the prompt inspector and persisted study manifests."""
from __future__ import annotations

from dataclasses import dataclass
from math import ceil
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field

type Depth = Literal["fast", "balanced", "deep"]
type Coverage = Literal["off", "finalists", "all"]


class OptimizationSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    mode: Literal["personal", "research"] = "personal"
    research_variant: int | None = Field(default=None, ge=1)
    evaluation: Depth = "balanced"
    max_concurrent_agent_optimizers: int = Field(default=8, ge=1, description="Concurrent roles sharing this home.")
    max_concurrent_cases: int = Field(default=16, ge=1, description="Shared workers across all roles.")
    min_replay_cases_for_optimization: int = Field(default=12, ge=1)
    gepa: bool = True
    swarm: bool = True
    max_cases: int = Field(default=24, ge=1)
    history_days: int = Field(default=28, ge=0)
    holdout_fraction: float = Field(default=0.20, gt=0, lt=1)
    max_minutes: float = Field(default=30, gt=0)
    max_posts: int | None = Field(default=None, ge=1)
    rounds: int = Field(default=1, ge=1, le=20)
    context_trials: int = Field(default=3, ge=0, le=5)
    evidence: Literal["off", "disputed", "all"] = "disputed"
    downstream: Coverage = "finalists"
    order_check: Coverage = "finalists"
    repeats: int = Field(default=1, ge=1)
    finalist_repeats: int = Field(default=2, ge=1)
    controls_percent: int = Field(default=10, ge=0, le=100)
    legacy_sample_percent: int = Field(default=10, ge=0, le=100)
    tie_margin: float = Field(default=0.05, ge=0, lt=1)
    minimum_confirmation_groups: int = Field(default=3, ge=1)
    minimum_coverage: float = Field(default=0.75, gt=0, le=1)
    reviewer_model: str | None = Field(default=None, min_length=1)
    proposer_model: str | None = Field(default=None, min_length=1)

    @classmethod
    def preset(cls, name: Depth) -> Self:
        """Expand shorthand before applying explicit operator arguments."""
        if name == "fast":
            return cls(evaluation=name, context_trials=1, evidence="off", downstream="off",
                       order_check="off", finalist_repeats=1, controls_percent=5, legacy_sample_percent=0)
        if name == "deep":
            return cls(evaluation=name, max_cases=80, rounds=3, context_trials=5, evidence="all",
                       downstream="all", order_check="all", repeats=2, finalist_repeats=3,
                       controls_percent=20, legacy_sample_percent=25)
        return cls(evaluation=name)

    @property
    def search_rounds(self) -> int:
        return self.rounds if self.research_variant is None else 0

    @property
    def candidate_limit(self) -> int:
        """Include distinct deployed, source, authored, retrieval and alternative recipes."""
        if self.research_variant is not None:
            return 2
        return 5 + self.rounds * (self.context_trials + int(self.gepa) + int(self.swarm))

    def estimate(self, development: int, confirmation: int, *, editable: bool, contextual: bool,
                 deterministic: bool, authored: int) -> Estimate:
        """Logical work before duplicate elimination, transport retries, repairs or guest tool loops."""
        swarm = int(editable and self.swarm and self.search_rounds > 0)
        gepa = int(editable and self.gepa and self.search_rounds > 0)
        candidates = authored + self.search_rounds * (swarm + gepa + (self.context_trials if contextual else 0))
        if self.research_variant is not None:
            candidates = 2
        draws = development * self.repeats
        final = confirmation * self.finalist_repeats
        pairs = draws * (candidates - 1) + final
        reverse = pairs if self.order_check == "all" else final if self.order_check == "finalists" else 0
        generations = draws * candidates + 2 * final
        consumers = generations if self.downstream == "all" else 2 * final if self.downstream == "finalists" else 0
        reviews = pairs + reverse + ceil(self.legacy_sample_percent * generations / 100)
        controls = ceil(self.controls_percent * development / 100)
        # One development observation per control case is shared with candidate comparisons.
        if self.downstream == "finalists":
            consumers += controls
        # Damage, repair and paraphrase each need an edit, verification and one or two blind votes.
        reviews += controls * (1 + int(self.downstream != "off")) * (9 + 3 * int(self.order_check != "off"))
        if swarm or gepa:
            reviews += development
        return Estimate(candidates, 0 if deterministic else generations, reviews,
                        (4 * swarm + gepa) * self.search_rounds, consumers, final)


@dataclass(frozen=True, slots=True)
class Estimate:
    candidates: int
    generations: int
    reviews: int
    proposals: int
    consumers: int
    confirmation_pairs: int

    @property
    def requests(self) -> int:
        return self.generations + self.proposals + self.reviews
