from __future__ import annotations

from typing import Self
from pydantic import BaseModel, ValidationInfo, model_validator

from workflows.main_cognition.schemas import CodeletRatings, GoalsResult, StructureRatings


class StructureRatingCheck(BaseModel):
    labels: tuple[str, ...]


class CheckedStructureRatings(StructureRatings):
    @model_validator(mode="after")
    def check_labels(self, info: ValidationInfo) -> Self:
        check = info.context
        if not isinstance(check, StructureRatingCheck):
            raise TypeError("Attention ratings require StructureRatingCheck.")
        if sorted(item.structure for item in self.ratings) != sorted(check.labels):
            raise ValueError(f"Rate each label exactly once: {', '.join(check.labels)}.")
        return self


class CodeletRatingCheck(BaseModel):
    names: frozenset[str]


class CheckedCodeletRatings(CodeletRatings):
    @model_validator(mode="after")
    def check_names(self, info: ValidationInfo) -> Self:
        check = info.context
        if not isinstance(check, CodeletRatingCheck):
            raise TypeError("Codelet ratings require CodeletRatingCheck.")
        self.ratings = {name: rating for name, rating in self.ratings.items() if name in check.names}
        return self


class CheckedGoals(GoalsResult):
    @model_validator(mode="after")
    def check_changes(self) -> Self:
        allowed = ("retain", "add", "complete", "reprioritize", "defer", "refuse")
        for change in self.changes:
            if change.change not in allowed:
                raise ValueError(f"Goal change {change.change!r} is not allowed. Use one of: {', '.join(allowed)}.")
        return self
