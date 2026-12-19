"""Workflow-owned output fields and the visible records each field may cite."""
from __future__ import annotations

from enum import StrEnum
from typing import Self, TYPE_CHECKING

from pydantic import BaseModel, ConfigDict, Field, model_validator

if TYPE_CHECKING:
    from pm.context_render.compiler.plan import BuiltPrompt


class Detail(StrEnum):
    Full = "full"
    Brief = "brief"
    Title = "title"


class PathKind(StrEnum):
    Field = "field"
    Items = "items"
    Keys = "keys"
    Values = "values"
    Branch = "branch"


class CitationSegment(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    kind: PathKind
    name: str | None = None
    branch: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def check_operands(self) -> Self:
        if (self.kind is PathKind.Field) != (self.name is not None):
            raise ValueError("Only a field segment takes a property name.")
        if (self.kind is PathKind.Branch) != (self.branch is not None):
            raise ValueError("Only a branch segment takes a union index.")
        return self


class CitationPath(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    grant: str
    segments: tuple[CitationSegment, ...] = Field(min_length=1)
    sources: tuple[str, ...] = ()
    record_types: tuple[str, ...] = ()
    allowed_details: tuple[Detail, ...] = (Detail.Full, Detail.Brief, Detail.Title)

    def authorized(self, prompt: BuiltPrompt) -> tuple[str, ...]:
        items = {item.key: item for item in prompt.semantic.occurrences}
        decisions = {decision.key: decision for decision in prompt.decisions}
        allowed_sources = set(self.sources)
        aliases: list[str] = []
        for target in prompt.citations.targets(self.grant):
            item = items[target.key]
            if allowed_sources and not allowed_sources.intersection((item.source, *item.membership)):
                continue
            if self.record_types and item.record_type not in self.record_types:
                continue
            if decisions[target.key].detail in self.allowed_details:
                aliases.append(target.display)
        return tuple(dict.fromkeys(aliases))
