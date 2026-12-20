"""Declarative step inputs and retry policy in a version-two compiler specification."""
from __future__ import annotations

from enum import StrEnum
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, RootModel

from pm.context_render.compiler.citation_paths import CitationPath
from pm.context_render.turns import Role
from pm.llm.generation import GenerationSettings


class StepRecord(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", populate_by_name=True)


class ContractOutput(StepRecord):
    source: Literal["task_contract"] = Field(validation_alias="from", serialization_alias="from")


class OutputMode(StrEnum):
    Text = "text"
    ValidatedJson = "validated_json"
    ProviderSchema = "provider_schema"


class StepIdentity(StepRecord):
    """Compatibility of one workflow-owned output and its permitted request settings."""

    name: str
    mode: OutputMode
    schema_hash: str
    grant_hashes: tuple[str, ...]
    grants: tuple[CitationPath, ...] = ()
    generation: GenerationSettings | None


class StepSegment(StepRecord):
    reuse: Literal["call"] = "call"
    text: str


class StepMessage(StepRecord):
    role: Role
    segments: tuple[StepSegment, ...] = Field(min_length=1)


class StepAppend(StepRecord):
    message: StepMessage


class StepDeclaration(StepRecord):
    name: str = Field(min_length=1)
    output: ContractOutput
    append: tuple[StepAppend, ...] = ()
    generation: GenerationSettings | None = None


class ChainRetryPolicy(StepRecord):
    max_attempts: int | None = Field(default=None, gt=0)
    max_elapsed_seconds: float | None = Field(default=None, gt=0)
    max_total_attempts: int | None = Field(default=None, gt=0)
    include_failed_output: bool = False
    diagnostic_policy: Literal["contract"] = "contract"


class TextStepOutput(RootModel[str]):
    """Unmodified provider text from a declared plain-text step."""

    root: str = Field(min_length=1, pattern=r"\S")
