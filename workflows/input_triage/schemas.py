"""Frozen classification inputs and durable receipts for early triage.

The host overview explains acceptance and publication ordering.
"""
from __future__ import annotations

import logging
from typing import Annotated
from pydantic import BaseModel, ConfigDict, Field, JsonValue, ValidationError, WithJsonSchema, field_validator
from datetime import datetime

from pm.memory.dependencies import SourceDependency
from pm.records.base import RecordScope
from workflows.entity_context.schemas import EntityClaimDraft, EntityContextKey, EntityContextProposal, EntityContextView, EntityExtractionDraft, EntityUpdateResult

from workflows.main_cognition.cycle_work import CycleRequest
from workflows.main_cognition.schemas import TriageResult, WorkflowOption


class InputSourcePayload(BaseModel):
    """The durable source identity carried by a user-input envelope."""

    knoxel_id: int = Field(strict=True, gt=0)


class TriageEvidence(BaseModel):
    """Exact source meanings and accepted commits supplied to classification."""

    model_config = ConfigDict(extra="forbid")
    record_fingerprints: dict[int, str]
    commit_ids: list[str]
    current_head_ids: list[int]


class EntityExtractionSource(BaseModel):
    """Frozen source bytes and clocks used to hydrate semantic model drafts."""

    dependency: SourceDependency
    content: str
    occurred_at_utc: datetime
    scope: RecordScope


class EntityExtractionFamily(BaseModel):
    """The actual parent and compact claims supplied for one subject family."""

    key: EntityContextKey
    parent_receipt_id: int | None
    context: EntityContextView


class EntityExtractionInput(BaseModel):
    """Host-owned provenance, kept outside the model's semantic answer contract."""

    model_config = ConfigDict(extra="forbid")
    source_ids: list[int]
    sources: list[EntityExtractionSource]
    families: list[EntityExtractionFamily]
    input_commit_ids: list[str]


class InputTriageAnswer(TriageResult):
    """One model call classifies input and proposes at most four entity claims."""

    # Validate optional claims independently after JSON repair. A malformed claim
    # must never cause the shared JSON repairer to discard a valid classification.
    entity_extraction: Annotated[EntityExtractionDraft, WithJsonSchema({})] = Field(default_factory=EntityExtractionDraft)

    @field_validator("entity_extraction", mode="before")
    @classmethod
    def read_optional_claims(cls, value: JsonValue | EntityExtractionDraft) -> EntityExtractionDraft:
        if isinstance(value, EntityExtractionDraft):
            return value
        if not isinstance(value, dict):
            logging.getLogger(__name__).warning("Omitting malformed optional triage extraction.")
            return EntityExtractionDraft()
        claims = value.get("claims", [])
        if not isinstance(claims, list) or len(claims) > 4:
            logging.getLogger(__name__).warning("Omitting extraction outside the four-claim budget.")
            return EntityExtractionDraft()
        accepted: list[EntityClaimDraft] = []
        for raw_claim in claims:
            try:
                accepted.append(EntityClaimDraft.model_validate(raw_claim))
            except ValidationError as error:
                logging.getLogger(__name__).warning("Omitting malformed optional triage claim: %s", error)
        return EntityExtractionDraft(claims=accepted)


class BodyRunTarget(BaseModel):
    run_id: str
    execution_epoch: int
    state: str


class InputTriageRequest(BaseModel):
    """A lightweight cycle view without retrieval, embeddings, or appraisal."""

    model_config = ConfigDict(extra="forbid")
    body_target: BodyRunTarget | None = None
    cycle: CycleRequest
    source_fingerprints: dict[int, str]
    guidance_tick: int | None
    evidence: TriageEvidence
    direct_workflows: list[WorkflowOption] = Field(default_factory=list[WorkflowOption])
    entity_extraction_input: EntityExtractionInput | None = None


class EarlyTriageAssessment(BaseModel):
    """One accepted classification and the evidence that its model observed.

    ``reconsideration_epoch`` advances only for a critical assessment. Main
    cognition acknowledges its sources in a later accepted cycle.
    """

    model_config = ConfigDict(extra="forbid")
    source_ids: list[int] = Field(min_length=1)
    source_fingerprints: dict[int, str]
    guidance_tick: int | None
    body_target: BodyRunTarget | None = None
    result: TriageResult
    evidence: TriageEvidence
    reconsideration_epoch: int = Field(default=0, ge=0)
    routine_task_action_ids: dict[int, int] = Field(default_factory=dict[int, int],  # pm-lint: allow PM004 -- action IDs indexed by source knoxel ID
        description="Input knoxel to the durable action committed for its explicit workflow request.")
    entity_proposals: list[EntityContextProposal] | None = None
    entity_outcomes: list[EntityUpdateResult] | None = None
