"""Frozen classification inputs and durable receipts for early triage.

The host overview explains acceptance and publication ordering.
"""
from __future__ import annotations

import logging
from typing import Annotated, Literal, Self
from pydantic import BaseModel, ConfigDict, Field, JsonValue, TypeAdapter, ValidationError, ValidationInfo, WithJsonSchema, field_validator, model_validator
from datetime import datetime

from pm.utils.llm_validation import format_error
from pm.context_render.compiler.records import ReadGrant, RecordEnvelope
from pm.context_render.provenance import RuleReturn
from pm.memory.dependencies import SourceDependency
from pm.records.base import RecordScope
from pm.records.conversation import (
    MATTER_TOPIC_CHARACTERS, ActionEffect, ActionLimit, ConversationAction, ConversationChange, ConversationContext,
)
from workflows.entity_context.schemas import EntityClaimDraft, EntityContextKey, EntityContextProposal, EntityContextView, EntityExtractionDraft, EntityUpdateResult

from workflows.main_cognition.cycle_work import CycleRequest
from workflows.main_cognition.schemas import TriageCheck, TriageResult, WorkflowOption


class InputSourcePayload(BaseModel):
    """The durable source identity carried by a user-input envelope."""

    knoxel_id: int = Field(strict=True, gt=0)


class TriageEvidence(BaseModel):
    """Exact source meanings and accepted commits supplied to classification."""

    model_config = ConfigDict(extra="forbid")
    record_fingerprints: dict[int, str]  # pm-lint: allow PM004 -- captured record fingerprints by knoxel ID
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


class ConversationDraft(BaseModel):
    """Local event and question references supplied by the classifier."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    knoxel_id: int = Field(strict=True)
    action: ConversationAction
    target: str | None = None
    topic: str | None = Field(default=None, max_length=MATTER_TOPIC_CHARACTERS)


class ActionLimitDraft(BaseModel):
    """A partner instruction, grounded in the event and any earlier protected lines."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    knoxel_id: int = Field(strict=True, description="Displayed current event number.")
    effect: ActionEffect
    topic: str = Field(default="", max_length=MATTER_TOPIC_CHARACTERS,
                       description="Specific subject. Empty for a blanket restriction or a release.")
    quote: str = Field(min_length=1, description="Exact current clause imposing or lifting this restriction.")
    evidence_ids: list[int] = Field(default_factory=list[int], description="Earlier partner lines being protected.")
    release: str | None = Field(default=None, description="One displayed L reference only for explicit new permission.")


class InputTriageCheck(TriageCheck):
    """Authority to cite a visible record in the frame of a particular event."""

    record_scopes: dict[int, RecordScope] = Field(default_factory=dict[int, RecordScope])  # pm-lint: allow PM004 -- captured scopes by record ID
    shown_input_parts: dict[int, list[str]]  # pm-lint: allow PM004 -- each independently displayed source passage by event alias
    allow_idle_status: bool = False
    allow_report_reminder: bool = False
    malformed_claims: list[str] = Field(default_factory=list[str])
    conversations: dict[int, ConversationContext] = Field(default_factory=dict[int, ConversationContext])  # pm-lint: allow PM004 -- captured conversation by event reference
    question_ids: dict[str, int] = Field(default_factory=dict[str, int])  # pm-lint: allow PM004 -- opening record by displayed question reference
    limit_targets: dict[str, ActionLimit] = Field(default_factory=dict[str, ActionLimit])  # pm-lint: allow PM004 -- displayed L references
    partner_lines: dict[int, frozenset[int]] = Field(default_factory=dict[int, frozenset[int]])  # pm-lint: allow PM004 -- earlier partner evidence aliases by event


class InputClassification(TriageResult):
    """Enforce the early-input contract at the model-response boundary."""

    conversation_changes: list[ConversationDraft] = Field(default_factory=list[ConversationDraft])
    action_limits: list[ActionLimitDraft] = Field(default_factory=list[ActionLimitDraft])

    def check_limits(self, check: InputTriageCheck) -> None:
        """Only this speaker's current words can change their limits in this frame."""
        if check.conversations and "action_limits" not in self.model_fields_set:
            raise ValueError("Supply action_limits alongside items. Use [] if the speaker changed no permissions.")
        changed: set[tuple[int, ActionEffect, str]] = set()
        releases: set[str] = set()
        for draft in self.action_limits:
            alias = draft.knoxel_id
            conversation = check.conversations.get(alias)
            if conversation is None:
                raise ValueError(f"No conversation was offered for limit event {alias}.")
            if draft.quote not in check.original_inputs[alias] or not any(
                    draft.quote in part for part in check.shown_input_parts[alias]):
                raise ValueError(f"Quote the permission change verbatim from current event {alias}.")
            if draft.release is not None:
                prior = check.limit_targets.get(draft.release)
                if prior is None or prior not in conversation.action_limits or prior.effect != draft.effect:
                    raise ValueError("Release only a displayed L reference for this speaker, effect and reality.")
                if draft.release in releases:
                    raise ValueError(f"Release {draft.release} only once.")
                releases.add(draft.release)
                continue
            if not check.partner_lines[alias].issuperset(draft.evidence_ids):
                raise ValueError(f"Limit evidence must cite earlier words from this speaker: {sorted(check.partner_lines[alias])}.")
            key = (alias, draft.effect, draft.topic)
            if key in changed:
                raise ValueError("Specify each action limit only once per event.")
            changed.add(key)

    @model_validator(mode="after")
    def check_grants(self, info: ValidationInfo) -> Self:
        if info.context is None:
            return self
        if not isinstance(info.context, InputTriageCheck):
            raise TypeError("Input classification requires InputTriageCheck.")
        check = info.context
        self.check_limits(check)
        categories = {item.knoxel_id: item.category for item in self.items}
        changed: set[tuple[int, str]] = set()
        for draft in self.conversation_changes:
            conversation = check.conversations.get(draft.knoxel_id)
            if conversation is None:
                raise ValueError(f"No conversation was offered for event {draft.knoxel_id}.")
            if draft.action in ("open", "quiet", "resume"):
                if draft.target is not None:
                    raise ValueError(f"{draft.action} needs no target. Only use Q references for earlier questions.")
                target = "new" if draft.action == "open" else "boundary"
            else:
                if draft.target is None or check.question_ids.get(draft.target) not in conversation.matters:
                    raise ValueError("Choose only a displayed Q reference for this speaker and reality.")
                target = draft.target
            if (draft.knoxel_id, target) in changed:
                raise ValueError(f"Give one change for {target} in event {draft.knoxel_id}.")
            changed.add((draft.knoxel_id, target))
            if draft.action == "open" and not draft.topic:
                raise ValueError("A newly opened question needs a short topic.")
            if draft.action == "quiet" and categories[draft.knoxel_id] != "Critical":
                raise ValueError("An explicit request to stop speaking requires Critical. Permission to wait is defer.")
        for item in self.items:
            if not (0 <= item.urgency <= 1 and 0 <= item.relevance <= 1):
                raise ValueError("Urgency and relevance must each be between 0 and 1.")
            if item.body_operation == "reminder":
                if not check.allow_report_reminder:
                    raise ValueError("Use reminder only for the offered pending body report.")
            elif (item.body_operation is not None and not check.classify_body_operation
                  and not (item.body_operation == "status" and check.allow_idle_status)):
                raise ValueError("No body run is available to control. Use null or an offered read-only status.")
            if item.workflow_task is not None:
                for clause in item.workflow_task.constraints:
                    if not any(clause in part for part in check.shown_input_parts[item.knoxel_id]):
                        raise ValueError("A workflow constraint must quote one displayed passage of the current input.")
            if item.knoxel_id in check.record_scopes:
                scope = check.record_scopes[item.knoxel_id]
                for evidence_id in item.evidence_ids:
                    if check.record_scopes.get(evidence_id) != scope:
                        raise ValueError(f"Evidence {evidence_id} is outside the frame of input {item.knoxel_id}.")
        return self


class InputTriageAnswer(InputClassification):
    """One model call classifies input and proposes at most four entity claims."""

    # A rejected optional claim cannot discard a valid classification. Its
    # explanation travels with the accepted proposal and trace.
    entity_extraction: Annotated[EntityExtractionDraft, WithJsonSchema({})] = Field(
        default_factory=EntityExtractionDraft, validate_default=True)

    @field_validator("entity_extraction", mode="before")
    @classmethod
    def read_optional_claims(cls, value: JsonValue | EntityExtractionDraft, info: ValidationInfo) -> EntityExtractionDraft:
        diagnostics: list[str] = []
        if isinstance(info.context, InputTriageCheck):
            diagnostics = info.context.malformed_claims
            diagnostics.clear()
        if isinstance(value, EntityExtractionDraft):
            return value
        if not isinstance(value, dict):
            diagnostics.append("Optional claim extraction is not an object.")
            logging.getLogger(__name__).warning(diagnostics[-1])
            return EntityExtractionDraft()
        claims = value.get("claims", [])
        if not isinstance(claims, list) or len(claims) > 4:
            diagnostics.append("Optional claim extraction requires a list of at most four claims.")
            logging.getLogger(__name__).warning(diagnostics[-1])
            return EntityExtractionDraft()
        accepted: list[EntityClaimDraft] = []
        decoder: TypeAdapter[JsonValue] = TypeAdapter(JsonValue)
        for index, raw_claim in enumerate(claims):
            try:
                encoded = decoder.dump_json(raw_claim)
                accepted.append(EntityClaimDraft.model_validate_json(encoded, strict=True))
            except ValidationError as error:
                diagnostics.append(f"Optional claim {index + 1}: {format_error(error)}")
                logging.getLogger(__name__).warning(diagnostics[-1])
        return EntityExtractionDraft(claims=accepted)


class BodyRunTarget(BaseModel):
    run_id: str
    execution_epoch: int
    state: str


class TriageSource(BaseModel):
    """Provenance of a record offered to the compiler by the frozen host view."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    dependency: SourceDependency
    scope: RecordScope
    evidence_role: str
    record_type: str | None = None
    envelope: RecordEnvelope | None = None
    time_provenance: Literal["record_world_time", "seed_record_time"] = "record_world_time"


class InputTriageRequest(BaseModel):
    """A lightweight cycle view without retrieval, embeddings, or appraisal."""

    model_config = ConfigDict(extra="forbid")
    renderer_returns: tuple[RuleReturn, ...] = ()
    tracing_warning: str = ""
    body_target: BodyRunTarget | None = None
    allow_idle_status: bool = False
    pending_report_id: int | None = None
    cycle: CycleRequest
    source_fingerprints: dict[int, str]  # pm-lint: allow PM004 -- original input fingerprints by knoxel ID
    guidance_tick: int | None
    evidence: TriageEvidence
    compiler_sources: tuple[TriageSource, ...] = ()
    compiler_grant: ReadGrant | None = None
    direct_workflows: list[WorkflowOption] = Field(default_factory=list[WorkflowOption])
    entity_extraction_input: EntityExtractionInput | None = None


class TriageCompilationReceipt(BaseModel):
    """Link the accepted assessment to the model attempt and its exact compiler trace."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    build_id: str
    snapshot_id: str
    attempt_id: str
    retained_after_rejection: bool
    omitted_claims: tuple[str, ...]
    acceptance_deadline_utc: datetime | None = None

    def check_deadline(self, now_utc: datetime) -> None:
        if self.acceptance_deadline_utc is not None and now_utc >= self.acceptance_deadline_utc:
            raise TimeoutError(f"Triage build {self.build_id} reached its acceptance deadline {self.acceptance_deadline_utc}.")


class EarlyTriageAssessment(BaseModel):
    """One accepted classification and the evidence that its model observed.

    ``reconsideration_epoch`` advances only for a critical assessment. Main
    cognition acknowledges its sources in a later accepted cycle.
    """

    model_config = ConfigDict(extra="forbid")
    source_ids: list[int] = Field(min_length=1)
    source_fingerprints: dict[int, str]  # pm-lint: allow PM004 -- accepted input fingerprints by knoxel ID
    guidance_tick: int | None
    body_target: BodyRunTarget | None = None
    allow_idle_status: bool = False
    reminded_source_id: int | None = None
    result: TriageResult
    conversation_changes: tuple[ConversationChange, ...] = ()
    action_limits: tuple[ActionLimit, ...] = ()
    evidence: TriageEvidence
    reconsideration_epoch: int = Field(default=0, ge=0)
    routine_task_action_ids: dict[int, int] = Field(default_factory=dict[int, int],  # pm-lint: allow PM004 -- action IDs indexed by source knoxel ID
        description="Input knoxel to the durable action committed for its explicit workflow request.")
    entity_proposals: list[EntityContextProposal] | None = None
    entity_outcomes: list[EntityUpdateResult] | None = None
    compilation: TriageCompilationReceipt | None = None
