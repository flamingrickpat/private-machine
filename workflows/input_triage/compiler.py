"""Classify one frozen partner-input batch using the pinned prompt compiler.

Step into classify to inspect the binding, contract, compiler plan, complete
snapshot, fitted turns, citation grants, validator context and final proposal.
Only the InputTriage host accepts the resulting assessment into memory.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import logging
from pathlib import Path

from pydantic import ValidationError

from pm.utils.llm_validation import format_error
from pm.constants import Sampler
from pm.context_render.compiler import BuiltPrompt, ResolvedSpec, TaskContract
from pm.context_render.compiler_trace import SavedBuild
from pm.llm.completion import AnswerAttemptsExhausted
from pm.llm.generation import GenerationSettings
from pm.llm.http_client import RetryableCompletionError
from pm.llm.prompt_compiler import CompilerRuntime
from pm.llm.structured import ModelFormatError
from pm.records.conversation import ActionLimit, ConversationChange
from workflows.entity_context.schemas import EntityClaimDraft, EntityContextProposal, EntityExtractionDraft
from workflows.input_triage.entity_updates import hydrate_entity_extraction
from workflows.input_triage.projection import EVENT, EVIDENCE, TRIAGE_CONTRACT
from workflows.input_triage.inspection import traced_triage_snapshot
from workflows.input_triage.references import TriageReferences
from workflows.input_triage.schemas import (
    EarlyTriageAssessment, EntityExtractionInput, InputClassification, InputTriageAnswer, InputTriageRequest, TriageCompilationReceipt,
)
from workflows.main_cognition.phases.triage import TRIAGE_CONTEXT_WINDOW_TOKENS, retained_triage
from workflows.main_cognition.schemas import TriageResult


TRIAGE_SPEC = Path(__file__).with_name("compiler.yaml")


@dataclass(frozen=True, slots=True)
class ClassifiedInput:
    assessment: EarlyTriageAssessment
    prompt: BuiltPrompt
    rejection: str | None
    omitted_claims: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class TriageTarget:
    """The contract, response schema and character that identify a live triage deployment."""

    contract: TaskContract
    response_schema: type[InputClassification]
    ghost_id: str

    @classmethod
    def for_request(cls, request: InputTriageRequest) -> TriageTarget:
        ghost_id = str(request.cycle.self_entity_id) if request.cycle.self_entity_id is not None else "unidentified"
        if request.entity_extraction_input is None:
            contract = TRIAGE_CONTRACT.model_copy(update={"citation_fields": (EVENT, EVIDENCE)})  # pm-lint: allow PM005 -- classification-only contract
            return cls(contract, InputClassification, ghost_id)
        return cls(TRIAGE_CONTRACT, InputTriageAnswer, ghost_id)


def accepted_entity_proposals(extraction: EntityExtractionInput, draft: EntityExtractionDraft,
                              references: TriageReferences, omitted: list[str]) -> list[EntityContextProposal]:
    """Hydrate claims that cite only shown, authorized sources and exact family targets."""
    originals = {item.dependency.record_id: item.content for item in extraction.sources}
    accepted: list[EntityClaimDraft] = []
    for proposed in draft.claims:
        try:
            claim = references.resolve_claim(proposed)
            if claim.exact_quote is not None and not any(
                claim.exact_quote in originals[key] and any(claim.exact_quote in part for part in references.claim_parts[key])
                for key in claim.source_ids):
                raise ModelFormatError("The quote must occur in both the displayed source and its original.")
            hydrate_entity_extraction(extraction, EntityExtractionDraft(claims=[claim]), producer="immediate")
        except (ModelFormatError, ValidationError) as error:
            omitted.append(f"{proposed.claim_key}: {format_error(error)}")
            logging.getLogger(__name__).warning("Omitting unsupported triage claim: %s", omitted[-1])
            continue
        accepted.append(claim)
    return hydrate_entity_extraction(extraction, EntityExtractionDraft(claims=accepted), producer="immediate")


@dataclass(slots=True)
class InputTriageCompiler:
    runtime: CompilerRuntime

    def classify(self, request: InputTriageRequest, spec: ResolvedSpec | None = None, *,
                 fresh_sample: bool = False, seed: int | None = None,
                 experiment_generation: GenerationSettings | None = None,
                 recorded: SavedBuild | None = None,
                 use_study_limits: bool = False) -> ClassifiedInput:
        """Run production or a named candidate on the same captured workload and validators."""
        generation = GenerationSettings(temperature=Sampler.TempInstruct, enable_thinking=True, fresh_sample=fresh_sample)
        if experiment_generation is not None:
            if spec is None:
                raise ValueError("An experimental sampler requires an explicit candidate recipe.")
            generation = experiment_generation.for_request(fresh_sample=True)
        extraction = request.entity_extraction_input
        target = TriageTarget.for_request(request)
        if recorded is not None and spec is None:
            raise ValueError("Recorded preparation requires an explicit study candidate.")
        if use_study_limits and spec is None:
            raise ValueError("Study limits require an explicit triage candidate.")
        context_cap = None if use_study_limits else TRIAGE_CONTEXT_WINDOW_TOKENS
        binding = self.runtime.bind(target.contract.prompt_id, target.response_schema, generation, seed=seed, context_cap=context_cap)
        if spec is None:
            plan = self.runtime.pin(target.contract, ResolvedSpec.load(TRIAGE_SPEC), binding, target.ghost_id)
        else:
            plan = self.runtime.candidate_plan(target.contract, spec, binding)

        snapshot = traced_triage_snapshot(self.runtime.store, request, plan.spec)
        built = self.runtime.build(plan, snapshot, recorded=recorded)
        self.runtime.record_input(built, request)
        current_ids = tuple(item.knoxel_id for item in request.cycle.stimuli)
        references = TriageReferences.from_prompt(request, built)
        validation = references.validation(request)
        rejected_answer: str | None = None
        omitted_claims: list[str] = []
        proposals: list[EntityContextProposal] | None = None
        conversation_changes: tuple[ConversationChange, ...] = ()
        action_limits: tuple[ActionLimit, ...] = ()
        thinking_repairs = self.runtime.session.model.connection.io.max_attempts_before_disable_thinking
        result: TriageResult
        try:
            if extraction is None:
                answer = self.runtime.complete(built, InputClassification, validation, include_failed_output=True,
                    max_attempts_before_disable_thinking=thinking_repairs)
            else:
                answer = self.runtime.complete(built, InputTriageAnswer, validation, include_failed_output=True,
                    max_attempts_before_disable_thinking=thinking_repairs)
                omitted_claims.extend(validation.malformed_claims)
                proposals = accepted_entity_proposals(extraction, answer.entity_extraction, references, omitted_claims)
            conversation_changes = references.resolve_conversation(answer, validation, request)
            action_limits = references.resolve_action_limits(answer, validation, request)
            result = answer
        except AnswerAttemptsExhausted as error:
            diagnostic = format_error(error)
            if validation.conversations:
                # The category-only fallback has no permission information. Keep
                # the intake fence until the host's cancellable retry succeeds.
                raise RetryableCompletionError(
                    f"Cannot establish action limits for {current_ids} in build {built.build_id}: {diagnostic}") from error
            rejected_answer = f"{diagnostic}\n\n{error.raw_answer}"
            logging.getLogger(__name__).warning("Triage classification exhausted its validation budget: %s", diagnostic)
            result = retained_triage(error.samples, validation)
            proposals = [] if extraction is not None else None
        classification = references.resolve_items(result)
        attempt_id = self.runtime.last_attempt_id
        if attempt_id is None:
            raise RuntimeError(f"No inference attempt was recorded for classification {built.build_id}.")
        remaining = self.runtime.remaining_seconds()
        deadline = datetime.now(timezone.utc) + timedelta(seconds=remaining) if remaining is not None else None
        compilation = TriageCompilationReceipt(build_id=built.build_id, snapshot_id=built.snapshot_id, acceptance_deadline_utc=deadline,
            attempt_id=attempt_id, retained_after_rejection=rejected_answer is not None, omitted_claims=tuple(omitted_claims))
        assessment = EarlyTriageAssessment(source_ids=list(current_ids), source_fingerprints=request.source_fingerprints,
            guidance_tick=request.guidance_tick, result=classification, evidence=request.evidence, body_target=request.body_target,
            allow_idle_status=request.allow_idle_status,
            reminded_source_id=request.pending_report_id if classification.items[0].body_operation == "reminder" else None,
            entity_proposals=proposals, compilation=compilation, conversation_changes=conversation_changes,
            action_limits=action_limits)
        return ClassifiedInput(assessment, built, rejected_answer, tuple(omitted_claims))
