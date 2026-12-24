"""Classify unassessed cycle events. Early accepted partner triage bypasses this call.

Only displayed E labels need classification. The host resolves displayed E/H
citations, assigns durable IDs, and leaves routing to its existing owners.
"""
from __future__ import annotations

from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError, ValidationInfo, model_validator

from pm.constants import CODELET_BUDGET_DEFAULT, CODELET_BUDGET_MAX
from pm.context_render.compiler import ResolvedSpec
from pm.llm.completion import AnswerAttemptsExhausted
from pm.llm.generation import GenerationSettings, ResponseFormat
from pm.llm.prompt_compiler import CompilerRuntime
from pm.llm.structured import JsonOutputError, extract_json
from workflows.main_cognition.phases.selection_input import CycleDecisionInput, EVENT_TRIAGE, RECIPES
from workflows.main_cognition.schemas import TriageItem, TriageResult

SPEC = RECIPES / "event_triage.yaml"
RULES = (f"Return JSON with items and codelet_budget (integer 1 to {CODELET_BUDGET_MAX}). "
         "Every event reaches main cognition. Set the shared budget for the most demanding event. "
         f"Use one or two codelets for background noise, about {CODELET_BUDGET_DEFAULT} for ordinary changes "
         "and more for uncertainty, commitments or conflicting aims. "
         "Each new E label needs exactly one item. Give event (its E label), category (Insignificant, "
         "Moderate, Significant, or Critical), input_kind, urgency and relevance (0..1), reasoning "
         "(one short sentence), and evidence (zero or more distinct E or H labels actually shown). "
         "Background record numbers cannot be cited. Inputs are already attributed. Do not propose actions.")


class EventGrant(BaseModel):
    events: dict[str, int]  # pm-lint: allow PM004 -- current batch E labels to event IDs
    citations: dict[str, int]  # pm-lint: allow PM004 -- displayed E and H labels to authorized record IDs


class EventRating(BaseModel):
    model_config = ConfigDict(extra="forbid")
    event: str
    category: Literal["Insignificant", "Moderate", "Significant", "Critical"]
    input_kind: str
    urgency: float = Field(ge=0, le=1)
    relevance: float = Field(ge=0, le=1)
    reasoning: str
    evidence: list[str]

    def resolve(self, grant: EventGrant) -> TriageItem:
        return TriageItem(knoxel_id=grant.events[self.event], category=self.category, input_kind=self.input_kind,
            urgency=self.urgency, relevance=self.relevance, reasoning=self.reasoning,
            evidence_ids=[grant.citations[label] for label in self.evidence])


class EventRatings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    items: list[EventRating]
    codelet_budget: int = Field(ge=1, le=CODELET_BUDGET_MAX)

    @model_validator(mode="after")
    def check_batch(self, info: ValidationInfo) -> Self:
        grant = info.context
        if not isinstance(grant, EventGrant):
            raise TypeError("Cycle triage requires a fitted event grant.")
        labels = [row.event for row in self.items]
        if len(set(labels)) != len(labels) or set(labels) != grant.events.keys():
            raise ValueError(f"Classify exactly these event labels once each: {list(grant.events)}.")
        for row in self.items:
            if len(set(row.evidence)) != len(row.evidence) or not set(row.evidence) <= grant.citations.keys():
                raise ValueError(f"For {row.event} cite distinct displayed labels from {list(grant.citations)}, or [].")
        return self


class EventAssessment(BaseModel):
    build_id: str
    result: TriageResult
    exhaustion: str | None = None


def classify_events(runtime: CompilerRuntime, request: CycleDecisionInput,
                    recipe: ResolvedSpec | None = None, *, seed: int | None = None) -> EventAssessment:
    settings = GenerationSettings(response_format=ResponseFormat(type="json_object"))
    binding = runtime.bind(EVENT_TRIAGE.prompt_id, EventRatings, settings, seed=seed, context_cap=32768)
    if recipe is None:
        plan = runtime.pin(EVENT_TRIAGE, ResolvedSpec.load(SPEC), binding, request.ghost)
    else:
        plan = runtime.candidate_plan(EVENT_TRIAGE, recipe, binding)
    built = runtime.build(plan, request.snapshot(EVENT_TRIAGE, RULES))
    runtime.record_input(built, request)
    displayed = set(built.presentation.displayed_keys)
    events = {f"E{i}": ev.record_id for i, ev in enumerate(request.events, 1)}
    if not events or not events.keys() <= displayed:
        raise ValueError("Cycle triage requires at least one event and every event must fit.")
    citations = dict(events)
    citations.update({f"H{i}": row.record_id for i, row in enumerate(request.history, 1) if f"H{i}" in displayed})
    grant = EventGrant(events=events, citations=citations)
    try:
        answer = runtime.complete(built, EventRatings, grant, include_failed_output=True,
            max_attempts_before_disable_thinking=runtime.session.model.connection.io.max_attempts_before_disable_thinking)
    except AnswerAttemptsExhausted as error:
        # Keep the prior safe continuation policy. Optional bad citations should not drop a valid category.
        recovered: dict[str, TriageItem] = {}
        for sample in error.samples:
            try:
                rows = extract_json(sample).get("items")
            except JsonOutputError:
                continue
            if not isinstance(rows, list):
                continue
            for row in rows:
                try:
                    item = EventRating.model_validate(row)
                except ValidationError:
                    continue
                if item.event in events:
                    item.evidence = list(dict.fromkeys(label for label in item.evidence if label in citations))
                    recovered[item.event] = item.resolve(grant)
        results: list[TriageItem] = []
        for label, record_id in events.items():
            results.append(recovered.get(label) or TriageItem(knoxel_id=record_id, category="Moderate",
                reasoning="Validation exhausted. Continue with the original event and no direct dispatch."))
        return EventAssessment(build_id=built.build_id, exhaustion=str(error),
            result=TriageResult(items=results, codelet_budget=CODELET_BUDGET_DEFAULT))
    result = TriageResult(items=[item.resolve(grant) for item in answer.items], codelet_budget=answer.codelet_budget)
    return EventAssessment(build_id=built.build_id, result=result)
