"""Validated model calls of memory reconsolidation.

Every call returns one JSON object that a pydantic schema validates. An
invalid answer gets a repair turn with the validation error, and every
rejection is logged with its attempt number. A provider failure
(``ModelError``: a filtered, cut-off, or empty completion) repeats the same
call. CSV import renews the validation budget for the current request until
success or cancellation. Transport errors and HTTP 429/5xx already retry inside
``pm.llm.http_client.JsonClient``. Other errors and cancellation propagate.

Each episode finishes its own requests before the next episode starts.
"""
from __future__ import annotations

import logging
from threading import Event
from dataclasses import dataclass, replace
from pm.utils.llm_validation import format_error
from pm.context_render.budget import TokenEstimator
from pm.llm.generation import GenerationSettings
from typing import TypeVar
from pydantic import BaseModel, ValidationError
from pm.constants import CYCLE_RETRY_DELAY_SECONDS, CYCLE_RETRY_MAX_DELAY_SECONDS, RECONSOLIDATION_TEMPERATURE
from pm.llm.stage_model import LazyStageModel
from pm.llm.session import ModelSession
from pm.llm.completion import AnswerAttemptsExhausted, SampleBudget
from pm.context_render.prompt import RenderedPrompt
from pm.context_render.correction import CorrectionHistory, JsonCorrectionInput, render_json_correction
from pm.llm.structured import parse_response, JsonOutputError, extract_json as extract_object, ModelFormatError as ReconsolidationOutputError
from pm.memory.reconsolidation.schemas import SummaryAnswer, MentalStateAnswer, FactsAnswer, FilingAnswer, FactFiling, NarrativeAnswer, FactExtractionValidation, FactClassificationValidation
from pm.memory.reconsolidation.rendering import (
    SceneSummaryInput, TemporalSummaryInput, RecordedStateInput, FactExtractionInput, FactClassificationInput, NarrativeRenderInput,
    render_scene_summary, render_temporal_summary, render_recorded_state, render_fact_extraction, render_fact_classification, render_narrative,
)
T = TypeVar("T", bound=BaseModel)


@dataclass(frozen=True, slots=True)
class NarrativeRefinement:
    answer: NarrativeAnswer
    selected_ids: tuple[int, ...]


class ModelCalls:
    """Make validated model calls and count them.

    ``complete`` is the configured stage model. ``cancel`` reaches each call, so a stopped
    run also stops the calls in flight. ``calls`` counts every request that
    this object sent, repairs and repeats included.
    """

    def __init__(self, complete: LazyStageModel, *, cancel: Event | None = None,
                 temperature: float = RECONSOLIDATION_TEMPERATURE, retry_exhausted_answers: bool = False) -> None:
        self.model = complete
        self.cancel = cancel if cancel is not None else Event()
        self.session = ModelSession(complete, self.cancel)
        self.retry_exhausted_answers = retry_exhausted_answers
        self.temperature = temperature
        self.generation = GenerationSettings(temperature=temperature, enable_thinking=False)
        self.calls = 0

    def json(self, rendered: RenderedPrompt, schema: type[T], *, context: BaseModel | None = None) -> T:
        original = rendered.turns
        operation = rendered.operation
        corrections = CorrectionHistory()
        budget = SampleBudget(self.session.validation_attempts)
        settings = self.session.renderer_settings_for(self.generation)
        delay_seconds = CYCLE_RETRY_DELAY_SECONDS
        attempt = 0
        while True:
            self.session.check_cancelled()
            attempt += 1
            self.calls += 1
            generation = self.generation.for_request(fresh_sample=attempt > 1)
            try:
                raw = self.session.complete(rendered.turns, settings=generation, budget=budget)
            except AnswerAttemptsExhausted as error:
                if not self.retry_exhausted_answers:
                    raise
                failure: AnswerAttemptsExhausted | JsonOutputError | ValidationError = error
            else:
                try:
                    return parse_response(raw, schema, validation_context=context)
                except (JsonOutputError, ValidationError) as error:
                    diagnostic = corrections.record_rejection(operation, format_error(error))
                    if budget.exhausted and not self.retry_exhausted_answers:
                        raise AnswerAttemptsExhausted(raw, diagnostic) from error
                    feedback = JsonCorrectionInput(operation, original, raw, diagnostic)
                    rendered = render_json_correction(feedback, settings)
                    if not budget.exhausted:
                        continue
                    failure = error

            # Keep the current fact batch and latest repair turn. Restarting the
            # generator would discard unfinished work and revisit published units.
            message = (f"CSV import: {operation} exhausted its sample budget at request {attempt}. "
                       f"Retrying this request in {delay_seconds:g} seconds.")
            logging.getLogger(__name__).error(message, exc_info=failure)
            print(message, flush=True)
            self.cancel.wait(delay_seconds)
            budget = SampleBudget(self.session.validation_attempts)
            delay_seconds = min(delay_seconds * 2, CYCLE_RETRY_MAX_DELAY_SECONDS)

    def bounded_scene(self, scene: SceneSummaryInput, field_tokens: int) -> SceneSummaryInput:
        intro = self.session.summarize_long_source(scene.intro, "character introduction", field_tokens)
        story = self.session.summarize_long_source(scene.story, "scene", field_tokens)
        return replace(scene, intro=intro, story=story)

    def summarize_scene(self, input: SceneSummaryInput) -> SummaryAnswer:
        settings = self.session.renderer_settings_for(self.generation)
        input = self.bounded_scene(input, settings.input_ceiling // 5)
        rendered = render_scene_summary(input, settings)
        return self.json(rendered, SummaryAnswer)

    def summarize_temporal(self, input: TemporalSummaryInput) -> SummaryAnswer:
        settings = self.session.renderer_settings_for(self.generation)
        input = replace(input, scene=self.bounded_scene(input.scene, settings.input_ceiling // 5))
        rendered = render_temporal_summary(input, settings)
        return self.json(rendered, SummaryAnswer)

    def describe_recorded_state(self, input: RecordedStateInput) -> MentalStateAnswer:
        settings = self.session.renderer_settings_for(self.generation)
        input = replace(input, scene=self.bounded_scene(input.scene, settings.input_ceiling // 6),
            recorded=self.session.summarize_long_source(input.recorded, "recorded state", settings.input_ceiling // 6))
        rendered = render_recorded_state(input, settings)
        return self.json(rendered, MentalStateAnswer)

    def extract_facts(self, input: FactExtractionInput, line_count: int) -> FactsAnswer:
        settings = self.session.renderer_settings_for(self.generation)
        rendered = render_fact_extraction(input, settings)
        return self.json(rendered, FactsAnswer, context=FactExtractionValidation(line_count=line_count))

    def classify_facts(self, input: FactClassificationInput) -> list[FactFiling]:
        settings = self.session.renderer_settings_for(self.generation)
        estimator = TokenEstimator(estimate_factor=settings.estimate_factor)
        # The answer has one sizable schema entry per fact. Batch both sides of the request.
        maximum_facts = max(1, settings.reserved_output_tokens // 400)
        evidence = list(input.facts)
        for options in input.claim_options:
            evidence.extend(option.statement for option in options)
        for priors in input.canonical_options:
            evidence.extend(prior.statement for prior in priors)
        listing = "\n".join(evidence)
        if len(input.facts) > 1 and (len(input.facts) > maximum_facts
                or estimator.text_tokens(listing) > settings.input_ceiling // 3):
            middle = len(input.facts) // 2
            first = self.classify_facts(replace(input, facts=input.facts[:middle], claim_options=input.claim_options[:middle],
                canonical_options=input.canonical_options[:middle], source_times=input.source_times[:middle]))
            second = self.classify_facts(replace(input, facts=input.facts[middle:], claim_options=input.claim_options[middle:],
                canonical_options=input.canonical_options[middle:], source_times=input.source_times[middle:]))
            for filing in second:
                filing.index += middle
            return [*first, *second]
        intro = self.session.summarize_long_source(input.intro, "character introduction", settings.input_ceiling // 6)
        input = replace(input, intro=intro)
        rendered = render_fact_classification(input, settings)
        subjects = tuple(subject.identity for subject in input.subjects)
        allowed = subjects or (input.companion_name, input.user_name, "both", "other")
        return self.json(rendered, FilingAnswer, context=FactClassificationValidation(
            fact_count=len(input.facts), allowed_subjects=allowed, claim_options=input.claim_options,
            canonical_options=input.canonical_options)).facts

    def refine_narrative(self, input: NarrativeRenderInput) -> NarrativeRefinement:
        settings = self.session.renderer_settings_for(self.generation)
        rendered = render_narrative(input, settings)
        selected_ids = tuple(item.record_id for item in rendered.evidence if item.included)
        return NarrativeRefinement(self.json(rendered, NarrativeAnswer), selected_ids)


__all__ = ["ModelCalls", "ReconsolidationOutputError", "extract_object"]
