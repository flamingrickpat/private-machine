"""Repair model JSON until its schema accepts it or its context is full.

The repair loop owns one uncommitted conversation. A malformed or schema-
rejected answer adds a correction turn that keeps the original task facts and
source ids; a rejected answer never becomes accepted state. Only syntax and
declared validation errors receive repair turns. Completion, measurement,
recording, and programming errors keep their original boundary and propagate.

Each repair starts with the same fitted evidence and the latest bounded
diagnostics. Each rejected sample consumes one configured validation attempt. Repairing a
completed agent report never runs the agent's tools again.
"""
from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from collections.abc import Sequence
import json
from threading import Event
from typing import TypeVar
from dataclasses import dataclass

from json_repair import json_repair
from json_repair.schema_repair import SchemaDefinitionError
from pm_workflows.protocol import AgentResult
from pm_workflows.runtime import AgentModel
from pydantic import BaseModel, SecretStr, ValidationError, JsonValue, TypeAdapter

from pm.utils.llm_validation import format_error
from pm.llm.prompt_encoding import TurnInput
from pm.llm.session import ModelSession
from pm.llm.completion import AnswerAttemptsExhausted, SampleBudget
from pm.llm.workflow_sessions import ConfiguredAgentModel
from pm.llm.generation import GenerationSettings
from pm.context_render.prompt import require_rendered_prompt
from pm.context_render.correction import (
    AgentReportCorrectionInput, CorrectionHistory, JsonCorrectionInput, render_agent_report_correction,
    render_json_correction,
)
from pm.llm.prompt_encoding import normalize_turns

T = TypeVar("T", bound=BaseModel)
@dataclass(frozen=True, slots=True)
class InitialResponse:
    raw_text: str



class InternalResponseSchemaError(RuntimeError):
    pass


class JsonOutputError(ValueError):
    """The model answer does not contain one valid JSON object."""


class JsonInputCheck(BaseModel, ABC):
    """A validation context that must see the submitted fields before schema repair drops unknown keys."""

    @abstractmethod
    def prepare_fields(self, fields: dict[str, JsonValue], schema: type[BaseModel]) -> None:  # pm-lint: allow PM004 -- raw model JSON before validation
        """Normalize only fields owned by the requested answer schema or raise JsonOutputError for a retry."""


class ModelFormatError(JsonOutputError):
    """Repair history exhausted the input budget before a valid answer."""


class RepeatedRejectionError(ModelFormatError):
    """One identical problem rejected every answer of two complete repair conversations.

    The second conversation started from the original messages, so the model
    made the same mistake again and the same correction text failed again. A
    further sample cannot plausibly help. The rejected answers stay where the
    caller's ``on_rejection`` callback wrote them.
    """

    def __init__(self, problem: str, rejected_answers: int) -> None:
        self.problem: str = problem
        self.rejected_answers: int = rejected_answers
        super().__init__(
            f"The same validation problem rejected {rejected_answers} consecutive answers across a fresh "
            f"repair conversation, so the correction text does not lead to a valid answer: {problem}")


def extract_json(text: str) -> dict[str, JsonValue]:  # pm-lint: allow PM004 -- decode a foreign JSON object before its workflow schema is known
    """Read an object, including an object inside a Markdown fence.

    Raise JsonOutputError for missing or malformed JSON. A non-text result
    raises TypeError because it violates the completion interface.
    """
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise JsonOutputError("The model returned no JSON object.")
    decoder = TypeAdapter(dict[str, JsonValue])
    try:
        return decoder.validate_json(text[start:end + 1])
    except ValidationError as error:
        raise JsonOutputError("The model returned invalid JSON.") from error


def parse_response(raw: str, schema: type[T], *, validation_context: BaseModel | None = None,
                   require_valid_json: bool = False) -> T:
    """Keep submitted fields available to decision checks before schema repair can discard them."""
    syntax_error: JsonOutputError | None = None
    try:
        fields = extract_json(raw)
    except JsonOutputError as error:
        # A repair can discard the requested action and keep a trailing fragment.
        if require_valid_json or isinstance(validation_context, JsonInputCheck):
            raise
        syntax_error = error
        extracted = raw
    else:
        if isinstance(validation_context, JsonInputCheck):
            validation_context.prepare_fields(fields, schema)
        if require_valid_json:
            return schema.model_validate(fields, context=validation_context)
        extracted = json.dumps(fields)  # pm-lint: allow PM007 -- schema repair library accepts JSON text
    schema_decoder: TypeAdapter[dict[str, JsonValue] | bool] = TypeAdapter(dict[str, JsonValue] | bool)  # pm-lint: allow PM004 -- JSON Schema input to json_repair
    try:
        repair_schema = schema_decoder.validate_python(schema.model_json_schema())
    except ValidationError as error:
        raise InternalResponseSchemaError(f"Invalid internal response schema: {schema.__name__}.") from error
    try:
        payload = json_repair.loads(extracted, schema=repair_schema)
    except SchemaDefinitionError as error:
        raise InternalResponseSchemaError("The internal response schema is invalid.") from error
    except ValueError as error:
        schema_rejection = error
    else:
        return schema.model_validate(payload, context=validation_context)

    # Revalidate the submitted fields without schema-driven coercion. In a nullable
    # union, json_repair can report "expected null" and hide a nested enum or type
    # error. Pydantic retains the field path and the permitted values. Validate
    # outside the except block so the repair library's message is not chained.
    submitted = json_repair.loads(extracted)
    if syntax_error is not None and not isinstance(submitted, dict):
        raise syntax_error
    schema.model_validate(submitted, context=validation_context)
    # Pydantic may accept an input that the JSON Schema check rejected. In that case
    # preserve the schema rejection and keep the original acceptance boundary.
    raise JsonOutputError("The answer failed the JSON Schema check.") from schema_rejection


def complete_json(session: ModelSession, messages: Sequence[TurnInput], schema: type[T], *,
                  validation_context: BaseModel | None = None, require_valid_json: bool = False,
                  initial: InitialResponse | None = None, initial_problem: str = "", cancel: Event | None = None,
                  settings: GenerationSettings = GenerationSettings(), budget: SampleBudget | None = None) -> T:
    """Validate samples against one decision budget. A caller-supplied budget includes its initial sample."""
    original = tuple(normalize_turns(messages))
    render_settings = session.renderer_settings_for(settings)
    prompt = require_rendered_prompt(schema.__name__, original, render_settings)
    corrections = CorrectionHistory()
    if budget is None:
        budget = SampleBudget(session.validation_attempts, used=int(initial is not None))
    rejected: list[str] = []
    if initial_problem:
        raw = initial.raw_text if initial is not None else ""
        diagnostic = initial_problem
        if initial is not None:
            # A completed agent report was already checked before opening this model session.
            rejected.append(raw)
            diagnostic = corrections.record_rejection(schema.__name__, initial_problem)
            if budget.exhausted:
                raise AnswerAttemptsExhausted(raw, diagnostic, samples=rejected)
            initial = None
        correction = JsonCorrectionInput(schema.__name__, original, raw, diagnostic)
        prompt = render_json_correction(correction, render_settings)
    while True:
        if cancel is not None and cancel.is_set():
            raise asyncio.CancelledError
        generation = settings.for_request(fresh_sample=corrections.rejected_answers > 0)
        try:
            raw = initial.raw_text if initial is not None else session.complete(prompt.turns, settings=generation, budget=budget)
        except AnswerAttemptsExhausted as error:
            error.samples = (*rejected, *error.samples)
            raise
        initial = None
        try:
            return parse_response(raw, schema, validation_context=validation_context,
                                  require_valid_json=require_valid_json)
        except (JsonOutputError, ValidationError) as error:
            diagnostic = corrections.record_rejection(schema.__name__, format_error(error))
            rejected.append(raw)
            if budget.exhausted:
                raise AnswerAttemptsExhausted(raw, diagnostic, samples=rejected) from error
            correction = JsonCorrectionInput(schema.__name__, original, raw, diagnostic)
            prompt = render_json_correction(correction, render_settings)


async def complete_json_async(session: ModelSession, messages: Sequence[TurnInput], schema: type[T], *,
                              validation_context: BaseModel | None = None,
                              initial: InitialResponse | None = None, cancel: Event | None = None,
                              settings: GenerationSettings = GenerationSettings()) -> T:
    original = tuple(normalize_turns(messages))
    render_settings = session.resolved_renderer_settings_for(settings)
    prompt = require_rendered_prompt(schema.__name__, original, render_settings)
    corrections = CorrectionHistory()
    budget = SampleBudget(session.validation_attempts, used=int(initial is not None))
    rejected: list[str] = []
    while True:
        if cancel is not None and cancel.is_set():
            raise asyncio.CancelledError
        generation = settings.for_request(fresh_sample=corrections.rejected_answers > 0)
        try:
            raw = initial.raw_text if initial is not None else await session.complete_async(prompt.turns, settings=generation, budget=budget)
        except AnswerAttemptsExhausted as error:
            error.samples = (*rejected, *error.samples)
            raise
        initial = None
        try:
            return parse_response(raw, schema, validation_context=validation_context)
        except (JsonOutputError, ValidationError) as error:
            diagnostic = corrections.record_rejection(schema.__name__, format_error(error))
            rejected.append(raw)
            if budget.exhausted:
                raise AnswerAttemptsExhausted(raw, diagnostic, samples=rejected) from error
            correction = JsonCorrectionInput(schema.__name__, original, raw, diagnostic)
            prompt = render_json_correction(correction, render_settings)


def agent_report_session(model: AgentModel, cancel: Event | None) -> ModelSession:
    """Open no-tools inference on the native worker's model and activation owner."""
    from pm.llm.activation import ModelActivation
    from pm.llm.config import Connection
    from pm.llm.stage_model import LazyStageModel
    # The session hands over a plain secret string; the connection field owns
    # the masking, so wrap it here instead of keeping a bare string around.
    if isinstance(model, ConfiguredAgentModel):
        connection = model.connection
        activation = model.activation
    else:
        # Standalone native callers supply their endpoint directly, without a PM preset.
        connection = Connection(base_url=model.base_url, model=model.model, api_key=SecretStr(model.api_key),
                                context_window=model.context_window)
        activation = ModelActivation()
    stage = LazyStageModel(connection, activation, live_test=model.live_test)
    return ModelSession(stage, cancel)


def repair_agent_result(result: AgentResult, schema: type[T], model: AgentModel, *, instruction: str,
                        cancel: Event | None = None, budget: SampleBudget | None = None) -> T:
    """Validate an agent's final answer without replay of its tool actions.

    A correction uses the same endpoint and the agent's final text. It has no
    tools. Valid answers require no model activation or extra completion.

    ``result.result_json`` is preferred as the initial answer; a session that
    ended with prose uses the final text as evidence for the correction.
    """
    if cancel is not None and cancel.is_set():
        raise asyncio.CancelledError
    raw = json.dumps(result.result_json, ensure_ascii=False) if result.result_json is not None else result.stdout  # pm-lint: allow PM007 -- preserve the external agent's submitted report
    try:
        return parse_response(raw, schema)
    except (JsonOutputError, ValidationError) as error:
        initial_problem = format_error(error)
    session = agent_report_session(model, cancel)
    generation = GenerationSettings(enable_thinking=model.enable_thinking)
    render_settings = session.renderer_settings_for(generation)
    input = AgentReportCorrectionInput(schema.__name__, instruction,
        json.dumps(schema.model_json_schema(), ensure_ascii=False), raw)  # pm-lint: allow PM007 -- the correction prompt explicitly requests the response schema
    prompt = render_agent_report_correction(input, render_settings)
    return complete_json(session, prompt.turns, schema, initial=InitialResponse(raw), initial_problem=initial_problem, cancel=cancel,
                         settings=generation, budget=budget)
