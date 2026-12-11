"""Lazy, application-owned model activation for the real cognitive path.

``build_app`` never contacts a model. The application constructs one
``LazyStageModel`` and hands it to every real workflow. The first completion
activates the configured connection on the calling module thread; later
completions reuse it. Activation is therefore explicit and observable, and no
model switch can happen while another completion is in flight.

Visible completions are bounded by ``Connection.completion_token_limit`` (8192
by default) so a degenerate sample cannot run to the provider's whole output
ceiling. Workflows can budget hidden reasoning separately, and an explicit
``max_tokens`` from the caller still wins. The application shares admission
slots across module threads. Cancellation releases a slot after the request finishes
cleanup. Unusable completions consume the current decision's sample budget.
An endpoint that is down pauses activation and requests until it returns.
"""
from __future__ import annotations

import asyncio
import logging
from threading import Event, Lock
from collections.abc import Sequence
from pm.utils.llm_validation import format_error
from pm.llm.contracts import ContextMeasurement
from pm.llm.generation import GenerationSettings

from pm.llm.activation import ChatClient, ChatResult, ModelActivation
from pm.constants import CYCLE_RETRY_DELAY_SECONDS, CYCLE_RETRY_MAX_DELAY_SECONDS
from pm.llm.http_client import RetryableCompletionError, TruncatedCompletionError, cancellable
from pm.llm.config import Connection
from pm.llm.completion import AnswerAttemptsExhausted, Completion, SampleBudget
from pm.context_render.prompt import RendererCaptureOptions
from pm.llm.prompt_encoding import TurnInput
from pm.llm.concurrency import connection_admission


async def complete_chat_with_retry(
    client: ChatClient,
    messages: Sequence[TurnInput],
    settings: GenerationSettings,
    cancel: Event | None = None,
    budget: SampleBudget | None = None,
) -> ChatResult:
    """Resample unusable output with the original prompt, tools and schema.

    The provider retains a separate prompt receipt for each sample. The delay
    holds no inference slot. Only a complete result reaches the caller.
    """
    budget = budget if budget is not None else SampleBudget(client.connection.io.validation_attempts)
    attempt = 1
    consecutive_truncations = 0
    reasoning_truncations = 0
    delay_seconds = CYCLE_RETRY_DELAY_SECONDS
    logger = logging.getLogger(__name__)
    while True:
        try:
            generation = settings.for_request(fresh_sample=attempt > 1)
            budget.take()
            return await client.complete(messages, settings=generation, cancel=cancel)
        except RetryableCompletionError as error:
            if budget.exhausted:
                raise AnswerAttemptsExhausted("", format_error(error)) from error
            if isinstance(error, TruncatedCompletionError):
                consecutive_truncations += 1
                reasoning_truncations = reasoning_truncations + 1 if error.reasoning_dominated else 0
                if reasoning_truncations == 2 and not client.connection.require_reasoning:
                    settings = settings.for_request(disable_reasoning=True)
                    logger.warning("Two reasoning-heavy truncations; retrying this request with thinking disabled.")
                elif consecutive_truncations >= 2:
                    maximum = client.connection.retry_completion_token_limit
                    current = settings.output_allowance(client.connection.completion_token_limit)
                    if maximum is not None and maximum > current and error.output_headroom is not None:
                        expanded = min(maximum, error.output_headroom, current * 2)
                        if expanded > current:
                            settings = settings.for_request(output_tokens=expanded)
                            logger.warning("Truncated answer; retry output allowance increased from %s to %s.", current, expanded)
            else:
                consecutive_truncations = 0
                reasoning_truncations = 0
            logger.warning("Model completion retry attempt=%s delay_seconds=%g error_type=%s reason=%s",
                           attempt, delay_seconds, type(error).__name__, error)
            await cancellable(asyncio.sleep(delay_seconds), cancel)
            attempt += 1
            delay_seconds = min(delay_seconds * 2, CYCLE_RETRY_MAX_DELAY_SECONDS)


async def complete_with_retry(
    client: ChatClient,
    messages: Sequence[TurnInput],
    settings: GenerationSettings,
    cancel: Event | None = None,
) -> str:
    """Return the final text of :func:`complete_chat_with_retry`."""
    result = await complete_chat_with_retry(client, messages, settings, cancel)
    return result.text


class LazyStageModel:
    """Activate a configured connection on first use, then serve completions."""

    def __init__(
        self,
        connection: Connection,
        owner: ModelActivation,
        *,
        live_test: bool = False,
        capture_options: RendererCaptureOptions | None = None,
    ) -> None:
        self.connection = connection
        self.fallback_models: tuple[LazyStageModel, ...] = ()
        self.readiness_timeout_seconds: float | None = None
        self.owner = owner.for_connection(connection)
        self.live_test = live_test
        self.capture_options = capture_options if capture_options is not None else RendererCaptureOptions()
        self.admission = connection_admission(connection)
        self._lock = Lock()
        self._client: ChatClient | None = None

    async def complete_chat_async(self, messages: Sequence[TurnInput], settings: GenerationSettings = GenerationSettings(),
                                  cancel: Event | None = None, budget: SampleBudget | None = None) -> ChatResult:
        client = await self.ensure_client_async(cancel=cancel)
        return await complete_chat_with_retry(client, messages, settings, cancel, budget)

    async def ensure_client_async(self, *, cancel: Event | None = None) -> ChatClient:
        if not self.owner.is_ready(self.connection):
            await self.owner.activate(self.connection, cancel=cancel, live_test=self.live_test)
        with self._lock:
            if self._client is None:
                self._client = ChatClient(self.connection, self.owner, live_test=self.live_test)
            return self._client

    @property
    def activated(self) -> bool:
        with self._lock:
            return self._client is not None

    @property
    def client(self) -> ChatClient:
        return self.ensure_client()

    @property
    def request_count(self) -> int:
        with self._lock:
            client = self._client
        return client.client.request_count if client is not None else 0

    def ensure_client(self, *, cancel: Event | None = None) -> ChatClient:
        """Activate and cache the client. Cancellation also stops readiness waits.

        Activation waits as long as the endpoint is down, so the first
        completion pauses rather than failing. See
        :meth:`pm.llm.activation.ModelActivation.activate`.
        """
        with self._lock:
            # Classification can already own this same ready connection.
            # Reuse it so the first cognitive call does not request a switch.
            if not self.owner.is_ready(self.connection):
                asyncio.run(self.owner.activate(self.connection, cancel=cancel, live_test=self.live_test))
            if self._client is None:
                self._client = ChatClient(self.connection, self.owner, live_test=self.live_test)
            return self._client

    def complete(self, messages: Sequence[TurnInput], settings: GenerationSettings = GenerationSettings(),
                 cancel: Event | None = None, budget: SampleBudget | None = None) -> str:
        return self.complete_chat(messages, settings, cancel, budget).text

    def complete_chat(self, messages: Sequence[TurnInput], settings: GenerationSettings = GenerationSettings(),
                      cancel: Event | None = None, budget: SampleBudget | None = None) -> ChatResult:
        return asyncio.run(self.complete_chat_async(messages, settings, cancel, budget))

    def complete_result(self, messages: Sequence[TurnInput], settings: GenerationSettings = GenerationSettings(),
                        cancel: Event | None = None) -> Completion:
        return self.complete_chat(messages, settings, cancel).completion()

    def measure_context(self, messages: Sequence[TurnInput], *, cancel: Event | None = None,
                        settings: GenerationSettings = GenerationSettings()) -> ContextMeasurement:
        from pm.llm.context_window import measure_context
        return asyncio.run(measure_context(self.connection, messages, cancel if cancel is not None else Event(),
                                           live_test=self.live_test, settings=settings))



__all__ = ["LazyStageModel", "complete_chat_with_retry", "complete_with_retry"]
