"""One HTTP path for chat, readiness, and embeddings.

Production waits through transient transport and server errors, with a
30-second pause until cancellation. Tests can select a bounded or fail-fast
policy. Permanent HTTP errors and invalid responses fail explicitly. Programming errors retain their tracebacks.
Neither response bodies nor credentials appear in transport error messages.

Chat responses use a per-prompt response sequence. Seeds are random and do
not affect cache keys. A cache hit does not establish endpoint readiness.
Busy SQLite transactions retry locally, including commit failures. A response
already received stays with its original call throughout storage retries.

:func:`wait_until_ready` extends the same endless wait to the readiness and
tokenizer probes that do not go through :class:`JsonClient`.
"""
from __future__ import annotations

import asyncio
import json
import logging
import secrets
import sqlite3
import sys
from collections.abc import Awaitable
from contextlib import closing, nullcontext
from pathlib import Path
from threading import Event
from typing import TypeVar
from urllib.parse import urlsplit

import httpx
from pydantic import BaseModel, JsonValue, TypeAdapter, ValidationError

from pm.llm.cache import completion_hash
from pm.llm.call_receipt import CallReceipt, PromptWriteWait
from pm.llm.compiler_exchange import HttpExchange, StudyPostBudget
from pm.llm.concurrency import AdmissionRequest, connection_admission
from pm.llm.config import Connection
from pm.llm.prompt_images import store_prompt_images
from pm.llm.prompt_log import ConversationCache, conversation_cache
from pm.utils.llm_validation import format_error

#: A value returned by one awaited endpoint operation.
T = TypeVar("T")


def transient_status(method: str, status: int) -> bool:
    """Retry a timed-out catalog read. Never expand timeout retries to potentially billed generations."""
    return (method == "GET" and status == 408) or status == 429 or status >= 500


class ModelError(RuntimeError):
    pass


class ModelRequestRejected(RuntimeError):
    def __init__(self, reason: str, *, status_code: int) -> None:
        super().__init__(reason)
        self.status_code = status_code


class RetryableCompletionError(ModelError):
    """A new sample can recover from this unusable completion."""


class EmptyCompletionError(RetryableCompletionError):
    """The provider returned neither usable text nor a tool call."""


class TruncatedCompletionError(RetryableCompletionError):
    """The provider reached the requested output limit before finishing."""

    def __init__(self, reason: str, *, completion_tokens: int = 0, reasoning_tokens: int = 0) -> None:
        super().__init__(reason)
        self.completion_tokens = completion_tokens
        self.reasoning_tokens = reasoning_tokens
        self.output_headroom: int | None = None

    @property
    def reasoning_dominated(self) -> bool:
        return self.completion_tokens > 0 and self.reasoning_tokens * 2 >= self.completion_tokens


class ProviderCompletionError(ModelError):
    """The provider ended generation. Partial text is not a result."""


class ProviderGenerationError(ProviderCompletionError, RetryableCompletionError):
    """The provider reported an error during generation."""


class CompletionChoiceStatus(BaseModel):
    finish_reason: str | None = None
    error: JsonValue = None


class CompletionStatus(BaseModel):
    choices: tuple[CompletionChoiceStatus, ...] = ()


class CompletionTokenDetails(BaseModel):
    reasoning_tokens: int | None = None


class TruncatedUsage(BaseModel):
    completion_tokens: int | None = None
    completion_tokens_details: CompletionTokenDetails | None = None


class TruncatedResponse(BaseModel):
    usage: TruncatedUsage | None = None


class ProviderErrorMessage(BaseModel):
    message: str = ""


class ProviderErrorEnvelope(BaseModel):
    error: ProviderErrorMessage


def http_failure_reason(response: httpx.Response) -> str:
    """Translate known provider errors without copying private text or account URLs into status."""
    status = f"HTTP {response.status_code}"
    try:
        message = ProviderErrorEnvelope.model_validate_json(response.content).error.message
    except ValidationError:
        return status
    if message == "Reasoning is mandatory for this endpoint and cannot be disabled.":
        return f"{status}: the endpoint requires reasoning to be enabled"
    if message.startswith("Key limit exceeded"):
        return f"{status}: the API key reached its spending limit"
    return status


def completion_error(data: JsonValue | None) -> ProviderCompletionError | RetryableCompletionError | None:
    try:
        status = CompletionStatus.model_validate(data)
    except ValidationError:
        return None
    for choice in status.choices:
        if choice.finish_reason == "content_filter":
            return ProviderCompletionError("The model provider filtered generation. No partial completion was accepted.")
        if choice.finish_reason == "length":
            try:
                usage = TruncatedResponse.model_validate(data).usage
            except ValidationError:
                # Length is authoritative even when a backend omits or malforms its counters.
                usage = None
            details = usage.completion_tokens_details if usage else None
            return TruncatedCompletionError("The completion reached the output limit (finish_reason=length).",
                completion_tokens=(usage.completion_tokens or 0) if usage else 0,
                reasoning_tokens=(details.reasoning_tokens or 0) if details else 0)
        if choice.error is not None or choice.finish_reason == "error":
            return ProviderGenerationError("The model provider failed during generation. No partial completion was accepted.")
    return None


def rejected_message_protocol(response: httpx.Response) -> bool:
    if response.status_code < 500:
        return False
    try:
        envelope = ProviderErrorEnvelope.model_validate_json(response.content)
    except ValidationError:
        return False
    return envelope.error.message.startswith("Failed to parse messages:")


async def cancellable(awaitable: Awaitable[T], cancel: Event | None) -> T:
    """Cancel in-flight I/O without a generation deadline or worker thread."""
    if cancel is None:
        return await awaitable
    task = asyncio.ensure_future(awaitable)
    try:
        while True:
            if cancel.is_set():
                raise asyncio.CancelledError
            if task.done():
                return task.result()
            await asyncio.wait({task}, timeout=0.1)
    finally:
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)


class EndpointRetry:
    def __init__(self, label: str, cancel: Event | None, *, live_test: bool = False,
                 delay_seconds: float = 30) -> None:
        self.label = label
        self.cancel = cancel
        self.live_test = live_test
        self.delay_seconds = delay_seconds
        self.attempts = 0

    async def wait(self, error: ModelError | httpx.HTTPError) -> None:
        if self.live_test:
            raise error
        if self.cancel is not None and self.cancel.is_set():
            raise asyncio.CancelledError
        self.attempts += 1
        reason = format_error(error) if isinstance(error, ModelError) else "The connection failed."
        logging.getLogger(__name__).warning("Endpoint wait label=%s attempt=%s reason=%s", self.label, self.attempts, reason)
        print(f"{self.label} is not ready: {reason} Retrying in {self.delay_seconds:g} seconds "
              f"(attempt {self.attempts}; until cancellation).", file=sys.stderr)
        await cancellable(asyncio.sleep(self.delay_seconds), self.cancel)


async def prepare_prompt(database: Path, request_hash: str, payload: JsonValue, cancel: Event | None) -> bytes | None:
    """Serialize a prompt lookup and its first insertion, including any associated media."""
    wait = PromptWriteWait("preparing prompt", cancel)
    while True:
        try:
            with closing(sqlite3.connect(database, timeout=0)) as db, db:
                db.execute("BEGIN IMMEDIATE")
                db.execute("CREATE TABLE IF NOT EXISTS prompts(hash TEXT PRIMARY KEY, request TEXT NOT NULL, completion BLOB)")
                row = db.execute("SELECT completion FROM prompts WHERE hash=?", (request_hash,)).fetchone()
                if row is not None:
                    return row[0]
                db.execute("CREATE TABLE IF NOT EXISTS media(id TEXT PRIMARY KEY, content BLOB NOT NULL)")
                stored = store_prompt_images(db, payload)
                request = json.dumps(stored, ensure_ascii=False, separators=(",", ":"))  # pm-lint: allow PM007 -- SQLite wire request JSON
                db.execute("INSERT INTO prompts(hash,request) VALUES (?,?)", (request_hash, request))
            return None
        except sqlite3.OperationalError as error:
            await wait.wait(error)


async def save_completion(database: Path, request_hash: str, response: bytes, cancel: Event | None) -> None:
    """Retry only the local update, after rollback and close, even when commit itself was busy."""
    wait = PromptWriteWait("saving completion", cancel)
    while True:
        try:
            with closing(sqlite3.connect(database, timeout=0)) as db, db:
                result = db.execute("UPDATE prompts SET completion=? WHERE hash=?", (response, request_hash))
                if result.rowcount != 1:
                    raise RuntimeError(f"Missing prompt for completed request {request_hash}.")
            return
        except sqlite3.OperationalError as error:
            await wait.wait(error)


class JsonClient:
    """Share cancellable transient waits across compatible model endpoints.

    Retries repeat the same HTTP request after a connection failure, HTTP 429
    or HTTP 5xx. A lost response can therefore cause duplicate inference.
    This client does not retry tool execution or accept a partial response.
    """

    def __init__(self, connection: Connection, *, live_test: bool = False,
                 transient_retries: int | None = None, retry_delay_seconds: float = 30) -> None:
        self.connection = connection
        self.live_test = live_test
        if transient_retries is None:
            transient_retries = 0 if live_test else connection.io.transient_retries
        self.transient_retries = transient_retries
        if self.transient_retries is not None and self.transient_retries < 0:
            raise ValueError("transient_retries must be nonnegative or None for unlimited waits.")
        self.retry_delay_seconds = retry_delay_seconds
        self.request_count = 0
        self.study_budget: StudyPostBudget | None = None
        self.cache_hits = 0
        self.database: Path | None = None
        self.conversation = ConversationCache()

    async def request(self, method: str, route: str, *, payload: dict[str, JsonValue] | None = None,
                      cancel: Event | None = None, fresh_sample: bool = False,
                      exchange: HttpExchange | None = None, admission: AdmissionRequest | None = None) -> dict[str, JsonValue]:  # pm-lint: allow PM004 -- provider response JSON
        """Wait through temporary failures until recovery or cancellation.

        Production waits have no retry quota. An explicit transient_retries
        bound permits finite diagnostics; exhaustion raises ModelError.
        Invalid JSON, provider-filtered output and permanent HTTP errors fail
        directly. Cancellation interrupts in-flight I/O and retry waits.

        The returned mapping is the provider's JSON body. It stays open here
        because each route has its own shape; the caller validates it (for chat
        through :class:`~pm.llm.activation.ChatResult`) or reads named fields.
        """
        if cancel is not None and cancel.is_set():
            raise asyncio.CancelledError
        headers: dict[str, str] = {}
        key = self.connection.api_key.get_secret_value()
        if key:
            headers["Authorization"] = f"Bearer {key}"
        request_hash: str | None = None
        chat = method == "POST" and route == "chat/completions"
        cached_chat = chat and self.connection.io.completion_cache and not self.live_test and not fresh_sample
        if chat and exchange is None:
            payload = dict(payload or {})
            if "seed" not in payload:
                payload["seed"] = secrets.randbelow(2**31)
            routing = self.connection.chat_routing
            if routing is not None:
                routing.apply(payload)  # pm-lint: allow PM005 -- OpenRouter chat body before hashing and transport
        if exchange is not None:
            if not chat or not fresh_sample:
                raise ValueError("A compiled exchange requires a fresh chat request.")
            headers["Content-Type"] = "application/json"
            if urlsplit(self.connection.base_url).hostname == "openrouter.ai":
                headers["X-OpenRouter-Cache"] = "false"
        # The read timeout includes time queued inside a local inference server.
        receipt = CallReceipt(self.database if chat else None, self.connection.model,
                              exchange.attempt_id if exchange is not None else None, cancel=cancel)
        async with receipt, httpx.AsyncClient(timeout=httpx.Timeout(self.connection.request_timeout_seconds, connect=10.0)) as client:
            retries = 0
            while True:
                if cancel is not None and cancel.is_set():
                    raise asyncio.CancelledError
                failure = None
                study_reservation: str | None = None
                try:
                    model_request = chat or method == "POST" and route in ("embeddings", "rerank", "../alpha/decisions")
                    ticket = exchange.admission if exchange is not None else admission
                    capacity = connection_admission(self.connection).slot(cancel, ticket) if model_request else nullcontext()
                    async with capacity:
                        if chat:
                            if request_hash is None and self.database is not None:
                                assert payload is not None
                                request_hash = completion_hash(self.connection.base_url, payload)
                                receipt.request_hash = request_hash
                                content = await prepare_prompt(self.database, request_hash, payload, cancel)  # pm-lint: allow PM005 -- exact HTTP wire payload
                                conversation = conversation_cache() or self.conversation
                                previous_hash = conversation.previous_hash
                                conversation.previous_hash = request_hash
                                if cached_chat and previous_hash != request_hash and content is not None:
                                    self.cache_hits += 1
                                    receipt.cached = True
                                    receipt.response = content
                                    return TypeAdapter(dict[str, JsonValue]).validate_json(content)
                            if self.study_budget is not None and exchange is None:
                                study_reservation = self.study_budget.reserve(route, None)
                            if exchange is None:
                                self.request_count += 1
                                response = await cancellable(client.request(method, f"{self.connection.base_url}/{route}",
                                                                            headers=headers, json=payload), cancel)  # pm-lint: allow PM005 -- httpx wire headers and body
                            else:
                                exchange.begin_post()
                                self.request_count += 1
                                try:
                                    response = await cancellable(client.request(method, f"{self.connection.base_url}/{route}",
                                        headers=headers, content=exchange.body.encode("utf-8")), cancel)  # pm-lint: allow PM005 -- httpx wire headers
                                except (httpx.TransportError, asyncio.CancelledError) as error:
                                    exchange.finish_post(None, None, type(error).__name__, None)
                                    raise
                                cache_status = response.headers.get("X-OpenRouter-Cache-Status")
                                exchange.finish_post(response.status_code, cache_status, None,
                                                     response.content if response.is_success else None)
                                if cache_status and cache_status.upper() == "HIT":
                                    raise ModelError("The provider returned a cached generation for a fresh request.")
                        else:
                            if method == "POST" and self.study_budget is not None:
                                study_reservation = self.study_budget.reserve(route, None)
                            self.request_count += 1
                            response = await cancellable(client.request(method, f"{self.connection.base_url}/{route}",
                                                                         headers=headers, json=payload), cancel)
                    if study_reservation is not None and self.study_budget is not None:
                        if response.is_success:
                            self.study_budget.settle(study_reservation, response.content)
                        else:
                            self.study_budget.uncertain(study_reservation)
                except httpx.TransportError:
                    if study_reservation is not None and self.study_budget is not None:
                        self.study_budget.uncertain(study_reservation)
                    # A transport failure is retryable: the request may never
                    # have reached the model, and the wait has no quota.
                    failure = "Model connection failed. Check the endpoint."
                else:
                    if response.is_error:
                        provider_error_text = response.text.lower()
                        context_overflow_markers = (
                            "context_length_exceeded", "maximum context length",
                            "exceed_context_size", "prompt is too long", "input is too long",
                            "exceeds the available context", "exceeds the context window",
                        )
                        if any(marker in provider_error_text for marker in context_overflow_markers):
                            from pm.context_render.budget import RequiredContextTooLarge
                            raise RequiredContextTooLarge(
                                f"The model rejected the rendered prompt as too large (HTTP {response.status_code}).")
                    if rejected_message_protocol(response):
                        raise ModelError("The model rejected the message protocol. Inspect the tool-call transcript.")
                    if transient_status(method, response.status_code):
                        failure = f"Model service returned HTTP {response.status_code}."
                    elif not response.is_success:
                        raise ModelRequestRejected(f"Model request rejected ({http_failure_reason(response)}).",
                                                   status_code=response.status_code)
                    else:
                        try:
                            data = TypeAdapter[dict[str, JsonValue]](dict[str, JsonValue]).validate_json(response.content)
                        except ValueError as error:
                            if chat:
                                raise RetryableCompletionError("The model service returned invalid completion JSON.") from error
                            raise ModelError("The model service returned invalid JSON.") from error
                        if "error" in data:
                            raise ModelError("The model service returned an invalid result or an API error.")
                        provider_error = completion_error(data)
                        if provider_error is not None:
                            raise provider_error
                        if request_hash is not None and self.database is not None:
                            receipt.response = response.content
                            await save_completion(self.database, request_hash, response.content, cancel)
                        return TypeAdapter[dict[str, JsonValue]](dict[str, JsonValue]).validate_python(data)
                # Exhaustion is only reachable through an explicit diagnostic
                # bound. Production keeps the same request until cancellation.
                if self.transient_retries is not None and retries >= self.transient_retries:
                    raise ModelError(failure) from None
                retries += 1
                logging.getLogger(__name__).warning("Model request retry route=%s attempt=%s delay_seconds=%s",
                                                    route, retries, self.retry_delay_seconds)
                limit = str(self.transient_retries) if self.transient_retries is not None else "until cancellation"
                print(f"{failure} Retrying in {self.retry_delay_seconds:g} seconds "
                      f"({retries}/{limit}).", file=sys.stderr)
                await cancellable(asyncio.sleep(self.retry_delay_seconds), cancel)
