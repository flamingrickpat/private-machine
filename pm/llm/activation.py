"""Explicit model activation and active-call ownership.

Finite startup scripts run only during activate(). Production activation keeps
retrying until the endpoint serves the configured alias, so a stopped server
pauses the caller instead of raising ModelError. A failed script and a wrong
served alias follow the same wait. Cancellation ends every wait, and live
tests still fail on the first error. Logic errors retain their tracebacks.
The owner covers clients in this process, not unrelated external model users.
The chat client checks visible prose before returning a sample to a workflow.
The caller owns resampling within the decision's remaining attempt budget.
"""
from __future__ import annotations

from pm.utils.operating_system import OperatingSystem
import asyncio
import json
import httpx
import logging
import re
import secrets
from collections import Counter
from pm.llm.chat_protocol import ChatProfile, FittedChatRequest, PreparedChat, prepare_chat
from pm.llm.compiler_exchange import HttpExchange
from collections.abc import Sequence
from contextlib import contextmanager
from pathlib import Path
from threading import Event, Lock
from typing import TypedDict, Required, Literal
from collections.abc import Generator

from pydantic import BaseModel, ConfigDict, Field, ValidationError, JsonValue, TypeAdapter

from pm.llm.http_client import EmptyCompletionError, JsonClient, ModelError, RetryableCompletionError, cancellable, EndpointRetry
from pm.llm.config import Connection
from pm.llm.prompt_encoding import TurnInput
from pm.llm.completion import Completion, Reasoning, ProviderTokenUsage
from pm.llm.http_client import TruncatedCompletionError
from pm.llm.generation import GenerationSettings, ResponseFormat
from pm.context_render.turns import Role, Turn, ProviderState, ToolCall
from pm.context_render.prompt import RenderSettings, require_rendered_prompt
from pm.constants import AGENT_CONTEXT_WINDOW_TOKENS
from pm.context_render.budget import RequiredContextTooLarge


class ModelDiscoveryLimits(TypedDict, total=False):
    """The serving limits that a local endpoint reports for one model.

    A local server states its loaded context window here. The overlay reads it
    only as a fallback, because a training context is not a serving limit.
    """

    n_ctx: int


class ModelDiscoveryReasoning(TypedDict, total=False):
    """The reasoning support that a hosted catalog advertises for one model."""

    supports_max_tokens: bool


class ModelDiscoveryProvider(TypedDict, total=False):
    """The provider-side caps that a hosted catalog publishes for one model."""

    max_completion_tokens: int | None


class ModelDiscoveryEntry(TypedDict, total=False):
    """One entry of a provider model catalog (``GET /models``).

    Only the fields this runtime reads are named. A provider can publish more
    optional fields, and the entry keeps them untouched.
    """

    id: Required[str]
    context_length: int
    reasoning: ModelDiscoveryReasoning
    top_provider: ModelDiscoveryProvider
    supported_parameters: list[str]
    meta: ModelDiscoveryLimits


def script_command(script: Path) -> list[str]:
    """Return the interpreter and arguments for one finite startup script.

    Raises ModelError for a missing script or an unsupported suffix, so a
    wrong config entry fails before any process starts.
    """
    if not script.is_file():
        raise ModelError("The startup script does not exist. Correct startup_script in the config.")
    if script.suffix.lower() not in {".ps1", ".py", ".sh"}:
        raise ModelError("Use a finite .ps1, .sh, or .py startup script.")
    return OperatingSystem.script_command(script)


async def run_startup(script: Path, cancel: Event | None = None) -> None:
    """Run one finite startup script and wait for its exit code.

    A nonzero exit raises ModelError with the code only; the script's output
    stays in its own local log. ``cancel`` stops the process and re-raises
    ``asyncio.CancelledError`` so the owner's cancellation is never swallowed.
    """
    if cancel is not None and cancel.is_set():
        raise asyncio.CancelledError
    process = await OperatingSystem.start_async_process(script_command(script), cwd=script.parent)
    try:
        code = await cancellable(process.wait(), cancel)
        if code != 0:
            raise ModelError(f"The model startup script failed (exit {code}). Check the script's local log.")
    finally:
        await OperatingSystem.terminate_async_process(process)


class ModelActivation:
    """Own which model this process admits calls for, and who may switch it.

    Endpoints in one load group share readiness, a switch lock and a load
    epoch. A generation holds a lease on the observed epoch until the HTTP
    call finishes. Configured independent load groups can serve concurrently.
    """

    def __init__(self, database: Path | None = None) -> None:
        self.database = database
        self._lock = Lock()
        self.group_id: str | None = None
        self._groups: dict[str, ModelActivation] = {}  # pm-lint: allow PM004 -- named independent model load groups
        self.load_epoch = 0
        self._active_calls = 0
        self._switching = False
        self._ready: dict[str, str] = {}
        self._metadata: dict[tuple[str, str], ModelDiscoveryEntry] = {}

    def for_connection(self, connection: Connection) -> ModelActivation:
        """Return the sole activation owner for all models that can evict each other."""
        group = connection.load_group_id
        if group is None or group == self.group_id:
            return self
        with self._lock:
            if group not in self._groups:
                child = ModelActivation(self.database)
                child.group_id = group
                self._groups[group] = child
            return self._groups[group]

    def is_ready(self, connection: Connection) -> bool:
        """Return whether this owner admits calls for the resolved alias."""
        with self._lock:
            return not self._switching and self._ready.get(connection.base_url) == connection.model

    async def activate(self, connection: Connection, *, cancel: Event | None = None,
                       live_test: bool = False) -> None:
        """Activate the connection. Wait as long as the endpoint is not ready.

        A closed port, a model that is still loading, and a failed startup
        script are repeated until the endpoint serves the configured alias.
        The caller waits instead of failing, so an endpoint restart resumes
        the paused work. A wait for a busy model also clears, because the
        active calls finish. ``cancel`` ends the wait with
        ``asyncio.CancelledError``. ``live_test=True`` fails on the first
        error, which is what tests and diagnostic gates need.
        """
        retry = EndpointRetry(f"Model {connection.model} at {connection.base_url}", cancel, live_test=live_test)
        while True:
            try:
                return await self._activate(connection, cancel=cancel, live_test=live_test)
            except (ModelError, httpx.HTTPError) as error:
                await retry.wait(error)


    async def _activate(self, connection: Connection, *, cancel: Event | None = None,
                        live_test: bool = False) -> None:
        """Try activation once. Readiness and errors follow the old contract."""
        logger = logging.getLogger(__name__)
        logger.info("Model activation start model=%s endpoint=%s", connection.model, connection.base_url)
        with self._lock:
            if not self._switching and self._ready.get(connection.base_url) == connection.model:
                return
            if self._active_calls or self._switching:
                raise ModelError("A model is in use. Finish active calls before activation.")
            self._switching = True
            # A script can switch GPU ownership across ports. Recheck each later group.
            self._ready.clear()
        try:
            if connection.startup_script is not None:
                await run_startup(connection.startup_script, cancel)
            result = ModelCatalog.model_validate(await JsonClient(connection, live_test=live_test).request("GET", "models", cancel=cancel))
            try:
                aliases = {entry["id"] for entry in result.data}
            except (KeyError, TypeError):
                raise ModelError("Model discovery returned an invalid model list.") from None
            if connection.model not in aliases:
                raise ModelError("The endpoint does not advertise the configured model alias.")
            with self._lock:
                self.load_epoch += 1
                self._ready[connection.base_url] = connection.model
                # Keep the catalog entry so a later call can read the served
                # context window and the advertised reasoning support.
                self._metadata[(connection.base_url, connection.model)] = next(
                    entry for entry in result.data if entry["id"] == connection.model)
            from pm.llm.workflow_sessions import invalidate_serving_context
            invalidate_serving_context(connection)
        finally:
            with self._lock:
                self._switching = False
            logger.info("Model activation exit model=%s ready=%s", connection.model, self.is_ready(connection))

    @contextmanager
    def use(self, connection: Connection, *, expected_epoch: int | None = None) -> Generator[None, None, None]:
        """Hold one active call so no activation can switch the model meanwhile."""
        with self._lock:
            if expected_epoch is not None and expected_epoch != self.load_epoch:
                raise RuntimeError(f"Model {connection.model} was built for load epoch {expected_epoch}, "
                                   f"but the current epoch is {self.load_epoch}.")
            if self._switching or self._ready.get(connection.base_url) != connection.model:
                raise ModelError("Activate the configured model before a generation group.")
            self._active_calls += 1
        try:
            yield
        finally:
            with self._lock:
                self._active_calls -= 1

    def metadata(self, connection: Connection) -> ModelDiscoveryEntry:
        """Return a copy of the discovery metadata of the active model.

        Activation owns the stored entry; a caller gets its own mapping so no
        reader can change what a later reasoning budget reads.
        """
        with self._lock:
            entry = self._metadata[(connection.base_url, connection.model)]
        return ModelDiscoveryEntry(**entry)


class ChatFunctionCall(BaseModel):
    model_config = ConfigDict(extra="allow")
    name: str
    arguments: str


class ChatToolCall(BaseModel):
    model_config = ConfigDict(extra="allow")
    id: str
    type: Literal["function"] = "function"
    function: ChatFunctionCall


# Count whole words, excluding digits, single letters and parts of identifiers.
PROSE_WORD = re.compile(r"\b[^\W\d_]{2,}\b")
PROSE_WORD_REPEAT_LIMIT = 32


def _structured_reply(content: str) -> bool:
    """Recognize prompt-requested JSON even when there is no wire schema."""
    candidate_json = content.strip()
    if candidate_json.startswith("```") and candidate_json.endswith("```"):
        candidate_json = candidate_json.partition("\n")[2][:-3].strip()
    if not candidate_json.startswith(("{", "[")):
        return False
    try:
        json.loads(candidate_json)
    except json.JSONDecodeError:
        # Bracketed narration still needs checking.
        return False
    return True


class ChatMessage(BaseModel):
    """One provider assistant message, keeping provider extras for replay.

    ``content`` stays separate from ``reasoning``, ``reasoning_content``, and
    the signed ``reasoning_details`` that a later tool turn can replay.
    Unexpected provider fields are kept because ``extra="allow"``.
    """

    model_config = ConfigDict(extra="allow", hide_input_in_errors=True)
    content: str | None = None
    tool_calls: list[ChatToolCall] = Field(default_factory=list[ChatToolCall])
    reasoning: str | None = None
    reasoning_content: str | None = None
    reasoning_details: list[dict[str, JsonValue]] | None = None

    def check_repetition(self, response_format: ResponseFormat | None) -> None:
        """Reject a stuck final answer before its text can enter working memory.

        A loop may vary its wording and end normally. Count frequent content
        words across the whole answer as well as checking for a repeated suffix.
        Tool arguments, private reasoning and repeated JSON keys are outside
        this check. Only counts enter diagnostics, preserving private text.
        """
        if not self.content or self.tool_calls:
            return
        if response_format is not None and response_format.type != "text":
            return
        words = self.content.split()
        if len(words) >= 96:
            last_word = words[-1].casefold().strip(".,")
            if last_word.isalpha() and all(word.casefold().strip(".,") == last_word for word in words[-96:]):
                raise RetryableCompletionError("The completion ended with 96 repetitions of the same word.")

        counts = Counter(PROSE_WORD.findall(self.content.casefold()))
        frequent = [word for word, count in counts.items() if count > PROSE_WORD_REPEAT_LIMIT]
        if len(frequent) < 2 or _structured_reply(self.content):
            return

        # Avoid loading the scientific stack on ordinary short completions.
        from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

        repetitions = [counts[word] for word in frequent if word not in ENGLISH_STOP_WORDS]
        if len(repetitions) >= 2:
            repetitions.sort(reverse=True)
            raise RetryableCompletionError(
                f"Two distinct content words occurred {repetitions[0]} and {repetitions[1]} times in the completion.")


class ChatChoice(BaseModel):
    """One provider choice. ``finish_reason`` decides whether it is usable."""

    model_config = ConfigDict(extra="allow", hide_input_in_errors=True)
    message: ChatMessage
    finish_reason: str | None = None


class ChatResult(BaseModel):
    """One non-streaming chat completion with its usage and provider extras."""

    model_config = ConfigDict(extra="allow", hide_input_in_errors=True)
    model: str
    choices: list[ChatChoice] = Field(min_length=1)
    provider: str | None = None

    @property
    def text(self) -> str:
        """Return final text without substituting reasoning or tool arguments."""
        return self.choices[0].message.content or ""

    def completion(self) -> Completion:
        """Normalize the provider result while retaining separate reasoning.

        Signed reasoning details stay available for replay on tool turns.
        Provider usage and final content remain distinct from that reasoning.
        """
        choice = self.choices[0]
        message = choice.message
        details = json.dumps(message.reasoning_details, ensure_ascii=False) if message.reasoning_details is not None else None
        state = ProviderState(message.reasoning, message.reasoning_content, details)
        turn = Turn(Role.Assistant, message.content or "", tuple(ToolCall(call.id, call.function.name, call.function.arguments) for call in message.tool_calls), provider_state=state)
        reasoning = Reasoning(message.reasoning or message.reasoning_content or "", details)
        usage = ProviderTokenUsage.model_validate((self.model_extra or {}).get("usage") or {})
        return Completion(turn, reasoning, usage, self.model, choice.finish_reason)



OPENROUTER_HOST = "openrouter.ai"




class ModelCatalog(BaseModel):
    data: list[ModelDiscoveryEntry]


class ChatClient:
    """Send neutral turns to one activated connection and check the result.

    Reasoning budgets are resolved against the activated model metadata, image
    tags become provider parts, and the response is validated into
    :class:`ChatResult`. A truncated, filtered, or empty completion raises
    instead of returning a partial answer.
    """

    def __init__(self, connection: Connection, activation: ModelActivation, *, live_test: bool = False) -> None:
        self.connection = connection
        self.activation = activation
        self.client = JsonClient(connection, live_test=live_test)
        self.client.database = activation.database

    async def complete(self, messages: Sequence[TurnInput], *, cancel: Event | None = None,
                       settings: GenerationSettings = GenerationSettings()) -> ChatResult:
        """Return one validated completion for these turns."""
        if cancel is not None and cancel.is_set():
            raise asyncio.CancelledError
        from pm.llm.workflow_sessions import agent_context
        from pm.llm.prompt_encoding import normalize_turns
        from pm.llm.protocol_context import reserve_protocol
        capacity = await agent_context(self.connection, cancel if cancel is not None else Event(),
                                                live_test=self.client.live_test)
        limits = RenderSettings(context_window=capacity.context_window, input_fraction=self.connection.context_input_fraction,
            reserved_output_tokens=settings.output_allowance(self.connection.completion_token_limit), correction_tokens=0)
        limits = reserve_protocol(limits, settings)
        prompt = require_rendered_prompt("chat transport", tuple(normalize_turns(messages)), limits)
        return await self._send_fitted(FittedChatRequest(prompt, settings, limits), cancel)

    async def _send_fitted(self, request: FittedChatRequest, cancel: Event | None) -> ChatResult:
        """Encode the measured turns with the generation options reserved at preparation."""
        profile = ChatProfile(endpoint=self.connection.base_url, model=self.connection.model,
            banned_providers=self.connection.banned_providers,
            provider=self.connection.provider, require_reasoning=self.connection.require_reasoning,
            output_tokens=request.limits.reserved_output_tokens)
        generation = request.generation.with_default_effort(self.connection.io.reasoning_effort)
        request = FittedChatRequest(request.prompt, generation, request.limits, request.expected_load_epoch)
        seed = generation.study_seed if generation.study_seed is not None else secrets.randbelow(2**31)
        wire = prepare_chat(request, profile, seed, canonical=False)
        return await self.send_prepared(request, wire, cancel)

    async def send_prepared(self, request: FittedChatRequest, wire: PreparedChat, cancel: Event | None,
                            exchange: HttpExchange | None = None) -> ChatResult:
        """Send the already encoded request under the shared model lease and admission limit."""
        if request.limits.context_window > AGENT_CONTEXT_WINDOW_TOKENS:
            raise RequiredContextTooLarge(
                f"{request.prompt.operation} was fitted with {request.limits.context_window} tokens. "
                f"Rebuild under the PM agent limit of {AGENT_CONTEXT_WINDOW_TOKENS}.")
        payload = TypeAdapter(dict[str, JsonValue]).validate_json(wire.body)
        settings = request.generation
        with self.activation.use(self.connection, expected_epoch=request.expected_load_epoch):
            try:
                response = await self.client.request("POST", "chat/completions", payload=payload, cancel=cancel,
                                                     fresh_sample=settings.fresh_sample, exchange=exchange)
            except TruncatedCompletionError as error:
                headroom = request.limits.context_window - request.prompt.estimated_tokens - request.limits.protocol_tokens
                provider = self.activation.metadata(self.connection).get("top_provider", {})
                error.output_headroom = min(headroom, provider.get("max_completion_tokens") or headroom)
                raise
        try:
            result = ChatResult.model_validate(response)
        except ValidationError as error:
            raise RetryableCompletionError("The model service returned an invalid chat completion.") from error
        if result.model != self.connection.model:
            raise ModelError("The completion model does not match the activated model alias.")
        message = result.choices[0].message
        if not (message.content or "").strip() and not message.tool_calls:
            raise EmptyCompletionError("The model returned no content or tool call. Inspect its generation config.")
        message.check_repetition(settings.response_format)
        if wire.reasoning_excluded:
            # Local servers can retain reasoning in their wire response. Hide
            # it here too, while preserving final content, usage and raw logs.
            for choice in result.choices:
                choice.message.reasoning = None
                choice.message.reasoning_content = None
                choice.message.reasoning_details = None
        return result


class OpenAICompletionBackend:
    """Normalize an activated chat client into the shared completion contract."""

    def __init__(self, client: ChatClient) -> None:
        self.client = client

    async def complete(self, turns: Sequence[TurnInput], *, cancel: Event | None = None,
                       settings: GenerationSettings = GenerationSettings()) -> Completion:
        """Return content and reasoning separately; transport errors propagate."""
        result = await self.client.complete(turns, cancel=cancel, settings=settings)
        return result.completion()
