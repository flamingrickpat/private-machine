"""Resolve model config without network calls or process changes.

Invalid configuration raises ValueError with redacted input. The selected YAML
owns endpoint, credential, cache, and prompt logging settings.
"""
from __future__ import annotations

from enum import StrEnum
from typing import TYPE_CHECKING, Literal
from pathlib import Path
from urllib.parse import urlsplit

import yaml

from pm.constants import DEFAULT_VALIDATION_ATTEMPTS
from pm.utils import yaml_util
from pydantic import BaseModel, ConfigDict, Field, JsonValue, SecretStr, StrictInt, field_validator, model_validator

from pm.llm.mcp_config import MinecraftConfig, ToolCallConfig
from pm.context_render.prompt import RendererCaptureOptions


if TYPE_CHECKING:
    from pm.context_render.compiler.retrieval import EmbeddingProfile


class LlmPreset(StrEnum):
    """The chat connections that every config must define."""

    Default = "Default"
    UnitTestEvaluator = "UnitTestEvaluator"


class InferenceIO(BaseModel):
    """Routing, generation, replay and prompt evidence settings for a model request."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    banned_providers: tuple[str, ...] = Field(default=(),
        description="OpenRouter chat providers to exclude, by base slug. Empty allows all. Ignored on other hosts.")

    @field_validator("banned_providers")
    @classmethod
    def provider_slugs(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        """A base slug covers all of a provider's endpoints, including quantization variants."""
        names = {name.strip().casefold() for name in values}
        if any(not name or "/" in name or any(char.isspace() for char in name) for name in names):
            raise ValueError("Use nonempty OpenRouter base slugs such as 'nextbit', without endpoint suffixes.")
        return tuple(sorted(names))

    validation_attempts: StrictInt = Field(default=DEFAULT_VALIDATION_ATTEMPTS, ge=1,
        description="Maximum samples for one output validation, including the initial answer.")
    max_attempts_before_disable_thinking: StrictInt = Field(default=4, ge=0,
        description="Triage repairs allowed to think after the initial answer. Zero disables thinking from repair one.")
    reasoning_effort: Literal["off", "low", "high", "xhigh"] | None = Field(default=None,
        description="Chat reasoning effort when the call has no more specific controls. Unset uses the model default.")
    transient_retries: StrictInt | None = Field(default=None, ge=0,
        description="HTTP retries per request after transient errors. Zero disables them. Unset waits until cancellation or a deadline.")
    completion_cache: bool = Field(default=True, description="Replay matching completions from disk.")
    cache_directory: Path = Field(default=Path("~/.pm/private-machine/cache"))
    prompt_log: bool = Field(default=True, description="Write request and response evidence.")
    prompt_log_directory: Path | None = Field(default=None,
        description="Override the persona prompt directory. Paths are relative to this YAML.")
    single_slot_lock: Path | None = Field(default=None,
        description="Share one chat slot across processes using this lock file. Relative paths start beside this YAML.")


class PoolScheduling(BaseModel):
    """Limits for one shared inference queue. Unidentified legacy calls share a character bucket."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    aging_seconds: float = Field(default=60, gt=0, description="A fitting waiter older than this enters oldest-first admission.")
    max_per_character: StrictInt | None = Field(default=None, gt=0)
    max_background: StrictInt | None = Field(default=None, gt=0, description="Combined private, optimization and reconsolidation ceiling.")
    max_optimization: StrictInt | None = Field(default=None, gt=0)
    max_reconsolidation: StrictInt | None = Field(default=None, gt=0)


class ProviderSelection(BaseModel, frozen=True):
    """OpenRouter chat routing fields. Omit unused fields from the actual request."""

    only: tuple[str, ...] | None = None
    allow_fallbacks: Literal[False] | None = None
    ignore: tuple[str, ...] | None = None

    @classmethod
    def for_endpoint(cls, endpoint: str, pin: str | None, banned: tuple[str, ...]) -> ProviderSelection | None:
        if urlsplit(endpoint).hostname != "openrouter.ai":
            return None
        if pin is not None:
            if pin.partition("/")[0].strip().casefold() in banned:
                raise ValueError("The pinned OpenRouter provider is also in inference_io.banned_providers.")
            return cls(only=(pin,), allow_fallbacks=False)
        return cls(ignore=banned) if banned else None

    def apply(self, body: dict[str, JsonValue]) -> None:  # pm-lint: allow PM004 -- OpenRouter chat wire fields
        """Preserve per-request parameter requirements when filtering the provider pool."""
        existing = body.get("provider")
        if existing is not None and not isinstance(existing, dict):
            raise ValueError("OpenRouter provider routing must be an object.")
        fields = dict(existing or {})
        if self.only is not None:
            fields.pop("order", None)
            fields.pop("ignore", None)
            fields["only"] = list(self.only)
            fields["allow_fallbacks"] = False
        elif self.ignore:
            exclusions = fields.get("ignore")
            if exclusions is None:
                exclusions = []
            if not isinstance(exclusions, list) or not all(isinstance(item, str) for item in exclusions):
                raise ValueError("OpenRouter provider.ignore must contain provider slugs.")
            fields["ignore"] = [*exclusions, *(item for item in self.ignore if item not in exclusions)]
        body["provider"] = fields


class Connection(BaseModel):
    """One resolved chat connection, including its credential.

    ``auto`` is not a connection: the runtime selects a preset by name, so no
    global environment variable can silently change the target model.
    ``context_input_fraction`` is the share of the serving context that input
    may use; the rest belongs to chat framing, the response, and estimate error.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    base_url: str
    model: str = Field(min_length=1)
    disable_threading: bool = Field(default=False, strict=True)
    provider: str | None = Field(default=None, min_length=1)
    capacity_pool_id: str | None = Field(default=None, min_length=1, description="Shared serving slots across endpoint URLs.")
    load_group_id: str | None = Field(default=None, min_length=1, description="Models that can evict each other share this load group.")
    shared_context_tokens: int | None = Field(default=None, gt=0, description="Total shared KV allocation; divided among configured slots.")
    compiler_timeout_seconds: float | None = Field(default=None, gt=0, description="Wall-clock deadline for a compiled invocation, including discovery, queue and repairs.")
    profile_revision: str | None = Field(default=None, description="Operator revision of deployed checkpoint, tokenizer and template for compiler compatibility.")
    require_reasoning: bool = Field(default=False, strict=True,
        description="Force reasoning on for endpoints that reject requests with reasoning disabled.")
    api_key: SecretStr = SecretStr("")
    startup_script: Path | None = None
    io: InferenceIO = Field(default_factory=InferenceIO, exclude=True)
    # Remote services can omit serving limits. This optional bound applies
    # to workflow classification, native agents, and direct project decisions.
    context_window: StrictInt | None = Field(default=None, gt=0)
    # Reserve the remainder for chat framing, response, and estimation error.
    context_input_fraction: float = Field(default=0.8, gt=0, lt=1, strict=True)
    # Cap the resolved serving context without increasing the model's limit.
    override_context: StrictInt | None = Field(default=None, gt=0)
    # Bound one ordinary visible completion. Without this, a completion may run
    # to the provider's whole output ceiling: a degenerate repetition sample then
    # costs minutes of wall clock and holds an admission slot the whole time.
    # ``None`` disables the cap. Hidden reasoning has its own smaller budget.
    completion_token_limit: StrictInt | None = Field(default=8192, gt=0)
    retry_completion_token_limit: StrictInt | None = Field(default=None, gt=0,
        description="Largest completion to request after repeated output truncation, subject to serving headroom.")

    max_concurrent_requests: StrictInt = Field(default=8,
        description="Shared endpoint request slots. Values <=0 or >=9999 mean unlimited.")
    pool_scheduling: PoolScheduling = Field(default_factory=PoolScheduling)
    request_timeout_seconds: float | None = Field(default=None, gt=0,
        description="HTTP read/write/pool timeout in seconds, including time queued at the server; null means unlimited.")

    @model_validator(mode="after")
    def validate_pool_capacity(self) -> Connection:
        if self.shared_context_tokens is not None and not 0 < self.max_concurrent_requests < 9999:
            raise ValueError("A shared context allocation requires a finite slot count.")
        if self.shared_context_tokens is not None and self.shared_context_tokens < self.max_concurrent_requests:
            raise ValueError("The shared context allocation must supply at least one token per slot.")
        return self

    @property
    def chat_routing(self) -> ProviderSelection | None:
        """Resolve the same chat policy for PM and pm-coder."""
        return ProviderSelection.for_endpoint(self.base_url, self.provider, self.io.banned_providers)

    @property
    def banned_providers(self) -> tuple[str, ...]:
        """The exclusions which actually affect this connection's replay identity."""
        policy = self.chat_routing  # pm-lint: allow PM003 -- resolved routing value from a property
        return policy.ignore if policy and policy.ignore else ()

    @field_validator("base_url")
    @classmethod
    def check_url(cls, value: str) -> str:
        parts = urlsplit(value)
        if parts.scheme not in {"http", "https"} or not parts.hostname:
            raise ValueError("Use an HTTP or HTTPS model URL.")
        if parts.username or parts.password or parts.query or parts.fragment:
            raise ValueError("Keep credentials and query parameters out of the model URL.")
        return value.rstrip("/")

    @field_validator("startup_script", mode="before")
    @classmethod
    def empty_script(cls, value: object) -> object:
        """Read an empty YAML value as "no startup script"."""
        return None if value == "" else value


class ConnectionConfig(Connection):
    """An endpoint as written in YAML."""

    api_key: SecretStr | None = None
    api_key_env: str | None = Field(default=None, exclude=True)

    def resolve(self) -> Connection:
        """Resolve one configured endpoint to a complete request connection."""
        if self.api_key_env is not None:
            raise ValueError(f"Move {self.api_key_env} into api_key in your local model YAML.")
        key = self.api_key or SecretStr("")
        return Connection(base_url=self.base_url, model=self.model, api_key=key, startup_script=self.startup_script, io=self.io,
                          disable_threading=self.disable_threading, provider=self.provider, profile_revision=self.profile_revision,
                          compiler_timeout_seconds=self.compiler_timeout_seconds, require_reasoning=self.require_reasoning, capacity_pool_id=self.capacity_pool_id,
                          load_group_id=self.load_group_id, shared_context_tokens=self.shared_context_tokens,
                          context_window=self.context_window, context_input_fraction=self.context_input_fraction,
                          override_context=self.override_context,
                          completion_token_limit=self.completion_token_limit,
                          retry_completion_token_limit=self.retry_completion_token_limit,
                          max_concurrent_requests=self.max_concurrent_requests, pool_scheduling=self.pool_scheduling,
                          request_timeout_seconds=self.request_timeout_seconds)


class EmbeddingConfig(ConnectionConfig):
    """The shared embedding connection and the vector size it returns."""

    dimensions: int = Field(gt=0)
    response_model: str | None = None

    def compiler_profile(self) -> EmbeddingProfile:
        """Freeze the non-secret service identity used to compare retrieval recipes."""
        from pm.context_render.compiler.retrieval import EmbeddingProfile
        return EmbeddingProfile(endpoint=self.base_url, model=self.model, dimensions=self.dimensions,
                                response_model=self.response_model, revision=self.profile_revision)

    @model_validator(mode="before")
    @classmethod
    def legacy_options(cls, value: object) -> object:
        """Accept old files while removing unused embedding cache settings."""
        if isinstance(value, dict):
            return {key: item for key, item in value.items() if key not in {"cache_dir", "legacy_cache_dir"}}
        return value

    @model_validator(mode="after")
    def remote_lifetime(self) -> "EmbeddingConfig":
        if self.startup_script is not None:
            raise ValueError("The shared embedding service does not use a chat startup script.")
        return self


class CompilerRoute(BaseModel):
    """Override the compiled agent's default connection, optionally for one named character."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    prompt_id: str = Field(min_length=1)
    ghost_name: str | None = None
    endpoint_id: str = Field(min_length=1)
    fallback_endpoint_ids: tuple[str, ...] = ()
    readiness_timeout_seconds: float | None = Field(default=None, gt=0)



def compiler_route(routes: tuple[CompilerRoute, ...], prompt_id: str, ghost_name: str) -> CompilerRoute | None:
    """Look up a character override before a prompt-wide route without activating any pools."""
    for scope in (ghost_name, None):
        for route in routes:
            if route.prompt_id == prompt_id and route.ghost_name == scope:
                return route
    return None


class OptimizerConfig(BaseModel):
    """Chat limits for ghost studies. Keep the chosen model, provider and credentials."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    override_context: StrictInt = Field(default=262144, gt=0, description="Maximum serving context per optimizer slot.")
    completion_token_limit: StrictInt = Field(default=65536, gt=0, description="Combined reasoning and answer allowance.")
    max_concurrent_requests: StrictInt | None = Field(default=None, gt=0,
        description="Optimizer slots. Null inherits each endpoint's normal admission limit.")
    require_reasoning: bool = Field(default=True, strict=True, description="Keep thinking enabled during study repairs.")
    reasoning_effort: Literal["low", "high", "xhigh"] | None = Field(default=None,
        description="Optimizer reasoning effort. Null uses the provider default without a separate reasoning budget.")

    @model_validator(mode="after")
    def check_headroom(self) -> "OptimizerConfig":
        if self.completion_token_limit >= self.override_context:
            raise ValueError("Optimizer completion_token_limit must leave room for input inside override_context.")
        return self

    def apply(self, endpoint: ConnectionConfig) -> ConnectionConfig:
        """Override only chat sizing and thinking. Discovery still enforces the real serving limit."""
        slots = self.max_concurrent_requests if self.max_concurrent_requests is not None else endpoint.max_concurrent_requests
        io = endpoint.io.model_copy(update={"reasoning_effort": self.reasoning_effort})  # pm-lint: allow PM005 -- study effort
        configured = endpoint.model_copy(update={  # pm-lint: allow PM005 -- typed optimizer limits
            "io": io,
            "override_context": self.override_context, "completion_token_limit": self.completion_token_limit,
            "require_reasoning": endpoint.require_reasoning or self.require_reasoning,
            "max_concurrent_requests": slots, "retry_completion_token_limit": None,
        })
        return ConnectionConfig.model_validate(configured)


class ModelConfig(BaseModel):
    """The model configuration file: chat connections, embeddings, and the companion's MCP tools.

    ``tool_call`` is optional. Without it the companion has no MCP tools
    (:class:`pm.llm.mcp_config.ToolCallConfig`).

    ``minecraft`` is optional. Without it the companion has no Minecraft body:
    no world poll, no live body read in the assistant, and no startup probe
    (:class:`pm.llm.mcp_config.MinecraftConfig`). With it the assembly asks the
    endpoint once at startup and stops when nothing answers.

    ``cognitive_control`` holds the operator limits for waits, focus, and
    mental sessions. It stays a plain mapping here because the runtime must
    not import ``workflows``. ``workflows.cognitive_control.schemas.ControlConfig``
    validates it when the assembly builds, so an unknown key fails at startup
    rather than being ignored.
    """

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    compiler_endpoints: dict[str, ConnectionConfig] = Field(default_factory=dict)  # pm-lint: allow PM004 -- named compiler endpoints
    compiler_routes: tuple[CompilerRoute, ...] = ()
    inference_io: InferenceIO = Field(default_factory=InferenceIO)
    optimizer: OptimizerConfig | None = Field(default_factory=OptimizerConfig)
    chat: dict[LlmPreset, ConnectionConfig]
    embedding: EmbeddingConfig
    tool_call: ToolCallConfig = Field(default_factory=ToolCallConfig)
    minecraft: MinecraftConfig | None = None
    ghost_backups: bool = Field(default=False, strict=True,
        description="Write an extra ghost copy after each accepted cognition cycle. The current checkpoint is always saved.")
    profile_cognition: bool = Field(default=False, strict=True,
        description="Record workflow spans in the character checkpoint. Ephemeral runs write a local span stream.")
    renderer_capture: RendererCaptureOptions = Field(default_factory=RendererCaptureOptions)
    thought_delay: float = Field(default=0.0, ge=0, allow_inf_nan=False,
        description="Wall-clock seconds to wait between accepted private graph operations; zero disables the delay.")
    cognitive_control: dict = Field(default_factory=dict)

    @model_validator(mode="after")
    def required_presets(self) -> "ModelConfig":
        for route in (*self.chat.values(), *self.compiler_endpoints.values()):
            ProviderSelection.for_endpoint(route.base_url, route.provider, self.inference_io.banned_providers)
        declared: dict[str, Connection] = {}  # pm-lint: allow PM004 -- owner of each explicitly configured capacity pool
        for connection in (*self.chat.values(), *self.compiler_endpoints.values(), self.embedding):
            if (connection.pool_scheduling != PoolScheduling() and not 0 < connection.max_concurrent_requests < 9999
                    and self.inference_io.single_slot_lock is None):
                raise ValueError("Pool scheduling requires finite request capacity or a shared single-slot lock.")
            name = connection.capacity_pool_id
            if name is None:
                continue
            previous = declared.get(name)
            if previous is not None and (previous.max_concurrent_requests != connection.max_concurrent_requests
                    or previous.shared_context_tokens != connection.shared_context_tokens or previous.pool_scheduling != connection.pool_scheduling):
                raise ValueError(f"Endpoints sharing capacity pool {name!r} require the same request, context and scheduling limits.")
            declared[name] = connection
        route_keys = {(route.prompt_id, route.ghost_name) for route in self.compiler_routes}
        if len(route_keys) != len(self.compiler_routes):
            raise ValueError("Duplicate prompt and character in compiler_routes.")
        for route in self.compiler_routes:
            endpoints = (route.endpoint_id,) + route.fallback_endpoint_ids
            if len(set(endpoints)) != len(endpoints):
                raise ValueError(f"Repeated endpoint in compiler route {route.prompt_id}.")
            if route.fallback_endpoint_ids and route.readiness_timeout_seconds is None:
                raise ValueError(f"Fallback route {route.prompt_id} requires a readiness timeout.")
            for endpoint in endpoints:
                if endpoint not in self.compiler_endpoints:
                    raise ValueError(f"Unknown compiler endpoint {endpoint}.")
        if set(self.chat) != set(LlmPreset):
            raise ValueError("Configure every LlmPreset, including UnitTestEvaluator.")
        return self

    def evaluator_shares_backend(self) -> bool:
        """Return whether the evaluator preset uses the same endpoint and model."""
        default = self.chat[LlmPreset.Default]
        evaluator = self.chat[LlmPreset.UnitTestEvaluator]
        return (default.base_url, default.model) == (evaluator.base_url, evaluator.model)


def load_config(path: str | Path, *, for_optimizer: bool = False) -> ModelConfig:
    """Read and validate one model config file.

    Optimizer batches resolve their chat limits once at startup. Other callers
    retain the normal endpoints and limits, including during recipe adoption.
    A relative ``startup_script`` resolves against the config file's directory,
    so a config stays valid from any working directory. Invalid YAML raises
    ValueError with a redacted message; schema errors keep their field paths.
    """
    path = Path(path).resolve()
    try:
        data = yaml_util.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError:
        raise ValueError("The model config contains invalid YAML. Check the local file.") from None
    config = ModelConfig.model_validate(data)
    cache_directory = (path.parent / config.inference_io.cache_directory.expanduser()).resolve()
    prompt_directory = config.inference_io.prompt_log_directory
    if prompt_directory is not None:
        prompt_directory = (path.parent / prompt_directory.expanduser()).resolve()
    single_slot_lock = config.inference_io.single_slot_lock
    if single_slot_lock is not None:
        single_slot_lock = (path.parent / single_slot_lock.expanduser()).resolve()
    config.inference_io = config.inference_io.model_copy(update={  # pm-lint: allow PM005 -- resolve file-relative I/O settings
        "cache_directory": cache_directory, "prompt_log_directory": prompt_directory, "single_slot_lock": single_slot_lock,
    })
    for preset, connection in config.chat.items():
        script = connection.startup_script
        if script is not None:
            script = (path.parent / script.expanduser()).resolve()
        config.chat[preset] = connection.model_copy(update={  # pm-lint: allow PM005 -- resolve chat preset settings
            "startup_script": script, "io": config.inference_io})
    for endpoint_id, connection in config.compiler_endpoints.items():
        script = connection.startup_script
        if script is not None:
            script = (path.parent / script.expanduser()).resolve()
        config.compiler_endpoints[endpoint_id] = connection.model_copy(update={  # pm-lint: allow PM005 -- resolve file-relative endpoint configuration
            "startup_script": script, "io": config.inference_io})
    config.embedding = config.embedding.model_copy(update={"io": config.inference_io})  # pm-lint: allow PM005 -- resolved I/O settings
    if for_optimizer and config.optimizer is not None:
        limits = config.optimizer
        config.chat = {preset: limits.apply(endpoint) for preset, endpoint in config.chat.items()}
        config.compiler_endpoints = {key: limits.apply(endpoint) for key, endpoint in config.compiler_endpoints.items()}
        return ModelConfig.model_validate(config)
    return config


def resolve_connection(
    config: ModelConfig | None = None, *, preset: LlmPreset | str | None = None,
    base_url: str | None = None, model: str | None = None,
    api_key: str | None = None, startup_script: str | Path | None = None,
) -> Connection:
    """Select a preset, or pass a complete explicit connection without config.

    Omitted selection means Default. Explicit relative scripts use the caller's
    working directory. Config-relative scripts use the config file directory.
    """
    explicit = any(value is not None for value in (base_url, model, api_key, startup_script))
    if explicit:
        if preset is not None:
            raise ValueError("Choose a preset or an explicit connection, not both.")
        if base_url is None or model is None or api_key is None:
            raise ValueError("An explicit connection requires base_url, model, and api_key.")
        script = Path(startup_script).expanduser().resolve() if startup_script else None
        return Connection(base_url=base_url, model=model, api_key=SecretStr(api_key), startup_script=script)
    if config is None:
        raise ValueError("Supply model config for a preset connection.")
    return config.chat[LlmPreset(preset) if preset is not None else LlmPreset.Default].resolve()
