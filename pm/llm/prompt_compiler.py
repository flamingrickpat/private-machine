"""Run one compiled prompt with the configured model session and its existing owners.

The workflow supplies the response model and its semantic validation context.
The runtime pins deployment before selection, persists the build before sending
it, and journals each validation sample and HTTP retry separately.
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from enum import Enum
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import re
import secrets
from threading import Event
from time import monotonic
from typing import TypeVar, cast
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, RootModel, ValidationError, create_model
from pm.utils.llm_validation import format_error
from pm.context_render.compiler.contracts import CompilerRecord
from pm.context_render.compiler import (Candidate, BuildSnapshot, BuiltPrompt, ContinuationState, ExecutionBinding, Plan, PreparedInputs,
                                        PromptCompiler, PromptInputs, RequestControl, ResolvedSpec, TaskContract)
from pm.context_render.compiler_deployment import BundleService
from pm.context_render.compiler_briefs import BriefStore
from pm.context_render.compiler_trace import AttemptReceipt, BuildTiming, SavedBuild, TraceStore, encode_built, request_identity
from pm.context_render.correction import CorrectionHistory, JsonCorrectionInput, render_json_correction
from pm.context_render.budget import RequiredContextTooLarge
from pm.context_render.prompt import RenderSettings
from pm.llm.activation import ChatClient, ChatResult, ModelDiscoveryEntry
from pm.llm.chat_protocol import ChatProfile, FittedChatRequest, PreparedChat
from pm.llm.compiler_assessment import CompilerAssessmentService
from pm.llm.config import EmbeddingConfig
from pm.llm.compiler_exchange import HttpExchange, StudyPostBudget
from pm.llm.completion import AnswerAttemptsExhausted, SampleBudget
from pm.llm.generation import GenerationSettings
from pm.llm.http_client import RetryableCompletionError
from pm.llm.protocol_context import reserve_protocol
from pm.llm.workflow_sessions import agent_context
from pm.llm.session import ModelSession
from pm.llm.structured import JsonOutputError
from pm.llm.compiler_citations import validate_wire_output
from pm.context_render.compiler.step_contracts import OutputMode, StepIdentity, TextStepOutput
from pm.context_render.turns import Role, Turn

Response = TypeVar("Response", bound=BaseModel)


class ServingCapabilities(BaseModel):
    """Discovery fields that can affect the protocol, output allowance, or serving context."""

    model_config = ConfigDict(frozen=True)
    model_id: str
    context_length: int | None
    local_context: int | None
    max_completion_tokens: int | None
    reasoning_token_limit: bool | None
    supported_parameters: tuple[str, ...]

    @classmethod
    def from_catalog(cls, entry: ModelDiscoveryEntry) -> ServingCapabilities:
        local = entry.get("meta")
        provider = entry.get("top_provider")
        reasoning = entry.get("reasoning")
        return cls(model_id=entry["id"], context_length=entry.get("context_length"),
                   local_context=local.get("n_ctx") if local is not None else None,
                   max_completion_tokens=provider.get("max_completion_tokens") if provider is not None else None,
                   reasoning_token_limit=reasoning.get("supports_max_tokens") if reasoning is not None else None,
                   supported_parameters=tuple(sorted(set(entry.get("supported_parameters", [])))))


class ProfileIdentity(BaseModel):
    """Deployment compatibility from configured identity and discovered serving data."""

    model_config = ConfigDict(frozen=True)
    chat: ChatProfile
    serving_window: int
    input_fraction: float
    counter_version: str
    adapter_version: str = "pm-openai-chat-v2"
    operator_revision: str | None = None
    catalog_fingerprint: str


def schema_digest(response_model: type[BaseModel]) -> str:
    schema_json = json.dumps(response_model.model_json_schema(), sort_keys=True, ensure_ascii=False)  # pm-lint: allow PM007 -- schema identity at model boundary
    return sha256(schema_json.encode("utf-8")).hexdigest()


class PassOutputs(BaseModel):
    """One required field per YAML step in declaration order. Python owns the response types."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    @classmethod
    def step_models(cls) -> tuple[type[BaseModel], ...]:
        """Translate Pydantic field metadata at the schema boundary, before any inference."""
        models: list[type[BaseModel]] = []
        for name, field in cls.model_fields.items():
            output = field.annotation
            if not field.is_required() or field.alias or field.metadata:
                raise TypeError(f"{cls.__name__}.{name} requires a plain required field. Validate inside its model.")
            if output is str:
                models.append(TextStepOutput)
            elif output is bool:
                models.append(RootModel[bool])
            elif output is int:
                models.append(RootModel[int])
            elif output is float:
                models.append(RootModel[float])
            elif isinstance(output, type) and issubclass(output, Enum):
                models.append(create_model(f"{output.__name__}Answer", __base__=RootModel[Enum], root=(output, ...)))
            elif isinstance(output, type) and issubclass(output, BaseModel) and not issubclass(output, (PassOutputs, RootModel)):
                models.append(output)
            else:
                raise TypeError(f"Unsupported pass output {cls.__name__}.{name}: {output}")
        if not models:
            raise ValueError(f"{cls.__name__} must declare at least one pass.")
        return tuple(models)

    @classmethod
    def identities(cls) -> tuple[StepIdentity, ...]:
        """Pin the ordered field names and parsers alongside the optimizer contract."""
        return tuple(StepIdentity(name=name, schema_hash=schema_digest(model), grant_hashes=(), generation=None,
            mode=OutputMode.Text if model is TextStepOutput else OutputMode.ValidatedJson)
            for name, model in zip(cls.model_fields, cls.step_models(), strict=True))


class RenderedInput(CompilerRecord):
    """A workflow's already selected, ordered evidence, including any accepted assistant draft."""

    invocation_id: str
    phase: str
    scope: str
    turns: tuple[Turn, ...]
    state_revision: int = 0

    def story_snapshot(self) -> BuildSnapshot:
        rows = tuple(Candidate(key=f"turn-{index}", source="story", turn=turn, required=True)
                     for index, turn in enumerate(self.turns))
        return BuildSnapshot(invocation_id=self.invocation_id, phase=self.phase, scope=self.scope,
                             state_revision=self.state_revision, candidates=rows)


class CompactPass(PassOutputs):
    """A follow-up for a draft already accepted by the workflow's own review."""

    compact: str


class CompilerRuntime:
    """One invocation owner. Set breakpoints in bind, build and complete."""

    def __init__(self, session: ModelSession, trace_path: Path, *, embedding: EmbeddingConfig | None = None) -> None:
        self.primary_session = session
        self.session = session
        self.store = TraceStore(trace_path)
        self.bundles = BundleService(trace_path)
        self.last_attempt_id: str | None = None
        self.last_accepted_attempt: AttemptReceipt | None = None
        self.last_accepted_samples = 0
        self.binding_seconds: float | None = None
        self.control = RequestControl(cancel=session.cancel)
        self.study_budget: StudyPostBudget | None = None
        self.embedding = embedding

    def remaining_seconds(self) -> float | None:
        self.control.check()
        if self.control.deadline_monotonic is None:
            return None
        return max(0.0, self.control.deadline_monotonic - monotonic())

    async def resolve_binding(self, prompt_id: str, response_model: type[BaseModel], generation: GenerationSettings,
                              seed: int | None, context_cap: int | None) -> ExecutionBinding:
        """Discover the active endpoint and its per-slot limits under the invocation deadline."""
        primary = self.primary_session
        routes = (primary.model,) + primary.model.fallback_models
        rejected: list[str] = []
        async with asyncio.timeout(self.remaining_seconds()):
            for index, model in enumerate(routes):
                try:
                    async with asyncio.timeout(primary.model.readiness_timeout_seconds):
                        client = await model.ensure_client_async(cancel=primary.cancel)
                        connection = client.connection
                        capacity = await agent_context(connection, primary.cancel or Event(), live_test=client.client.live_test)
                except TimeoutError:
                    if index + 1 == len(routes):
                        raise
                    rejected.append(f"{model.connection.base_url} {model.connection.model}: readiness timeout")
                    continue
                self.session = primary if index == 0 else ModelSession(model, primary.cancel, primary.yield_requested)
                break
            else:
                raise RuntimeError("The compiler route has no model.")

        generation = generation.with_default_effort(connection.io.reasoning_effort)
        allowance = generation.output_allowance(connection.completion_token_limit)
        resolved = reserve_protocol(RenderSettings(context_window=capacity.context_window, input_fraction=connection.context_input_fraction,
                                                   reserved_output_tokens=allowance), generation)

        render_limits = RenderSettings(context_window=min(resolved.context_window, context_cap or resolved.context_window),
            input_fraction=resolved.input_fraction, reserved_output_tokens=resolved.reserved_output_tokens,
            protocol_tokens=resolved.protocol_tokens, correction_tokens=resolved.correction_tokens,
            estimate_factor=resolved.estimate_factor)
        chat = ChatProfile(endpoint=connection.base_url, model=connection.model, provider=connection.provider,
            banned_providers=connection.banned_providers,
            require_reasoning=connection.require_reasoning, output_tokens=resolved.reserved_output_tokens)
        metadata = self.session.model.owner.metadata(connection)
        capabilities = ServingCapabilities.from_catalog(metadata)
        capability_bytes = capabilities.model_dump_json().encode("utf-8")  # pm-lint: allow PM007 -- canonical serving capability identity
        profile = ProfileIdentity(chat=chat, serving_window=capacity.serving_window,
            input_fraction=resolved.input_fraction, counter_version=version("tiktoken"),
            operator_revision=connection.profile_revision, catalog_fingerprint=sha256(capability_bytes).hexdigest())
        profile_bytes = profile.model_dump_json().encode()  # pm-lint: allow PM007 -- versioned model profile identity
        model_profile = sha256(profile_bytes).hexdigest()
        catalog_json = json.dumps(metadata, sort_keys=True)  # pm-lint: allow PM007 -- preserve the observed model catalog entry in its original parameter order
        self.store.record_discovery(model_profile, catalog_json)
        return ExecutionBinding(prompt_id=prompt_id, pool_id=connection.capacity_pool_id or connection.base_url,
            load_group_id=connection.load_group_id or "default", operator_revision=connection.profile_revision,
            catalog_fingerprint=profile.catalog_fingerprint, counter_version=profile.counter_version,
            context_source=capacity.source, rejected_routes=tuple(rejected), load_epoch=self.session.model.owner.load_epoch, endpoint_id=connection.base_url, model_profile=model_profile,
            model_id=connection.model, provider_id=connection.provider, require_reasoning=connection.require_reasoning,
            banned_providers=connection.banned_providers,
            bundle_id="unresolved", render_settings=render_limits, generation=generation,
            seed=secrets.randbelow(2**31) if seed is None else seed, response_schema_hash=schema_digest(response_model),
            serving_window=capacity.serving_window, max_concurrent_requests=connection.max_concurrent_requests)

    def bind(self, prompt_id: str, response_model: type[BaseModel], generation: GenerationSettings, *,
             seed: int | None = None, context_cap: int | None = None) -> ExecutionBinding:
        self.session.check_cancelled()
        timeout = self.primary_session.model.connection.compiler_timeout_seconds
        deadline = monotonic() + timeout if timeout is not None else None
        self.control = RequestControl(cancel=self.session.cancel, deadline_monotonic=deadline)
        # Delivery policy is separate from the sampler stored in the frozen plan.
        sampler = generation.model_copy(update={"fresh_sample": False})  # pm-lint: allow PM005 -- separate runtime delivery policy
        started = monotonic()
        binding = asyncio.run(self.resolve_binding(prompt_id, response_model, sampler, seed, context_cap))
        self.binding_seconds = monotonic() - started
        return binding

    async def send_sample(self, client: ChatClient, request: FittedChatRequest, wire: PreparedChat,
                          exchange: HttpExchange) -> ChatResult:
        """Cancel owned activation, queue waits and HTTP work when the decision expires."""
        async with asyncio.timeout(self.remaining_seconds()):
            return await client.send_prepared(request, wire, self.session.cancel, exchange)

    def pin(self, contract: TaskContract, spec: ResolvedSpec, binding: ExecutionBinding, ghost_id: str) -> Plan:
        deployment = self.bundles.pin(contract.prompt_id, binding.model_profile, ghost_id, spec,
                                      contract_hash=contract.fingerprint(), response_schema_hash=binding.response_schema_hash)
        pinned = binding.model_copy(update={"bundle_id": deployment.bundle_id,  # pm-lint: allow PM005 -- frozen deployment pointer from SQLite
                                            "activation_generation": deployment.generation})
        return PromptCompiler().compile(contract, deployment.spec, pinned)

    @staticmethod
    def candidate_plan(contract: TaskContract, spec: ResolvedSpec, binding: ExecutionBinding) -> Plan:
        serialized = spec.model_dump_json()  # pm-lint: allow PM007 -- immutable unelected candidate identity
        candidate_id = "candidate-" + sha256(serialized.encode()).hexdigest()
        candidate = binding.model_copy(update={"bundle_id": candidate_id, "offline_experiment": True})  # pm-lint: allow PM005 -- frozen experiment identity
        return PromptCompiler().compile(contract, spec, candidate)

    def build(self, plan: Plan, snapshot: BuildSnapshot, *, recorded: SavedBuild | None = None) -> BuiltPrompt:
        """Only isolated candidates may reuse exact recorded preparation without a service call."""
        self.session.check_cancelled()
        prepared: PreparedInputs | None = None
        try:
            started = monotonic()
            control = self.control
            inputs = PromptInputs()
            if recorded is not None:
                if (not plan.binding.offline_experiment or not recorded.plan.binding.offline_experiment
                        or recorded.plan.contract != plan.contract or recorded.plan.spec != plan.spec
                        or recorded.snapshot != snapshot or recorded.continuation is not None):
                    raise ValueError("Preparation requires an identical captured experiment, recipe and snapshot.")
                prepared = recorded.prepared
            elif plan.spec.oracles:
                service = CompilerAssessmentService.from_connection(self.session.model.connection, self.session.model.live_test, self.embedding)
                service.client.study_budget = self.study_budget
                if service.embedding_client is not None:
                    service.embedding_client.study_budget = self.study_budget
                inputs = PromptInputs(service)
                prepared = asyncio.run(inputs.prepare(plan, snapshot, control))
            else:
                prepared = inputs.capture(plan, snapshot, control)
            if recorded is None and any(policy.brief is not None for policy in plan.spec.sources):
                briefs = BriefStore(self.store.path).capture(plan.contract,plan.spec,snapshot)
                prepared = prepared.model_copy(update={"briefs":briefs})  # pm-lint: allow PM005 -- captured available and unavailable artifacts
            self.session.check_cancelled()
            prepared_at = monotonic()
            built = plan.build(snapshot, prepared)
            selected_at = monotonic()
            wire = encode_built(built)
            exact_hash = request_identity(plan.binding.model_profile, wire)
            encoded_at = monotonic()
            self.store.save(SavedBuild(plan=plan, snapshot=snapshot, prepared=prepared, built=built,
                                       wire=wire, request_hash=exact_hash))
            self.store.record_timing(BuildTiming(build_id=built.build_id, observation_id=uuid4().hex,
                binding_seconds=self.binding_seconds, preparation_seconds=prepared_at-started,
                selection_seconds=selected_at-prepared_at, encoding_seconds=encoded_at-selected_at,
                storage_seconds=monotonic()-encoded_at))
        except (Exception, asyncio.CancelledError) as error:
            self.store.record_failure(plan, snapshot, prepared, format_error(error))
            raise
        return built

    def record_input(self, built: BuiltPrompt, request: BaseModel) -> None:
        self.store.record_input(built.build_id, request)

    def build_repair(self, saved: SavedBuild, attempt: AttemptReceipt, response_name: str,
                     seed: int, *, include_failed_output: bool, disable_thinking: bool) -> SavedBuild:
        """Retain the original evidence and, when requested, the rejected reply in the measured repair."""
        built = saved.built
        limits = built.binding.render_settings
        suffix: tuple[Turn, ...] = ()
        try:
            if attempt.response is not None and attempt.response.strip():
                if attempt.diagnostic is None:
                    raise ValueError(f"Rejected response {attempt.attempt_id} requires a validation diagnostic.")
                correction = JsonCorrectionInput(response_name, built.rendered.turns, attempt.response, attempt.diagnostic)
                repaired = render_json_correction(correction, limits)
                suffix = repaired.turns[len(built.rendered.turns):]
                if include_failed_output:
                    suffix = (Turn(Role.Assistant, attempt.response), *suffix)
            repair_generation = built.generation.for_request(disable_reasoning=True) if disable_thinking else None
            prior = saved.continuation
            if prior is None:
                continuation = ContinuationState(parent_build_id=built.build_id, appended=suffix, seed=seed, step_generation=repair_generation)
            else:
                continuation = ContinuationState(parent_build_id=prior.parent_build_id, appended=prior.appended + suffix,
                    seed=seed, step_name=prior.step_name, step_generation=repair_generation or prior.step_generation,
                    step_schema_hash=prior.step_schema_hash, preceding_attempt=attempt.attempt_id, validation_format=prior.validation_format,
                    step_limits=limits.without_correction_reserve() if prior.step_name is not None else None)
            child = saved.plan.build(saved.snapshot, saved.prepared, continuation, frozen_prefix=built.semantic.frozen_prefix)
        except RequiredContextTooLarge as error:
            self.store.record_failure(saved.plan, saved.snapshot, saved.prepared, f"Repair of attempt {attempt.attempt_id}: {format_error(error)}")
            raise
        wire = encode_built(child)
        repaired_build = SavedBuild(plan=saved.plan, snapshot=saved.snapshot, prepared=saved.prepared, built=child,
            continuation=continuation, wire=wire, request_hash=request_identity(child.binding.model_profile, wire))
        self.store.save(repaired_build)
        return repaired_build

    def complete_rendered(self, request: RenderedInput, recipe: ResolvedSpec, response_model: type[Response],
                          validation_context: BaseModel, generation: GenerationSettings, *, ghost_id: str,
                          max_attempts: int | None = None) -> Response:
        """Pin the ordered story as mandatory evidence for a typed recipe."""
        if not issubclass(response_model, PassOutputs):
            raise TypeError("Rendered passes require named PassOutputs.")
        contract = TaskContract(prompt_id=recipe.prompt_id, contract_version=recipe.contract_version,
                                required_sources=("story",), optional_sources=(), citation_fields=(),
                                step_outputs=response_model.identities())
        binding = self.bind(contract.prompt_id, response_model, generation)
        plan = self.pin(contract, recipe, binding, ghost_id)
        prompt = self.build(plan, request.story_snapshot())
        self.record_input(prompt, request)
        return self.complete(prompt, response_model, validation_context, include_failed_output=True,
                             max_attempts=max_attempts)

    def compact(self, request: RenderedInput, recipe: ResolvedSpec, original_text: str, *, ghost_id: str) -> str:
        """Continue an accepted draft without repeating its selection, repair or external actions."""
        if not original_text.strip():
            raise ValueError(f"{recipe.prompt_id} requires a nonempty draft.")
        turns = (*request.turns, Turn(Role.Assistant, original_text))
        accepted = request.model_copy(update={"turns": turns})  # pm-lint: allow PM005 -- frozen rendered input
        settings = GenerationSettings(temperature=0.2, enable_thinking=False, max_tokens=768)
        answer = self.complete_rendered(accepted, recipe, CompactPass, accepted, settings, ghost_id=ghost_id)
        return answer.compact.strip()

    def complete(self, built: BuiltPrompt, response_model: type[Response], validation_context: BaseModel, *,
                 max_attempts: int | None = None, include_failed_output: bool = False,
                 max_attempts_before_disable_thinking: int | None = None) -> Response:
        """Execute the frozen wire body. Retry invalid samples within the decision's shared budget."""
        if issubclass(response_model, PassOutputs):
            if schema_digest(response_model) != built.binding.response_schema_hash:
                raise ValueError(f"{response_model.__name__} differs from the schema bound to {built.build_id}.")
            from pm.llm.compiler_chain import CompilerChain, StepContract

            contracts = tuple(
                StepContract(name, OutputMode.Text if model is TextStepOutput else OutputMode.ValidatedJson,
                             model, validation_context)
                for name, model in zip(response_model.model_fields, response_model.step_models(), strict=True)
            )
            chain = CompilerChain(self, max_attempts=max_attempts, include_failed_output=include_failed_output,
                                  max_attempts_before_disable_thinking=max_attempts_before_disable_thinking)
            result = chain.execute(built, contracts)
            self.last_accepted_samples = result.attempts
            # Reassemble the ordered Pydantic fields without re-serializing nested model instances.
            fields: dict[str, BaseModel | str | bool | int | float | Enum] = {}  # pm-lint: allow PM004 -- Pydantic field names at the response boundary
            for step in result.steps:
                parsed = step.parsed
                if isinstance(parsed, RootModel):
                    # Only the scalar and enum parsers in step_models() can supply a root model.
                    scalar = cast(RootModel[str | bool | int | float | Enum], parsed)
                    fields[step.name] = scalar.root
                else:
                    fields[step.name] = parsed
            return response_model.model_validate(fields, strict=True, context=validation_context)  # pm-lint: allow PM005 -- Pydantic response parsing boundary
        return self.sample(built, response_model, validation_context, max_attempts=max_attempts,
                           include_failed_output=include_failed_output,
                           max_attempts_before_disable_thinking=max_attempts_before_disable_thinking)

    def sample(self, built: BuiltPrompt, response_model: type[Response], validation_context: BaseModel, *,
               max_attempts: int | None, include_failed_output: bool,
               max_attempts_before_disable_thinking: int | None) -> Response:
        """Send one frozen request, retaining its accepted answer and all validation attempts."""
        binding = built.binding
        if schema_digest(response_model) != binding.response_schema_hash:
            raise ValueError(f"{response_model.__name__} differs from the schema bound to {built.build_id}.")
        # Activation and capability discovery occurred at bind(). Identity must still match.
        self.control.check()
        if not self.session.model.owner.is_ready(self.session.model.connection):
            raise RuntimeError(f"The deployment for {built.build_id} changed after preparation.")
        client = self.session.model.client
        connection = client.connection
        if (connection.base_url, connection.model, connection.provider, connection.require_reasoning,
                connection.banned_providers) != (binding.endpoint_id, binding.model_id, binding.provider_id,
                                                 binding.require_reasoning, binding.banned_providers):
            raise ValueError(f"The active connection differs from the binding of {built.build_id}.")
        if self.session.model.owner.load_epoch != binding.load_epoch:
            raise RuntimeError(f"The deployment was reactivated after build {built.build_id}. Rebuild from current state.")
        saved = self.store.load(built.build_id)
        if not saved.built.same_model_input(built):
            raise ValueError("The supplied build differs from its stored immutable artifact.")
        limits = binding.render_settings
        generation = binding.generation.for_request(fresh_sample=True)
        limit = self.session.validation_attempts if max_attempts is None else max_attempts
        budget = SampleBudget(limit)
        rejected: list[str] = []
        corrections = CorrectionHistory()
        request = FittedChatRequest(built.rendered, generation, limits, expected_load_epoch=binding.load_epoch)
        wire = saved.wire
        parent_attempt = saved.continuation.preceding_attempt if saved.continuation is not None else None
        active = saved
        while True:
            self.session.check_cancelled()
            budget.take()
            attempt = AttemptReceipt(attempt_id=uuid4().hex, build_id=active.built.build_id, parent_attempt=parent_attempt,
                request_hash=request_identity(binding.model_profile, wire), wire=wire, status="started",
                started_utc=datetime.now(timezone.utc).isoformat())
            self.last_attempt_id = attempt.attempt_id
            self.store.record_attempt(attempt)
            exchange = HttpExchange(self.store.path, attempt.attempt_id, wire.body, self.study_budget,
                invocation_id=active.snapshot.invocation_id, character_id=active.snapshot.grant.ghost_id if active.snapshot.grant else None,
                deadline_monotonic=self.control.deadline_monotonic)
            started = monotonic()
            try:
                reply = asyncio.run(self.send_sample(client, request, wire, exchange))
                attempt.response = reply.text
                attempt.usage = reply.completion().usage
                attempt.provider = reply.provider
                if response_model is TextStepOutput:
                    answer = TextStepOutput.model_validate(reply.text, context=validation_context)
                else:
                    validation_format = saved.continuation.validation_format if saved.continuation is not None else None
                    check_format = validation_format or generation.response_format
                    response_json = reply.text
                    if check_format is None or check_format.json_schema is None:
                        # Some text-only profiles wrap JSON in Markdown. Strip the wrapper
                        # without introducing or coercing values in the actual response.
                        fenced = re.fullmatch(r"```(?:json)?[ \t]*\r?\n(.*?)\r?\n```", reply.text.strip(),
                                              flags=re.DOTALL | re.IGNORECASE)
                        response_json = fenced.group(1) if fenced is not None else reply.text
                    answer = response_model.model_validate_json(response_json, strict=True, context=validation_context)
                    if check_format is not None and check_format.json_schema is not None:
                        # The compiled schema also narrows citations to this build's grants.
                        # Report typed field errors first, including each invalid nested field.
                        validate_wire_output(response_json, check_format)
                self.session.check_cancelled()
                self.control.check()
                attempt.parsed = answer.model_dump_json()  # pm-lint: allow PM007 -- accepted validation receipt
                attempt.status = "accepted"
                self.last_accepted_attempt = attempt
                self.last_accepted_samples = budget.used
                return cast(Response, answer)
            except (ValidationError, JsonOutputError, RetryableCompletionError) as error:
                attempt.status = "rejected"
                diagnostic = corrections.record_rejection(response_model.__name__, format_error(error))
                attempt.diagnostic = diagnostic
                if attempt.response is not None:
                    rejected.append(attempt.response)
                if budget.exhausted:
                    raise AnswerAttemptsExhausted(attempt.response or "", diagnostic, samples=rejected) from error
                parent_attempt = attempt.attempt_id
                seed = (binding.seed + budget.used) % 2**31
                # When a sample ends without answer text, retry the same request,
                # including any earlier validation feedback that has already been sent.
                origin = active if attempt.response is None else saved
                disable_thinking = (max_attempts_before_disable_thinking is not None
                                    and budget.used > max_attempts_before_disable_thinking)
                active = self.build_repair(origin, attempt, response_model.__name__, seed,
                    include_failed_output=include_failed_output, disable_thinking=disable_thinking)
                generation = active.built.generation.for_request(fresh_sample=True)
                wire = active.wire
                request = FittedChatRequest(active.built.rendered, generation, active.built.binding.render_settings.without_correction_reserve(),
                                            expected_load_epoch=binding.load_epoch)
            except (Exception, asyncio.CancelledError) as error:
                attempt.status = "cancelled" if isinstance(error, asyncio.CancelledError) else "failed"
                attempt.diagnostic = format_error(error)
                raise
            finally:
                attempt.elapsed_seconds = monotonic() - started
                self.store.record_attempt(attempt)
