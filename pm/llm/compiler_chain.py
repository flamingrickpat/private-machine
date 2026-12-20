"""Execute a declared sequence of text and structured steps from one pinned build.

The workflow supplies named Pydantic response models and their validator
contexts. Each step freezes its exact output schema, full prior conversation
and sampler in the trace before inference. No step invokes tools or publishes
workflow results. The caller owns those effects after accepting the chain.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
import re
from time import monotonic

from pydantic import BaseModel, RootModel

from pm.utils.llm_validation import format_error
from pm.context_render.compiler import BuiltPrompt, ContinuationState, RequestControl
from pm.context_render.compiler.step_contracts import OutputMode, StepDeclaration, StepIdentity, TextStepOutput
from pm.context_render.compiler_trace import SavedBuild, encode_built, request_identity
from pm.context_render.prompt import RenderSettings
from pm.context_render.turns import Role, Turn
from pm.llm.compiler_citations import CitationPath, WireSchema
from pm.llm.completion import AnswerAttemptsExhausted
from pm.llm.generation import GenerationSettings, ResponseFormat
from pm.llm.prompt_compiler import CompilerRuntime, schema_digest
from pm.llm.protocol_context import reserve_protocol


@dataclass(frozen=True, slots=True)
class StepContract:
    """A workflow-owned parser and grants; optimizer text cannot alter this contract."""

    name: str
    mode: OutputMode
    model: type[BaseModel]
    validation: BaseModel
    citations: tuple[CitationPath, ...] = ()
    protocol_turns: tuple[Turn, ...] = ()
    generation: GenerationSettings | None = None

    def identity(self) -> StepIdentity:
        grant_hashes: list[str] = []
        for path in self.citations:
            encoded = path.model_dump_json().encode("utf-8")  # pm-lint: allow PM007 -- hash of the declared field path and permissions
            grant_hashes.append(sha256(encoded).hexdigest())
        return StepIdentity(name=self.name, mode=self.mode, schema_hash=schema_digest(self.model),
                            grant_hashes=tuple(grant_hashes), grants=self.citations, generation=self.generation)


@dataclass(frozen=True, slots=True)
class StepResult:
    name: str
    initial_build: BuiltPrompt
    accepted_build: BuiltPrompt
    attempt_id: str
    raw_output: str
    parsed: BaseModel
    attempts: int


@dataclass(frozen=True, slots=True)
class ChainResult:
    steps: tuple[StepResult, ...]
    attempts: int


@dataclass(frozen=True, slots=True)
class StepFrame:
    """The absent literal is the single whole assistant turn filled by a prior response."""

    role: Role
    literal: str | None


@dataclass(frozen=True, slots=True)
class PreparedStep:
    contract: StepContract
    frames: tuple[StepFrame, ...]
    wire_format: ResponseFormat | None
    sampler: GenerationSettings


def prepare_frames(declaration: StepDeclaration, saved: SavedBuild, *, first: bool) -> tuple[StepFrame, ...]:
    frames: list[StepFrame] = []
    previous_slots = 0
    blocks = {block.source: block.text for block in saved.plan.spec.instructions}
    for append in declaration.append:
        message = append.message
        text = "".join(segment.text for segment in message.segments)
        if re.fullmatch(r"\s*\{\{\s*previous\.output\s*\}\}\s*", text):
            if first or frames or message.role is not Role.Assistant:
                raise ValueError(f"{declaration.name}: previous.output must be the first appended assistant turn.")
            previous_slots += 1
            frames.append(StepFrame(message.role, None))
            continue
        parts: list[str] = []
        for token in re.split(r"(\{\{.*?\}\})", text, flags=re.DOTALL):
            if token.startswith("{{") and token.endswith("}}"):
                name = token[2:-2].strip()
                if not name.startswith("block.") or name[6:] not in blocks:
                    raise ValueError(f"{declaration.name}: unknown or misplaced step slot {name!r}.")
                parts.append(blocks[name[6:]])
            elif "{{" in token or "}}" in token:
                raise ValueError(f"{declaration.name}: malformed template segment {token!r}.")
            else:
                parts.append(token)
        frames.append(StepFrame(message.role, "".join(parts)))
    if not first and previous_slots != 1:
        raise ValueError(f"{declaration.name} requires the entire previous.output once in its own assistant turn.")
    return tuple(frames)


@dataclass(slots=True)
class CompilerChain:
    runtime: CompilerRuntime
    max_attempts: int | None = None
    include_failed_output: bool = False
    max_attempts_before_disable_thinking: int | None = None

    def execute(self, root: BuiltPrompt, contracts: tuple[StepContract, ...]) -> ChainResult:
        saved = self.runtime.store.load(root.build_id)
        if saved.built != root or saved.continuation is not None:
            raise ValueError("A chain starts at its original immutable build.")
        spec = saved.plan.spec
        step_names = [step.name for step in spec.steps]
        if not step_names or len(step_names) != len(set(step_names)) or step_names != [step.name for step in contracts]:
            raise ValueError("Each declared step must have one matching ordered output contract.")
        if saved.plan.contract.step_outputs != tuple(contract.identity() for contract in contracts):
            raise ValueError("Step output contracts differ from the pinned schemas, grants or sampler permissions.")
        previous_control = self.runtime.control
        ends = previous_control.deadline_monotonic
        if spec.retry.max_elapsed_seconds is not None:
            elapsed_limit = monotonic() + spec.retry.max_elapsed_seconds
            ends = min(ends, elapsed_limit) if ends is not None else elapsed_limit
        self.runtime.control = RequestControl(previous_control.cancel, deadline_monotonic=ends)
        try:
            return self.execute_steps(saved, contracts)
        finally:
            self.runtime.control = previous_control

    def execute_steps(self, saved: SavedBuild, contracts: tuple[StepContract, ...]) -> ChainResult:
        spec = saved.plan.spec
        retry = spec.retry
        results: list[StepResult] = []
        spent = 0
        prepared_steps: list[PreparedStep] = []
        for index, (declaration, contract) in enumerate(zip(spec.steps, contracts, strict=True)):
            self.runtime.control.check()
            sampler = contract.generation or saved.built.generation
            override = declaration.generation
            if override is not None and contract.generation is not None and override != sampler:
                raise ValueError(f"{contract.name}: sampler differs from the request approved by the workflow.")
            if override is not None and contract.generation is None:
                # GenerationSettings also has nested transport settings. Only sampler fields may be inherited.
                settings = override.model_dump(exclude_defaults=True)  # pm-lint: allow PM007 -- scalar sampler overrides from the resolved recipe
                unsupported = settings.keys() - {"temperature", "top_p", "top_k", "min_p", "max_tokens",
                                                 "enable_thinking", "frequency_penalty", "presence_penalty",
                                                 "repetition_penalty"}
                if unsupported:
                    raise ValueError(f"{contract.name}: unsupported recipe sampler overrides: {sorted(unsupported)}")
                if override.max_tokens is not None:
                    sampler = sampler.for_request(output_tokens=override.max_tokens)
                if override.enable_thinking is not None:
                    settings.update(reasoning=None, reasoning_effort=None, reasoning_budget=None,
                                    reasoning_tokens=None, reasoning_budget_tokens=None, chat_template_kwargs=None)
                sampler = sampler.model_copy(update=settings)
            if sampler.tools or sampler.response_format is not None:
                raise ValueError(f"{contract.name}: a text or structured step requires control of its output format.")
            frames = prepare_frames(declaration, saved, first=index == 0)
            wire_format: ResponseFormat | None = None
            if contract.mode is OutputMode.Text:
                if contract.model is not TextStepOutput or contract.citations:
                    raise ValueError(f"{contract.name}: plain text requires TextStepOutput and no citation paths.")
            else:
                if contract.model is TextStepOutput:
                    raise ValueError(f"{contract.name}: a structured step needs an object output model.")
                if contract.mode is OutputMode.ProviderSchema:
                    owner = self.runtime.session.model
                    metadata = owner.owner.metadata(owner.connection)
                    if "structured_outputs" not in metadata.get("supported_parameters", []):
                        raise ValueError(f"{contract.name}: pinned endpoint does not advertise structured_outputs.")
                wire_schema = WireSchema(contract.model)
                for path in contract.citations:
                    wire_schema.restrict(path, path.authorized(saved.built))
                wire_format = wire_schema.response_format(contract.model.__name__)
            prepared_steps.append(PreparedStep(contract, frames, wire_format, sampler))

        for step in prepared_steps:
            self.runtime.control.check()
            contract = step.contract
            maximum = retry.max_attempts or self.runtime.session.validation_attempts
            if self.max_attempts is not None:
                maximum = min(maximum, self.max_attempts)
            if retry.max_total_attempts is not None:
                maximum = min(maximum, retry.max_total_attempts - spent)
            if maximum < 1:
                raise AnswerAttemptsExhausted("", f"Chain exhausted its {spent} samples before {contract.name}.")
            previous = results[-1] if results else None
            try:
                child = self.build_step(saved, previous, step)
            except ValueError as error:
                self.runtime.store.record_failure(saved.plan, saved.snapshot, saved.prepared, f"{contract.name}: {format_error(error)}")
                raise
            parsed = self.runtime.sample(
                child, contract.model, contract.validation, max_attempts=maximum,
                include_failed_output=retry.include_failed_output or self.include_failed_output,
                max_attempts_before_disable_thinking=self.max_attempts_before_disable_thinking,
            )
            receipt = self.runtime.last_accepted_attempt
            if receipt is None or receipt.response is None:
                raise RuntimeError(f"No accepted raw response for {contract.name}.")
            accepted = self.runtime.store.load(receipt.build_id)
            count = self.runtime.last_accepted_samples
            spent += count
            results.append(StepResult(contract.name, child, accepted.built, receipt.attempt_id, receipt.response, parsed, count))
        return ChainResult(tuple(results), spent)

    def build_step(self, saved: SavedBuild, previous: StepResult | None, step: PreparedStep) -> BuiltPrompt:
        root = saved.built
        contract = step.contract
        schema_hash = schema_digest(contract.model)
        wire_format = step.wire_format
        turns: list[Turn] = []
        if previous is not None:
            turns.extend(previous.accepted_build.rendered.turns[len(root.rendered.turns):])
        else:
            turns.extend(contract.protocol_turns)
        for frame in step.frames:
            if frame.literal is None:
                if previous is None:
                    raise ValueError(f"{contract.name}: no previous step output.")
                turns.append(Turn(frame.role, previous.raw_output))
                turns.extend(contract.protocol_turns)
            else:
                turns.append(Turn(frame.role, frame.literal))
        sampler = step.sampler
        if contract.mode is OutputMode.ProviderSchema:
            sampler = sampler.model_copy(update={"response_format": wire_format})  # pm-lint: allow PM005 -- compiled provider schema on the immutable sampler
        elif contract.mode is OutputMode.ValidatedJson:
            if wire_format is None or wire_format.json_schema is None:
                raise ValueError(f"No compiled output schema for {contract.name}.")
            if issubclass(contract.model, RootModel):
                schema_json = json.dumps(wire_format.json_schema.schema_body, ensure_ascii=False)  # pm-lint: allow PM007 -- scalar JSON Schema on the model wire
                instruction = "Return the single JSON value alone. No object, field name or code fence. Schema:\n"
            else:
                schema_json = wire_format.json_schema.model_dump_json(by_alias=True)  # pm-lint: allow PM007 -- exact bounded output-schema protocol supplied as text
                instruction = "Return only JSON that satisfies this schema.\n"
            turns.append(Turn(Role.User, instruction + schema_json))
        bound = root.binding.render_settings
        output_limit = sampler.output_allowance(bound.reserved_output_tokens)
        limits = reserve_protocol(RenderSettings(context_window=bound.context_window, input_fraction=bound.input_fraction,
            reserved_output_tokens=output_limit, correction_tokens=bound.correction_tokens, estimate_factor=bound.estimate_factor), sampler)
        continuation = ContinuationState(parent_build_id=root.build_id, appended=tuple(turns), step_name=contract.name,
            step_generation=sampler, step_schema_hash=schema_hash, step_limits=limits,
            validation_format=wire_format, preceding_attempt=previous.attempt_id if previous is not None else None)
        child = saved.plan.build(saved.snapshot, saved.prepared, continuation, frozen_prefix=root.semantic.frozen_prefix)
        wire = encode_built(child)
        self.runtime.store.save(SavedBuild(plan=saved.plan, snapshot=saved.snapshot, prepared=saved.prepared,
            built=child, continuation=continuation, wire=wire, request_hash=request_identity(child.binding.model_profile, wire)))
        return child
