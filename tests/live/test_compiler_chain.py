"""Verify text, a field-limited schema and validation repair on the configured model."""
from __future__ import annotations

import asyncio
from enum import StrEnum
from pathlib import Path
from threading import Event
from time import monotonic
import unittest
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, ValidationInfo, field_validator

from dev.tools.compiler_token_calibration import CalibrationManifest, TraceSession, report
from pm.context_render.compiler import BuildSnapshot, Candidate, RequestControl, ResolvedSpec, TaskContract
from pm.context_render.compiler.step_contracts import (
    ChainRetryPolicy, ContractOutput, StepAppend, StepDeclaration, StepMessage, StepSegment, TextStepOutput,
)
from pm.context_render.compiler_trace import ReplayService
from pm.context_render.turns import Role, Turn
from pm.llm.activation import ModelActivation
from pm.llm.compiler_chain import CompilerChain, OutputMode, StepContract
from pm.llm.compiler_citations import CitationPath, CitationSegment, PathKind
from pm.llm.completion import AnswerAttemptsExhausted
from pm.llm.config import load_config, resolve_connection
from pm.llm.generation import GenerationSettings
from pm.llm.prompt_compiler import CompilerRuntime, PassOutputs
from pm.llm.session import ModelSession
from pm.llm.stage_model import LazyStageModel
from tests.live.configuration import live_model_config


class CodeValidation(BaseModel):
    verification_code: str


class EvidenceAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    evidence_id: int
    verification_code: str

    @field_validator("verification_code")
    @classmethod
    def verify_code(cls, value: str, info: ValidationInfo) -> str:
        validation = info.context
        if not isinstance(validation, CodeValidation):
            raise TypeError("The live verification case needs its code.")
        if value != validation.verification_code:
            raise ValueError(f"Set verification_code to exactly {validation.verification_code}.")
        return value


class Observation(BaseModel):
    color: str


class Animal(StrEnum):
    Bird = "bird"
    Cat = "cat"


class ObservationPasses(PassOutputs):
    observation: Observation
    description: str
    blue: bool
    animal: Animal


class LiveCompilerChainTest(unittest.TestCase):
    def test_pinned_two_step_with_real_repair_and_budget(self) -> None:
        root = Path(__file__).resolve().parents[2]
        evidence = root / ".runtime" / "compiler-chain" / uuid4().hex
        evidence.mkdir(parents=True)
        print(f"Chain evidence at {evidence}", flush=True)
        config = load_config(live_model_config(root / "config.yaml", evidence))
        model = LazyStageModel(resolve_connection(config), ModelActivation(), live_test=True,
                               capture_options=config.renderer_capture)
        cancel = Event()
        runtime = CompilerRuntime(ModelSession(model, cancel=cancel), evidence / "chain.sqlite")
        contract = TaskContract(prompt_id="chain-conformance", contract_version="1",
            required_sources=("observation",), optional_sources=(), citation_fields=("evidence_id",), use_local_aliases=True)
        first = StepDeclaration(name="read", output=ContractOutput(source="task_contract"))
        prior_output = StepAppend(message=StepMessage(role=Role.Assistant, segments=(StepSegment(text="{{ previous.output }}"),)))
        instruction = StepAppend(message=StepMessage(role=Role.User, segments=(StepSegment(
            text="Return the shown observation reference and verification code. Initially use PENDING. "
                 "If the validator supplies a replacement code, copy the new code exactly."),)))
        second = StepDeclaration(name="cite", output=ContractOutput(source="task_contract"), append=(prior_output, instruction))
        spec = ResolvedSpec(prompt_id=contract.prompt_id, contract_version=contract.contract_version, layout=("observation",),
            steps=(first, second), retry=ChainRetryPolicy(max_attempts=3, max_total_attempts=4, include_failed_output=True))
        item = Candidate(key="a", source="observation", required=True, record_id=986, cite_fields=("evidence_id",),
            turn=Turn(Role.User, "Observation: a blue bird is singing. Summarize the observation in one sentence."))
        snapshot = BuildSnapshot(invocation_id=uuid4().hex, phase="conformance", scope="test", state_revision=1, candidates=(item,))
        binding = runtime.bind(contract.prompt_id, TextStepOutput, GenerationSettings(max_tokens=1536, enable_thinking=False), seed=11)
        validation = CodeValidation(verification_code=uuid4().hex[:8])
        first_contract = StepContract(first.name, OutputMode.Text, TextStepOutput, validation)
        grant = CitationPath(grant="evidence_id", segments=(CitationSegment(kind=PathKind.Field, name="evidence_id"),))
        advertised = model.owner.metadata(model.connection).get("supported_parameters", [])
        native = "structured_outputs" in advertised
        mode = OutputMode.ProviderSchema if native else OutputMode.ValidatedJson
        print(f"Configured model {model.connection.model}, structured output mode {mode.value}", flush=True)
        second_contract = StepContract(second.name, mode, EvidenceAnswer, validation, (grant,))
        contracts = (first_contract, second_contract)
        contract = contract.model_copy(update={"step_outputs": tuple(step.identity() for step in contracts)})  # pm-lint: allow PM005 -- pin workflow output grants before selection
        initial = runtime.build(runtime.candidate_plan(contract, spec, binding), snapshot)
        runner = CompilerChain(runtime)
        results = runner.execute(initial, contracts)
        read, cite = results.steps
        self.assertEqual(read.attempts, 1)
        self.assertGreaterEqual(cite.attempts, 2)
        self.assertLessEqual(results.attempts, 4)
        attempts = runtime.store.chain_attempts(initial.build_id)
        self.assertEqual(len(attempts), results.attempts)
        self.assertIn(Turn(Role.Assistant, read.raw_output), cite.initial_build.rendered.turns)
        self.assertGreater(cite.initial_build.budget.estimated_tokens, read.accepted_build.budget.estimated_tokens)
        self.assertEqual(cite.initial_build.budget.protocol_tokens > 0, native)
        self.assertEqual(cite.initial_build.citations, initial.citations)
        answer = cite.parsed
        assert isinstance(answer, EvidenceAnswer)
        self.assertEqual(answer.evidence_id, 1)
        self.assertEqual(answer.verification_code, validation.verification_code)
        rejected = runtime.store.attempts(cite.initial_build.build_id)[0]
        self.assertEqual(rejected.parent_attempt, read.attempt_id)
        self.assertEqual(rejected.status, "rejected")
        assert rejected.response is not None
        assert rejected.diagnostic is not None
        self.assertEqual(rejected.diagnostic.count("$.verification_code"), 1)
        self.assertNotIn("errors.pydantic.dev", rejected.diagnostic)
        repair = next(attempt for attempt in attempts if attempt.parent_attempt == rejected.attempt_id)
        repair_turns = runtime.store.load(repair.build_id).built.rendered.turns
        self.assertEqual(repair_turns[-1].content.text.count(rejected.diagnostic), 1)
        self.assertEqual(repair_turns[-2], Turn(Role.Assistant, rejected.response))
        self.assertGreater(cite.accepted_build.budget.estimated_tokens, cite.initial_build.budget.estimated_tokens)
        self.assertEqual(ReplayService(runtime.store).render_exact(cite.accepted_build.build_id), cite.accepted_build)

        one_call = spec.model_copy(update={"retry": ChainRetryPolicy(max_total_attempts=1)})  # pm-lint: allow PM005 -- fresh study limits
        limited = runtime.build(runtime.candidate_plan(contract, one_call, binding), snapshot)
        with self.assertRaisesRegex(AnswerAttemptsExhausted, "before cite"):
            runner.execute(limited, contracts)
        accepted = runtime.last_accepted_attempt
        assert accepted is not None
        self.assertEqual(runtime.store.load(accepted.build_id).built.parent_build_id, limited.build_id)
        self.assertEqual(len(runtime.store.posts(accepted.attempt_id)), 1)
        cancel.set()
        with self.assertRaises(asyncio.CancelledError):
            runner.execute(limited, contracts)
        cancel.clear()
        runtime.control = RequestControl(cancel, deadline_monotonic=monotonic() - 1)
        with self.assertRaises(TimeoutError):
            runner.execute(limited, contracts)
        self.assertEqual(runtime.last_attempt_id, accepted.attempt_id)

        # Compare actual usage from these same HTTP responses with every frozen step.
        reference = TraceSession(session_id="native-chain", split="reference", database=runtime.store.path)
        calibration = report(CalibrationManifest(sessions=(reference,)), evidence, 10.0)
        profile = calibration.profiles[0]
        assert profile.reference is not None
        self.assertEqual(profile.reference.count, results.attempts + 1)
        self.assertIsNone(profile.validation)
        self.assertTrue(profile.bound_diagnostics)
        measured = calibration.sessions[0].rows
        self.assertTrue(any("repair" in row.flags for row in measured))
        for row in measured:
            parts = row.contributions
            assert parts is not None
            whole_request = parts.framing + parts.text + parts.tool_messages + parts.provider_state + parts.media
            whole_request += parts.tool_definitions + parts.response_protocol + parts.template_options
            self.assertEqual(whole_request, row.estimated_input)
            self.assertEqual(parts.response_protocol > 0, native and row.step == "cite")
        repeated = reference.model_copy(update={"session_id": "copied", "split": "validation"})  # pm-lint: allow PM005 -- test duplicate trace under another session label
        with self.assertRaisesRegex(ValueError, "share"):
            report(CalibrationManifest(sessions=(reference, repeated)), evidence, None)

    def test_named_outputs_follow_the_accepted_conversation(self) -> None:
        root = Path(__file__).resolve().parents[2]
        evidence = root / ".runtime" / "compiler-chain" / uuid4().hex
        evidence.mkdir(parents=True)
        print(f"Named chain evidence at {evidence}", flush=True)
        config = load_config(live_model_config(root / "config.yaml", evidence))
        model = LazyStageModel(resolve_connection(config), ModelActivation(), live_test=True)
        runtime = CompilerRuntime(ModelSession(model, Event()), evidence / "chain.sqlite")
        task = TaskContract(prompt_id="named-observation", contract_version="1",
            required_sources=("scene",), optional_sources=(), citation_fields=(),
            step_outputs=ObservationPasses.identities())
        shared = evidence / "shared.yaml"
        shared.write_text("instruction: Answer in English.", encoding="utf-8")
        recipe = evidence / "recipe.yaml"
        recipe.write_text("""prompt_id: named-observation
contract_version: "1"
layout: [scene]
steps:
  - name: observation
  - name: description
    include: shared.yaml
    instruction: Describe the bird in one short sentence.
    generation: {temperature: 0.1}
  - name: blue
    instruction: Is the described bird blue? Return the JSON boolean true or false.
  - name: animal
    instruction: What kind of animal was observed? Return the lowercase JSON string alone.
""", encoding="utf-8")
        spec = ResolvedSpec.load(recipe)
        shared.write_text("instruction: This must never enter the pinned build.", encoding="utf-8")
        item = Candidate(key="bird", source="scene", required=True,
                         turn=Turn(Role.User, "A blue bird landed. Report its color in lowercase English."))
        snapshot = BuildSnapshot(invocation_id=uuid4().hex, phase="observation", scope="test",
                                 state_revision=1, candidates=(item,))
        generation = GenerationSettings(max_tokens=512, enable_thinking=False)
        binding = runtime.bind(task.prompt_id, ObservationPasses, generation)
        reversed_spec = spec.model_copy(update={"steps": tuple(reversed(spec.steps))})  # pm-lint: allow PM005 -- malformed candidate for order check
        wrong = runtime.build(runtime.candidate_plan(task, reversed_spec, binding), snapshot)
        with self.assertRaisesRegex(ValueError, "ordered output contract"):
            runtime.complete(wrong, ObservationPasses, snapshot)
        self.assertFalse(runtime.store.chain_attempts(wrong.build_id))
        plan = runtime.pin(task, spec, binding, "test")
        prompt = runtime.build(plan, snapshot)
        runtime.record_input(prompt, snapshot)
        answers = runtime.complete(prompt, ObservationPasses, snapshot)
        self.assertEqual(answers.observation.color, "blue")
        self.assertTrue(answers.description.strip())
        self.assertIs(answers.blue, True)
        self.assertIs(answers.animal, Animal.Bird)
        accepted = [a for a in runtime.store.chain_attempts(prompt.build_id) if a.status == "accepted"]
        first, second, third, fourth = accepted
        self.assertIsNotNone(fourth.response)
        built = runtime.store.load(second.build_id).built
        self.assertEqual(built.generation.temperature, 0.1)
        self.assertEqual(built.generation.enable_thinking, False)
        self.assertEqual(built.generation.max_tokens, 512)
        self.assertIn("Answer in English.", built.rendered.turns[-1].content.text)
        self.assertEqual(built.rendered.turns[-2].content.text, first.response)
        last = runtime.store.load(third.build_id).built
        self.assertIn(Turn(Role.Assistant, answers.description), last.rendered.turns)
