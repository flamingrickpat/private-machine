"""Check token-budget configuration and real transport boundaries."""
import asyncio
import socket
from threading import Event
import unittest

from pydantic import ValidationError

from pm.context_render.budget import RequiredContextTooLarge
from pm.context_render.compiler import BuildSnapshot, Candidate, OracleKind, OracleSpec, TaskContract
from pm.context_render.compiler.preparation import RequestControl
from pm.context_render.turns import Role, Turn
from pm.llm.compiler_assessment import CompilerAssessmentService
from pm.llm.context_window import measure_context
from pm.llm.http_client import ModelError
from pm.llm.config import ConnectionConfig
from pm.llm.generation import GenerationSettings
from pm.llm.activation import ModelActivation
from pm.llm.session import ModelSession
from pm.llm.stage_model import LazyStageModel
from pm.llm.workflow_sessions import agent_context, serving_context


class ModelContextTests(unittest.TestCase):
    def test_token_fraction_survives_connection_resolution(self):
        # TODO: Recheck a long, captured planner prompt against the configured token allowance.
        for capacity, expected in ((98304, 78643), (131072, 104857), (186624, 149299), (1000000, 800000)):
            config = ConnectionConfig(base_url="http://localhost/v1", model="qwen", context_window=capacity)
            connection = config.resolve()
            self.assertEqual(connection.context_window, capacity)
            self.assertEqual(int(connection.context_window * connection.context_input_fraction), expected)
        tuned = ConnectionConfig(base_url="http://localhost/v1", model="qwen", context_input_fraction=0.7)
        self.assertEqual(tuned.resolve().context_input_fraction, 0.7)

    def test_fraction_rejects_strings_booleans_and_missing_response_space(self):
        for fraction in (True, False, "0.8", 0, 1, -0.1, 1.1):
            with self.subTest(fraction=fraction), self.assertRaises(ValidationError):
                ConnectionConfig(base_url="http://localhost/v1", model="qwen", context_input_fraction=fraction)

    def test_configured_capacity_keeps_the_native_window_and_caps_agent_estimates(self) -> None:
        connection = ConnectionConfig(base_url="http://127.0.0.1:1/v1", model="qwen", context_window=98304).resolve()
        receipt = asyncio.run(measure_context(connection, [], Event(), live_test=True))
        self.assertEqual(receipt["context_window"], 65_536)
        self.assertEqual(receipt["input_budget_tokens"], 52_428)
        self.assertIn("PM agent limit 65536", receipt["context_source"])
        self.assertTrue(receipt["measurement_complete"])
        self.assertIn("tiktoken.conservative", receipt["measurement"])
        self.assertEqual(asyncio.run(serving_context(connection, Event())), (98_304, "configuration"))

    def test_input_budget_reserves_output_and_repairs_without_capping_pm_coder(self) -> None:
        connection = ConnectionConfig(base_url="http://127.0.0.1:1/v1", model="qwen",
                                      context_window=131_072, override_context=98_000).resolve()
        session = ModelSession(LazyStageModel(connection, ModelActivation(), live_test=True))
        generation = GenerationSettings(max_completion_tokens=16_384)
        settings = session.renderer_settings_for(generation)
        self.assertEqual(settings.context_window, 65_536)
        self.assertEqual(settings.transport_input_ceiling, 49_152)
        self.assertEqual(settings.input_ceiling, 49_152 - settings.correction_tokens)
        self.assertEqual(session.pm_coder_render_settings().context_window, 98_000)
        self.assertEqual(session.resolved_renderer_settings_for(generation), settings)
        receipt = asyncio.run(measure_context(connection, [], Event(), live_test=True, settings=generation))
        self.assertEqual(receipt["input_budget_tokens"], settings.transport_input_ceiling)

    def test_smaller_shared_slot_retains_its_ceiling(self) -> None:
        connection = ConnectionConfig(base_url="http://127.0.0.1:1/v1", model="qwen",
                                      context_window=131_072, max_concurrent_requests=4,
                                      shared_context_tokens=196_608).resolve()
        capacity = asyncio.run(agent_context(connection, Event()))
        self.assertEqual(capacity.serving_window, 49_152)
        self.assertEqual(capacity.context_window, 49_152)
        self.assertEqual(capacity.source, "configuration")

    def test_chat_assessment_rejects_an_oversized_single_candidate_before_transport(self) -> None:
        connection = ConnectionConfig(base_url="http://127.0.0.1:1/v1", model="qwen",
                                      context_window=131_072).resolve()
        service = CompilerAssessmentService.from_connection(connection, live_test=True)
        contract = TaskContract(prompt_id="classification", contract_version="1",
            required_sources=("input",), optional_sources=("memory",), citation_fields=())
        spec = OracleSpec(kind=OracleKind.Generative, model="qwen", profile_revision="r1",
            sources=("memory",), rubric="Does this help?", max_output_tokens=16_384)
        candidate = Candidate(key="large", source="memory", turn=Turn(Role.User, " evidence" * 36_000))
        question = Candidate(key="current", source="input", required=True, turn=Turn(Role.User, "What happened?"))
        snapshot = BuildSnapshot(invocation_id="i", phase="intake", state_revision=1, scope="synthetic",
            candidates=(question, candidate), query=question.turn.content.text)
        with self.assertRaisesRegex(RequiredContextTooLarge,
                r"classification usefulness assessment: .*context 65536, reserved output 16384, protocol [1-9]"):
            asyncio.run(service.assess(spec, contract, snapshot, (candidate,), RequestControl()))

    def test_missing_capacity_still_reports_a_discovery_failure(self):
        with socket.socket() as reserved:
            reserved.bind(("0.0.0.0", 0))
            connection = ConnectionConfig(base_url=f"http://127.0.0.1:{reserved.getsockname()[1]}/v1", model="qwen").resolve()
            with self.assertRaisesRegex(ModelError, "Serving context discovery failed"):
                asyncio.run(measure_context(connection, [], Event(), live_test=True))

    def test_tool_schemas_occupy_context_without_mutating_the_original_turns(self):
        connection = ConnectionConfig(base_url="http://127.0.0.1:1/v1", model="qwen", context_window=98304).resolve()
        turns = [Turn(Role.User, "Read the referenced record.")]
        plain = asyncio.run(measure_context(connection, turns, Event(), live_test=True))
        tools = [{"type": "function", "function": {"name": "read_record", "description": "Read an exact knoxel ID.",
                 "parameters": {"type": "object", "properties": {"id": {"type": "integer"}}}}}]
        with_tools = asyncio.run(measure_context(connection, turns, Event(), settings=GenerationSettings.model_validate({"tools": tools}), live_test=True))
        self.assertGreater(with_tools["input_tokens"], plain["input_tokens"])
        self.assertEqual(len(turns), 1)

    def test_cancelled_measurement_does_not_wait_for_the_endpoint(self):
        cancel = Event()
        cancel.set()
        connection = ConnectionConfig(base_url="http://127.0.0.1:1/v1", model="qwen", context_window=98304).resolve()
        with self.assertRaises(asyncio.CancelledError):
            asyncio.run(measure_context(connection, [], cancel))
