"""Verify chat wire bytes and copied simulation YAML without a substitute provider."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest

import pm_coder
from pydantic import JsonValue, ValidationError

from pm.context_render.prompt import RenderedPrompt, RenderSettings
from pm.context_render.turns import Role, Turn
from pm.llm.chat_protocol import ChatProfile, FittedChatRequest, PreparedChat, prepare_chat
from pm.llm.config import Connection, InferenceIO, ProviderSelection, load_config, resolve_connection
from pm.llm.generation import GenerationSettings
from pm.llm.http_client import transient_status
from pm.llm.workflow_sessions import native_request_policy
from simulation.source import SimulationConfigOverrides, copy_simulation_config


OPENROUTER = "https://openrouter.ai/api/v1"


def encode(connection: Connection, repair: bool = False) -> PreparedChat:
    prompt = RenderedPrompt(operation="test", turns=(Turn(Role.User, "Group the labels"),), raw_text="",
                            estimated_tokens=32, input_ceiling=5000, evidence=())
    limits = RenderSettings(context_window=65536, input_fraction=0.8, reserved_output_tokens=12288)
    settings = GenerationSettings().with_default_effort("low").for_request(disable_reasoning=repair)
    profile = ChatProfile(endpoint=connection.base_url, model=connection.model, provider=connection.provider,
                          banned_providers=connection.banned_providers, require_reasoning=False, output_tokens=12288)
    return prepare_chat(FittedChatRequest(prompt, settings, limits), profile, 7)


class ChatRoutingTests(unittest.TestCase):
    def test_exclusion_survives_simulation_copy_and_repairs_without_changing_effort(self) -> None:
        with TemporaryDirectory() as root:
            target = Path(root) / "model.yaml"
            copy_simulation_config(Path("config.example.yaml"), target, SimulationConfigOverrides(model_url=OPENROUTER))
            for optimizer in (False, True):
                route = resolve_connection(load_config(target, for_optimizer=optimizer))
                self.assertEqual(route.banned_providers, ("nextbit",))
                self.assertEqual(route.chat_routing, ProviderSelection(ignore=("nextbit",)))
                first = json.loads(encode(route).body)
                self.assertEqual(first["reasoning"], {"effort": "low"})
                self.assertEqual(first["provider"], {"ignore": ["nextbit"]})
                repair = json.loads(encode(route, repair=True).body)
                self.assertEqual(first["provider"], repair["provider"])

    def test_only_read_timeouts_reenter_the_transport_retry_loop(self) -> None:
        self.assertTrue(transient_status("GET", 408))
        self.assertFalse(transient_status("POST", 408))
        self.assertFalse(transient_status("GET", 401))
        self.assertTrue(transient_status("POST", 429))
        self.assertTrue(transient_status("POST", 503))

    def test_local_and_unrestricted_do_not_send_provider_fields(self) -> None:
        for host in ("http://127.0.0.1:8080/v1", "https://openrouter.ai.example/v1", OPENROUTER):
            io = InferenceIO(banned_providers=("NextBit",)) if host != OPENROUTER else InferenceIO()
            endpoint = Connection(base_url=host, model="qwen", io=io)
            self.assertNotIn("provider", json.loads(encode(endpoint).body))
            self.assertEqual(endpoint.banned_providers, ())

    def test_native_agent_and_summary_receive_the_same_request_policy(self) -> None:
        route = Connection(base_url=OPENROUTER, model="qwen", io=InferenceIO(banned_providers=("nextbit",)))
        with TemporaryDirectory() as root:
            settings = pm_coder.build_settings(cwd=root, base_url=route.base_url, model=route.model,
                api_key="", context_window=32768, enable_thinking=True, workspace_discovery=False,
                request_policy=native_request_policy(route, Event()))
            self.assertEqual(pm_coder.thinking_body(settings), {"provider": {"ignore": ["nextbit"]}})

    def test_applying_the_policy_twice_preserves_request_specific_options(self) -> None:
        routing = ProviderSelection(ignore=("nextbit",))
        body: dict[str, JsonValue] = {"provider": {"require_parameters": True, "ignore": ["other"]}}
        routing.apply(body)
        routing.apply(body)
        self.assertEqual(body["provider"], {"require_parameters": True, "ignore": ["other", "nextbit"]})

    def test_pin_must_be_consistent_and_cannot_fall_back(self) -> None:
        policy = InferenceIO(banned_providers=(" NextBit ", "nextbit"))
        self.assertEqual(policy.banned_providers, ("nextbit",))
        route = Connection(base_url=OPENROUTER, model="qwen", provider="modal/fp8", io=policy)
        self.assertEqual(json.loads(encode(route).body)["provider"], {"only": ["modal/fp8"], "allow_fallbacks": False})
        with self.assertRaisesRegex(ValueError, "banned_providers"):
            encode(Connection(base_url=OPENROUTER, model="qwen", provider="NextBit/fp4", io=policy))
        with self.assertRaises(ValidationError):
            InferenceIO(banned_providers=("",))
