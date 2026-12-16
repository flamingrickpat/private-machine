"""Real subprocess and cancellation tests, separate from live generation."""
import asyncio
import json
import socket
import tempfile
import unittest
from unittest import mock
from pathlib import Path
from threading import Event

from pydantic import JsonValue
from pm.context_render.prompt import RenderSettings, require_rendered_prompt
from pm.context_render.turns import Role, Turn
from pm.llm.chat_protocol import ChatProfile, FittedChatRequest, prepare_chat
from pm.llm.generation import ChatTemplateOptions, GenerationSettings
from pm.llm.reasoning import ReasoningOptions
from pm.utils.operating_system import OperatingSystem
from pm.llm.activation import ModelActivation, run_startup
from pm.llm.http_client import JsonClient, ModelError
from pm.llm.config import resolve_connection


class ActivationTests(unittest.IsolatedAsyncioTestCase):
    async def test_failed_chat_attempt_retains_prompt_without_credentials(self) -> None:
        with tempfile.TemporaryDirectory() as directory, socket.socket() as reserved:
            reserved.bind(("0.0.0.0", 0))
            connection = resolve_connection(base_url=f"http://127.0.0.1:{reserved.getsockname()[1]}/v1",
                                            model="qwen", api_key="private-credential-marker")
            client = JsonClient(connection, live_test=True)
            payload = {"model": "qwen", "messages": [{"role": "user", "content": "hello"}]}
            with mock.patch.dict(OperatingSystem.environment, {"PM_PROMPT_LOG_DIR": directory, "PM_PROMPT_LOG": "1"}):
                with self.assertRaises(ModelError):
                    await client.request("POST", "chat/completions", payload=payload)
            prompt = next(Path(directory).glob("*.md"))
            text = prompt.read_text(encoding="utf-8")
            self.assertIn("- model: qwen", text)
            self.assertIn("### 1. user\n\n  hello", text)
            events = [json.loads(line) for line in next(Path(directory).glob("usage-*.jsonl")).read_text(
                encoding="utf-8").splitlines()]
            self.assertEqual([event["event"] for event in events], ["start", "error"])
            self.assertEqual(events[-1]["call_id"], prompt.stem)
            # The exact payload is retained beside the transcript, and neither
            # of those files may carry the credential.
            self.assertTrue(prompt.with_suffix(".json").exists())
            self.assertNotIn("private-credential-marker", "".join(
                path.read_text() for path in Path(directory).iterdir()))

    async def test_real_finite_script_runs_and_exits(self):
        with tempfile.TemporaryDirectory() as directory:
            script = Path(directory) / "start.py"
            script.write_text("from pathlib import Path\nPath('started.txt').write_text('started')\n", encoding="utf-8")
            await run_startup(script)
            self.assertEqual((script.parent / "started.txt").read_text(), "started")

    async def test_native_shell_startup_script(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            script = Path(directory) / ("start.ps1" if OperatingSystem.is_windows() else "start.sh")
            body = "Set-Content -LiteralPath 'started.txt' -Value 'started'\nexit 0\n" if OperatingSystem.is_windows() else "printf started > started.txt\nexit 0\n"
            script.write_text(body, encoding="utf-8")
            await run_startup(script)
            self.assertEqual((script.parent / "started.txt").read_text().strip(), "started")

    async def test_nonzero_script_exit_is_not_readiness(self):
        with tempfile.TemporaryDirectory() as directory:
            script = Path(directory) / "start.py"
            script.write_text("print('private-output-marker')\nraise SystemExit(7)\n", encoding="utf-8")
            with self.assertRaises(ModelError) as error:
                await run_startup(script)
            self.assertIn("exit 7", str(error.exception))
            self.assertNotIn("private-output-marker", str(error.exception))

    async def test_cancellation_stops_owned_script(self):
        with tempfile.TemporaryDirectory() as directory:
            script = Path(directory) / "wait.py"
            script.write_text("import time\ntime.sleep(3600)\n", encoding="utf-8")
            cancel = Event()
            asyncio.get_running_loop().call_later(0.1, cancel.set)
            with self.assertRaises(asyncio.CancelledError):
                await run_startup(script, cancel)

    async def test_readiness_wait_is_cancellable(self):
        with socket.socket() as reserved:
            reserved.bind(("0.0.0.0", 0))
            connection = resolve_connection(base_url=f"http://127.0.0.1:{reserved.getsockname()[1]}/v1", model="qwen", api_key="")
            owner = ModelActivation()
            cancel = Event()
            asyncio.get_running_loop().call_later(0.1, cancel.set)
            with self.assertRaises(asyncio.CancelledError):
                await owner.activate(connection, cancel=cancel)
            self.assertFalse(owner._switching)
            with self.assertRaises(ModelError):
                with owner.use(connection):
                    self.fail("A cancelled activation cannot admit generation.")

    async def test_live_test_mode_fails_without_retry_or_credential_echo(self):
        with socket.socket() as reserved:
            reserved.bind(("0.0.0.0", 0))
            connection = resolve_connection(base_url=f"http://127.0.0.1:{reserved.getsockname()[1]}/v1", model="qwen", api_key="private-credential-marker")
            client = JsonClient(connection, live_test=True)
            with self.assertRaises(ModelError) as error:
                await client.request("GET", "models")
            self.assertNotIn("private-credential-marker", str(error.exception))
            self.assertEqual(client.request_count, 1)

    async def test_cancelled_request_never_sends(self):
        connection = resolve_connection(base_url="http://127.0.0.1:1/v1", model="qwen", api_key="")
        client = JsonClient(connection, live_test=True)
        cancel = Event()
        cancel.set()
        with self.assertRaises(asyncio.CancelledError):
            await client.request("GET", "models", cancel=cancel)
        self.assertEqual(client.request_count, 0)


class ProviderGenerationTests(unittest.TestCase):
    """Check the serialized request before any provider I/O."""

    def request_body(self, endpoint: str, generation: GenerationSettings) -> dict[str, JsonValue]:
        settings = RenderSettings(context_window=65536, input_fraction=0.8, reserved_output_tokens=4096)
        prompt = require_rendered_prompt("reasoning controls", (Turn(Role.User, "Read this."),), settings)
        request = FittedChatRequest(prompt, generation, settings)
        profile = ChatProfile(endpoint=endpoint, model="qwen", provider=None,
                              require_reasoning=False, output_tokens=4096)
        return json.loads(prepare_chat(request, profile, seed=7).body)

    def test_thinking_is_per_request_and_uses_the_endpoint_protocol(self) -> None:
        for enabled in (False, True):
            with self.subTest(enabled=enabled):
                settings = GenerationSettings(enable_thinking=enabled, temperature=0.2)
                hosted = self.request_body("https://openrouter.ai/api/v1", settings)
                local = self.request_body("http://127.0.0.1:8080/v1", settings)
                self.assertEqual(hosted["reasoning"], {"enabled": enabled})
                self.assertEqual(local["chat_template_kwargs"], {"enable_thinking": enabled})
                self.assertNotIn("enable_thinking", hosted)
                self.assertNotIn("chat_template_kwargs", hosted)
                self.assertNotIn("enable_thinking", local)
                self.assertEqual(settings.enable_thinking, enabled)

    def test_explicit_controls_take_precedence_over_the_template(self) -> None:
        template = ChatTemplateOptions(enable_thinking=False)
        settings = GenerationSettings(chat_template_kwargs=template)
        self.assertEqual(self.request_body("http://localhost/v1", settings)["chat_template_kwargs"],
                         {"enable_thinking": False})
        self.assertEqual(self.request_body("https://openrouter.ai/api/v1", settings)["reasoning"],
                         {"enabled": False})
        explicit = GenerationSettings(chat_template_kwargs=template, reasoning=ReasoningOptions(effort="low"))
        self.assertEqual(self.request_body("https://openrouter.ai/api/v1", explicit)["reasoning"], {"effort": "low"})

    def test_token_budgets_and_effort_are_translated_at_the_wire_boundary(self) -> None:
        settings = GenerationSettings(reasoning=ReasoningOptions(enabled=True, max_tokens=768))
        hosted = self.request_body("https://openrouter.ai/api/v1", settings)
        local = self.request_body("http://localhost/v1", settings)
        self.assertEqual(hosted["reasoning"], {"enabled": True, "max_tokens": 768})
        self.assertEqual(local["reasoning_budget_tokens"], 768)
        self.assertEqual(local["chat_template_kwargs"], {"enable_thinking": True})
        legacy = GenerationSettings(reasoning_budget_tokens=768)
        self.assertEqual(self.request_body("https://openrouter.ai/api/v1", legacy)["reasoning"], {"max_tokens": 768})
        effort = GenerationSettings(reasoning_effort="low")
        self.assertEqual(self.request_body("https://openrouter.ai/api/v1", effort)["reasoning"], {"effort": "low"})
        self.assertEqual(self.request_body("http://localhost/v1", effort)["reasoning_effort"], "low")
        excluded = GenerationSettings(reasoning=ReasoningOptions(exclude=True))
        self.assertEqual(self.request_body("http://localhost/v1", excluded)["reasoning"], {"exclude": True})
        self.assertNotIn("reasoning", self.request_body("https://openrouter.ai/api/v1", GenerationSettings()))


if __name__ == "__main__":
    unittest.main()
