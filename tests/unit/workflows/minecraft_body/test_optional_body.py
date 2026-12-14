"""Verify the assembled workflow and orientation boundaries without connecting to MCP."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

from pm.introspection.runtime_state import MachineIdentity, RuntimeSelfState
from pm.llm.mcp_config import McpServerConfig, MinecraftConfig, ToolCallConfig
from pm.memory.store import MemoryStore
from pm.records.cycle_state import PersonaConfig
from pm.runs.supervisor import ManagedRunSupervisor
from workflows.companion import _managed_workflows  # pyright: ignore[reportPrivateUsage] -- exercise assembly before any service starts
from workflows.main_cognition.catalogue import WorkflowCatalogue
from workflows.minecraft.host import MinecraftRuntimeOwner
from workflows.minecraft_body.capabilities import CapabilitySnapshot


class OptionalBodyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.body = MinecraftConfig(mcp_url="http://127.0.0.1:6767/mcp", worker_images=False,
                                    request_timeout_seconds=181)
        self.suite = McpServerConfig(name="minecraft", url="http://localhost:6767/mcp/",
                                     headers={"X-Profile": "body"})
        self.alias = McpServerConfig(name="avatar", url="http://[::1]:6767/mcp")
        self.calendar = McpServerConfig(name="calendar", url="http://localhost:7676/mcp")

    def test_unconfigured_has_no_body_or_empty_tool_workflow(self) -> None:
        specs = _managed_workflows()
        self.assertIn("local_task", specs)
        self.assertTrue({"minecraft", "minecraft_project", "tool_call", "assistant"}.isdisjoint(specs))
        snapshot = CapabilitySnapshot()
        self.assertEqual(snapshot.body_abilities("Jesse"), [])
        self.assertEqual(snapshot.body_status(life_changed=False), [])

    def test_unassigned_body_port_does_not_hide_unrelated_tools(self) -> None:
        notes = McpServerConfig(name="notes", url=self.body.mcp_url)
        tools = ToolCallConfig(mcp_servers=[notes])
        specs = _managed_workflows(tool_call=tools)
        self.assertNotIn("minecraft", specs)
        self.assertNotIn("minecraft_project", specs)
        for name in ("tool_call", "assistant"):
            self.assertEqual(specs[name].tool_call_config, tools)

    def test_triage_and_cognition_only_offer_an_assigned_body(self) -> None:
        for enabled, body in ((True, None), (False, self.body), (True, self.body)):
            with self.subTest(enabled=enabled, configured=bool(body)), TemporaryDirectory() as home:
                store = MemoryStore(PersonaConfig(user_name="Jesse", companion_name="Spamuel"))
                specs = _managed_workflows(minecraft_config=body, enable_minecraft=enabled)
                supervisor = ManagedRunSupervisor(store, runtime_root=Path(home), workflows=specs, clock=monotonic)
                catalogue = WorkflowCatalogue(supervisor, None)
                actions = catalogue.options()
                direct = catalogue.direct_request_options()
                if enabled and body is not None:
                    self.assertIn("minecraft", [item.name for item in direct])
                    self.assertIn("minecraft_project", [item.name for item in actions])
                else:
                    for item in [*actions, *direct]:
                        self.assertNotIn("minecraft", item.model_dump_json().lower())
                    self.assertIsNone(catalogue.body_target())

    def test_disabling_a_body_excludes_its_suite_and_aliases_only(self) -> None:
        tools = ToolCallConfig(mcp_servers=[self.alias, self.calendar, self.suite], timeout_seconds=190)
        specs = _managed_workflows(tool_call=tools, minecraft_config=self.body, enable_minecraft=False)
        self.assertNotIn("minecraft", specs)
        self.assertNotIn("minecraft_project", specs)
        for name in ("tool_call", "assistant"):
            self.assertEqual(specs[name].tool_call_config,
                             ToolCallConfig(mcp_servers=[self.calendar], timeout_seconds=190))
        self.assertEqual(tools.mcp_servers, [self.alias, self.calendar, self.suite])
        for config in (ToolCallConfig(mcp_servers=[self.suite]), ToolCallConfig(mcp_servers=[self.alias])):
            disabled = _managed_workflows(tool_call=config, minecraft_config=self.body, enable_minecraft=False)
            self.assertTrue({"minecraft", "minecraft_project", "tool_call", "assistant"}.isdisjoint(disabled))

    def test_configured_workers_share_the_body_and_keep_transport_settings(self) -> None:
        tools = ToolCallConfig(mcp_servers=[self.alias, self.suite, self.calendar])
        specs = _managed_workflows(tool_call=tools, minecraft_config=self.body)
        owner = specs["minecraft"].runtime_owner
        assert isinstance(owner, MinecraftRuntimeOwner)
        self.assertIs(specs["minecraft_project"].runtime_owner, owner)
        self.assertIs(specs["minecraft"].reservation, owner.ownership)
        self.assertIs(specs["minecraft_project"].reservation, owner.ownership)
        self.assertEqual(owner.transport.settings.endpoint, self.body.mcp_url)
        self.assertEqual(owner.transport.settings.request_timeout_seconds, 181)
        self.assertFalse(owner.transport.settings.worker_images)
        self.assertEqual(owner.transport.headers, self.suite.headers)
        for name in ("tool_call", "assistant"):
            self.assertEqual(specs[name].tool_call_config, ToolCallConfig(mcp_servers=[self.calendar]))

    def test_explicit_endpoint_or_named_suite_assigns_only_dedicated_workers(self) -> None:
        tools = ToolCallConfig(mcp_servers=[self.suite])
        for specs in (_managed_workflows(minecraft_endpoint=self.suite.url),
                      _managed_workflows(tool_call=tools)):
            self.assertTrue({"minecraft", "minecraft_project"}.issubset(specs))
            self.assertTrue({"tool_call", "assistant"}.isdisjoint(specs))
            owner = specs["minecraft"].runtime_owner
            assert isinstance(owner, MinecraftRuntimeOwner)
            self.assertEqual(owner.transport.settings.endpoint, self.suite.url)
        disabled = _managed_workflows(tool_call=tools, enable_minecraft=False)
        self.assertTrue({"minecraft", "minecraft_project", "tool_call", "assistant"}.isdisjoint(disabled))
        with self.assertRaisesRegex(ValueError, "must name the same body"):
            _managed_workflows(tool_call=tools, minecraft_endpoint="http://localhost:7888/mcp")

    def test_orientation_only_includes_an_assigned_body(self) -> None:
        machine = MachineIdentity("device", "cpu", 32, "gpu", "build")
        for status in (None, "Minecraft avatar: connected"):
            text = RuntimeSelfState(machine, (), ("dialogue_story",), ("notes available",), status, ()).render()
            self.assertIn("notes available", text)
            if status is None:
                self.assertNotIn("Minecraft", text)
            else:
                self.assertIn(status, text)
                self.assertEqual(text.count("Minecraft avatar:"), 1)
