"""Startup check for the configured Minecraft body endpoint."""
from __future__ import annotations

import unittest
from pm.host.mcp_listeners import ScopedMcpRegistry
from pm.memory.store import MemoryStore
from pm.memory.store_tools import build_mcp
from pm.paths import REPO_ROOT
from pm.runs.errors import TaskServiceError
from workflows.dialogue_story.standalone import make_environment
from workflows.minecraft_body.mcp_client import probe_body


class ProbeBodyTests(unittest.TestCase):
    def test_memory_mcp_does_not_pass_as_a_minecraft_body(self) -> None:
        ghost = MemoryStore.from_yaml(REPO_ROOT / "test_data/personas/spamuel/canon.yaml")
        with ScopedMcpRegistry() as registry:
            services = registry.serve({"ghost": build_mcp(make_environment(ghost))})
            with self.assertRaisesRegex(TaskServiceError, "minecraft_observe"):
                probe_body(services["ghost"]["url"])


if __name__ == "__main__":
    unittest.main()
