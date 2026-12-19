"""Pass private updates through the actual pm-coder MCP loader and tool-message formatter.

The local guidance tool reads a bundled resource. No game or model request
is involved. This exercises the response path shared by the body tools.
"""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from fastmcp import FastMCP
from fastmcp.tools import Tool
from pm_coder import load_timed_mcp_toolsets
from pydantic_ai.mcp import MCPToolset
from pydantic_ai.messages import ToolReturnPart

from pm.host.mcp_listeners import serve_services
from pm.memory.store import MemoryStore
from pm.records.base import Provenance
from pm.records.cycle_state import PersonaConfig
from pm.records.enums import EntityClass, FeatureType, InterlocusType, SourceKind
from pm.records.memory_records import Entity, Feature
from workflows.minecraft.continuation import ActorUpdates
from workflows.minecraft.host import MinecraftContextOwner
from workflows.minecraft.whole_goal import GoalSession
from workflows.public_speech.publication import acknowledge_reply, commit_public_reply


class ActorContinuationTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.store = MemoryStore(
            PersonaConfig(user_name="Jesse", companion_name="Spamuel"),
            checkpoint=self.root / "ghost.db",
        )
        batch = self.store.begin_batch("people", embed=False)
        self.actor = batch.create(
            Entity(content="Spamuel", aliases=[], entity_class=EntityClass.Self)
        )
        self.partner = batch.create(
            Entity(content="Jesse", aliases=[], entity_class=EntityClass.Human)
        )
        self.store.commit(batch)
        self.owner = MinecraftContextOwner("minecraft")

    def speak(self, content: str) -> int:
        line = self.store.store_knoxel(
            Feature(
                content=content,
                feature_type=FeatureType.Dialogue,
                causal=True,
                provenance=Provenance(source_kind=SourceKind.User),
                entity_id=self.partner.id,
                addressee_entity_id=self.actor.id,
                interlocus=InterlocusType.Public,
            )
        )
        return line.id

    def test_pending_delivery_does_not_repeat_the_opening_or_become_a_new_instruction(
        self,
    ) -> None:
        opening = self.speak("Watch the water.")
        reply_id = commit_public_reply(
            self.store,
            "I see the waves.",
            "",
            commit_id="draft",
            addressee_entity_id=self.partner.id,
        )
        if reply_id is None:
            self.fail("Expected a newly committed reply.")
        original = self.owner.capture(
            self.store,
            {},  # pm-lint: allow PM005 -- no launch arguments
        ).persona_context
        self.assertIn(opening, original.window.dialogue_ids)
        updates = ActorUpdates(self.store, original)
        self.assertEqual(updates.next_update().text, "")
        acknowledge_reply(self.store, reply_id)
        delivered = updates.next_update()
        self.assertEqual(delivered.record_ids, (reply_id,))
        self.assertIn("I see the waves.", delivered.text)
        self.assertEqual(updates.next_update().text, "")
        fresh = self.owner.capture(
            self.store,
            {},  # pm-lint: allow PM005 -- same launch grant
        ).persona_context
        updates.begin_session(fresh)
        self.assertIn("I see the waves.", fresh.workspace)
        self.assertEqual(updates.next_update().text, "")

    def test_long_opening_cannot_push_earlier_speech_into_the_first_new_update(
        self,
    ) -> None:
        old = self.speak("A comment from yesterday.")
        self.speak("A long message. " * 1500)
        opening = self.owner.capture(
            self.store,
            {},  # pm-lint: allow PM005 -- no launch arguments
        ).persona_context
        self.assertNotIn(old, opening.window.dialogue_ids)
        updates = ActorUpdates(self.store, opening)
        self.assertEqual(updates.next_update().text, "")
        late = self.speak("The next line.")
        self.assertEqual(updates.next_update().record_ids, (late,))

    async def test_real_pm_coder_receives_the_update_once_alongside_the_original_local_result(
        self,
    ) -> None:
        self.speak("The original direction.")
        persona = self.owner.capture(
            self.store,
            {},  # pm-lint: allow PM005 -- no launch arguments
        ).persona_context
        server = FastMCP("minecraft_actor")
        server.add_middleware(ActorUpdates(self.store, persona))
        server.add_tool(
            Tool.from_function(
                GoalSession.guidance, name="actor_guidance", output_schema=None
            )
        )
        resource = GoalSession.guidance("builder")
        self.speak("We could visit a lake later.")
        self.store.store_knoxel(
            Feature(
                content="That roof is making me nervous.",
                entity_id=self.actor.id,
                feature_type=FeatureType.InnerMonologue,
                interlocus=InterlocusType.PrivateInternal,
                provenance=Provenance(source_kind=SourceKind.Self),
                metadata={  # pm-lint: allow PM005 -- persisted choice
                    "loop": "inquiry",
                    "disclosure": {"mode": "withhold"},
                },
            )
        )
        with serve_services(
            {"minecraft_actor": server},  # pm-lint: allow PM005 -- per-run service map
            loopback_only=True,
        ) as servers:
            endpoint = servers["minecraft_actor"]["url"]
            self.assertTrue(endpoint.startswith("http://127.0.0.1:"))
            self.assertIn("/mcp/", endpoint)
            config = self.root / "actor-mcp.json"
            document = (
                json.dumps(  # pm-lint: allow PM007 -- actual pm-coder configuration
                    {  # pm-lint: allow PM005 -- wire configuration
                        "mcpServers": servers
                    }
                )
            )
            config.write_text(document, encoding="utf-8")
            [toolset] = load_timed_mcp_toolsets(config)
            client = toolset.wrapped
            self.assertIsInstance(client, MCPToolset)
            async with client:
                first = await client.direct_call_tool(
                    "actor_guidance",
                    {"topic": "builder"},  # pm-lint: allow PM005 -- wire arguments
                )
                self.assertEqual(first[0], resource)
                self.assertEqual(len(first), 2)
                self.assertNotIn("The original direction.", first[1])
                self.assertIn("Jesse: We could visit a lake later.", first[1])
                self.assertIn("would not want to say it out loud", first[1])
                part = ToolReturnPart(
                    tool_name="actor_guidance", content=first, tool_call_id="read-1"
                )
                rendered, files = part.model_response_str_and_user_content()
                self.assertIn("That roof is making me nervous.", rendered)
                self.assertFalse(files)
                second = await client.direct_call_tool(
                    "actor_guidance",
                    {"topic": "builder"},  # pm-lint: allow PM005 -- wire arguments
                )
                self.assertEqual(second, resource)
                self.speak("One more thing.")
                third = await client.direct_call_tool(
                    "actor_guidance",
                    {"topic": "builder"},  # pm-lint: allow PM005 -- wire arguments
                )
                self.assertEqual(third[0], resource)
                self.assertIn("One more thing.", third[1])
                self.assertNotIn("That roof is making me nervous.", third[1])
                self.assertNotIn("visit a lake", third[1])
        self.assertEqual(GoalSession.guidance("builder"), resource)
