"""Role-scoped MemoryStore proposals over a real write batch."""

import asyncio
import unittest

from pm.memory.store import MemoryStore
from pm.memory.store_tools import MemoryTools, RecordTextReplacement, build_mcp
from pm.memory.yaml_codec import RecordPayload
from pydantic import ValidationError
from pm.records.cycle_state import PersonaConfig
from pm.records.memory_records import Feature
from pm.records.enums import FeatureType
from pm.memory.bash_view import MemoryBashEnvironment


def _ghost() -> MemoryStore:
    return MemoryStore(PersonaConfig(user_name="Jesse", companion_name="Spamuel"))


def _record(content: str) -> RecordPayload:
    return RecordPayload(Feature(feature_type=FeatureType.Dialogue, content=content))


class GhostProposalTests(unittest.TestCase):
    def test_read_only_tools_expose_no_proposal_tools(self):
        env = MemoryBashEnvironment({}, {}, "read")
        keys = {tool.name for tool in asyncio.run(build_mcp(env).list_tools())}
        self.assertEqual(keys, {"ghost_get", "ghost_search", "ghost_gwt"})

    def test_create_is_staged_in_the_batch_then_becomes_canonical(self):
        ghost = _ghost()
        env = MemoryBashEnvironment({}, {}, "read")
        batch = ghost.begin_batch("turn")
        tools = MemoryTools(env, batch)

        created = tools.ghost_propose_create(_record("a new memory"))
        new_id, = batch.view().all_knoxels
        self.assertIn(f"Source {new_id} |", created)
        self.assertIsNone(ghost.get_knoxel_by_id(new_id))
        self.assertIn("a new memory", tools.ghost_get(new_id))
        self.assertIn(f"Source {new_id} (", tools.ghost_search("new memory")[0])

        ghost.commit(batch)

        self.assertEqual(ghost.get_knoxel_by_id(new_id).content, "a new memory")
        view = ghost.snapshot()
        committed_env = MemoryBashEnvironment(view.serialize_knoxels(), view.serialize_gwt(), "read")
        self.assertIn("a new memory", MemoryTools(committed_env).ghost_get(new_id))

    def test_proposal_is_invisible_to_an_uncommitted_other_run(self):
        ghost = _ghost()
        env = MemoryBashEnvironment({}, {}, "read")
        first_batch = ghost.begin_batch("first")
        first = MemoryTools(env, first_batch)
        second = MemoryTools(env, ghost.begin_batch("second"))

        created = first.ghost_propose_create(_record("first run only"))
        new_id, = first_batch.view().all_knoxels
        self.assertIn(f"Source {new_id} |", created)

        with self.assertRaises(KeyError):
            second.ghost_get(new_id)
        self.assertEqual(second.ghost_search("first run only"), [])

    def test_replace_updates_the_batch_view_before_commit(self):
        ghost = _ghost()
        original = ghost.store_knoxel(
            Feature(feature_type=FeatureType.Dialogue, content="before",
                    metadata={"schema": "original.v1", "generation_source_revisions": {"42": 1}})
        )
        env = MemoryBashEnvironment({}, {}, "read")
        batch = ghost.begin_batch("update")
        tools = MemoryTools(env, batch)

        replacement = RecordTextReplacement(id=original.id, content="after")
        successor = tools.ghost_propose_replace(replacement)
        successor_id, = (record.id for record in batch.view().all_knoxels.values() if record.supersedes_id == original.id)

        self.assertNotEqual(successor_id, original.id)
        self.assertIn("after", tools.ghost_get(successor_id))
        self.assertEqual(ghost.get_knoxel_by_id(original.id).content, "before")

        ghost.commit(batch)
        self.assertEqual(ghost.get_knoxel_by_id(original.id).content, "before")
        self.assertEqual(ghost.get_knoxel_by_id(successor_id).content, "after")
        stored = ghost.get_knoxel_by_id(successor_id)
        self.assertEqual(stored.metadata, original.metadata)
        self.assertEqual(stored.supersedes_id, original.id)
        self.assertEqual(stored.feature_type, original.feature_type)
        self.assertIn(f"Source {successor_id} |", successor)
        self.assertNotIn("generation_source_revisions", successor)

    def test_text_replacement_rejects_other_fields_before_staging(self) -> None:
        ghost = _ghost()
        original = ghost.store_knoxel(Feature(feature_type=FeatureType.Dialogue, content="before"))
        batch = ghost.begin_batch("invalid-edit")
        with self.assertRaises(ValidationError):
            RecordTextReplacement.model_validate({"id": original.id, "content": "after", "metadata": {}})
        self.assertEqual(batch.view().get(original.id).content, "before")

    def test_structured_mcp_text_edit_stages_a_successor(self) -> None:
        ghost = _ghost()
        original = ghost.store_knoxel(Feature(feature_type=FeatureType.Dialogue, content="before"))
        batch = ghost.begin_batch("mcp-edit")
        server = build_mcp(MemoryBashEnvironment({}, {}, "read"), batch)
        asyncio.run(server.call_tool("ghost_propose_replace",
            {"replacement": {"id": original.id, "content": "after"}}))
        successors = [record for record in batch.view().all_knoxels.values()
                      if record.supersedes_id == original.id]
        self.assertEqual(len(successors), 1)
        self.assertEqual(successors[0].content, "after")
        self.assertEqual(ghost.get_knoxel_by_id(original.id).content, "before")

    def test_untrusted_record_is_rejected(self) -> None:
        with self.assertRaises(KeyError):
            RecordPayload.model_validate({"__type__": "NotAKnoxel", "data": {}})

    # TODO: Verify a real workflow proposal reaches the commit owner exactly once and publishes the new ID.
