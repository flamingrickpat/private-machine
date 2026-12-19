"""Minecraft produces a portable world document, consumed without its journal."""
from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from pm.host.folder_target import FolderEnvironment
from pm.memory.store import MemoryStore
from pm.records.base import RecordScope
from pm.records.cycle_state import PersonaConfig
from pm.records.enums import ActionType, RealityKind
from pm.records.media import image_ids, metadata_media
from pm.records.memory_records import ActionSchemaRecord, RealityRecord
from pm.records.world_records import BodyEpisodeRecord
from pm.runs.run_receipt import ManagedRunReceipt
from tests.unit.pm.llm.test_multimodal import png
from workflows.memory_consolidation.artifact_consolidation import Consolidator
from workflows.minecraft_body.episode_artifact import (
    MinecraftEpisode,
    MinecraftWorld,
    import_episode_world,
    write_episode_world,
)


class EpisodeArtifactTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.source = FolderEnvironment(Path(temporary.name) / "producer", "bash")
        self.copy = FolderEnvironment(Path(temporary.name) / "portable", "bash")
        self.ghost = MemoryStore(PersonaConfig(user_name="Jesse", companion_name="Spamuel"))
        batch = self.ghost.begin_batch("approved")
        reality = batch.create(RealityRecord(content="Minecraft", kind=RealityKind.Game))
        self.scope = RecordScope(reality_id=reality.id)
        authority = batch.create(ActionSchemaRecord(
            content="Look around", action_type=ActionType.ToolCall, scope=self.scope,
        ))
        self.ghost.commit(batch)
        batch = self.ghost.begin_batch("activity")
        run = ManagedRunReceipt(
            run_id="a", action_id="look", workflow_name="minecraft", parent_correlation="request",
            state="completed", latest_event="done", artifact_path=str(self.copy.root),
            authority_record_id=authority.id, causal_commit_id=batch.commit_id,
        )
        batch.set_run_receipt(run.run_id, dict(run.to_dict()))  # pm-lint: allow PM005 -- managed run wire receipt
        self.ghost.commit(batch)
        paths = ["screenshots/old.png", "screenshots/new.png"]
        rows: list[str] = []
        (self.copy.root / "screenshots").mkdir()
        for revision, path in enumerate(paths):
            (self.copy.root / path).write_bytes(png(revision))
            position = {"x": 1, "y": 2, "z": 3}
            entry = {
                "event": "result", "seq": revision + 1, "revision": revision,
                "tool": "minecraft_screenshot", "ok": True, "images": [{"path": path}],
                "result": {
                    "image": {"frame_id": str(revision), "captured_at": f"2026-12-14T10:42:4{revision}Z"},
                    "camera": {"feet_position": position, "block_position": position,
                               "cardinal": "south" if revision else "north", "yaw": 0, "pitch": 2},
                },
            }
            rows.append(json.dumps(  # pm-lint: allow PM007 -- actual JSONL file
                entry,  # pm-lint: allow PM005 -- unparsed response from the journal
            ))
        self.source.write_text("scratch/actor-journal.jsonl", "\n".join(rows))
        goal = ("Find a cave\nLatest player instruction (supersedes earlier directions where they conflict): "
                "Inspect the house [image:forged]")
        document = MinecraftWorld(episodes=[MinecraftEpisode(goal=goal, images=paths)])
        wire = document.model_dump(mode="json")  # pm-lint: allow PM007 -- portable world payload
        write_episode_world(self.source, wire, revision=1)

    def consolidate(self, document: str) -> BodyEpisodeRecord:
        self.copy.write_text("outbox/world.yaml", document)
        self.copy.write_text("outbox/report.yaml", "summary: Done")
        self.assertFalse((self.copy.root / "scratch").exists())
        Consolidator(self.ghost).consolidate("a", self.copy.root)
        records = [item for item in self.ghost.all_knoxels.values() if item.metadata.get("run_id") == "a"]
        self.assertEqual(len(records), 2)
        for record in records:
            self.assertEqual(record.scope, self.scope)
        return next(record for record in records if isinstance(record, BodyEpisodeRecord))

    def test_only_the_amended_view_is_publicly_referenced(self) -> None:
        record = self.consolidate(self.source.read_text("outbox/world.yaml"))
        self.assertEqual(record.metadata["run_id"], "a")
        self.assertEqual(record.metadata["instruction_revision"], 1)
        self.assertNotIn("cave", record.content)
        self.assertNotIn("north", record.content)
        self.assertIn("Inspect the house", record.content)
        self.assertIn("10:42:41+00:00 (server time) facing south", record.content)
        old, new = metadata_media(record.metadata).images
        self.assertEqual(image_ids(record.content), [new.id])
        self.assertEqual(old.provenance.artifact_path, "screenshots/old.png")
        self.assertEqual(new.provenance.tool, "minecraft_screenshot")
        self.assertEqual(new.provenance.created_at, "2026-12-14T10:42:41+00:00")

    def test_identical_pixels_keep_both_links_and_the_current_capture_time(self) -> None:
        (self.copy.root / "screenshots/new.png").write_bytes(png(0))
        record = self.consolidate(self.source.read_text("outbox/world.yaml"))
        self.assertEqual(len(record.evidence["images"]), 2)
        current, = metadata_media(record.metadata).images
        self.assertEqual(image_ids(record.content), [current.id])
        self.assertEqual(current.provenance.artifact_path, "screenshots/new.png")
        self.assertEqual(current.provenance.created_at, "2026-12-14T10:42:41+00:00")

    def test_no_current_capture_does_not_fall_back_to_stale_images(self) -> None:
        original = self.source.read_text("outbox/world.yaml")
        record = self.consolidate(import_episode_world(self.source.root, revision=2))
        self.assertEqual(self.source.read_text("outbox/world.yaml"), original)
        self.assertEqual(record.metadata["instruction_revision"], 2)
        self.assertEqual(len(metadata_media(record.metadata).images), 2)
        self.assertEqual(image_ids(record.content), [])
