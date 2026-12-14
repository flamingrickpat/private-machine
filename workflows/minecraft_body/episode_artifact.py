"""Publish a Minecraft episode for ordinary artifact consolidation.

The producer owns the journal, capture clock and instruction boundary. Its
portable world document names task-relative media and the captions to display.
Consumers need only the document and its images, including during replay.
"""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from pm_workflows.working_target import WorkingEnvironment
from pydantic import BaseModel, ConfigDict, Field, JsonValue

from pm.constants import BODY_EPISODE_TAGGED_IMAGES, MINECRAFT_MCP_SERVER
from pm.host.folder_target import FolderEnvironment
from pm.records.media import IMAGE_TAG, MediaProvenance
from pm.utils import yaml_util
from workflows.memory_consolidation.artifact_consolidation import EpisodeArtifact
from workflows.minecraft_body.journal import read_actor_journal
from workflows.minecraft_body.world_text import ImageObservation

_AMENDMENT = "\nLatest player instruction (supersedes earlier directions where they conflict): "


class ScreenshotFile(BaseModel):
    path: str


class CaptureCall(BaseModel):
    """Keep the saved paths tied to the exact observation that supplied them."""

    seq: int
    revision: int = Field(default=0, ge=0)
    tool: str
    images: tuple[ScreenshotFile, ...]
    result: ImageObservation


class MinecraftEpisode(EpisodeArtifact):
    model_config = ConfigDict(extra="allow")
    gameplay: JsonValue = Field(default=None, exclude=True)

    def describe(self, revision: int, captures: tuple[CaptureCall, ...]) -> None:
        """Retain every file, tagging just the latest views for this instruction."""
        self.instruction_revision = revision
        # The supervisor keeps prior instructions in the actor's work order.
        original, *amendments = (self.goal or "").split(_AMENDMENT)
        goal = amendments[-1] if revision and amendments else original
        self.goal = IMAGE_TAG.sub("", goal).strip()
        self.content = f"Goal ({self.outcome}). {self.goal}"
        if isinstance(self.gameplay, dict):
            self.evidence["gameplay"] = self.gameplay
            recent = self.gameplay.get("recent_outcomes")
            if isinstance(recent, list):
                failures = [row for row in recent if isinstance(row, dict) and row.get("unsuccessful")
                            and row.get("revision", 0) == revision]
                if failures:
                    self.content += f" Latest failure: {failures[-1].get('reason')}."
            recovery = self.gameplay.get("recovery")
            if isinstance(recovery, dict) and recovery.get("causes"):
                self.content += f" Recovery remains active: {recovery['causes']}."
        self.content = IMAGE_TAG.sub("", self.content)

        paths = set(self.images or ())
        labels: list[tuple[str, str]] = []
        readings: dict[str, JsonValue] = {}  # pm-lint: allow PM004 -- recorded observations by artifact path
        for call in captures:
            capture = call.result.image
            if capture is None:
                continue
            timestamp = capture.captured_at.isoformat()
            direction = IMAGE_TAG.sub("", call.result.direction)
            for image in call.images:
                if image.path not in paths:
                    continue
                self.image_sources[image.path] = MediaProvenance(
                    source="tool", server=MINECRAFT_MCP_SERVER, tool=call.tool, created_at=timestamp,
                )
                readings[image.path] = {"frame_id": capture.frame_id, "captured_at": timestamp,
                                        "direction": direction, "revision": call.revision, "sequence": call.seq}
                if call.revision == revision:
                    caption = f"View at {timestamp} (server time)" + (f" facing {direction}" if direction else "")
                    labels.append((image.path, caption))
        self.image_labels = dict(labels[-BODY_EPISODE_TAGGED_IMAGES:]) if BODY_EPISODE_TAGGED_IMAGES else {}
        self.evidence["captures"] = readings


class MinecraftWorld(BaseModel):
    """Keep the spatial records and any project receipts alongside the episodes."""

    model_config = ConfigDict(extra="allow")
    episodes: list[MinecraftEpisode]

    def publish(self, root: Path, revision: int) -> str:
        captures = tuple(
            CaptureCall.model_validate(row)
            for row in read_actor_journal(root / "scratch/actor-journal.jsonl")
            if row["event"] == "result" and row.get("images") and row.get("ok") is not False
        )
        for episode in self.episodes:
            episode.describe(revision, captures)
        document = self.model_dump(mode="json")  # pm-lint: allow PM007 -- portable YAML artifact
        return yaml_util.safe_dump(document, allow_unicode=True, sort_keys=False)


def write_episode_world(
    environment: WorkingEnvironment,
    world: Mapping[str, JsonValue],  # pm-lint: allow PM004 -- legacy build_world payload validated here
    *,
    revision: int,
) -> None:
    """Finish the portable artifact while the producing workflow still owns it."""
    if not isinstance(environment, FolderEnvironment):
        raise TypeError("The Minecraft episode requires its managed task folder.")
    document = MinecraftWorld.model_validate(world)
    environment.write_text("outbox/world.yaml", document.publish(environment.root, revision))


def import_episode_world(source_root: Path, *, revision: int) -> str:
    """Upgrade one archived world in memory without editing the original run."""
    source = (source_root / "outbox/world.yaml").read_text(encoding="utf-8-sig")
    return MinecraftWorld.model_validate(yaml_util.safe_load(source)).publish(source_root, revision)
