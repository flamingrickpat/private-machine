"""Publish a Minecraft episode for ordinary artifact consolidation.

The producer owns the journal, capture clock and instruction boundary. Its
portable world document names task-relative media and the captions to display.
Consumers need only the document and its images, including during replay.
"""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from pm_workflows.working_target import WorkingEnvironment
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, JsonValue, NaiveDatetime

from pm.constants import BODY_EPISODE_TAGGED_IMAGES, MINECRAFT_MCP_SERVER
from pm.host.folder_target import FolderEnvironment
from pm.records.media import IMAGE_TAG, MediaProvenance
from pm.runs.visual_observation import VisualObservation
from pm.utils import yaml_util
from workflows.memory_consolidation.artifact_consolidation import EpisodeArtifact
from workflows.minecraft_body.journal import read_actor_journal
from workflows.minecraft_body.world_text import ImageObservation

_AMENDMENT = "\nLatest player instruction (supersedes earlier directions where they conflict): "


class ScreenshotFile(BaseModel):
    path: str
    media_type: str = ""


class EpisodeControl(BaseModel):
    """The managed folder is reused even when a resume changes only the epoch."""

    execution_epoch: int = Field(default=1, ge=1)


class ObservationReceipt(BaseModel):
    """Keep the original dispatch grant and clock alongside the producer's result."""

    run_id: str
    execution_epoch: int = Field(ge=1)
    received_at: AwareDatetime
    world_time: NaiveDatetime
    body_session: str
    digests: tuple[str, ...]


class CaptureCall(BaseModel):
    """Keep the saved paths tied to the exact observation that supplied them."""

    seq: int
    revision: int = Field(default=0, ge=0)
    tool: str
    images: tuple[ScreenshotFile, ...]
    result: ImageObservation
    observation: ObservationReceipt | None = None

    def observations(self) -> tuple[VisualObservation, ...]:
        """Recover exactly the same camera records from a completed journal append."""
        receipt = self.observation
        if receipt is None:
            return ()
        camera = self.result.image
        return tuple(VisualObservation(
            run_id=receipt.run_id, execution_epoch=receipt.execution_epoch, instruction_revision=self.revision,
            body_session=receipt.body_session, sequence=self.seq, path=image.path, media_type=image.media_type,
            sha256=digest, server=MINECRAFT_MCP_SERVER, tool=self.tool,
            frame_id=camera.frame_id if camera else "", captured_at=camera.captured_at if camera else None,
            received_at=receipt.received_at, world_time=receipt.world_time, direction=self.result.direction,
        ) for image, digest in zip(self.images, receipt.digests, strict=True))


class MinecraftEpisode(EpisodeArtifact):
    model_config = ConfigDict(extra="allow")
    gameplay: JsonValue = Field(default=None, exclude=True)

    def describe(self, revision: int, captures: tuple[CaptureCall, ...], execution_epoch: int = 1) -> None:
        """Retain every file, tagging just the latest views from this execution."""
        self.instruction_revision = revision
        self.execution_epoch = execution_epoch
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
                reading: dict[str, JsonValue] = {  # pm-lint: allow PM004 -- fields in the portable episode document
                    "frame_id": capture.frame_id, "captured_at": timestamp, "direction": direction,
                    "revision": call.revision, "sequence": call.seq,
                }
                capture_epoch = call.observation.execution_epoch if call.observation is not None else 1
                reading["execution_epoch"] = capture_epoch
                if call.observation is not None:
                    reading["world_time"] = call.observation.world_time.isoformat()
                    reading["body_session"] = call.observation.body_session
                readings[image.path] = reading
                if call.revision == revision and capture_epoch == execution_epoch:
                    caption = f"View at {timestamp} (server time)" + (f" facing {direction}" if direction else "")
                    labels.append((image.path, caption))
        self.image_labels = dict(labels[-BODY_EPISODE_TAGGED_IMAGES:]) if BODY_EPISODE_TAGGED_IMAGES else {}
        self.evidence["captures"] = readings


class MinecraftWorld(BaseModel):
    """Keep the spatial records and any project receipts alongside the episodes."""

    model_config = ConfigDict(extra="allow")
    episodes: list[MinecraftEpisode]

    def publish(self, root: Path, revision: int) -> str:
        rows = read_actor_journal(root / "scratch/actor-journal.jsonl")
        captures = tuple(
            CaptureCall.model_validate(row)
            for row in rows
            if row["event"] == "result" and row.get("images") and row.get("ok") is not False
        )
        control = root / "control.json"
        if control.is_file():
            epoch = EpisodeControl.model_validate_json(control.read_bytes()).execution_epoch
        else:
            # Child actors keep a separate journal and share the parent's control.
            epoch = max((EpisodeControl.model_validate(row).execution_epoch for row in rows), default=1)
        for episode in self.episodes:
            episode.describe(revision, captures, epoch)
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
