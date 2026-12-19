"""Evidence-backed conversion of managed-run artifacts into memory.

A consolidation reads a stable inventory of real task files, converts the
observations, outcome, reusable experience, spatial records, and screenshot
evidence into typed knoxels, and records one receipt keyed by the run and the
inventory hash. Repeating the request returns the original receipt instead of
duplicating memories. A failed read or commit preserves the artifacts and
leaves no partial accepted state.

The producer describes each episode's images in ``outbox/world.yaml``.
This reader attaches all referenced files through shared record media,
substituting content-addressed tags for the producer's selected paths.
Image bytes never enter the episode text or its evidence links.
"""
from __future__ import annotations

from pm import vclock

import base64
import hashlib
import mimetypes
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, TypedDict

from pydantic import BaseModel, Field, JsonValue, TypeAdapter

from pm.runs.run_receipt import ManagedRunReceipt
from pm.runs.visual_observation import published_observation
from pm.constants import BODY_EPISODE_TAGGED_IMAGES
from pm.records.media import MediaProvenance, RecordImage, attach_images, image_from_bytes, with_tags
from pm.utils import yaml_util

from pm.records.memory_records import Feature
from pm.records.base import Provenance, RecordScope
from pm.records.world_records import BodyEpisodeRecord, WorldObjectRecord, WorldPlaceRecord
from pm.records.enums import FeatureType, InterlocusType, SourceKind

if TYPE_CHECKING:
    from pm.memory.store import MemoryStore

TEXT_SUFFIXES = frozenset({".md", ".txt", ".yaml", ".yml", ".json"})
IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".webp", ".gif"})
_TEXT_DIRECTORIES = ("outbox", "scratch")
_IMAGE_DIRECTORIES = ("screenshots", "frames", "images")


class TextArtifact(TypedDict):
    """A saved report or observation from the run directory."""

    path: str
    text: str
    sha256: str


class ImageArtifact(TypedDict):
    """Image in the inventory prior to conversion to shared record media."""

    artifact_root: str
    path: str
    media_type: str
    sha256: str
    size: int
    observed_at: float
    base64: str


class EpisodeArtifact(BaseModel):
    """Portable episode with optional ordered captions keyed by relative image path.

    An explicit empty selection keeps all files in memory without tagging any.
    Older producers that omit the selection get the most recent images.
    """

    body_id: str = "body"
    goal: str | None = None
    outcome: str = "observed"
    action_count: int = 0
    content: str = ""
    instruction_revision: int = Field(default=0, ge=0)
    execution_epoch: int = Field(default=1, ge=1)
    images: list[str] | None = None
    image_labels: dict[str, str] | None = None  # pm-lint: allow PM004 -- selected captions by relative image path
    image_sources: dict[str, MediaProvenance] = Field(default_factory=dict)  # pm-lint: allow PM004 -- media provenance by relative path
    evidence: dict[str, JsonValue] = Field(default_factory=dict)  # pm-lint: allow PM004 -- producer-owned evidence by key


@dataclass
class ConsolidationReceipt:
    key: str
    run_id: str
    artifact_path: str
    evidence: list[dict] = field(default_factory=list)
    image_evidence: list[dict] = field(default_factory=list)
    source_event_ids: list[int] = field(default_factory=list)
    memory_ids: list[int] = field(default_factory=list)
    state: str = "consolidated"
    created_at: float = 0.0
    memory_keys: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "key": self.key,
            "run_id": self.run_id,
            "artifact_path": self.artifact_path,
            "evidence": list(self.evidence),
            "image_evidence": list(self.image_evidence),
            "source_event_ids": list(self.source_event_ids),
            "memory_ids": list(self.memory_ids),
            "state": self.state,
            "created_at": self.created_at,
            "memory_keys": list(self.memory_keys),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ConsolidationReceipt":
        known = {name: data[name] for name in cls.__dataclass_fields__ if name in data}
        return cls(**known)


class Consolidator:
    """One consolidator bound to one MemoryStore."""

    def __init__(self, ghost: MemoryStore, *, clock: vclock.SystemClock | None = None, unix_timestamps: bool = False) -> None:
        """Retain the store whose records the consolidation commits into."""
        self.ghost = ghost
        self.clock = clock if clock is not None else vclock.current_clock()
        self.unix_timestamps = unix_timestamps

    # --------------------------------------------------------- inventory

    def timestamp(self) -> float:
        if self.unix_timestamps:
            return self.clock.utc().timestamp()
        return self.clock.monotonic()

    def inventory(self, artifact_path: str | Path) -> list[TextArtifact]:
        """Return the real text artifacts with their content hashes."""
        root = Path(artifact_path)
        items: list[TextArtifact] = []
        for directory in _TEXT_DIRECTORIES:
            base = root / directory
            if not base.is_dir():
                continue
            for path in sorted(base.iterdir()):
                if not path.is_file() or path.suffix.lower() not in TEXT_SUFFIXES:
                    continue
                text = path.read_text(encoding="utf-8", errors="replace")
                if not text.strip():
                    continue
                items.append({
                    "path": f"{directory}/{path.name}",
                    "text": text,
                    "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                })
        return items

    def image_inventory(self, artifact_path: str | Path) -> list[ImageArtifact]:
        """Return real image artifacts with media type, hash, and base64."""
        root = Path(artifact_path)
        items: list[ImageArtifact] = []
        for directory in _IMAGE_DIRECTORIES:
            base = root / directory
            if not base.is_dir():
                continue
            for path in sorted(base.iterdir()):
                if not path.is_file():
                    continue
                suffix = path.suffix.lower()
                if suffix == ".b64":
                    try:
                        raw = base64.b64decode(path.read_text(encoding="ascii").strip())
                    except (ValueError, UnicodeError):
                        continue
                    name = path.with_suffix("").name
                elif suffix in IMAGE_SUFFIXES:
                    raw = path.read_bytes()
                    name = path.name
                else:
                    continue
                if not raw:
                    continue
                media_type = mimetypes.guess_type(name)[0] or "application/octet-stream"
                items.append({
                    "artifact_root": str(root),
                    "path": f"{directory}/{path.name}",
                    "media_type": media_type,
                    "sha256": hashlib.sha256(raw).hexdigest(),
                    "size": len(raw),
                    "observed_at": self.timestamp(),
                    "base64": base64.b64encode(raw).decode("ascii"),
                })
        return items

    def _key(self, run_id: str, inventory: list[TextArtifact], images: list[ImageArtifact]) -> str:
        digest = hashlib.sha256(
            "\n".join(
                [*(f"{item['path']}:{item['sha256']}" for item in inventory),
                 *(f"{item['path']}:{item['sha256']}" for item in images)]
            ).encode("utf-8")
        ).hexdigest()
        return f"{run_id}:{digest}"

    # ------------------------------------------------------- proposals

    def proposals(
        self,
        run_id: str,
        inventory: list[TextArtifact],
        images: list[ImageArtifact] | None = None,
        root: Path | None = None,
    ) -> list[Any]:
        """Convert the inventory into typed knoxels. No model is involved.

        ``root`` is the run folder. A tool-call report
        (``pm.tool-call-report.v1``) gets its own outcome record with the
        typed report, the source action links, and the tool images
        (:func:`workflows.tool_call.consolidation.tool_call_outcome`).
        """
        images = images or []
        by_path = {item["path"]: item for item in inventory}
        metadata = {"run_id": run_id, "evidence": [item["path"] for item in inventory],
                    "memory_kind": "artifact_report", "factual_promotion": False}
        proposals: list[Any] = []

        with self.ghost.lock:
            run = self.ghost.managed_runs.get(run_id)
            active_epoch = run.get("execution_epoch", 1) if run is not None else 1
        report = by_path.get("outbox/report.yaml")
        from workflows.tool_call.consolidation import is_tool_call_report, tool_call_outcome
        if report is not None and root is not None and is_tool_call_report(self._parsed(report["text"])):
            # Resumed tool sessions retain the prior outbox. The report's
            # content-addressed copies cannot prove when a camera call occurred.
            published = frozenset(item["sha256"] for item in images
                                  if published_observation(self.ghost, run_id, item["path"], item["sha256"]) is not None
                                  or active_epoch > 1)
            proposals.append(tool_call_outcome(run_id, report["text"], root, published_digests=published))
        elif report is not None:
            summary = self._report_summary(report["text"])
            proposals.append(Feature(
                content=f"Task {run_id} outcome: {summary}",
                feature_type=FeatureType.WorldEvent,
                interlocus=InterlocusType.PrivateInternal,
                causal=True,
                override_source="memory_consolidation",
                metadata={**metadata, "kind": "outcome"},
            ))
        observations = by_path.get("scratch/observations.md")
        if observations is not None:
            proposals.append(Feature(
                content=self._clip(f"Task {run_id} observations: {observations['text']}"),
                feature_type=FeatureType.WorldEvent,
                interlocus=InterlocusType.PrivateInternal,
                causal=True,
                override_source="memory_consolidation",
                metadata={**metadata, "kind": "observation"},
            ))
        result = by_path.get("scratch/result.md")
        if result is not None:
            proposals.append(Feature(
                content=self._clip(f"Task {run_id} experience: {result['text']}"),
                feature_type=FeatureType.InnerMonologue,
                interlocus=InterlocusType.PrivateReportable,
                causal=True,
                override_source="memory_consolidation",
                metadata={**metadata, "kind": "experience"},
            ))

        world = by_path.get("outbox/world.yaml")
        proposals.extend(self._spatial_proposals(run_id, world["text"] if world else None, images, active_epoch))
        return proposals

    def _spatial_proposals(self, run_id: str, world_text: str | None, images: list[ImageArtifact],
                           active_epoch: int) -> list[WorldPlaceRecord | WorldObjectRecord | BodyEpisodeRecord]:
        if world_text is None and not images:
            return []
        data = {}
        if world_text is not None:
            try:
                data = yaml_util.safe_load(world_text) or {}
            except yaml_util.YAMLError:
                data = {}
        if not isinstance(data, dict):
            data = {}

        proposals: list[WorldPlaceRecord | WorldObjectRecord | BodyEpisodeRecord] = []
        for place in data.get("places", []) or []:
            proposals.append(WorldPlaceRecord(
                content=str(place.get("content") or place.get("place_key") or "known place"),
                body_id=str(place.get("body_id", "body")),
                place_key=str(place.get("place_key", "")),
                position=dict(place.get("position", {})),
                dimension=str(place.get("dimension", "unknown")),
                landmarks=[str(item) for item in place.get("landmarks", [])],
                confidence=float(place.get("confidence", 0.0)),
                metadata={"run_id": run_id, "kind": "place"},
            ))
        for obj in data.get("objects", []) or []:
            proposals.append(WorldObjectRecord(
                content=str(obj.get("content") or obj.get("object_key") or "known object"),
                body_id=str(obj.get("body_id", "body")),
                object_key=str(obj.get("object_key", "")),
                object_kind=str(obj.get("object_kind", "unknown")),
                position=dict(obj.get("position", {})),
                dimension=str(obj.get("dimension", "unknown")),
                confidence=float(obj.get("confidence", 0.0)),
                metadata={"run_id": run_id, "kind": "object"},
            ))

        images_by_path = {item["path"]: item for item in images}
        episodes = TypeAdapter(list[EpisodeArtifact]).validate_python(data.get("episodes") or [])
        if not episodes and images:
            episodes = [EpisodeArtifact(
                body_id=str(data.get("body_id", "body")),
                goal=str(data.get("goal", "")),
                outcome=str(data.get("outcome", "observed")),
                images=[item["path"] for item in images],
            )]
        for episode in episodes:
            paths = episode.images or list(images_by_path)
            attached: list[dict[str, JsonValue]] = []  # pm-lint: allow PM004 -- durable per-file evidence links
            media: list[RecordImage] = []
            retained_paths: list[str] = []
            for path in paths:
                item = images_by_path[path]
                # The live record owns the timestamp and pixels. A finished
                # task links that exact occurrence without making it look new.
                observation_id = published_observation(self.ghost, run_id, path, item["sha256"])
                if observation_id is not None:
                    attached.append({  # pm-lint: allow PM005 -- portable link to the original observation
                        "media_type": item["media_type"], "source_artifact": path,
                        "sha256": item["sha256"], "observation_id": observation_id,
                    })
                    continue
                if active_epoch > 1 and (episode.execution_epoch != active_epoch or path not in (episode.image_labels or ())):
                    # Preserve the file reference. A retained folder or an old
                    # world document cannot supply pixels for a fresh execution.
                    attached.append({  # pm-lint: allow PM005 -- portable link to retained evidence
                        "media_type": item["media_type"], "source_artifact": path, "sha256": item["sha256"],
                    })
                    continue
                retained_paths.append(path)
                source = episode.image_sources.get(path) or MediaProvenance(source="tool")
                provenance = source.model_copy(update={"run_id": run_id, "artifact_path": path})  # pm-lint: allow PM005 -- actual artifact identity
                image = image_from_bytes(base64.b64decode(item["base64"], validate=True), provenance=provenance)
                media.append(image)
                attached.append({  # pm-lint: allow PM005 -- persistent evidence without the image bytes
                    "media_type": item["media_type"], "source_artifact": path,
                    "sha256": item["sha256"], "observed_at": item["observed_at"], "image_id": image.id,
                })
            caption = episode.content or f"Body episode for {episode.body_id}: {episode.outcome}. {episode.goal or ''}"
            record = BodyEpisodeRecord(
                content=self._clip(caption),
                body_id=episode.body_id,
                goal=episode.goal,
                outcome=episode.outcome,
                action_count=episode.action_count,
                evidence={**episode.evidence, "images": attached, "run_id": run_id},
                metadata={"run_id": run_id, "kind": "episode", "instruction_revision": episode.instruction_revision,
                          "execution_epoch": episode.execution_epoch},
            )
            # The same bytes can be observed twice. Preserve both file links
            # while attributing shared pixels to the latest selected view.
            preferred = {image.id: image for image in media
                         if episode.image_labels is None or image.provenance.artifact_path in episode.image_labels}
            ordered = [preferred.get(image.id, image) for image in media]
            tags = attach_images(record.metadata, ordered) if ordered else []
            if episode.image_labels is None:
                lines = tags[-BODY_EPISODE_TAGGED_IMAGES:] if BODY_EPISODE_TAGGED_IMAGES else []
            else:
                tags_by_path = dict(zip(retained_paths, tags, strict=True))
                lines = [f"{label} {tags_by_path[path]}".strip() for path, label in episode.image_labels.items()
                         if path in tags_by_path]
            record.content = with_tags(record.content, lines)
            proposals.append(record)
        return proposals

    @staticmethod
    def _parsed(text: str) -> object:
        """Return parsed report YAML, or None when the text is not YAML."""
        try:
            return yaml_util.safe_load(text)
        except yaml_util.YAMLError:
            return None

    @staticmethod
    def _report_summary(text: str) -> str:
        try:
            data = yaml_util.safe_load(text)
        except yaml_util.YAMLError:
            return Consolidator._clip(text)
        if isinstance(data, dict):
            for key in ("summary", "result", "outcome"):
                value = data.get(key)
                if value:
                    return str(value)
        return Consolidator._clip(text)

    @staticmethod
    def _clip(text: str, limit: int = 500) -> str:
        text = str(text).strip()
        return text if len(text) <= limit else text[: limit - 1].rstrip() + "\u2026"

    # -------------------------------------------------------- operation

    def consolidate(
        self,
        run_id: str,
        artifact_path: str | Path,
        *,
        source_event_ids: list[int] | None = None,
    ) -> dict[str, JsonValue]:  # pm-lint: allow PM004 -- JSON receipt returned to the workflow
        """Commit one evidence-backed consolidation, or reuse its receipt."""
        inventory = self.inventory(artifact_path)
        images = self.image_inventory(artifact_path)
        key = self._key(run_id, inventory, images)
        with self.ghost.lock:
            existing = self.ghost.consolidations.get(key)
        if existing is not None:
            return dict(existing)

        batch = self.ghost.begin_batch(f"consolidation:{key}", new_tick=True)
        batch.guard_consolidation_run(run_id)
        # A dependency records causality. Each record must separately inherit
        # the reality and frame of the action that authorized the run.
        authority_scope: RecordScope | None = None
        with self.ghost.lock:
            run_row = self.ghost.managed_runs.get(run_id)
            if run_row is not None:
                run = ManagedRunReceipt.from_dict(run_row)
                if run.authority_record_id is not None:
                    authority_scope = batch.view().get(run.authority_record_id).scope
                    batch.depend_on(source_event_ids or [], authority=run.authority_record_id,
                                    manifest={"operation": "consolidate_artifacts", "run_id": run_id})
                    batch.depend_on_commits([run.causal_commit_id])
        existing_keys = {memory_key for receipt in batch._initial_consolidations.values()
                         if receipt.get("run_id") == run_id for memory_key in receipt.get("memory_keys", [])}
        proposals = self.proposals(run_id, inventory, images, root=Path(artifact_path))
        memory_ids: list[int] = []
        memory_keys: list[str] = []
        for proposal in proposals:
            if authority_scope is not None:
                proposal.scope = authority_scope
            kind = proposal.metadata.get("kind", "")
            paths = {"outcome": ["outbox/report.yaml"], "observation": ["scratch/observations.md"],
                     "experience": ["scratch/result.md"], "place": ["outbox/world.yaml"],
                     "object": ["outbox/world.yaml"], "episode": ["outbox/world.yaml"]}.get(kind, [])
            sources = [{"path": item["path"], "sha256": item["sha256"]}
                       for item in inventory if item["path"] in paths]
            if kind == "episode":
                sources.extend({"path": item["path"], "sha256": item["sha256"]} for item in images)
                batch.depend_on(item["observation_id"] for item in proposal.evidence["images"]
                                if "observation_id" in item)
            # Identity includes the typed payload and its exact artifact hashes.
            # Unchanged report and observation files survive progress snapshots
            # without producing another memory of the same material.
            material = f"{type(proposal).__name__}:{proposal.content}:{sources}"
            memory_key = hashlib.sha256(material.encode("utf-8")).hexdigest()
            if memory_key in existing_keys:
                continue
            existing_keys.add(memory_key)
            memory_keys.append(memory_key)
            proposal.metadata.update(memory_key=memory_key, evidence=[item["path"] for item in sources],
                                     artifact_evidence=sources,
                                     memory_kind="artifact_report", factual_promotion=False)
            proposal.provenance = Provenance(source_kind=SourceKind.Workflow, source_ref=run_id)
            if hasattr(proposal, "source_event_ids"):
                proposal.source_event_ids = [event_id for event_id in source_event_ids or []
                                             if event_id in batch.view().revisions]
            created = batch.create(proposal)
            memory_ids.append(created.id)
        receipt = ConsolidationReceipt(
            key=key,
            run_id=run_id,
            artifact_path=str(artifact_path),
            evidence=[{"path": item["path"], "sha256": item["sha256"]} for item in inventory],
            image_evidence=[
                {
                    "path": item["path"], "sha256": item["sha256"],
                    "media_type": item["media_type"],
                }
                for item in images
            ],
            source_event_ids=list(source_event_ids or []),
            memory_ids=memory_ids,
            state="consolidated",
            created_at=self.timestamp(),
            memory_keys=memory_keys,
        )
        batch.set_consolidation_receipt(key, receipt.to_dict())
        self.ghost.commit(batch)
        return receipt.to_dict()


def build_consolidation_tools(consolidator: Consolidator) -> dict[str, Callable[..., object]]:
    """Return the consolidation operations as plain functions."""

    def consolidated_artifacts(run_id: str, artifact_path: str,
                               source_event_ids: list[int] | None = None) -> dict:
        """Consolidate one run's text and image artifacts into memory."""
        return consolidator.consolidate(
            run_id, artifact_path, source_event_ids=source_event_ids,
        )

    def list_consolidations() -> list[dict]:
        """List every consolidation receipt in the one ledger."""
        with consolidator.ghost.lock:
            return [dict(item) for item in consolidator.ghost.consolidations.values()]

    return {
        "consolidated_artifacts": consolidated_artifacts,
        "list_consolidations": list_consolidations,
    }


__all__ = [
    "ConsolidationReceipt",
    "Consolidator",
    "EpisodeArtifact",
    "build_consolidation_tools",
]
