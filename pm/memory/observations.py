"""Select ordinary image-bearing observations from an authorized memory snapshot.

The producer owns capture, labels and tags. A task may pin its own result.
A later question can recall the same record as dated evidence, even when
the thing asked about only appeared in the picture and has no text match.
"""
from __future__ import annotations

import re
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np
from pydantic import BaseModel

from pm.context_render.window import ShardContextRequest
from pm.memory.evidence import EvidenceItem
from pm.memory.retrieval import candidate, distinctive_terms
from pm.memory.snapshot import CommitOrder, Snapshot
from pm.memory.semantic_clusters import semantic_clusters
from pm.memory.visual_index import ImageVectors
from pm.records.base import RecordBase, RecordScope
from pm.records.enums import FeatureType
from pm.records.media import MEDIA_KEY, RecordImage, image_ids, metadata_media
from pm.records.workspace import ScreenshotReference
from pm.shard_constants import BODY_ACTIVE_MINUTES, BODY_VISION_MINUTES, STORY_OBSERVATION_LIMIT, VISUAL_CLUSTER_CANDIDATES
from pm.records.memory_records import Feature
from pm.records.world_records import BodyEpisodeRecord


def has_observation(record: RecordBase) -> bool:
    """Only original sensory records can supply additional visual evidence."""
    if record.tombstone or MEDIA_KEY not in record.metadata:
        return False
    if not (isinstance(record, BodyEpisodeRecord) or
            isinstance(record, Feature) and record.feature_type == FeatureType.WorldEvent):
        return False
    return bool(image_ids(record.content))


def task_observation_ids(view: Snapshot, scope: RecordScope, run_id: str, revision: int,
                         execution_epoch: int | None = None) -> tuple[int, ...]:
    """A resume can keep the instruction while requiring a new observation.

    Untagged historical records are evidence only for the original execution.
    """
    if not run_id:
        return ()
    latest: RecordBase | None = None
    if view.embedding_index is not None and view.embedding_index.visual.profile:
        records = (view.get(key) for key in view.embedding_index.visual.owners(view.all_knoxels))
    else:
        records = view.all_knoxels.values()
    for record in records:
        if (record.scope != scope or record.metadata.get("run_id") != run_id
                or (execution_epoch is not None and record.metadata.get("execution_epoch", 1) != execution_epoch)
                or record.metadata.get("instruction_revision", 0) != revision or not has_observation(record)):
            continue
        if (latest is None or record.timestamp_world_end > latest.timestamp_world_end
                or (record.timestamp_world_end == latest.timestamp_world_end
                    and view.commit_order(record.id) > view.commit_order(latest.id))):
            latest = record
    return (latest.id,) if latest is not None else ()


def task_observation(view: Snapshot, key: int, scope: RecordScope, run_id: str, revision: int,
                     execution_epoch: int | None = None, *, camera: CameraContinuity | None = None,
                     as_of: datetime | None = None) -> EvidenceItem:
    """Recheck the task authority before exposing the pinned record to a writer."""
    record = view.get(key)
    if (key not in view.all_knoxels or not run_id or record.scope != scope or record.metadata.get("run_id") != run_id
            or (execution_epoch is not None and record.metadata.get("execution_epoch", 1) != execution_epoch)
            or record.metadata.get("instruction_revision", 0) != revision or not has_observation(record)):
        raise ValueError(f"Observation {key} does not belong to this task, instruction, execution and scope.")
    item = observation_item(view, record)
    if (camera is not None and as_of is not None and record.metadata.get("kind") == "visual_observation"
            and current_capture(record, camera, as_of)):
        item.lane = "current_observation"
    return item


def observation_item(view: Snapshot, record: RecordBase) -> EvidenceItem:
    """Keep tag labels with their source even if the ordinary excerpt would cut them off."""
    owned = {image.id for image in metadata_media(record.metadata).images}
    lines: list[str] = []
    for line in record.content.splitlines():
        tags = image_ids(line)
        if tags and all(tag in owned for tag in tags):
            lines.append(line)
    if not lines:
        raise ValueError(f"Observation {record.id} has no locally attached image for its tags.")
    item = candidate(view, record.id, record)
    item.lane = "observation"
    item.text = f"Observation recorded at {item.timestamp} (world time).\n" + "\n".join(lines[-2:])
    return item


def visual_question(words: str) -> bool:
    """Keep unsolicited historical pictures out of small talk."""
    return bool(re.search(
        r"\b(?:look(?:s|ed)? like|looking at|you(?:\s+\w+){0,3}\s+(?:see|saw|seeing)|visible|picture|photo|image|"
        r"screenshot|camera|view|colou?r|visually)\b",
        words.casefold()))


def recall_observations(view: Snapshot, question_id: int, selected_ids: Sequence[int],
                        audience: ShardContextRequest | None) -> tuple[EvidenceItem, ...]:
    """Historical lookup for a direct question without a frozen reply plan."""
    question = view.get(question_id)
    words = question.content.casefold()
    asks_to_see = visual_question(words)
    selected = set(selected_ids)
    if not asks_to_see and not selected:
        return ()
    terms = set(distinctive_terms(words))
    best: RecordBase | None = None
    best_score = -1
    for record in view.all_knoxels.values():
        if (record.id >= question_id or record.scope != question.scope or not has_observation(record)
                or record.timestamp_world_end > question.timestamp_world_begin
                or audience is not None and not audience.visible(record)):
            continue
        if record.id not in selected and (
                not asks_to_see or question.timestamp_world_begin - record.timestamp_world_end > timedelta(hours=24)):
            continue
        score = len(terms.intersection(distinctive_terms(record.content))) + int(record.id in selected)
        if (best is None or score > best_score or score == best_score
                and (record.timestamp_world_end, record.id) > (best.timestamp_world_end, best.id)):
            best, best_score = record, score
    return (observation_item(view, best),) if best is not None else ()


class CameraContinuity(BaseModel):
    """Body-owned facts that can retire a viewpoint before its world-time expiry."""

    connected: bool
    session: str
    life: str | int | None = None
    deaths: int | None = None
    changed_at: datetime | None = None

    def permits(self, record: BodyEpisodeRecord) -> bool:
        if not self.connected or not self.session or record.metadata.get("body_session") != self.session:
            return False
        received = record.evidence.get("received_at")
        # Compare host receipt times to the host's movement clock, never to simulated time.
        return self.changed_at is None or (
            isinstance(received, str) and datetime.fromisoformat(received) >= self.changed_at)


def current_capture(record: RecordBase, camera: CameraContinuity | None, as_of: datetime) -> bool:
    """Apply the same clock and viewpoint limits to a pinned task and a retrieved frame."""
    return (isinstance(record, BodyEpisodeRecord)
            and (camera is None or camera.permits(record))
            and timedelta(0) <= as_of - record.timestamp_world_end <= timedelta(minutes=BODY_VISION_MINUTES))


@dataclass(frozen=True, slots=True)
class VisualQuery:
    """The original planner's grant, world clock and already encoded focus."""

    permitted: Collection[int]
    audience: ShardContextRequest
    text: str
    vector: Sequence[float]
    selected: frozenset[int]
    camera: CameraContinuity | None = None


class ChoiceView(BaseModel):
    """One bounded preview of the same original available to a fast reply."""

    record_id: int
    captured_at: datetime
    preview: RecordImage

    @classmethod
    def preview_of(cls, view: Snapshot, ref: ScreenshotReference) -> ChoiceView:
        from pm import shard_constants
        from pm.context_render.images import preview_image
        source = view.get(ref.record_id)
        image = next(image for image in metadata_media(source.metadata).images if image.id == ref.image_id)
        return cls(record_id=source.id, captured_at=source.timestamp_world_end,
                   preview=preview_image(image, shard_constants.FAST_VIEW_MAX_EDGE))

    @classmethod
    def capture(cls, view: Snapshot, audience: ShardContextRequest,
                camera: CameraContinuity | None) -> ChoiceView | None:
        """Return a preview only if the caller needs a current viewpoint."""
        ref = latest_screenshot(view, audience, camera)
        if ref and current_capture(view.get(ref.record_id), camera, audience.as_of_utc):
            return cls.preview_of(view, ref)
        return None


@dataclass(frozen=True, slots=True)
class VisualReading:
    record: RecordBase
    image: RecordImage

    def evidence(self, view: Snapshot, *, reason: str, score: float) -> EvidenceItem:
        """One selected frame, even when a legacy episode owns several pictures."""
        item = candidate(view, self.record.id, self.record)
        item.timestamp = self.record.timestamp_world_end.isoformat()
        item.lane = "observation"
        item.score = score
        item.reasons = [reason]
        label = next((line for line in self.record.content.splitlines()
                      if image_ids(line) == [self.image.id]), self.image.tag)
        if self.record.metadata.get("run_id") and self.record.metadata.get("kind") != "visual_observation":
            # Old outcomes only time-stamped the report in world time. Never
            # turn this into a present-tense camera reading.
            item.lane = "archived_observation"
            label = f"Earlier still captured at {self.image.provenance.created_at} (source clock). {self.image.tag}"
        item.text = f"Observation recorded at {item.timestamp} (world time).\n{label}"
        return item


def original_capture(record: BodyEpisodeRecord) -> bool:
    """Direct tool checks have no run. Within a run only the capture owns the observation time."""
    return record.metadata.get("kind") == "visual_observation" or not record.metadata.get("run_id")


def latest_screenshot(view: Snapshot, audience: ShardContextRequest,
                      camera: CameraContinuity | None) -> ScreenshotReference | None:
    """Freeze a reference from this grant without waiting for visual indexing.

    An activity can keep the session active without taking another picture.
    A later task summary can never replace an original capture or date it anew.
    """
    if camera is None or not camera.connected or not camera.session:
        return None
    active_since = audience.as_of_utc - timedelta(minutes=BODY_ACTIVE_MINUTES)
    active = False
    captures: list[tuple[datetime, CommitOrder]] = []
    for record in view.all_knoxels.values():
        if (not isinstance(record, BodyEpisodeRecord) or record.metadata.get("body_session") != camera.session
                or record.timestamp_world_end > audience.as_of_utc or not audience.visible(record)):
            continue
        active |= record.timestamp_world_end >= active_since
        if original_capture(record) and has_observation(record):
            captures.append((record.timestamp_world_end, view.commit_order(record.id)))
    if active:
        for _, order in sorted(captures, reverse=True):
            record = view.get(order.record_id)
            tagged = image_ids(record.content)
            for image in reversed(metadata_media(record.metadata).images):
                if image.provenance.source == "tool" and image.id in tagged:
                    return ScreenshotReference(record_id=record.id, revision=view.revisions[record.id], image_id=image.id)
    return None


def screenshot_pair(view: Snapshot, audience: ShardContextRequest, camera: CameraContinuity | None,
                    shard: ScreenshotReference | None) -> tuple[ScreenshotReference, ...]:
    """Keep distinct cycle and writer frames even when their embeddings are identical.

    Revalidate the cycle reference against the writer's audience and session.
    Only the most recent capture may make a claim about the current viewpoint.
    """
    latest = latest_screenshot(view, audience, camera)
    if latest is None or camera is None:
        return ()
    if shard is None or shard.image_id == latest.image_id:
        return (latest,)
    record = view.all_knoxels.get(shard.record_id)
    if (not isinstance(record, BodyEpisodeRecord) or view.revisions[shard.record_id] != shard.revision
            or not audience.visible(record) or record.timestamp_world_end > audience.as_of_utc
            or not original_capture(record)
            or record.metadata.get("body_session") != camera.session or shard.image_id not in image_ids(record.content)):
        return (latest,)
    return latest, shard


def reserved_screenshots(view: Snapshot, audience: ShardContextRequest, camera: CameraContinuity | None,
                         shard: ScreenshotReference | None) -> tuple[EvidenceItem, ...]:
    """Keep the original dates even after a camera move or a pause."""
    frames: list[EvidenceItem] = []
    for ref in screenshot_pair(view, audience, camera, shard):
        record = view.get(ref.record_id)
        image = next((item for item in metadata_media(record.metadata).images
                      if item.id == ref.image_id and item.provenance.source == "tool"), None)
        if image is None:
            raise ValueError(f"Missing original attachment for body observation {ref.record_id}.")
        lane = "shard_observation"
        if not frames:
            lane = "current_observation" if current_capture(record, camera, audience.as_of_utc) else "latest_observation"
        item = VisualReading(record, image).evidence(view, reason=lane, score=1.0)
        item.lane = lane
        frames.append(item)
    return tuple(frames)


def merge_observations(view: Snapshot, reserved: tuple[EvidenceItem, ...], planned: tuple[EvidenceItem, ...],
                       *, task: bool) -> tuple[EvidenceItem, ...]:
    """Deduplicate by pixels, then let reserved pictures represent their recall clusters."""
    if not reserved:
        return planned
    result = list(reserved)
    seen = {tag for item in reserved for tag in image_ids(item.text)}
    optional = [item for item in planned if (task or item.lane != "current_observation")
                and not seen.intersection(image_ids(item.text))]
    # A task result is separately authorized evidence. Preserve it even if it
    # resembles the current view. An unindexed frame still gets its own slot.
    if optional and not task and view.embedding_index is not None:
        ordered = [tag for item in (*reserved, *optional) for tag in image_ids(item.text)]
        vectors = view.embedding_index.visual.vectors(ordered)
        ranked = ImageVectors((key, vectors[key]) for key in ordered if key in vectors)
        for cluster in semantic_clusters(ranked, indistinguishable_distance=0.002):
            seen.update(cluster[1:])
    for item in optional:
        tags = image_ids(item.text)
        if not seen.intersection(tags):
            result.append(item)
            seen.update(tags)
    return tuple(result[:STORY_OBSERVATION_LIMIT])


class CaptureRevision(BaseModel):
    revision: int
    execution_epoch: int = 1


class EpisodeSources(BaseModel):
    captures: dict[str, CaptureRevision] = {}  # pm-lint: allow PM004 -- producer capture by artifact path


def plan_observations(view: Snapshot, query: VisualQuery) -> tuple[EvidenceItem, ...]:
    """Freeze the last body view and relevant historical frames at reply planning.

    Membership already respects the query's scope and audience. No lookups into
    a newer memory view are allowed. A task's older multi-frame report is a
    historical source and cannot refresh a camera when consolidation finishes.
    """
    index = view.embedding_index
    if index is None or index.visual.profile is None:
        return ()
    now = query.audience.as_of_utc
    readings: dict[str, VisualReading] = {}  # pm-lint: allow PM004 -- latest occurrence per content ID
    recent: VisualReading | None = None
    owners = index.visual.owners(query.permitted)
    for key in sorted(owners.keys() & view.all_knoxels.keys(), key=view.commit_order):
        record = view.get(key)
        if not query.audience.visible(record) or record.timestamp_world_end > now or not has_observation(record):
            continue
        capture = isinstance(record, BodyEpisodeRecord) and original_capture(record)
        tagged = set(image_ids(record.content))
        sources = EpisodeSources.model_validate(record.evidence) if isinstance(record, BodyEpisodeRecord) and not capture else None
        for image in metadata_media(record.metadata).images:
            if image.provenance.source != "tool":
                continue
            source = sources.captures.get(image.provenance.artifact_path) if sources is not None else None
            if source is not None:
                if (source.revision != record.metadata.get("instruction_revision", 0)
                        or source.execution_epoch != record.metadata.get("execution_epoch", 1)):
                    continue
            elif image.id not in tagged:
                continue
            reading = VisualReading(record, image)
            readings[image.id] = reading
            if (capture and current_capture(record, query.camera, now)
                    and (recent is None or record.timestamp_world_end >= recent.record.timestamp_world_end)):
                recent = reading

    results: list[EvidenceItem] = []
    if recent is not None:
        latest = recent.evidence(view, reason="latest body capture in snapshot", score=1.0)
        latest.lane = "current_observation"
        results.append(latest)
    if not readings or not len(query.vector):
        return tuple(results)
    # Rank pixels even when neither the scene caption nor an English cue
    # mentions the subject. Ordinary conversation admits only one matching
    # historical view. Explicit visual requests may compare several scenes.
    scores = index.visual.scores(query.vector, list(readings))  # pm-lint: allow PM005 -- authorized image IDs
    if not scores:
        return tuple(results)
    ranked = [key for _, key in sorted((-score, key) for key, score in scores.items())]
    comparison = visual_question(query.text)
    if not comparison:
        best = readings[ranked[0]]
        if best.record.id not in query.selected and "?" not in query.text:
            # No overt question. Keep only a clear visual match against this
            # same query's other pictures, independent of encoder scale.
            lower, upper = np.percentile(list(scores.values()), (25, 75))
            if scores[ranked[0]] <= upper + 1.5 * (upper - lower):
                return tuple(results)
        ranked = ranked[:1]
    compare_leaders = recent is not None and recent.image.id in scores and recent.image.id != ranked[0]
    if recent is not None and recent.image.id in scores:
        ranked = [recent.image.id, *(key for key in ranked if key != recent.image.id)]
    ordered = ranked[:VISUAL_CLUSTER_CANDIDATES]
    vectors = index.visual.vectors(ordered)
    prioritized = ImageVectors((key, vectors[key]) for key in ordered)
    clusters = semantic_clusters(prioritized, indistinguishable_distance=0.002, compare_leaders=compare_leaders)
    for group in clusters:
        key = group[0]
        if recent is None or key != recent.image.id:
            results.append(readings[key].evidence(view, reason="visual similarity", score=scores[key]))
        if len(results) >= STORY_OBSERVATION_LIMIT:
            break
    return tuple(results[:STORY_OBSERVATION_LIMIT])
