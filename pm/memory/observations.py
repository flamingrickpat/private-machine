"""Select ordinary image-bearing observations from an authorized memory snapshot.

The producer owns capture, labels and tags. A task may pin its own result.
A later question can recall the same record as dated evidence, even when
the thing asked about only appeared in the picture and has no text match.
"""
from __future__ import annotations

import re
from collections.abc import Sequence
from datetime import timedelta

from pm.context_render.window import ShardContextRequest
from pm.memory.evidence import EvidenceItem
from pm.memory.retrieval import candidate, distinctive_terms
from pm.memory.snapshot import Snapshot
from pm.records.base import RecordBase, RecordScope
from pm.records.enums import FeatureType
from pm.records.media import MEDIA_KEY, image_ids, metadata_media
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


def task_observation_ids(view: Snapshot, scope: RecordScope, run_id: str, revision: int) -> tuple[int, ...]:
    """Pin one result from this instruction. A redirect cannot reuse an earlier view."""
    if not run_id:
        return ()
    for key in sorted(view.all_knoxels, reverse=True):
        record = view.get(key)
        if (record.scope == scope and record.metadata.get("run_id") == run_id
                and record.metadata.get("instruction_revision", 0) == revision and has_observation(record)):
            return (key,)
    return ()


def task_observation(view: Snapshot, key: int, scope: RecordScope, run_id: str, revision: int) -> EvidenceItem:
    """Recheck the task authority before exposing the pinned record to a writer."""
    record = view.get(key)
    if (not run_id or record.scope != scope or record.metadata.get("run_id") != run_id
            or record.metadata.get("instruction_revision", 0) != revision or not has_observation(record)):
        raise ValueError(f"Observation {key} does not belong to this task, instruction and scope.")
    return observation_item(view, record)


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


def recall_observations(view: Snapshot, question_id: int, selected_ids: Sequence[int],
                        audience: ShardContextRequest | None) -> tuple[EvidenceItem, ...]:
    """Prefer a relevant selected memory. A visual follow-up can recall a recent uncaptioned view."""
    question = view.get(question_id)
    words = question.content.casefold()
    asks_to_see = bool(re.search(
        r"\b(?:look(?:s|ed)? like|looking at|you(?:\s+\w+){0,3}\s+(?:see|saw|seeing)|visible|picture|photo|image|"
        r"screenshot|camera|view|colou?r|visually)\b",
        words))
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
