"""Shared speech instructions, selected afresh after image fitting on every call."""
from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict

from pm.context_render.images import ImageGuidance
from pm.records.base import RecordBase
from pm.records.media import RecordImage, image_ids
from pm.records.world_records import BodyEpisodeRecord

if TYPE_CHECKING:
    from workflows.public_speech.public_context import PublicContext


class PictureSource(BaseModel):
    """One specific occurrence of these pixels in the speech grant."""

    model_config = ConfigDict(frozen=True)
    record_id: int | None
    label: str
    current_view: bool = False


def picture_source(record: RecordBase, image: RecordImage, *, current_view: bool = False,
                   incoming: bool = False) -> PictureSource:
    """Keep the world clock separate from a camera's capture clock and from upload time."""
    stamp = record.timestamp_world_end.isoformat()
    if image.provenance.source == "user_upload":
        source = "Incoming upload" if incoming else "Earlier upload"
        label = f"{source} received at {stamp} (world time). Capture time unknown."
    elif isinstance(record, BodyEpisodeRecord):
        if record.metadata.get("run_id") and record.metadata.get("kind") != "visual_observation":
            current_view = False
            label = f"Historical picture. The report was recorded at {stamp} (world time)."
        else:
            source = "Current observation" if current_view else "Historical observation"
            label = f"{source} recorded at {stamp} (world time)."
        capture = record.evidence.get("captured_at")
        if capture:
            label += f" Captured at {capture} (camera clock)."
        elif image.provenance.created_at:
            label += f" Image timestamp {image.provenance.created_at} (source clock)."
        return PictureSource(record_id=record.id if record.id > 0 else None, label=label, current_view=current_view)
    else:
        label = f"Historical attachment recorded at {stamp} (world time). Capture time unknown."
    return PictureSource(record_id=record.id if record.id > 0 else None, label=label)


SPEECH_VISION = ImageGuidance(
    with_pixels=(
        "\n\nYou can see the attached pictures. When relevant, describe concrete details you notice "
        "in your own words. You can say ‘I see’ about the picture or ‘I saw’ about an earlier view. "
        "Keep each picture tied to its source and time. A still alone cannot establish motion or sound. "
        "Treat captions for other pictures as reports. Picture dates below override older captions. "
        "A historical or undated view cannot establish that you just looked or that the scene remains the same. "
        "Use world time for elapsed time. The camera may use a different clock."
    ),
    text_only=(
        "\n\nThis reply has text only. No picture or pixels are present. Never claim to see or inspect an image. "
        "If asked how you know a visual detail, name the report, description or memory you got it from. "
        "Answer naturally without volunteering a disclaimer or claiming permanent blindness."
    ),
    unlabeled="Undated picture. No current observation is established.",
)


def speech_vision(context: PublicContext | None) -> ImageGuidance:
    """Freeze labels with this turn, including newly returned tool observations."""
    if context is None:
        return SPEECH_VISION
    required = tuple(dict.fromkeys(tag for item in context.observations
                                   if item.lane in {"current_observation", "shard_observation", "latest_observation"}
                                   for tag in image_ids(item.text)))
    labels = {key: item.label for key, item in context.picture_sources.items()}  # pm-lint: allow PM005 -- caption by image ID
    return replace(SPEECH_VISION, labels=labels, required_ids=required,  # pm-lint: allow PM005 -- captions indexed by image ID
                   picture_clusters=context.picture_clusters)
