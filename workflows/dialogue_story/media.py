"""Separate attached pictures from the words an entity actually said.

The memory store keeps attachment tags inline in dialogue records. Story shows
the attributed attachment as a private feature at the same time as the speech,
so image selection and alt-text generation cannot add prose to an assistant turn.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from pm.memory.retrieval import utc_time
from pm.records.media import IMAGE_TAG
from workflows.public_speech.public_context import DialogueTurn
from workflows.public_speech.story_rendering import ArtifactLine


@dataclass(frozen=True, slots=True)
class StoryAttachments:
    speech: tuple[DialogueTurn, ...]
    artifacts: tuple[ArtifactLine, ...]


def split_story_attachments(speech: Sequence[DialogueTurn]) -> StoryAttachments:
    """Keep actual words intact and turn each entity's image tags into one dated feature."""
    spoken: list[DialogueTurn] = []
    artifacts: list[ArtifactLine] = []
    for turn in speech:
        tags = [match.group() for match in IMAGE_TAG.finditer(turn.text)]
        if not tags:
            spoken.append(turn)
            continue
        words = IMAGE_TAG.sub("", turn.text).rstrip()
        if words.strip():
            utterance = turn.model_copy()
            utterance.text = words
            spoken.append(utterance)
        timestamp = utc_time(turn.timestamp) if turn.timestamp else None
        attachments = "\n".join(tags)
        artifacts.append(ArtifactLine(timestamp=timestamp, record_id=turn.knoxel_id or 0, lane="attachment",
            text=f"{turn.speaker} shared:\n{attachments}"))
    return StoryAttachments(tuple(spoken), tuple(artifacts))
