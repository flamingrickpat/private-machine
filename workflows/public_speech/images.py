"""Resolve the image tags in a public reply from its accepted evidence."""
from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING

from pm.records.media import MEDIA_KEY, RecordImage, image_ids, metadata_media
from workflows.public_speech.dependencies import InteractionContextChanged

if TYPE_CHECKING:
    from pm.memory.store import MemoryStore
    from workflows.public_speech.public_context import PublicContext


def resolve_public_images(ghost: MemoryStore, context: PublicContext, texts: Iterable[str]) -> tuple[RecordImage, ...]:
    """Keep provenance tied to the selected source even when pixels repeat.

    Each image ID has one slot in the prompt catalog. Current uploads take
    priority over matching camera frames, then tags carried by older prose.
    """
    wanted = {tag for text in texts for tag in image_ids(text)}
    for item in context.observations:
        wanted.update(image_ids(item.text))
    if not wanted:
        return ()

    images: dict[str, RecordImage] = {}  # pm-lint: allow PM004 -- selected attachment by content ID
    with ghost.lock:
        for key in reversed(context.stimulus_user_ids):
            revision = context.revisions.get(key)
            if revision is None:
                continue
            record = ghost.get_knoxel_by_id(key)
            if record is None or record.tombstone or ghost.revisions.get(key) != revision:
                raise InteractionContextChanged(f"Message {key} changed before image resolution.")
            tagged = wanted.intersection(image_ids(record.content))
            if tagged:
                for image in metadata_media(record.metadata).images:
                    if image.id in tagged:
                        images.setdefault(image.id, image)

        for item in context.observations:
            tags = set(image_ids(item.text))
            if not tags or not item.knoxel_id:
                continue
            key = item.knoxel_id
            record = ghost.get_knoxel_by_id(key)
            if (record is None or record.tombstone or record.scope != item.scope
                    or ghost.revisions.get(key) != item.revision
                    or context.revisions.get(key, item.revision) != item.revision):
                raise InteractionContextChanged(f"Observation {key} changed before image resolution.")
            for image in metadata_media(record.metadata).images:
                if image.id in tags:
                    images.setdefault(image.id, image)
                    tags.remove(image.id)
            if tags:
                raise ValueError(f"Observation {key} lacks its own image attachments {sorted(tags)}.")

        # A summary can carry a tag without owning the bytes. Search only
        # the frozen reply grant for an attachment in that case.
        window = context.shard_window
        if wanted - images.keys():
            for key in sorted(context.revisions, reverse=True):
                record = ghost.get_knoxel_by_id(key)
                if (record is None or record.tombstone or MEDIA_KEY not in record.metadata
                        or ghost.revisions.get(key) != context.revisions[key]
                        or window is not None and not window.request.visible(record)):
                    continue
                for image in metadata_media(record.metadata).images:
                    if image.id in wanted:
                        images.setdefault(image.id, image)
                if wanted == images.keys():
                    break
        for tag in sorted(wanted - images.keys()):
            # Captures predating source grants only retained the tag.
            legacy = ghost.find_image(tag) if not context.revisions and window is None else None
            if legacy is None:
                raise ValueError(f"Prompt references missing image {tag}.")
            images[tag] = legacy
    return tuple(images[tag].model_copy(deep=True) for tag in sorted(wanted))
