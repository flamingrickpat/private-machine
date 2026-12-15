"""Identify accepted entity speech before exposing a memory record as dialogue."""
from __future__ import annotations

from pm.memory.snapshot import Snapshot
from pm.records.enums import FeatureType, FrameEnum, InterlocusType, SourceKind
from pm.records.memory_records import Entity, Feature
from workflows.public_speech.public_context import DialogueTurn


def is_public_dialogue(record: Feature) -> bool:
    """Check the event's type, occurrence and visibility before attributing speech."""
    return (record.feature_type == FeatureType.Dialogue and record.causal and bool(record.content.strip())
            and record.scope.frame == FrameEnum.InWorld
            and record.interlocus in (InterlocusType.Public, InterlocusType.Undefined))


def public_utterance(view: Snapshot, record: Feature) -> DialogueTurn | None:
    """Return original public words with the speaker established by this checkpoint.

    Older named speakers may have a migration receipt; locally created turns
    can have explicit speaker provenance before their entity ID is available.
    An utterance-shaped summary or a private dialogue feature is not speech.
    """
    if not is_public_dialogue(record):
        return None
    provenance = record.provenance
    if provenance is not None and provenance.source_kind in (SourceKind.Workflow, SourceKind.System):
        return None
    entity = view.get_knoxel_by_id(record.entity_id) if record.entity_id else None
    if isinstance(entity, Entity):
        if (record.override_source and record.override_source != entity.content
                and view.entity_id_for_content(record.override_source, include_aliases=True) != entity.id):
            return None
        speaker = entity.content
    else:
        speaker = record.override_source or ""
        if not speaker:
            return None
        if view.entity_id_for_content(speaker) is None:
            if (provenance is None or provenance.source_kind not in (SourceKind.User, SourceKind.Agent, SourceKind.Self)
                    or provenance.source_ref != speaker):
                return None
    return DialogueTurn(speaker=speaker, text=record.content, knoxel_id=record.id,
                        timestamp=record.timestamp_world_begin.isoformat())
