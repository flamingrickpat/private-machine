"""Freeze evidence and partner frontiers shared by selection and speech.

The publication overview is :mod:`workflows.public_speech.public_dialogue`.
The memory store owns source meaning and atomic source guards. This library
adds the observed partner frontier, compact entity meaning, and governing main
tick without owning intentions or treating every later event as cancellation.
"""
from __future__ import annotations

from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict, Field

from pm import vclock
from pm.memory.dependencies import SourceDependency, capture_source, source_fingerprint
from pm.memory.snapshot import GhostConflict, Snapshot
from pm.memory.store import MemoryStore
from pm.records.base import RecordScope
from pm.records.enums import FeatureType, InterlocusType, SourceKind
from pm.records.memory_records import Entity, Feature
from workflows.entity_context.projection import EntityContextChanged, validate_entity_context
from workflows.entity_context.schemas import EntityContextView


class InteractionContextChanged(GhostConflict):
    """Current evidence requires a new local choice rather than a stale reply."""


class PartnerFrontierChanged(InteractionContextChanged):
    """A partner added input after this exchange context was frozen."""


class WorkDependencies(BaseModel):
    """Evidence observed by one local choice, including its partner frontier."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    sources: list[SourceDependency]
    input_commit_ids: list[str]
    guidance_tick: int = Field(description="Accepted main tick used as guidance, not a global freshness veto.")
    critical_epoch: int = Field(ge=0, description="Critical assessment epoch at capture time.")
    partner_entity_id: int | None
    partner_name: str | None = None
    scopes: list[RecordScope] = Field(min_length=1)
    source_ids: list[int]
    latest_partner_input_id: int | None
    entity_contexts: list[EntityContextView] = Field(default_factory=list[EntityContextView],
        description="Original compact entity estimates governing this current-direction choice.")


def is_public_player_dialogue(source: Feature) -> bool:
    """Whether this feature records an actual public utterance from a user."""
    return (source.feature_type == FeatureType.Dialogue and source.causal
            and source.interlocus == InterlocusType.Public and source.provenance is not None
            and source.provenance.source_kind == SourceKind.User)


def _partner_input(record: Feature, *, partner_entity_id: int | None,
                   partner_name: str | None, scopes: Sequence[RecordScope]) -> bool:
    """Identify actual attributed input in this partner's reality and frame."""
    if (record.feature_type != FeatureType.Dialogue or not record.causal
            or record.interlocus != InterlocusType.Public or record.scope not in scopes
            or record.provenance is None
            or record.provenance.source_kind not in {SourceKind.User, SourceKind.Agent}):
        return False
    if partner_entity_id is not None and record.entity_id:
        return record.entity_id == partner_entity_id
    return partner_name is not None and record.source == partner_name


def latest_partner_input(view: Snapshot, *, partner_entity_id: int | None,
                         partner_name: str | None, scopes: Sequence[RecordScope],
                         before: int | None = None) -> int | None:
    """Return the newest committed input identity for this exact partner before the given turn."""
    latest: int | None = None
    for record in view.all_knoxels.values():
        if before is not None and record.id >= before:
            continue
        if isinstance(record, Feature) and _partner_input(record, partner_entity_id=partner_entity_id,
                                                        partner_name=partner_name, scopes=scopes):
            if latest is None or record.id > latest:
                latest = record.id
    return latest


def capture_dependencies(view: Snapshot, source_ids: Sequence[int], *, guidance_tick: int,
                         critical_epoch: int, partner_entity_id: int | None,
                         scopes: Sequence[RecordScope],
                         entity_contexts: Sequence[EntityContextView] = ()) -> WorkDependencies:
    """Keep supplied source meanings and the observed partner frontier.

    Historical evidence remains historical. Caller-selected current members
    must remain heads. This operation performs no inference or mutation.
    """
    selected_ids = list(dict.fromkeys(source_ids))
    selected_scopes = list(dict.fromkeys(scopes))
    partner_name: str | None = None
    if partner_entity_id is not None:
        identity = view.get(partner_entity_id)
        if not isinstance(identity, Entity):
            raise TypeError("A dependency partner must identify an Entity record.")
        partner_name = identity.content
    else:
        for record_id in sorted(selected_ids, reverse=True):
            record = view.get(record_id)
            if (isinstance(record, Feature) and record.feature_type == FeatureType.Dialogue
                    and record.provenance is not None
                    and record.provenance.source_kind in {SourceKind.User, SourceKind.Agent}):
                partner_name = record.source
                break
    return WorkDependencies(
        sources=[capture_source(view, key, current_head=key in view.all_knoxels) for key in selected_ids],
        input_commit_ids=sorted(view.commit_ids), guidance_tick=guidance_tick,
        critical_epoch=critical_epoch, partner_entity_id=partner_entity_id, partner_name=partner_name,
        scopes=selected_scopes, source_ids=selected_ids, entity_contexts=list(entity_contexts),
        latest_partner_input_id=latest_partner_input(view, partner_entity_id=partner_entity_id,
            partner_name=partner_name, scopes=selected_scopes))


def validate_dependencies(ghost: MemoryStore, dependencies: WorkDependencies, *,
                          current_partner_input: bool) -> None:
    """Compare original sources and, for current direction, entity meaning.

    The caller holds the store lock through its subsequent commit. Critical
    epoch validation remains with cognitive control. An unrelated partner's
    new input does not invalidate this exchange. Historical main appraisal
    keeps its original source guards without requiring newer entity estimates.
    A current-direction conflict asks the host to refresh its local choice.
    """
    if current_partner_input:
        for context in dependencies.entity_contexts:
            try:
                validate_entity_context(ghost, context, as_of_utc=vclock.utcnow())
            except EntityContextChanged as error:
                raise InteractionContextChanged(str(error)) from error
    current = ghost.snapshot(capture=False)
    conflict_type = InteractionContextChanged if current_partner_input else GhostConflict
    for dependency in dependencies.sources:
        if dependency.current_head and dependency.record_id not in current.all_knoxels:
            raise conflict_type(f"Source {dependency.record_id} acquired a successor.")
        record = current.get_knoxel_by_id(dependency.record_id)
        if record is None or source_fingerprint(record) != dependency.fingerprint:
            raise conflict_type(f"Source {dependency.record_id} changed meaning.")
    if current_partner_input:
        newest = latest_partner_input(current, partner_entity_id=dependencies.partner_entity_id,
            partner_name=dependencies.partner_name, scopes=dependencies.scopes)
        if newest != dependencies.latest_partner_input_id:
            raise PartnerFrontierChanged("New partner input requires a refreshed interaction context.")
