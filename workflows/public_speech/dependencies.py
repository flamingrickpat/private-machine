"""Freeze evidence and partner frontiers shared by selection and speech.

The publication overview is :mod:`workflows.public_speech.public_dialogue`.
The memory store owns source meaning and atomic source guards. This library
adds the observed partner frontier, compact entity meaning, and governing main
tick without owning intentions or treating every later event as cancellation.
"""
from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from hashlib import sha256

from pydantic import BaseModel, ConfigDict, Field

from pm import vclock
from pm.memory.dependencies import SourceDependency, capture_source, source_fingerprint
from pm.memory.snapshot import GhostConflict, Snapshot
from pm.memory.store import MemoryStore
from pm.records.base import RecordScope
from pm.records.enums import EntityClass, FeatureType, InterlocusType, SourceKind
from pm.records.memory_records import Entity, Feature
from workflows.entity_context.projection import (
    EntityContextChanged,
    validate_entity_context,
)
from workflows.entity_context.schemas import EntityContextView
from workflows.minecraft_body.capabilities import CapabilitySnapshot


class InteractionContextChanged(GhostConflict):
    """Current evidence requires a new local choice rather than a stale reply."""


class PartnerFrontierChanged(InteractionContextChanged):
    """New input or an answer to a later exchange changed the conversation."""


class ConversationFrontier(BaseModel):
    """The partner inputs visible at selection, independent of context fitting.

    The latest ID locates the boundary in committed dialogue. A digest covers
    the whole visible prefix so a changed grant, correction or recovery branch
    cannot masquerade as an unchanged conversation. Only the digest and the
    last ID travel with each action, keeping receipts small on long histories.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    partner_entity_id: int | None
    partner_name: str | None
    scopes: tuple[RecordScope, ...] = Field(min_length=1)
    latest_partner_input_id: int | None
    input_digest: str

    def late_partner_lines(self, view: Snapshot) -> list[int]:
        """Return appended inputs in commit order or require a new choice if the prefix changed."""
        inputs = _partner_inputs(view, partner_entity_id=self.partner_entity_id,
                                 partner_name=self.partner_name, scopes=self.scopes)
        end = 0
        if self.latest_partner_input_id is not None:
            if self.latest_partner_input_id not in inputs:
                raise PartnerFrontierChanged(f"Partner input {self.latest_partner_input_id} is no longer visible.")
            end = inputs.index(self.latest_partner_input_id) + 1
        if _input_digest(inputs[:end]) != self.input_digest:
            raise PartnerFrontierChanged("Earlier partner input changed in the conversation.")
        return inputs[end:]

    def validate_current(self, view: Snapshot) -> None:
        """Reject a stale speech choice before drafting or committing it."""
        late_ids = self.late_partner_lines(view)
        if late_ids:
            raise PartnerFrontierChanged(f"Partner input advanced from {self.latest_partner_input_id} to {late_ids[-1]}.")


class FastTurn(BaseModel):
    """Non-ledger observations accompanying the selection's exact commit grant."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    as_of_utc: datetime
    capabilities: CapabilitySnapshot | None
    outcome_ids: tuple[int, ...] = ()
    permitted_runs: frozenset[str] = frozenset()


class WorkDependencies(BaseModel):
    """Evidence observed by one local choice, including its partner frontier."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    sources: list[SourceDependency]
    input_commit_ids: list[str]
    turn: FastTurn | None = None
    guidance_tick: int = Field(description="Accepted main tick used as guidance, not a global freshness veto.")
    critical_epoch: int = Field(ge=0, description="Critical assessment epoch at capture time.")
    partner_entity_id: int | None
    partner_name: str | None = None
    scopes: list[RecordScope] = Field(min_length=1)
    source_ids: list[int]
    latest_partner_input_id: int | None
    conversation_frontier: ConversationFrontier | None = None
    selected_through_id: int | None = Field(default=None,
        description="Newest actual stimulus of an ordinary choice, excluding background evidence.")
    later_reply_id: int | None = Field(default=None,
        description="Last answer committed to a newer exchange with this partner at selection time.")
    entity_contexts: list[EntityContextView] = Field(default_factory=list[EntityContextView],
        description="Original compact entity estimates governing this current-direction choice.")


def is_public_player_dialogue(source: Feature) -> bool:
    """Whether this feature records an actual public utterance from a user."""
    return (source.feature_type == FeatureType.Dialogue and source.causal
            and source.interlocus == InterlocusType.Public and source.provenance is not None
            and source.provenance.source_kind == SourceKind.User)


def _partner_input(view: Snapshot, record: Feature, *, partner_entity_id: int | None,
                   partner_name: str | None, scopes: Sequence[RecordScope]) -> bool:
    """Identify actual attributed input in this partner's reality and frame."""
    if (record.feature_type != FeatureType.Dialogue or not record.causal
            or record.interlocus != InterlocusType.Public or record.scope not in scopes
            or record.metadata.get("publication_status") not in {None, "published"}
            or record.provenance is None
            or record.provenance.source_kind not in {SourceKind.User, SourceKind.Agent}):
        return False
    if record.addressee_entity_id:
        listener = view.all_knoxels.get(record.addressee_entity_id)
        if not isinstance(listener, Entity) or listener.entity_class != EntityClass.Self:
            return False
    if partner_entity_id is not None and record.entity_id:
        return record.entity_id == partner_entity_id
    return partner_name is not None and record.source == partner_name


def _partner_inputs(view: Snapshot, *, partner_entity_id: int | None,
                    partner_name: str | None, scopes: Sequence[RecordScope]) -> list[int]:
    """List visible incoming dialogue in journal order, including exchanges already resolved."""
    inputs = [view.commit_order(record.id) for record in view.features()
              if record.id in view.revisions and _partner_input(view, record, partner_entity_id=partner_entity_id,
                                partner_name=partner_name, scopes=scopes)]
    return [position.record_id for position in sorted(inputs)]


def _input_digest(ids: Sequence[int]) -> str:
    """Digest immutable input identities without coupling speech to delivery metadata."""
    return sha256(",".join(str(key) for key in ids).encode("ascii")).hexdigest()


def capture_conversation_frontier(view: Snapshot, *, partner_entity_id: int | None,
                                  partner_name: str | None, scopes: Sequence[RecordScope]) -> ConversationFrontier:
    """Capture only from the deciding invocation's original snapshot, before staging any outputs."""
    selected_scopes = tuple(dict.fromkeys(scopes))
    inputs = _partner_inputs(view, partner_entity_id=partner_entity_id, partner_name=partner_name,
                             scopes=selected_scopes)
    return ConversationFrontier(partner_entity_id=partner_entity_id, partner_name=partner_name,
                                scopes=selected_scopes, latest_partner_input_id=inputs[-1] if inputs else None,
                                input_digest=_input_digest(inputs))


def latest_partner_input(view: Snapshot, *, partner_entity_id: int | None,
                         partner_name: str | None, scopes: Sequence[RecordScope],
                         before: int | None = None) -> int | None:
    """Return the newest committed input identity for this exact partner before the given turn."""
    inputs = _partner_inputs(view, partner_entity_id=partner_entity_id, partner_name=partner_name, scopes=scopes)
    for key in reversed(inputs):
        if before is None or view.commit_order(key) < view.commit_order(before):
            return key
    return None


def later_exchange_reply(view: Snapshot, *, selected_through_id: int | None,
                         latest_partner_input_id: int | None, partner_entity_id: int | None,
                         partner_name: str | None, scopes: Sequence[RecordScope]) -> int | None:
    """Follow explicit exchange resolutions only when an ordinary choice trails its partner.

    A reply to a later question changes what the character might still need to say.
    It does not by itself resolve an older question. Unrelated public speech, a
    global generation frontier and acknowledgements of delivery are insufficient.
    """
    if selected_through_id is None or latest_partner_input_id is None:
        return None
    selected = view.commit_order(selected_through_id)
    through = view.commit_order(latest_partner_input_id)
    if through <= selected:
        return None
    latest: int | None = None
    for record in view.features():
        reply_id = record.metadata.get("public_reply_id")
        if (isinstance(reply_id, int) and reply_id in view.all_knoxels
                and record.id in view.revisions and record.metadata.get("exchange_status") == "resolved"
                and selected < view.commit_order(record.id) <= through
                and _partner_input(view, record, partner_entity_id=partner_entity_id,
                                   partner_name=partner_name, scopes=scopes)
                and (latest is None or view.commit_order(reply_id) > view.commit_order(latest))):
            latest = reply_id
    return latest


def capture_dependencies(view: Snapshot, source_ids: Sequence[int], *, guidance_tick: int,
                         critical_epoch: int, partner_entity_id: int | None,
                         scopes: Sequence[RecordScope],
                         turn: FastTurn | None = None,
                         selected_through_id: int | None = None,
                         historical_ids: frozenset[int] = frozenset(),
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
        for position in sorted((view.commit_order(key) for key in selected_ids), reverse=True):
            record = view.get(position.record_id)
            if (isinstance(record, Feature) and record.feature_type == FeatureType.Dialogue
                    and record.provenance is not None
                    and record.provenance.source_kind in {SourceKind.User, SourceKind.Agent}):
                partner_name = record.source
                break
    frontier = capture_conversation_frontier(view, partner_entity_id=partner_entity_id,
                                             partner_name=partner_name, scopes=selected_scopes)
    newest = frontier.latest_partner_input_id
    later_reply_id = later_exchange_reply(view, selected_through_id=selected_through_id,
        latest_partner_input_id=newest, partner_entity_id=partner_entity_id,
        partner_name=partner_name, scopes=selected_scopes)
    if later_reply_id is not None and later_reply_id not in selected_ids:
        selected_ids.append(later_reply_id)
    return WorkDependencies(
        turn=turn,
        sources=[capture_source(view, key, current_head=key in view.all_knoxels and key not in historical_ids)
                 for key in selected_ids],
        input_commit_ids=sorted(view.commit_ids), guidance_tick=guidance_tick,
        critical_epoch=critical_epoch, partner_entity_id=partner_entity_id, partner_name=partner_name,
        scopes=selected_scopes, source_ids=selected_ids, entity_contexts=list(entity_contexts),
        conversation_frontier=frontier, latest_partner_input_id=newest,
        selected_through_id=selected_through_id, later_reply_id=later_reply_id)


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
        if dependencies.conversation_frontier is None:
            raise PartnerFrontierChanged("The saved choice lacks its original conversation frontier.")
        dependencies.conversation_frontier.validate_current(current)
        later_reply_id = later_exchange_reply(current, selected_through_id=dependencies.selected_through_id,
            latest_partner_input_id=dependencies.latest_partner_input_id, partner_entity_id=dependencies.partner_entity_id,
            partner_name=dependencies.partner_name, scopes=dependencies.scopes)
        if later_reply_id != dependencies.later_reply_id:
            raise PartnerFrontierChanged("Speech answering a later partner input requires a fresh ordinary choice.")
