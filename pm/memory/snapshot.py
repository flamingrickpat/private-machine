"""Typed membership and revisions over shared memory records."""
from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any, NamedTuple, Protocol

from pm.memory.membership import RecordMembership
from pm.memory.vector_index import RecordVectors, VectorIndex
from pm.records.base import RecordBase
from pm.records.global_workspace import GwtTurnRecord
from pm.records.memory_records import Entity, Feature


class RecordView(Protocol):
    """Read-only record membership shared by a store and a frozen snapshot."""

    @property
    def all_knoxels(self) -> Mapping[int, RecordBase]: ...

    @property
    def revisions(self) -> Mapping[int, int]: ...

    def vectors(self, record_ids: Iterable[int]) -> RecordVectors:
        """Return the stored vector of each requested record. Empty map when none."""
        ...


class GhostConflict(RuntimeError):
    """An inspected input changed before the caller's commit.

    The caller must refresh the view and reconsider its draft. Retrying the
    same commit cannot succeed; nothing of the rejected batch was accepted.
    """


class GhostCancelled(RuntimeError):
    """The owner revoked this read grant or cancelled the surrounding run."""



@dataclass(slots=True)
class RecordPayloads(Mapping[int, dict[str, Any]]):
    """Render tool payloads on demand over typed shared records."""

    records: Mapping[int, RecordBase]

    def __getitem__(self, key: int) -> dict[str, Any]:
        return self.records[key].as_payload(include_embedding=False)

    def __iter__(self) -> Iterator[int]:
        return iter(self.records)

    def __len__(self) -> int:
        return len(self.records)


class CommitOrder(NamedTuple):
    """Compare committed records by producer, then by allocation within that atomic write."""

    sequence: int
    record_id: int


@dataclass(slots=True)
class Snapshot:
    """Keep record references and captured revisions. Record values stay shared."""

    _records: Mapping[int, RecordBase]
    _gwt: dict[int, GwtTurnRecord]
    revisions: dict[int, int]
    embedding_index: VectorIndex | None = None
    commit_ids: frozenset[str] = frozenset()
    historical_records: Mapping[int, RecordBase] = field(default_factory=dict)

    entity_ids: tuple[int, ...] | None = None
    feature_ids: tuple[int, ...] | None = None
    _producer_sequences: Mapping[int, int] = field(  # pm-lint: allow PM004 -- record IDs to creating transaction sequences
        default_factory=dict[int, int], repr=False, compare=False)
    _lifecycle_sequences: Mapping[int, int] = field(  # pm-lint: allow PM004 -- record IDs to latest lifecycle transaction
        default_factory=dict[int, int], repr=False, compare=False)

    def lifecycle_sequence(self, record_id: int) -> int:
        """Return when the state visible in this grant took effect.

        A committed utterance may be acknowledged much later. A response
        must follow the delivery, while transcript order stays unchanged.
        """
        created = self.commit_order(record_id)
        return self._lifecycle_sequences.get(record_id, created.sequence)

    def commit_order(self, record_id: int) -> CommitOrder:
        """Return insertion order inside this grant, independent of work started in parallel.

        A batch allocates IDs before it commits. Only its eventual journal sequence
        orders it against other batches. Baseline records precede the journal in
        their original ID order. A lifecycle update never moves its source.
        """
        if record_id not in self.revisions:
            raise KeyError(f"No committed record {record_id} in this snapshot.")
        return CommitOrder(self._producer_sequences.get(record_id, 0), record_id)

    def latest_committed(self, record_ids: Iterable[int]) -> int:
        """Return the last committed record in a nonempty selection."""
        latest = max(self.commit_order(record_id) for record_id in record_ids)
        return latest.record_id

    def latest_producer_sequence(self) -> int:
        """Return the latest insertion in this frozen grant, including historical versions.

        The producer index is shared with the writer and can already contain
        later commits. Only records in this snapshot can advance its boundary.
        """
        return max((self._producer_sequences.get(key, 0) for key in self.revisions), default=0)

    def features(self) -> Iterator[Feature]:
        """Read visible features in one database visit on a cold checkpoint.

        A restricted or manually projected snapshot may have no class index.
        In that case filter its own membership, never the owner's live index.
        """
        records = self._records
        if self.feature_ids is None:
            candidates = records.values()
        elif isinstance(records, RecordMembership):
            candidates = records.select(self.feature_ids).values()
        else:
            for key in self.feature_ids:
                record = records[key]
                if isinstance(record, Feature):
                    yield record
            return
        for record in candidates:
            if isinstance(record, Feature):
                yield record

    def entity_id_for_content(self, name: str, *, include_aliases: bool = False) -> int | None:
        """Resolve dialogue names only when the visible people agree on a single ID."""
        keys = self.entity_ids if self.entity_ids is not None else self._records
        match = None
        for key in keys:
            record = self._records[key]
            if not isinstance(record, Entity) or record.tombstone:
                continue
            if not include_aliases and record.content == name:
                return key
            if include_aliases and (record.content == name or name in record.aliases):
                if match is not None:
                    return None
                match = key
        return match

    @property
    def all_knoxels(self) -> Mapping[int, RecordBase]:
        """Return this view's members without copying their records."""
        return self._records

    @property
    def gwt_turns(self) -> Mapping[int, GwtTurnRecord]:
        """Expose the frozen workspace turns through a typed read interface."""
        return self._gwt

    def get(self, record_id: int) -> RecordBase:
        """Return the shared record. A missing ID raises KeyError."""
        if record_id in self._records:
            return self._records[record_id]
        return self.historical_records[record_id]

    def get_knoxel_by_id(self, record_id: int) -> RecordBase | None:
        """Return a shared member or None. Keep its central owner."""
        return self._records.get(record_id) or self.historical_records.get(record_id)

    def get_entity_name(self, entity_id: int) -> str:
        """Return the content of a visible entity."""
        return self.get(entity_id).content

    def vectors(self, record_ids: Iterable[int]) -> RecordVectors:
        """Return the stored vector of each requested member.

        The record bodies this view shares carry no vector after a disk load, so
        similarity work reads the FP16 column through the vector index the store
        bound here. A member with no stored vector is absent from the result.
        """
        keys = list(record_ids)
        for key in keys:
            if key not in self._records and key not in self.historical_records:
                raise KeyError(key)
        if self.embedding_index is not None:
            return self.embedding_index.vectors(keys)
        return {key: self.get(key).embedding for key in keys if self.get(key).embedding}

    def stored_vector(self, record_id: int) -> list[float]:
        """Return the stored vector of one member. Empty when it has none."""
        return self.vectors((record_id,)).get(record_id, [])

    def serialize_knoxels(self) -> dict[int, dict[str, Any]]:
        """Render records for external tools and evidence capture.

        Each value is the ``__type__``/``data`` payload of one record, without
        its embedding. Record kind decides which fields ``data`` holds.
        """
        return {key: record.as_payload(include_embedding=False) for key, record in self._records.items()}

    def serialize_gwt(self) -> dict[int, dict[str, Any]]:
        """Render workspace turns for external tools and evidence capture."""
        return {key: record.model_dump(mode="json") for key, record in self._gwt.items()}

