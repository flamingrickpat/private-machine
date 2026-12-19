"""Private proposals over a scoped, stable MemoryStore read view.

Invalid proposals, stale commits, and cancellation are explicit failures.
Model and network calls belong outside these objects. The batch is a trusted
host API, not an unrestricted tool grant. Role-scoped write tools belong to W3.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace

from threading import Event
from collections import ChainMap
from collections.abc import Iterable
from pm.memory.membership import RecordMembership
from typing import TYPE_CHECKING, Any

from pm.records.cycle_state import CycleState
from pm.records.enums import FeatureType
from pm.records.global_workspace import GwtTurnRecord
from pm.records.memory_records import Entity, Feature
from pm.records.base import RecordBase
from pm.records.base import get_causal_datetime, get_real_datetime
from pm.records.lineage import RecordLineage
from pm.memory.snapshot import GhostCancelled, Snapshot
from pm.memory.dependencies import SourceDependency
from pm.memory.causal import SubTick, SubTickIndex

if TYPE_CHECKING:
    from pm.memory.store import MemoryStore


class WriteBatch:
    """Stage typed records. Callers copy accepted records before an isolated edit."""

    def __init__(self, ghost: MemoryStore, commit_id: str, snapshot: Snapshot, tick_id: int,
                 cancel: Event | None, *, embed: bool = True, thread_name: str = "main_cognition") -> None:
        self._ghost = ghost
        self.commit_id = commit_id
        self._snapshot = snapshot
        self._historical_links: dict[int, RecordBase] = {}
        self.tick_id = tick_id
        self._main_at_open = ghost.current_main_tick_id
        self._subtick_basis: int | None = None
        self._subtick_origin: int | None = None
        self.cancel = cancel
        self.thread_name = thread_name
        self.embed = embed
        self._new: dict[int, RecordBase] = {}
        self._replacements: dict[int, RecordBase] = {}
        self._superseded: set[int] = set()
        self._successor_ids: dict[int, int] = {}
        self._lifecycle: dict[int, dict[str, Any]] = {}
        self._input_ids: set[int] = set()
        self._input_commits: set[str] = set()
        self._authority: int | None = None
        self._manifest: dict[str, Any] = {}
        self._recovery_root: bool = False
        self._expected: dict[int, int] = {}
        self._source_dependencies: list[SourceDependency] = []
        self._heads: set[int] = set()
        self._metadata_guards: list[tuple[str, object, dict[int, int]]] = []
        self._initial_runs = dict(ghost.managed_runs)
        self._runs: dict[str, dict[str, Any]] = {}
        self._initial_consolidations = dict(ghost.consolidations)
        self._consolidations: dict[str, dict[str, Any]] = {}
        self._consolidation_run_guards: set[str] = set()
        self._gwt: GwtTurnRecord | None = None
        self._cycle: CycleState | None = None
        self._closed = False

    @property
    def store(self) -> MemoryStore:
        """Return the owning store for typed host acceptance collaborators."""
        return self._ghost

    def check_cancelled(self) -> None:
        """Raise GhostCancelled when this batch is closed or its owner stopped."""
        if self._closed or (self.cancel is not None and self.cancel.is_set()):
            raise GhostCancelled("The Ghost batch is closed or cancelled.")

    def start_subtick(self, main_tick: int) -> None:
        """Count an independent selection or private step against its frozen main state."""
        self.check_cancelled()
        if self._subtick_origin is not None or self._subtick_basis is not None:
            raise ValueError("A batch can belong to only one auxiliary turn.")
        if main_tick:
            turn = self._snapshot.gwt_turns.get(main_tick)
            if turn is None or turn.slot_id != "main":
                raise ValueError(f"Auxiliary work requires a visible main basis, got tick {main_tick}.")
        self._subtick_basis = main_tick

    def continue_subtick(self, source_id: int) -> None:
        """Project one accepted choice or thought without consuming a second turn."""
        self.check_cancelled()
        if self._subtick_origin is not None or self._subtick_basis is not None:
            raise ValueError("A batch can belong to only one auxiliary turn.")
        if source_id not in self._snapshot.revisions:
            raise ValueError(f"Unknown auxiliary source {source_id}.")
        self._subtick_origin = source_id
        self._input_ids.add(source_id)

    def assign_subtick(self, positions: SubTickIndex) -> SubTick | None:
        """Stamp records once the store has serialized competing commits.

        GWT identities stay unique. Only actual auxiliary turns advance
        their basis counter. A delayed auxiliary step can arrive during a
        different main tick. It never advances that tick's counter.
        """
        basis = self._subtick_basis
        source_id = self._subtick_origin
        if self._gwt is not None and self._gwt.slot_id == "main":
            if basis is not None or source_id is not None:
                raise ValueError("Main appraisal cannot be an auxiliary turn.")
            return None
        if not self._new and basis is None and source_id is None:
            return None
        step: SubTick | None = None
        if basis is not None:
            if not self._new:
                raise ValueError("An auxiliary turn requires a new record.")
            previous = positions.by_basis.get(basis, 0)
            step = SubTick(basis_tick=basis, number=previous + 1)
        elif source_id is not None:
            # Legacy actions and graph steps predate the retained basis.
            step = positions.by_source.get(source_id)
        logical_tick = step.basis_tick if step is not None else self._main_at_open
        if logical_tick is None:
            logical_tick = self.tick_id
        ordinal = step.number if step is not None else positions.by_basis.get(logical_tick, 0)
        for record in self._new.values():
            record.basis_tick_id = logical_tick if logical_tick != record.tick_id else None
            record.sub_tick_id = ordinal
        return step

    def view(self, visible_ids: Iterable[int] | None = None) -> Snapshot:
        """Read staged heads, optionally restricted to an explicit identity grant.

        Superseded sources move into the historical part of the view so their
        successors can still resolve references to them.
        """
        base = self._snapshot._records
        keep = set(visible_ids) if visible_ids is not None else None
        ids = [key for key in base if key not in self._superseded and (keep is None or key in keep)]
        selected = base.select(ids) if isinstance(base, RecordMembership) else {key: base[key] for key in ids}
        staged = {key: record for key, record in (self._new | self._replacements).items() if keep is None or key in keep}
        records = ChainMap(staged, selected)
        if keep is not None and keep.difference(records):
            raise KeyError(f"Unknown record IDs {sorted(keep.difference(records))}")
        history = (ChainMap({key: self._snapshot.get(key) for key in self._superseded},
                            self._snapshot.historical_records) if keep is None else {})
        allowed = set(records) | set(history)
        gwt = {tick: raw for tick, raw in self._snapshot._gwt.items() if set(raw.knoxel_ids).issubset(allowed)}
        revisions = {key: revision for key, revision in self._snapshot.revisions.items() if key in records or key in history}
        # Retain the captured producer order. Staged membership invalidates
        # the original entity and feature indexes.
        return replace(self._snapshot, _records=records, _gwt=gwt, revisions=revisions,  # pm-lint: allow PM005 -- snapshot indexes by tick and record ID
                       historical_records=history, entity_ids=None, feature_ids=None)

    def create[T: RecordBase](self, knoxel: T) -> T:
        self.check_cancelled()
        record = knoxel
        if record.id != -1:
            raise ValueError("Create requires an unassigned knoxel ID.")
        if record.tick_id not in {-1, self.tick_id}:
            raise ValueError("New knoxels must use the batch tick.")
        with self._ghost.lock:
            self._ghost.current_knoxel_id += 1
            record.id = self._ghost.current_knoxel_id
        if record.tick_id == -1:
            record.tick_id = self.tick_id
        if isinstance(record, Feature) and not record.entity_id and record.override_source:
            entity_id = self._snapshot.entity_id_for_content(
                record.override_source, include_aliases=record.feature_type == FeatureType.Dialogue)
            if entity_id is not None:
                record.entity_id = entity_id
        record._owner = self._ghost
        self._new[record.id] = record
        return record

    def replace[T: RecordBase](self, knoxel: T) -> T:
        """Append a successor with a new ID and guard the previous head.

        Existing payloads stay unchanged. Use lifecycle receipts for exchange
        and execution status. Those receipts do not create mental events.
        """
        self.check_cancelled()
        if knoxel.id in self._new:
            self.revise(knoxel)
            return knoxel
        if knoxel.id in self._successor_ids:
            knoxel.id = self._successor_ids[knoxel.id]
            knoxel.tick_id = self.tick_id
            staged = self._new[knoxel.id]
            knoxel.supersedes_id = staged.supersedes_id
            knoxel.timestamp_creation = staged.timestamp_creation
            knoxel.timestamp_world_begin = staged.timestamp_world_begin
            knoxel.timestamp_world_end = staged.timestamp_world_end
            self.revise(knoxel)
            return knoxel
        previous = self._snapshot.get(knoxel.id)
        if (type(knoxel) is not type(previous) or knoxel.scope != previous.scope or knoxel.tick_id != previous.tick_id):
            raise ValueError("Replacement cannot change a knoxel's class, visibility scope, or creation tick.")
        if knoxel.content != previous.content:
            knoxel.embedding = []
        elif not knoxel.embedding:
            knoxel.embedding = self._ghost.stored_vector(previous.id)
        previous_id = knoxel.id
        self._expected.setdefault(previous_id, self._snapshot.revisions[previous_id])
        self._input_ids.add(previous_id)
        self._superseded.add(previous_id)
        knoxel.id = -1
        knoxel.tick_id = self.tick_id
        knoxel.basis_tick_id = None
        knoxel.sub_tick_id = 0
        knoxel.supersedes_id = previous_id
        # The successor starts now. Its predecessor retains the original dates.
        knoxel.timestamp_creation = get_real_datetime()
        knoxel.timestamp_world_begin = get_causal_datetime()
        knoxel.timestamp_world_end = knoxel.timestamp_world_begin
        created = self.create(knoxel)
        self._successor_ids[previous_id] = created.id
        return created

    def set_lifecycle(self, record_id: int, **fields: object) -> None:
        """Append operational status without changing the source knoxel.

        The live view overlays these fields for existing workflow readers.
        Raw history keeps the original payload and each separate receipt.
        """
        self.check_cancelled()
        if record_id not in self._snapshot._records and record_id not in self._new:
            raise ValueError("Lifecycle source is outside the batch view.")
        self._lifecycle.setdefault(record_id, {}).update(deepcopy(fields))
        if record_id not in self._new:
            self._input_ids.add(record_id)

    def depend_on(self, record_ids: Iterable[int], *, authority: int | None = None,
                  manifest: dict[str, Any] | None = None) -> None:
        """Capture exact input identities and optional approved action authority."""
        self.check_cancelled()
        self._input_ids.update(record_ids)
        if authority is not None:
            self._authority = authority
            self._input_ids.add(authority)
        if manifest is not None:
            self._manifest.update(deepcopy(manifest))

    def depend_on_commits(self, commit_ids: Iterable[str]) -> None:
        """Retain receipt and collection-view dependencies without a knoxel."""
        self._input_commits.update(commit_ids)

    def preserve_on_recovery(self) -> None:
        """Retain this append-only receipt without requiring a main cognition cycle.

        Commit rejects speculative dependencies and any workspace or state
        mutation. This opt-in does not give dependent drafts acceptance.
        """
        self.check_cancelled()
        self._recovery_root = True

    def delete(self, record_id: int) -> RecordBase:
        """Append a tombstone. An excluded deletion cannot hide accepted data."""
        record = self._snapshot.get(record_id).copy_for_edit()
        record.tombstone = True
        return self.replace(record)

    def revise(self, knoxel: RecordBase) -> None:
        """Replace a record that this batch created and did not commit yet.

        Two new records can point at each other, for example a fact and its
        canonical semantic record. The second id exists only after the first
        ``create``, so the first record needs this update. The class, the
        scope, and the tick must stay the same. An id that this batch did not
        create raises ValueError; use ``replace`` for accepted records.
        """
        self.check_cancelled()
        if knoxel.id not in self._new:
            raise ValueError("Revise requires a record created in this batch.")
        previous = self._new[knoxel.id]
        if (type(knoxel) is not type(previous) or knoxel.scope != previous.scope or knoxel.tick_id != previous.tick_id):
            raise ValueError("Revise cannot change a knoxel's class, visibility scope, or creation tick.")
        self._new[knoxel.id] = knoxel

    @property
    def created_ids(self) -> frozenset[int]:
        """Return IDs created in this batch, excluding replacements of old sources."""
        return frozenset(self._new)

    def annotate_lineage(self, record_id: int, lineage: RecordLineage) -> None:
        """Attach causal episode links to a new record in this batch only.

        Existing sources cannot acquire a new history through this API.
        Reference validation still occurs at the atomic commit boundary.
        """
        self.check_cancelled()
        if record_id not in self._new:
            raise ValueError("Lineage annotation requires a record created in this batch.")
        self._new[record_id].lineage = lineage

    def expect_revision(self, record_id: int, revision: int) -> None:
        """Guard an exact historical payload. Supersession does not change its revision."""
        self.check_cancelled()
        if record_id not in self._snapshot.revisions:
            raise ValueError("The evidence is outside the batch view.")
        self._expected[record_id] = revision

    def include_reference(self, source: Snapshot, record_id: int) -> None:
        """Retain an exact historical link from the owner's frozen source grant.

        A prepared successor can cite a predecessor's old sources without
        reading them as current evidence. Accept only the frozen identity.
        """
        if record_id in self._snapshot.revisions:
            return
        if not self._historical_links:
            self._snapshot.historical_records = ChainMap(self._historical_links, self._snapshot.historical_records)
        self._historical_links[record_id] = source.get(record_id)
        self._snapshot.revisions[record_id] = source.revisions[record_id]

    def expect_source(self, dependency: SourceDependency) -> None:
        """Guard captured source meaning at the atomic commit boundary.

        The original fingerprint remains unchanged. Equal source meaning can
        survive operational revision changes. An additional ``expect_revision``
        or ``expect_head`` keeps its stricter status-dependent requirement.
        """
        self.check_cancelled()
        if dependency.record_id not in self._snapshot.revisions:
            raise ValueError("The source dependency is outside the batch view.")
        self._source_dependencies.append(dependency)

    def expect_head(self, record_id: int, revision: int) -> None:
        """Require a cited version to remain current through this commit.

        Use this guard when a decision requires the current fact. Historical
        evidence only needs an exact ID and its revision guard.
        """
        self.expect_revision(record_id, revision)
        self._heads.add(record_id)

    def expect_metadata_version(self, key: str, value: object, revisions: dict[int, int]) -> None:
        """Guard a versioned record family, including an empty family.

        Pass the matching IDs and revisions from the invocation's frozen view.
        Commit rejects a concurrent append or replacement in that family.
        This guard closes the gap that a revision check on the old head leaves.
        """
        self.check_cancelled()
        self._metadata_guards.append((key, deepcopy(value), dict(revisions)))

    def set_gwt(self, record: GwtTurnRecord, cycle: CycleState | None = None) -> None:
        """Publish one workspace turn, and its cycle state when the run has one."""
        self.check_cancelled()
        if record.tick_id != self.tick_id or (cycle is not None and cycle.tick_id != self.tick_id):
            raise ValueError("GWT and cycle ticks must match the batch tick.")
        self._gwt = record
        self._cycle = cycle

    def set_run_receipt(self, run_id: str, receipt: dict[str, Any]) -> None:
        """Stage one managed-run receipt. Unknown states raise ValueError."""
        self.check_cancelled()
        if receipt["state"] not in {"accepted", "running", "waiting_for_input", "completed", "failed", "cancelled", "interrupted"}:
            raise ValueError("Unknown managed-run state.")
        self._runs[run_id] = deepcopy(receipt)

    def set_consolidation_receipt(self, key: str, receipt: dict[str, Any]) -> None:
        """Stage one consolidation receipt. Repeated keys reuse accepted state."""
        self.check_cancelled()
        self._consolidations[key] = deepcopy(receipt)

    def guard_consolidation_run(self, run_id: str) -> None:
        """Require the run's artifact ledger to stay unchanged until commit."""
        self._consolidation_run_guards.add(run_id)

    def discard(self) -> None:
        self._closed = True
        self._new.clear()
        self._replacements.clear()
        self._runs.clear()
        self._consolidations.clear()
        self._gwt = None
        self._cycle = None

