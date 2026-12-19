"""MemoryStore ownership, scoped snapshots, and atomic accepted memory.

Invalid proposals and revision conflicts reject a complete batch. A failed
checkpoint leaves the previous file intact. Errors reach the debugger.
Persistent commits write their changed rows before publishing the new membership.
Embedding requests complete before entering the commit lock.

The store is the only writer of accepted records: it owns record membership
(inherited from :mod:`pm.memory.record_index`), the revision map, the causal
history, workspace turns, managed-run receipts, and the embedding index. A
caller stages a change in :class:`pm.memory.write_batch.WriteBatch` and hands
it to :meth:`MemoryStore.commit`; reads use :meth:`MemoryStore.snapshot` so a
long read keeps one stable membership and revision set. The package overview
is :mod:`pm.memory`; ranking lives in :mod:`pm.memory.retrieval`.
"""
from __future__ import annotations


import hashlib
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from itertools import batched
from pathlib import Path
import json
import sqlite3
from contextlib import closing
from threading import Event, RLock
from typing import TYPE_CHECKING, Any, TypedDict
from uuid import uuid4

from pydantic import JsonValue

from pm.memory.database import open_ghost_database
from pm.memory.membership import RecordMembership, RecordSequence, StoredRecord
from pm.memory.snapshot import GhostCancelled, GhostConflict, Snapshot
from pm.memory.dependencies import SourceDependency, source_fingerprint
from pm.memory.write_batch import WriteBatch
from pm.memory.record_index import RecordIndex
from pm.memory.references import check_references
from pm.memory.references import referenced_ids
from pm.memory.causal import CausalHistory, SubTickIndex, Transaction
from copy import deepcopy
from pm.memory.read_scope import current as current_reads
from pm.records.immutable import freeze_record
from pm.records.codelet_records import ModuleOutput
from pm.records.cycle_state import CycleState, CycleStateModel, PersonaConfig
from pm.records.global_workspace import GwtTurnRecord
from pm.records.base import RecordBase, RecordKind
from pm.records.memory_records import Entity, Feature
from pm.records.enums import RecordSubtypeBase
from pm.memory.yaml_codec import ghost_state_to_dict, load_ghost_state_from_yaml
from pm.memory.vector_index import RecordVectors, VectorIndex
from pm.memory.embeddings import EmbeddingService, run_embedding_work
from pm.memory.echo_calibration import calibrate_echoes, dataset_digest
from pm.memory.checkpoint import CommitReceipt, Checkpoint, append_commit, copy_database, promote_input_roots, store_position, read_checkpoint, write_checkpoint
from pm.records.media import MEDIA_KEY, RecordImage, merge_alt_text, metadata_media

if TYPE_CHECKING:
    from pm.memory.retrieval import RecallPolicy, RetrievalResult
    from pm.memory.bash_view import MemoryBashTarget
    from pm.memory.retrieval import ActivitySummary


class DialogueTurn(TypedDict):
    """One public dialogue line of accepted memory, ordered by world time."""

    id: int
    speaker: str
    text: str
    timestamp: str | None
    wall_at: str | None
    tick_id: int | None


def read_dialogue_turns(database: sqlite3.Connection, visible_ids: Iterable[int], companion_name: str,
                        user: str | None) -> list[DialogueTurn]:
    """Project public turns within the caller's exact checkpoint membership and transaction."""
    rows = database.execute("""
        with visible(id) as (select value from json_each(?))
        select k.id, coalesce(nullif(k.payload ->> '$.data.override_source',''),
                        e.payload ->> '$.data.content', 'Unknown') as speaker,
               k.payload ->> '$.data.content', k.payload ->> '$.data.timestamp_world_begin',
               k.payload ->> '$.data.timestamp_creation', k.payload ->> '$.data.tick_id'
        from knoxels k
        left join knoxels e on e.id = k.payload ->> '$.data.entity_id'
                         and e.id in visible and e.payload ->> '$.__type__' = 'Entity'
        where k.id in visible and k.subtype = 'Dialogue' and k.payload ->> '$.__type__' = 'Feature'
              and k.payload ->> '$.data.interlocus' = 1
        order by coalesce(k.payload ->> '$.data.timestamp_world_begin',k.payload ->> '$.data.timestamp_creation'), k.id
        """, (json.dumps(list(visible_ids)),))
    return [DialogueTurn(id=key, speaker=speaker, text=text, timestamp=world or wall, wall_at=wall, tick_id=tick)
            for key, speaker, text, world, wall, tick in rows
            if user is None or speaker in (user, companion_name)]


@dataclass(slots=True)
class _RecoveryRecords:
    """Accepted payloads, current heads, and workspace ticks from one ledger view."""

    records: Mapping[int, RecordBase]
    head_ids: set[int]
    ticks: set[int]
    lifecycle_sequences: dict[int, int]  # pm-lint: allow PM004 -- latest applied lifecycle sequence by record ID


class MemoryStore(RecordIndex):
    """Own one central record map. Reads share records and writes use the store lock."""

    def _bind_memberships(self, path: Path) -> None:
        """Drop central record references after the baseline and derived caches are durable."""
        overlays = {}
        for key, transaction in self.causal_history.transactions.items():
            if key in self._live_transactions:
                for record_id, fields in transaction.lifecycle.items():
                    overlays.setdefault(record_id, {}).update(fields)
        for record in self._history.values():
            if record.embedding:
                record.use_stored_embedding(record.embedding_model)
        for record in self._visible_history.values():
            if record.embedding:
                record.use_stored_embedding(record.embedding_model)
        raw = {key: StoredRecord(key, {}, record) for key, record in self._history.items()}
        visible = {key: StoredRecord(key, overlays[key], record) if key in overlays else raw[key]
                   for key, record in self._visible_history.items()}
        self._history = RecordMembership(self, path, raw)
        self._visible_history = RecordMembership(self, path, visible)
        self._all_knoxels = self._visible_history.select(self._all_knoxels)

    def _observe_records(self, records: Iterable[RecordBase]) -> None:
        """Capture direct host reads and operational overlays in the invocation.

        Deletions also affect empty collection results. Record those commit
        dependencies without treating unrelated appended messages as inputs.
        """
        reads = current_reads()
        if reads is None or not reads.collecting:
            return
        ids = {record.id for record in records}
        self._observe_ids(ids)

    def _observe_ids(self, ids: set[int]) -> None:
        reads = current_reads()
        if reads is None or not reads.collecting:
            return
        transactions = self.causal_history.transactions if self.causal_history is not None else {}
        commits = [key for key, item in transactions.items()
                   if key in self._live_transactions and (item.tombstone_ids or ids.intersection(item.lifecycle))]
        reads.observe(self, ids, commits)

    @RecordIndex.all_knoxels.getter
    def all_knoxels(self) -> Mapping[int, RecordBase]:
        """Return stable live membership and retain its causal read dependencies."""
        with self.lock:
            records = (self._all_knoxels.select(self._all_knoxels) if isinstance(self._all_knoxels, RecordMembership)
                       else dict(self._all_knoxels))
            self._observe_ids(set(records))
            return records

    def _knoxels_for_type(self, kind: RecordKind) -> Sequence[RecordBase]:
        with self.lock:
            if isinstance(self._all_knoxels, RecordMembership):
                ids = self._knoxels_by_type.get(kind, [])
                self._observe_ids(set(ids))
                return RecordSequence(self._all_knoxels, ids)
            records = list(super()._knoxels_for_type(kind))
            self._observe_records(records)
            return records

    def _knoxels_for_class(self, cls: type[RecordBase]) -> Sequence[RecordBase]:
        with self.lock:
            if isinstance(self._all_knoxels, RecordMembership):
                ids = self._knoxels_by_class.get(cls, [])
                self._observe_ids(set(ids))
                return RecordSequence(self._all_knoxels, ids)
            records = list(super()._knoxels_for_class(cls))
            self._observe_records(records)
            return records

    def knoxels_by_subtype(self, subtype: RecordSubtypeBase, *, needs_causal: bool = False) -> list[RecordBase]:
        with self.lock:
            records = super().knoxels_by_subtype(subtype, needs_causal=needs_causal)
            self._observe_records(records)
            return records

    def get_knoxels_of_types(self, *type_filters: object, needs_causal: bool = True) -> list[RecordBase]:
        """Read typed membership under the store lock and retain its dependencies."""
        with self.lock:
            records = super().get_knoxels_of_types(*type_filters, needs_causal=needs_causal)
            self._observe_records(records)
            return records

    def read_run_receipts(self) -> dict[str, dict[str, Any]]:
        """Copy live managed-run receipts and capture their exact transactions.

        A receipt is an open mapping written by the managed-run supervisor, so
        its fields are not restated here. The copy keeps the caller from
        mutating accepted state.
        """
        with self.lock:
            rows = deepcopy(self.managed_runs)
            reads = current_reads()
            if reads is not None:
                reads.observe(self, [], [row["causal_commit_id"] for row in rows.values() if row.get("causal_commit_id")])
            return rows

    def _observe_ticks(self, ticks: Iterable[int]) -> None:
        """Link consumed cycle and workspace state to its creating transactions."""
        reads = current_reads()
        if reads is not None and self.causal_history is not None:
            ticks = set(ticks)
            reads.observe(self, [], [key for key, item in self.causal_history.transactions.items()
                if key in self._live_transactions and item.manifest.get("gwt") and item.tick_id in ticks])

    def read_cycles(self) -> list[CycleState]:
        """Read stable cycle membership and retain its causal dependencies."""
        with self.lock:
            states = list(self.states)
            self._observe_ticks(item.tick_id for item in states)
            return states

    def main_state_at(self, view: Snapshot, tick: int) -> CycleState:
        """Read a specific accepted main workspace and track its creating transaction.

        A snapshot can outlive a rollback. A missing projection must invalidate
        that read, even when an older workspace would still be available.
        Callers that update tails or initialize partners must take a copy.
        """
        with self.lock:
            turn = view.gwt_turns.get(tick)
            if turn is None or turn.slot_id != "main":
                raise ValueError(f"Main workspace tick {tick} is not a visible main turn in this snapshot.")
            if self.gwt_turns.get(tick) != turn:
                raise GhostConflict(f"Main workspace tick {tick} changed after snapshot capture.")
            for projected_cycle in reversed(self.states):
                if projected_cycle.tick_id == tick:
                    self._observe_ticks([tick])
                    return projected_cycle
            raise RuntimeError(f"Main workspace tick {tick} has a visible turn but no projected cycle state.")

    def latest_main_state(self, view: Snapshot) -> CycleState | None:
        """Return the last main state visible at capture, or None before first acceptance."""
        tick = max((key for key, turn in view.gwt_turns.items() if turn.slot_id == "main"), default=None)
        if tick is None:
            return None
        return self.main_state_at(view, tick)

    def read_workspace_turns(self) -> dict[int, GwtTurnRecord]:
        """Read workspace history without depending on unrelated new messages."""
        with self.lock:
            turns = dict(self.gwt_turns)
            self._observe_ticks(turns)
            return turns

    def get_entity_name(self, entity_id: int) -> str | None:
        """Resolve an exact identity version, including historical attribution."""
        record = self.get_knoxel_by_id(entity_id)
        return record.content if isinstance(record, Entity) else None
    def __init__(self, config: PersonaConfig, *, checkpoint: Path | None = None):
        self.lock = RLock()
        self.causal_history: CausalHistory | None = None
        self._pending_input_roots: set[str] = set()
        self._baseline_needs_save = False
        self._restart_commit_id: str | None = None
        self._live_transactions: set[str] = set()
        self._subticks = SubTickIndex()
        # Snapshots share this append-only index. Their frozen revisions bound
        # lookups, and a new projection installs a separate index.
        self._producer_sequences: dict[int, int] = {}  # pm-lint: allow PM004 -- record IDs to creating transaction sequences
        # A caption can finish while an identical new frame is still in a write batch.
        self._model_captions: dict[str, str] = {}  # pm-lint: allow PM004 -- image digest to derived description
        self._lifecycle_sequences: dict[int, int] = {}  # pm-lint: allow PM004 -- latest lifecycle sequence per record
        super().__init__(None, config)
        self.embedding_index = VectorIndex()
        self.embeddings: EmbeddingService | None = None
        self.checkpoint = Path(checkpoint) if checkpoint is not None else None
        if self.checkpoint is not None and self.checkpoint.suffix.lower() in {".json", ".yaml", ".yml"}:
            self.checkpoint = self.checkpoint.with_suffix(".db")
        self.gwt_turns: dict[int, GwtTurnRecord] = {}
        self.revisions: dict[int, int] = {}
        self.applied_commits: dict[str, CommitReceipt] = {}
        self.managed_runs: dict[str, dict[str, Any]] = {}
        self.consolidations: dict[str, dict[str, Any]] = {}
        self.previous_emb_model = ""
        self._reserved_tick_id = 0
        self._history: dict[int, RecordBase] | RecordMembership = {}
        self._visible_history: dict[int, RecordBase] | RecordMembership = {}
        self._raw_gwt: dict[int, GwtTurnRecord] = {}
        self._raw_cycles: list[CycleState] = []
        self._raw_commits: dict[str, CommitReceipt] = {}

    @classmethod
    def load(cls, path: str | Path, *, checkpoint: Path | None = None, raw: bool = False) -> "MemoryStore":
        """Open a character database or import a JSON or YAML seed."""
        from pm.memory.yaml_codec import ghost_state_from_dict
        path = Path(path)
        if path.suffix.lower() in {".yaml", ".yml"}:
            return cls.from_yaml(path, checkpoint=checkpoint)
        with path.open("rb") as stream:
            sqlite_file = stream.read(16) == b"SQLite format 3\x00"
        if sqlite_file:
            if checkpoint is None or path == checkpoint:
                return cls.from_checkpoint(path, raw=raw)
            copy_database(path, checkpoint)
            return cls.from_checkpoint(checkpoint, raw=raw)
        data = path.read_bytes()
        loaded = json.loads(data)
        if "schema_id" in loaded:
            return cls._restore(Checkpoint.model_validate(loaded), checkpoint or path.with_suffix(".db"), raw=raw)
        return cls.from_state(ghost_state_from_dict(loaded), checkpoint=checkpoint)

    @classmethod
    def from_state(cls, state: CycleStateModel, *, checkpoint: Path | None = None) -> "MemoryStore":
        config = PersonaConfig.model_validate(state.model_dump(exclude={"knoxels", "cycles", "previous_emb_model"}))
        ghost = cls(config, checkpoint=checkpoint)
        ghost.states = state.cycles
        ghost._all_knoxels = {knoxel.id: knoxel for knoxel in state.knoxels}
        if len(ghost._all_knoxels) != len(state.knoxels):
            raise ValueError("The seed contains duplicate knoxel IDs.")
        ghost.previous_emb_model = state.previous_emb_model
        ghost.current_tick_id = max([0] + [cycle.tick_id for cycle in state.cycles] + [k.tick_id for k in state.knoxels])
        ghost._reserved_tick_id = ghost.current_tick_id
        ghost.revisions = {record_id: 1 for record_id in ghost._all_knoxels}
        ghost.rebuild_knoxel_indexes()
        for record in ghost._all_knoxels.values():
            freeze_record(record)
        ghost.embedding_index.rebuild(state.knoxels)
        return ghost

    @classmethod
    def from_yaml(cls, path: str | Path, *, checkpoint: Path | None = None) -> "MemoryStore":
        """Import the seed as attributed background without rewriting its file.

        Imported dialogue establishes what the source says. It does not prove
        that this runtime performed an action or had a sensory capability.
        The original provenance remains in metadata for later inspection.
        """
        path = Path(path)
        ghost = cls.from_state(load_ghost_state_from_yaml(path), checkpoint=checkpoint)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        from pm.records.base import Provenance
        from pm.records.enums import SourceKind
        for record in ghost._all_knoxels.values():
            object.__setattr__(record, "metadata", {**record.metadata, "memory_kind": "background",
                               "seed_sha256": digest, "seed_source": str(path.resolve()),
                               "imported_provenance": record.provenance.model_dump(mode="json") if record.provenance else None})
            object.__setattr__(record, "provenance", Provenance(source_kind=SourceKind.Migration, source_ref=digest))
            freeze_record(record)
        return ghost

    @classmethod
    def from_checkpoint(cls, path: str | Path, *, raw: bool = False) -> "MemoryStore":
        """Open the accepted view by default. Raw mode retains provisional activity."""
        return cls._restore(read_checkpoint(Path(path), include_records=False), Path(path), raw=raw)

    @classmethod
    def _restore(cls, data: Checkpoint, path: Path | None, *, raw: bool = False) -> "MemoryStore":
        # Loading must not rewrite the source checkpoint while removing
        # executable leftovers from its accepted in-memory projection.
        ghost = cls.from_state(data.state, checkpoint=None)
        lazy = path is not None and not data.state.knoxels and bool(data.revisions)
        if lazy:
            assert path is not None
            ghost._all_knoxels = RecordMembership(ghost, path, {key: StoredRecord(key, {}) for key in data.revisions})
            ghost.current_knoxel_id = max(data.revisions)
            with closing(open_ghost_database(path)) as db:
                latest_tick, = db.execute("select coalesce(max(json_extract(payload,'$.data.tick_id')),0) from knoxels").fetchone()
            ghost.current_tick_id = max(ghost.current_tick_id, latest_tick)
            ghost.embedding_index = VectorIndex(path)
        if set(data.revisions) != set(ghost._all_knoxels) or any(revision < 1 for revision in data.revisions.values()):
            raise ValueError("Checkpoint record revisions do not match stored memory.")
        if (data.current_knoxel_id < ghost.current_knoxel_id
                or data.current_tick_id < ghost.current_tick_id
                or data.reserved_tick_id < data.current_tick_id):
            raise ValueError("Checkpoint counters would reuse accepted IDs.")
        if any(tick != record.tick_id or tick > data.current_tick_id for tick, record in data.gwt_turns.items()):
            raise ValueError("Checkpoint GWT keys do not match accepted ticks.")
        if any(key != receipt.commit_id for key, receipt in data.applied_commits.items()):
            raise ValueError("Checkpoint receipt keys do not match commit IDs.")
        ghost.current_knoxel_id = data.current_knoxel_id
        ghost.current_tick_id = data.current_tick_id
        ghost._reserved_tick_id = data.reserved_tick_id
        ghost.revisions = dict(data.revisions)
        ghost.gwt_turns = data.gwt_turns
        ghost.applied_commits = dict(data.applied_commits)
        ghost.managed_runs = data.managed_runs
        ghost.consolidations = data.consolidations
        ghost.causal_history = getattr(data, "causal_history", None)
        if ghost.causal_history is not None:
            ghost._history = ghost._all_knoxels if lazy else dict(ghost._all_knoxels)
            ghost._raw_gwt = dict(data.gwt_turns)
            ghost._raw_cycles = list(data.state.cycles)
            ghost._raw_commits = dict(data.applied_commits)
            ghost._project(raw=raw)
        legacy_raw = raw and ghost.causal_history is None
        if ghost.causal_history is None:
            ghost._ensure_history()
            ghost._all_knoxels = dict(ghost._history)
            ghost.rebuild_knoxel_indexes()
        if not raw:
            from pm.memory.restart import discard_unfinished_work
            discarded = discard_unfinished_work(ghost)
            ghost._restart_commit_id = discarded.commit_id
            ghost._baseline_needs_save = data.causal_history is None or (discarded.commit_id is not None and not lazy)
        ghost.checkpoint = path
        if path is not None and path.is_file():
            ghost.embedding_index = VectorIndex(path)
            if not isinstance(ghost._all_knoxels, RecordMembership):
                ghost._bind_memberships(path)
        if legacy_raw:
            ghost.causal_history = None
        return ghost

    def _ensure_history(self) -> None:
        """Establish an explicit legacy baseline before the first new transaction."""
        if self.causal_history is None:
            self.causal_history = CausalHistory(
                baseline_ids=tuple(self._all_knoxels),
                baseline_ticks=tuple(sorted(set(self.gwt_turns) | {cycle.tick_id for cycle in self.states})),
                baseline_runs=deepcopy(self.managed_runs),
                baseline_commit_ids=tuple(self.applied_commits),
                baseline_consolidations=deepcopy(self.consolidations))
            self._history = dict(self._all_knoxels)
            self._visible_history = dict(self._all_knoxels)
            self._raw_gwt = dict(self.gwt_turns)
            self._raw_cycles = list(self.states)
            self._raw_commits = dict(self.applied_commits)
            # A fresh import baseline no longer has the old transactions.
            # Snapshots must not advertise those commit IDs as dependencies.
            self._live_transactions = set()
            self._subticks = SubTickIndex(current_basis=max(
                (key for key, turn in self.gwt_turns.items() if turn.slot_id == "main"), default=None))
            self._producer_sequences = {}
            self._model_captions.clear()
            self._lifecycle_sequences = {}

    def accept_import(self) -> None:
        """Make an explicit persona import the recovery baseline and save it.

        Use only before runtime cognition starts. This operation cannot recover
        the missing history of an imported legacy file.
        """
        with self.lock:
            if self.causal_history is not None and any(item.main for item in self.causal_history.transactions.values()):
                raise ValueError("A running persona cannot replace its causal baseline.")
            self.causal_history = None
            self._baseline_needs_save = True
            self._ensure_history()
            self.save()

    def export_clean(self, destination: Path) -> Path:
        """Write accepted history to a separate file. Keep the source unchanged.

        Historical superseded records remain because exact references need
        them. Excluded transactions and their knoxels leave the exported file.
        """
        destination = Path(destination).resolve()
        if self.checkpoint is not None and destination == self.checkpoint.resolve():
            raise ValueError("Clean export requires a different destination file.")
        if destination.exists():
            raise FileExistsError("Clean export requires a new destination file.")
        with self.lock:
            data = self.checkpoint_data()
            accepted = self.causal_history.accepted()
            transactions = {key: value for key, value in self.causal_history.transactions.items() if key in accepted}
            ids = set(self.causal_history.baseline_ids)
            ticks = set(self.causal_history.baseline_ticks)
            for item in transactions.values():
                ids.update(item.created_ids)
                if item.manifest.get("gwt"):
                    ticks.add(item.tick_id)
            # The raw source still keeps every generation input. A clean
            # export can only refer to records and commits it contains.
            public_commits = {item.publication_commit_id for item in self.causal_history.published_replies()}
            for key in public_commits:
                publication = transactions[key]
                discarded_authority = publication.authority is not None and publication.authority not in accepted
                transactions[key] = publication.model_copy(update={  # pm-lint: allow PM005 -- Pydantic field update on a typed transaction
                    "input_ids": tuple(record_id for record_id in publication.input_ids if record_id in ids),
                    "dependencies": tuple(dependency for dependency in publication.dependencies if dependency in accepted),
                    "authority": None if discarded_authority else publication.authority,
                    "authority_record_id": None if discarded_authority else publication.authority_record_id,
                    "lifecycle": {record_id: fields for record_id, fields in publication.lifecycle.items() if record_id in ids},
                })
            history = self.causal_history.model_copy(update={"transactions": transactions})
            data = data.model_copy(update={
                "state": self.state({record.id: record for record in data.state.knoxels if record.id in ids},
                                    [cycle for cycle in self._raw_cycles if cycle.tick_id in ticks]),
                "revisions": {key: self.revisions[key] for key in ids},
                "gwt_turns": {key: value for key, value in self._raw_gwt.items() if key in ticks},
                "applied_commits": {key: value for key, value in self._raw_commits.items()
                                    if key in accepted or key in history.baseline_commit_ids},
                "causal_history": history})
            # Validate the projection before publishing a clean artifact.
            cleaned = self._restore(data, None)
            write_checkpoint(destination, cleaned.checkpoint_data())
            self.embedding_index.export_similarity(destination)
            if self.checkpoint is not None and self.checkpoint.is_file():
                with closing(open_ghost_database(destination)) as db, db:
                    db.execute("attach database ? as original", (str(self.checkpoint),))
                    db.execute("insert into prompts select * from original.prompts")
                    db.execute("insert or ignore into media select * from original.media")
        return destination

    def _recovery_records(self, accepted: set[str]) -> _RecoveryRecords:
        """Project ledger records without changing the live store or raw payloads."""
        history = self.causal_history
        membership = history.record_membership(accepted)
        ids = membership.record_ids
        heads = membership.head_ids
        ticks = membership.ticks
        lifecycle = membership.lifecycle
        if isinstance(self._history, RecordMembership):
            records = self._history.select(ids)
            for key, fields in lifecycle.items():
                records.members[key] = StoredRecord(key, fields)
            return _RecoveryRecords(records=records, head_ids=heads, ticks=ticks,  # pm-lint: allow PM005 -- recovered records keyed by ID
                                    lifecycle_sequences=membership.lifecycle_sequences)
        records = {key: self._history[key] for key in ids}
        for key, fields in lifecycle.items():
            record = records[key].copy_for_edit()
            record.metadata = {**record.metadata, **deepcopy(fields)}
            freeze_record(record)
            records[key] = record
        return _RecoveryRecords(records=records, head_ids=heads, ticks=ticks,  # pm-lint: allow PM005 -- recovered records keyed by ID
                                lifecycle_sequences=membership.lifecycle_sequences)

    def _project(self, *, raw: bool = False) -> None:
        """Install a recovery view while retaining raw records and maximum counters."""
        history = self.causal_history
        assert history is not None
        accepted = set(history.transactions) if raw else history.accepted()
        projection = self._recovery_records(accepted)
        self._live_transactions = accepted
        self._subticks = SubTickIndex(current_basis=max(
            (key for key in history.baseline_ticks if key in self._raw_gwt and self._raw_gwt[key].slot_id == "main"),
            default=None))
        self._producer_sequences = {key: item.sequence for item in history.transactions.values()
                                    for key in item.created_ids}
        self._lifecycle_sequences = projection.lifecycle_sequences
        runs = deepcopy(history.baseline_runs)
        consolidations = deepcopy(history.baseline_consolidations)
        for transaction in history.transactions.values():
            if transaction.commit_id in accepted:
                self._subticks.observe(transaction)
                runs.update(deepcopy(transaction.runs))
                consolidations.update(deepcopy(transaction.consolidations))
        self._visible_history = projection.records
        self._all_knoxels = (projection.records.select(projection.head_ids) if isinstance(projection.records, RecordMembership)
                            else {key: projection.records[key] for key in projection.head_ids})
        self.gwt_turns = {key: turn for key, turn in self._raw_gwt.items() if key in projection.ticks}
        self.states = [cycle for cycle in self._raw_cycles if cycle.tick_id in projection.ticks]
        self.managed_runs = runs
        self.consolidations = consolidations
        self.applied_commits = {key: self._raw_commits[key] for key in history.baseline_commit_ids}
        for item in sorted(history.transactions.values(), key=lambda row: row.sequence):
            if item.commit_id in accepted:
                logical_id = item.manifest.get("logical_commit_id", item.commit_id)
                if not isinstance(logical_id, str):
                    raise ValueError(f"Invalid logical commit ID on {item.commit_id!r}.")
                self.applied_commits[logical_id] = self._raw_commits[item.commit_id].model_copy(
                    update={"commit_id": logical_id})  # pm-lint: allow PM005 -- restore the original receipt identity
        if isinstance(self._all_knoxels, RecordMembership):
            from pm.memory.yaml_codec import KNOXEL_TYPE_REGISTRY
            with closing(open_ghost_database(self._all_knoxels.path)) as db:
                rows = db.execute("select id,json_extract(payload,'$.__type__'),subtype,feature_subtype from knoxels order by id")
                for key, type_name, subtype, feature_subtype in rows:
                    if key not in self._all_knoxels:
                        continue
                    cls = KNOXEL_TYPE_REGISTRY[type_name]
                    for ancestor in cls.mro():
                        if ancestor is RecordBase:
                            break
                        self._knoxels_by_class[ancestor].append(key)
                    kind = RecordKind.__members__.get(cls.__name__)
                    if kind is not None:
                        self._knoxels_by_type[kind].append(key)
                    self._knoxels_by_subtype[subtype].append(key)
                    if feature_subtype:
                        self._knoxels_by_subtype[feature_subtype].append(key)
        else:
            self.rebuild_knoxel_indexes()
            self.embedding_index.rebuild(self._all_knoxels.values())

    def recovery_snapshot(self, visible_ids: Iterable[int] | None = None, *, capture: bool = True,
                          through_commits: frozenset[str] | None = None) -> Snapshot:
        """Read the default clean projection without replacing live runtime state.

        Explicit recovery roots remain visible. Unaccepted branches and their
        lifecycle overlays do not enter. Persistent vector reads use the IDs of this projection. IDs and counters remain
        unchanged. A resumed choice can request its original accepted commit
        set, including the lifecycle overlays and heads at that boundary.
        """
        with self.lock:
            self._ensure_history()
            accepted = self.causal_history.accepted()
            if through_commits is not None:
                if not through_commits.issubset(accepted):
                    raise GhostConflict("The original choice includes commits that are no longer accepted.")
                accepted = set(through_commits)
            projection = self._recovery_records(accepted)
            ids = projection.head_ids if visible_ids is None else visible_ids
            if isinstance(projection.records, RecordMembership):
                records = projection.records.select(ids)
                historical = projection.records.select(key for key in projection.records if visible_ids is None and key not in records)
            else:
                records = {key: projection.records[key] for key in ids}
                historical = ({key: record for key, record in projection.records.items() if key not in records}
                              if visible_ids is None else {})
            allowed = set(records) | set(historical)
            gwt = {key: turn for key, turn in self._raw_gwt.items()
                   if key in projection.ticks and set(turn.knoxel_ids).issubset(allowed)}
            reads = current_reads()
            if capture and reads is not None:
                reads.observe(self, records, accepted)
            return Snapshot(records, gwt, {key: self.revisions[key] for key in allowed},
                            embedding_index=self.embedding_index if self.embedding_index.path or self.embedding_index.visual.profile else None,
                            commit_ids=frozenset(accepted), historical_records=historical,
                            _producer_sequences=self._producer_sequences,
                            _lifecycle_sequences=projection.lifecycle_sequences)

    def state(self, records: Mapping[int, RecordBase] | None = None, cycles: list[CycleState] | None = None) -> CycleStateModel:
        """Return typed state with shared records. This method copies no record values."""
        return CycleStateModel.model_construct(
            **self.ghost_config.model_dump(), previous_emb_model=self.previous_emb_model,
            cycles=self.states if cycles is None else cycles,
            knoxels=list((self._all_knoxels if records is None else records).values()),
        )

    def _with_stored_vectors(self, records: Mapping[int, RecordBase]) -> Mapping[int, RecordBase]:
        """Return export copies of records that each carry the vector memory holds.

        A body read back from the database keeps its vector in the vector index, so
        an export that serialized the bodies alone would quietly drop every vector.
        These copies exist only for the export; the resident bodies are left without
        a vector, which is what the separation buys. Reading the whole vector table
        costs a few hundred MB briefly, and only an explicit export pays it.
        """
        if self.embedding_index.path is None:
            return records
        exported: dict[int, RecordBase] = {}
        for group in batched(records.values(), 256):
            stored = self.embedding_index.vectors(record.id for record in group if not record.embedding)
            for record in group:
                vector = stored.get(record.id)
                if vector is not None:
                    record = record.model_copy(update={"embedding": vector})
                exported[record.id] = record
        return exported

    def state_dict(self) -> dict[str, JsonValue]:
        """Render an explicit JSON export. Normal commits append SQLite rows."""
        with self.lock:
            return ghost_state_to_dict(self.state(self._with_stored_vectors(self._all_knoxels)))

    def recovery_snapshot_at(self, view: Snapshot) -> Snapshot:
        with self.lock:
            self._ensure_history()
            assert self.causal_history is not None
            accepted = self.causal_history.accepted() & set(view.commit_ids)
            projection = self._recovery_records(accepted)
            visible_ids = set(view.revisions)
            eligible_ids: set[int] = set()
            omitted_meaning_ids: set[int] = set()
            for record_id in visible_ids & set(projection.records):
                accepted_record = projection.records[record_id]
                frozen_record = view.get(record_id)
                if source_fingerprint(accepted_record) != source_fingerprint(frozen_record):
                    omitted_meaning_ids.add(record_id)
                    continue
                eligible_ids.add(record_id)
            records = {key: projection.records[key] for key in projection.head_ids if key in eligible_ids}
            historical = {key: record for key, record in projection.records.items()
                          if key in eligible_ids and key not in records}
            allowed = set(records) | set(historical)
            gwt = {tick: turn for tick, turn in view.gwt_turns.items()
                   if tick in projection.ticks and set(turn.knoxel_ids).issubset(allowed)}
            return Snapshot(records, gwt, {key: view.revisions[key] for key in allowed},
                self.embedding_index if self.embedding_index.path else None, frozenset(accepted), historical,  # pm-lint: allow PM005 -- historical versions by record ID
                _producer_sequences=self._producer_sequences, _lifecycle_sequences=projection.lifecycle_sequences)

    def snapshot(self, visible_ids: Iterable[int] | None = None, *, capture: bool = True) -> Snapshot:
        """Capture membership and revisions while sharing the central record instances.

        ``visible_ids`` limits membership to an explicit grant; the historical
        records outside it stay available for reference resolution. ``capture``
        records the read as an input of the current invocation, so a later
        commit knows which records this decision depended on.
        """
        import logging
        import time as _time
        _started = _time.monotonic()
        with self.lock:
            ids = self._all_knoxels.keys() if visible_ids is None else visible_ids
            if isinstance(self._all_knoxels, RecordMembership):
                records = self._visible_history.select(ids)
                historical = self._visible_history.select(key for key in self._visible_history
                                                         if visible_ids is None and key not in records)
            else:
                records = {key: self._all_knoxels.get(key) or self._visible_history[key] for key in ids}
                historical = ({key: record for key, record in self._visible_history.items() if key not in records}
                              if visible_ids is None else {})
            reads = current_reads()
            if capture and reads is not None:
                reads.observe(self, records, self._live_transactions)
            allowed = set(records) | set(historical)
            gwt = {tick: record for tick, record in self.gwt_turns.items()
                   if set(record.knoxel_ids).issubset(allowed)}
            snapshot = Snapshot(records, gwt, {key: self.revisions[key] for key in allowed}, self.embedding_index,
                                frozenset(self._live_transactions), historical,
                                tuple(key for key in self._knoxels_by_class[Entity] if key in records),
                                tuple(key for key in self._knoxels_by_class[Feature] if key in records),
                                _producer_sequences=self._producer_sequences,
                                _lifecycle_sequences=self._lifecycle_sequences)
            logging.getLogger(__name__).info(
                "Memory snapshot knoxels=%s historical=%s gwt=%s seconds=%.3f",
                len(records), len(historical), len(gwt), _time.monotonic() - _started)
            return snapshot

    def record_access_time(self, record: RecordBase) -> None:
        if isinstance(self._history, RecordMembership) and record.id in self._history:
            with closing(open_ghost_database(self._history.path)) as db, db:
                db.execute("update knoxels set payload=json_set(payload,'$.data.last_accessed',?) where id=?",
                           (record.last_accessed.isoformat(), record.id))

    def vectors(self, record_ids: Iterable[int]) -> RecordVectors:
        """Return the stored vector of each requested record without holding bodies.

        A body loaded from the character database carries no vector, so ranking
        and comparison work reads the FP16 column here (one query for the whole
        request). A record with no stored vector is absent from the result.
        """
        return self.embedding_index.vectors(record_ids)

    def stored_vector(self, record_id: int) -> list[float]:
        """Return the stored vector of one record. Empty when it has none."""
        return self.embedding_index.stored_vector(record_id)

    def index_embedding(self, record: RecordBase, *, model_only: bool = False) -> None:
        """Index a vector update only when this record is the accepted central instance."""
        if self._all_knoxels.get(record.id) is not record:
            return
        with self.lock:
            if self._all_knoxels.get(record.id) is record:
                self.embedding_index.update(record, model_only=model_only)
                if isinstance(self._history, RecordMembership):
                    raw = self._history.members[record.id]
                    if raw is not self._all_knoxels.members[record.id]:
                        raw.cached = None

    def check_embeddings(self, embeddings: EmbeddingService) -> dict[str, float]:
        """Probe the embedding endpoint before this store writes any vector.

        Returns the quality report. A degenerate endpoint returns vectors that
        all point nearly the same way. Those vectors are durable, and every
        merge, retrieval, coalition, and expectation rule reads them, so the
        damage is silent and permanent. This method raises
        ``EmbeddingQualityError`` instead. Record embeddings are the shared
        vector space of the whole store, so one probe per service is enough.
        """
        return run_embedding_work(embeddings.smoke_test())

    def rebuild_embeddings(self, embeddings: EmbeddingService,
                           progress: Callable[[int, int], None] | None = None) -> int:
        """Recompute every stored vector with the current model, then save.

        The endpoint probe precedes the first vector write. SQLite replaces each
        batch of vectors and model identifiers together.
        Records keep their IDs, so links, states, and story text do not change.
        Returns the number of records that carry a vector afterwards.
        """
        self.embeddings = embeddings
        self.check_embeddings(embeddings)
        if self.checkpoint is not None or self.embedding_index.echo_calibration is not None:
            run_embedding_work(embeddings.check_image_support())
        records = self.snapshot().all_knoxels
        if isinstance(records, RecordMembership):
            completed = 0
            for group in batched(records, 32):
                run_embedding_work(embeddings.encode_stored_records(records, group, self.embedding_index))
                completed += len(group)
                if progress is not None:
                    progress(completed, len(records))
        else:
            for record in records.values():
                record.embedding = []
            run_embedding_work(embeddings.prepare_index(records, progress=progress))
        self.previous_emb_model = embeddings.config.model
        embedded = self.embedding_index.count_vectors(records)
        if self.checkpoint is not None:
            self.save()
        if self.checkpoint is not None or self.embedding_index.echo_calibration is not None:
            # An offline scratch index can be rebuilt without starting cognition.
            self.initialize_similarity(embeddings)
        return embedded

    def initialize_similarity(self, embeddings: EmbeddingService, *, defer_images: bool = False) -> None:
        """A fork inherits the finished fit. Changing labels only refits the rule."""
        previous = self.embedding_index.read_calibration()
        if previous is not None and previous.matches(embeddings, dataset_digest()):
            self.embedding_index.echo_calibration = previous
        else:
            self.embedding_index.save_calibration(run_embedding_work(calibrate_echoes(embeddings)))
        visual = self.embedding_index.visual
        visual.initialize(embeddings, self.snapshot(capture=False).all_knoxels)
        if not defer_images and visual.available.is_set():
            run_embedding_work(visual.encode_pending(embeddings))

    def initialize_embeddings(self, embeddings: EmbeddingService, *, defer_images: bool = False) -> None:
        """Embed all missing records on load. Save once when vectors or the format change.

        A changed model or dimension invalidates the affected rows. A new
        deployment revision under the same name also needs a fresh encoding.
        Live companions leave pending images to their cancellable worker.
        """
        self.embeddings = embeddings
        previous = self.embedding_index.read_calibration()
        different_space = previous is not None and previous.profile != embeddings.config.compiler_profile().identity()
        if previous is None or different_space:
            self.check_embeddings(embeddings)
            run_embedding_work(embeddings.check_image_support())
        records = self.snapshot().all_knoxels
        if isinstance(records, RecordMembership):
            missing_ids = (list(records) if different_space else
                           self.embedding_index.require_encoding(records, embeddings.config.model, embeddings.dimensions))
            if missing_ids:
                run_embedding_work(embeddings.encode_stored_records(records, missing_ids, self.embedding_index))
            changed_model = self.previous_emb_model != embeddings.config.model
            self.previous_emb_model = embeddings.config.model
            if missing_ids or changed_model or self._restart_commit_id is not None:
                self.save(accept_pending_inputs=False)
            self.initialize_similarity(embeddings, defer_images=defer_images)
            return
        changed_model = bool(self.previous_emb_model and self.previous_emb_model != embeddings.config.model)
        for record in records.values():
            if not record.embedding_model and record.embedding:
                record.embedding_model = self.previous_emb_model
            if (different_space or changed_model or record.embedding_model != embeddings.config.model
                    or len(record.embedding) != embeddings.dimensions):
                record.embedding = []
        missing = any(not record.embedding for record in records.values())
        run_embedding_work(embeddings.prepare_index(records))
        self.previous_emb_model = embeddings.config.model
        if self.checkpoint is not None:
            if missing or changed_model or not self.checkpoint.exists():
                self.save()
        self.initialize_similarity(embeddings, defer_images=defer_images)

    def checkpoint_data(self) -> Checkpoint:
        """Collect all typed records for an explicit export."""
        self._ensure_history()
        self._sync_caches()
        return Checkpoint(
            state=self.state(self._with_stored_vectors(self._history), self._raw_cycles),
            current_knoxel_id=self.current_knoxel_id,
            current_tick_id=self.current_tick_id, reserved_tick_id=self._reserved_tick_id,
            revisions=self.revisions, gwt_turns=self._raw_gwt,
            applied_commits=self._raw_commits, managed_runs=self.managed_runs,
            consolidations=self.consolidations,
            causal_history=self.causal_history,
        )

    def _sync_caches(self) -> None:
        """Keep derived caches beside raw payloads after receipt overlays.

        Logical fields remain unchanged. A materialized receipt view can own
        a newer vector or image description than its archived source instance.
        """
        if isinstance(self._visible_history, RecordMembership):
            return
        for key, record in self._visible_history.items():
            original = self._history[key]
            if original is record:
                continue
            original.embedding = record.embedding
            original.embedding_model = record.embedding_model
            original.last_accessed = record.last_accessed
            if MEDIA_KEY in record.metadata:
                metadata = dict(original.metadata)
                merge_alt_text(metadata, record.metadata)
                object.__setattr__(original, "metadata", metadata)
                freeze_record(original)

    def save(self, *, accept_pending_inputs: bool = True) -> None:
        """Save character metadata. Explicit operator saves also preserve unanswered input."""
        with self.lock:
            if self.checkpoint is not None:
                if (isinstance(self._history, RecordMembership) and self._history.path == self.checkpoint
                        and not self._baseline_needs_save):
                    if self._restart_commit_id is not None:
                        restart_id = self._restart_commit_id
                        append_commit(self.checkpoint, self.causal_history.transactions[restart_id],
                                      self._raw_commits[restart_id], [], self.revisions, None, None,
                                      self.current_knoxel_id, self.current_tick_id, self._reserved_tick_id, set())
                        self._restart_commit_id = None
                    persona = self.ghost_config.model_dump(mode="json")
                    persona["previous_emb_model"] = self.previous_emb_model
                    with closing(open_ghost_database(self.checkpoint)) as db, db:
                        if accept_pending_inputs:
                            promote_input_roots(db, self._pending_input_roots)
                        store_position(db, self.current_knoxel_id, self.current_tick_id, self._reserved_tick_id)
                        db.execute("update character_position set persona=? where id=1", (json.dumps(persona),))
                    if accept_pending_inputs:
                        self._pending_input_roots.clear()
                    return
                write_checkpoint(self.checkpoint, self.checkpoint_data())
                rebind = self.embedding_index.path != self.checkpoint
                if rebind:
                    old_index = self.embedding_index
                    if old_index.echo_calibration is not None:
                        old_index.export_similarity(self.checkpoint)
                    self.embedding_index = VectorIndex(self.checkpoint)
                    self.embedding_index.echo_calibration = old_index.echo_calibration
                self._bind_memberships(self.checkpoint)
                if rebind and self.embeddings is not None and self.embedding_index.echo_calibration is not None:
                    self.embedding_index.visual.initialize(self.embeddings, self._all_knoxels)
                self._baseline_needs_save = False
                self._restart_commit_id = None

    def backup(self, destination: Path | None = None) -> Path | None:
        """Save full history beside the ghost. Default loading opens its accepted view.

        Main cognition calls this method after a successful cycle commit.
        The commit lock keeps all fields at one stable revision. Backups have
        no retention limit. I/O errors propagate without undoing accepted
        memory. An ephemeral store returns None and writes no file.
        """
        from datetime import datetime, timezone
        from uuid import uuid4
        import logging

        if self.checkpoint is None:
            if destination is not None:
                with self.lock:
                    write_checkpoint(destination, self.checkpoint_data())
            return destination
        with self.lock:
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
            path = destination or self.checkpoint.with_name(f"ghost_{self.current_tick_id}_{stamp}_{uuid4().hex[:8]}.db")
            self.save(accept_pending_inputs=False)
            copy_database(self.checkpoint, path)
        logging.getLogger(__name__).info("Memory backup tick=%s path=%s", self.current_tick_id, path)
        return path

    def dialogue_history(self, *, visible_ids: Iterable[int] | None = None,
                         user: str | None = None) -> list[DialogueTurn]:
        """Return public dialogue from accepted memory, ordered by world time.

        ``visible_ids`` limits the read scope. ``user`` selects that speaker
        and the companion. This method reads no trace files or network state.
        """
        view = self.snapshot(visible_ids)
        if isinstance(view.all_knoxels, RecordMembership):
            with closing(view.all_knoxels.open_reader()) as db:
                return read_dialogue_turns(db, view.all_knoxels, self.ghost_config.companion_name, user)
        records = view.serialize_knoxels()
        names = {key: raw["data"]["content"] for key, raw in records.items() if raw["__type__"] == "Entity"}
        result = []
        for key, raw in records.items():
            data = raw["data"]
            if raw["__type__"] != "Feature" or data.get("feature_type") != "Dialogue" or data.get("interlocus") != 1:
                continue
            speaker = data.get("override_source") or names.get(data.get("entity_id"), "Unknown")
            if user is not None and speaker not in {user, self.ghost_config.companion_name}:
                continue
            result.append({"id": key, "speaker": speaker, "text": data["content"],
                           "timestamp": data.get("timestamp_world_begin") or data.get("timestamp_creation"),
                           "wall_at": data.get("timestamp_creation"), "tick_id": data.get("tick_id")})
        return sorted(result, key=lambda row: (row["timestamp"] or "", row["id"]))

    async def retrieve_experiences(self, query: str, embeddings: EmbeddingService | None = None, *,
                                   view: Snapshot | None = None, visible_ids: Iterable[int] | None = None,
                                   frontier: tuple[int, int] | None = None,
                                   scopes: set[tuple[int, str]] | None = None,
                                   limit: int = 24, cancel: Event | None = None,
                                   recall: RecallPolicy | None = None) -> RetrievalResult:
        """Retrieve from the supplied stable view or a fresh permitted snapshot.

        Scope and frontier filters run before embedding calls. The returned
        revisions let the caller reject evidence that changed before commit.
        """
        from pm.memory.retrieval import retrieve
        return await retrieve(view if view is not None else self.snapshot(visible_ids), query,
                              embeddings, frontier=frontier, scopes=scopes, limit=limit, cancel=cancel, recall=recall)

    def activity_summary(self, start: str | datetime, end: str | datetime, *,
                         visible_ids: Iterable[int] | None = None) -> ActivitySummary:
        """Read actual activity and original evidence IDs in one UTC interval.

        The interval is half-open, and both bounds accept an ISO timestamp or a
        datetime. Only records that show executed work count as activity.
        """
        from pm.memory.retrieval import activity
        return activity(self.snapshot(visible_ids), start, end)

    async def search_memory(self, query: str, embeddings: EmbeddingService, *,
                            visible_ids: Iterable[int] | None = None, limit: int = 50,
                            prepare: bool = False, cancel: Event | None = None,
                            progress: Callable[[int, int], None] | None = None,
                            record_type: str = "", subtype: str = "") -> dict[str, Any]:
        """Search visible SQLite vectors after embedding any missing vectors.

        Type and subtype filters apply before ranking. Pass the permitted
        record IDs. The legacy ``prepare`` argument has no effect.
        """
        view = self.snapshot(visible_ids)
        records = view.all_knoxels
        if record_type or subtype:
            records = {key: record for key, record in records.items()
                   if (not record_type or record.type.value == record_type)
                   and (not subtype or subtype in [f"{field}: {getattr(record, field)}"
                        for field in type(record).model_fields if field.endswith("_type")])}
        results = await embeddings.search(query, records, index=view.embedding_index, cancel=cancel)
        return {"indexed": len(records), "total": len(records), "missing": 0,
                "model": embeddings.config.model,
                "matches": [{"id": key, "score": score, "record": records[key].as_payload(include_embedding=False),
                             "revision": view.revisions[key]} for key, score in results[:max(1, min(limit, 250))]]}

    def gwt_turns_of(self, slot_id: str, limit: int = 8) -> list[GwtTurnRecord]:
        """Return the newest published turns of one loop, newest first.

        Both conscious loops publish into the same keyed tick map. The slot id
        of a turn names its loop (``main`` or ``inner``), so one loop can read
        the latest turn of the other without a second store.
        """
        with self.lock:
            turns = [record for record in self.gwt_turns.values() if record.slot_id == slot_id]
            self._observe_ticks(item.tick_id for item in turns)
        turns.sort(key=lambda record: record.tick_id, reverse=True)
        return turns[:max(1, limit)]

    def has_workspace_entry(self, record_id: int) -> bool:
        """Read later percept participation without rewriting the original event."""
        with self.lock:
            reads = current_reads()
            if reads is not None and self.causal_history is not None:
                commits = [key for key, item in self.causal_history.transactions.items()
                           if item.manifest.get("gwt") and key in self._live_transactions]
                reads.observe(self, [], commits)
            return any(record_id in turn.trace.causal_percept_ids for turn in self.gwt_turns.values())

    @property
    def current_main_tick_id(self) -> int | None:
        """Return the active main basis independently of private workspace ticks."""
        with self.lock:
            return self._subticks.current_basis

    def begin_batch(self, commit_id: str, *, visible_ids: Iterable[int] | None = None,
                    new_tick: bool = False, cancel: Event | None = None,
                    embed: bool = True, thread_name: str = "main_cognition") -> WriteBatch:
        """Capture a stable view. A new tick reserves an ID without accepting memory.

        Set ``embed=False`` for stimulus delivery so intake does not wait on a model.
        A completed main cycle or an explicit save later checkpoints the input. Cognition can fill the derived vectors later.
        """
        with self.lock:
            tick = self.current_tick_id
            if new_tick:
                self._reserved_tick_id = max(self._reserved_tick_id, self.current_tick_id) + 1
                tick = self._reserved_tick_id
            return WriteBatch(self, commit_id, self.snapshot(visible_ids, capture=False), tick, cancel, embed=embed, thread_name=thread_name)

    def commit(self, batch: WriteBatch) -> CommitReceipt:
        """Accept a whole batch in memory, or raise without accepting its proposals.

        Repeated commit IDs return their original receipt. Revision conflicts
        raise GhostConflict. A cancellation before acceptance raises GhostCancelled.
        """
        reads = current_reads()
        if reads is not None:
            reads.apply(self, batch)
            if reads.completed_invocation_id is not None:
                self._finish_parked(batch, reads.completed_invocation_id)
        if self.embeddings is not None and batch.embed and batch.commit_id not in self.applied_commits:
            batch.check_cancelled()
            run_embedding_work(self.embeddings.prepare_index(
                {**batch._new, **batch._replacements}, cancel=batch.cancel))
        with self.lock:
            if batch._ghost is not self:
                raise ValueError("The batch belongs to another Ghost.")
            if batch.commit_id in self.applied_commits:
                batch._closed = True
                return self.applied_commits[batch.commit_id]
            batch.check_cancelled()
            expected_revisions = dict(batch._expected)
            source_conflicts: list[int] = []
            for dependency in batch._source_dependencies:
                record_id = dependency.record_id
                if not self.source_matches(dependency):
                    source_conflicts.append(record_id)
                    continue
                # Compare the captured meaning first. Never refresh an explicit
                # raw guard: execution status can require an exact revision.
                expected_revisions.setdefault(record_id, self.revisions[record_id])
            conflicts = [record_id for record_id, revision in expected_revisions.items()
                         if self.revisions.get(record_id) != revision
                         or record_id in (batch._superseded | batch._heads) and record_id not in self._all_knoxels]
            family_conflicts = [key for key, value, expected in batch._metadata_guards
                                if {record.id: self.revisions[record.id]
                                    for record in self._all_knoxels.values()
                                    if record.metadata.get(key) == value} != expected]
            run_conflicts = [run_id for run_id in batch._runs if self.managed_runs.get(run_id) != batch._initial_runs.get(run_id)]
            consolidation_conflicts = [
                key for key in batch._consolidations
                if self.consolidations.get(key) != batch._initial_consolidations.get(key)
            ]
            for run_id in batch._consolidation_run_guards:
                before = {key: value for key, value in batch._initial_consolidations.items() if value.get("run_id") == run_id}
                current = {key: value for key, value in self.consolidations.items() if value.get("run_id") == run_id}
                if before != current:
                    consolidation_conflicts.append(run_id)
            if conflicts or source_conflicts or run_conflicts or consolidation_conflicts or family_conflicts:
                raise GhostConflict(
                    f"Stale memory revisions: {conflicts}. Stale source meanings: {source_conflicts}. "
                    f"Stale run receipts: {run_conflicts}. "
                    f"Stale consolidation receipts: {consolidation_conflicts}. Stale record families: {family_conflicts}."
                )
            allowed_ids = set(batch._snapshot.revisions) | set(batch._new)
            for record in (*batch._new.values(), *batch._replacements.values()):
                check_references(record, allowed_ids)
            if batch._gwt is not None:
                if batch.tick_id in self.gwt_turns:
                    raise GhostConflict(f"GWT tick {batch.tick_id} is already committed.")
                check_references(batch._gwt, allowed_ids)
            if batch._cycle is not None:
                if any(cycle.tick_id == batch.tick_id for cycle in self.states):
                    raise GhostConflict(f"Cycle tick {batch.tick_id} is already committed.")
                check_references(batch._cycle, allowed_ids)

            self._ensure_history()
            assert self.causal_history is not None
            subtick = batch.assign_subtick(self._subticks)
            for record in batch._new.values():
                if record.supersedes_id is not None:
                    merge_alt_text(record.metadata, self.get_knoxel_by_id(record.supersedes_id).metadata)
                if MEDIA_KEY in record.metadata and self._model_captions:
                    self._retain_caption(record)
            records = {key: self._all_knoxels[key] for key in batch._lifecycle if key not in batch._new}
            records.update({key: record for key, record in batch._new.items() if not record.tombstone})
            lifecycle_ids: list[int] = []
            for key, fields in batch._lifecycle.items():
                lifecycle_ids.append(key)
                record = records[key].copy_for_edit()
                record.metadata = {**record.metadata, **deepcopy(fields)}
                records[key] = record
            cycles = self.states if batch._cycle is None else [*self.states, batch._cycle]
            revisions = dict(self.revisions)
            # Successors have distinct IDs. Lifecycle overlays keep the ID but
            # advance its revision, so exact execution guards detect new status.
            for record_id in set(batch._new) | set(batch._replacements) | set(batch._lifecycle):
                revisions[record_id] = revisions.get(record_id, 0) + 1
            receipt = CommitReceipt(commit_id=batch.commit_id, added_ids=tuple(batch._new),
                                    updated_ids=tuple(batch._superseded), tick_id=batch.tick_id)
            gwt = dict(self.gwt_turns)
            if batch._gwt is not None:
                gwt[batch.tick_id] = batch._gwt
            # Everything this commit read, plus every visible record it cites,
            # becomes a causal input of the transaction. A record created in
            # this same batch is an output, not an input.
            inputs = set(batch._input_ids) | set(expected_revisions) | set(batch._superseded)
            for record in batch._new.values():
                inputs.update(referenced_ids(record) - set(batch._new))
            if batch._gwt is not None:
                inputs.update(referenced_ids(batch._gwt) - set(batch._new))
                inputs.update(set(batch._gwt.stimulus_ids) - set(batch._new))
            if batch._cycle is not None:
                inputs.update(referenced_ids(batch._cycle) - set(batch._new))
            inputs.difference_update(batch._new)
            producers = self.causal_history.producers()
            missing = inputs - set(self._visible_history) - set(self._all_knoxels)
            if missing:
                raise ValueError(f"Causal inputs are outside the live view: {sorted(missing)}")
            if not batch._input_commits.issubset(self._live_transactions):
                raise ValueError("A transaction dependency is outside the live view.")
            # Delivered speech is witnessed by its acknowledgement. Other
            # outputs normally depend on the generation inputs. If recovery
            # discarded those inputs, reading a retained observation must
            # never pull the abandoned branch back into accepted history.
            observed_publications: dict[str, str] = {}  # pm-lint: allow PM004 -- acknowledgement commit IDs by publication commit ID
            for item in self.causal_history.published_replies():
                if item.acknowledgement_commit_id in self._live_transactions:
                    observed_publications[item.publication_commit_id] = item.acknowledgement_commit_id
                    producers[item.reply_id] = item.acknowledgement_commit_id
                    publication = self.causal_history.transactions[item.publication_commit_id]
                    if ((publication.authority is not None and publication.authority not in self._live_transactions)
                            or any(key not in self._live_transactions for key in publication.dependencies)):
                        for record_id in publication.created_ids:
                            producers[record_id] = item.acknowledgement_commit_id
            dependencies = {producers[key] for key in inputs if key in producers}
            dependencies.update(observed_publications.get(key, key) for key in batch._input_commits)
            authority = producers.get(batch._authority)
            baseline_authority = batch._authority in self.causal_history.baseline_ids
            if batch._authority is not None and authority is None and not baseline_authority:
                raise ValueError("An action authority must have a recorded transaction.")
            if batch._recovery_root:
                if (batch._gwt is not None or batch._cycle is not None or batch._superseded
                        or batch._replacements or batch._lifecycle or batch._runs or batch._consolidations
                        or any(record.tombstone for record in batch._new.values())):
                    raise ValueError("A recovery root must only append input or control records.")
                accepted_dependencies = self.causal_history.accepted()
                unaccepted = dependencies - accepted_dependencies
                if authority is not None and authority not in accepted_dependencies:
                    unaccepted.add(authority)
                if unaccepted:
                    raise ValueError(f"Recovery root depends on unaccepted transactions: {sorted(unaccepted)}")
            transaction_id = batch.commit_id
            if transaction_id in self.causal_history.transactions:
                transaction_id = f"{transaction_id}:branch:{uuid4().hex}"
            transaction = Transaction(
                commit_id=transaction_id, thread_name=batch.thread_name, sequence=max((item.sequence for item in self.causal_history.transactions.values()), default=0) + 1,
                subtick=subtick,
                input_ids=tuple(sorted(inputs)), dependencies=tuple(sorted(dependencies)),
                created_ids=tuple(batch._new), superseded_ids=tuple(batch._superseded),
                tombstone_ids=tuple(key for key, record in batch._new.items() if record.tombstone),
                lifecycle=deepcopy(batch._lifecycle), runs=deepcopy(batch._runs),
                consolidations=deepcopy(batch._consolidations), tick_id=batch.tick_id,
                main=batch._gwt is not None and batch._gwt.slot_id == "main", recovery_root=batch._recovery_root,
                authority=authority,
                authority_record_id=batch._authority, baseline_authority=baseline_authority,
                manifest={**batch._manifest, "gwt": batch._gwt is not None, "logical_commit_id": batch.commit_id})
            history = self.causal_history.model_copy(update={
                "transactions": {**self.causal_history.transactions, transaction_id: transaction}})
            raw_cycles = self._raw_cycles if batch._cycle is None else [*self._raw_cycles, batch._cycle]
            raw_gwt = dict(self._raw_gwt)
            if batch._gwt is not None:
                raw_gwt[batch.tick_id] = batch._gwt
            raw_commits = {**self._raw_commits, transaction_id: receipt.model_copy(update={"commit_id": transaction_id})}
            # Persist before publishing any live heads.
            batch.check_cancelled()
            if self.checkpoint is not None:
                if self.embedding_index.path != self.checkpoint or self._baseline_needs_save or self._restart_commit_id is not None:
                    self.save()
                published_inputs: set[str] = set()
                if batch.commit_id.startswith("public-ack:") and authority is not None:
                    publication = history.transactions[authority]
                    for key, fields in publication.lifecycle.items():
                        if fields.get("exchange_status") == "resolved" and producers.get(key) in self._pending_input_roots:
                            published_inputs.add(producers[key])
                append_commit(self.checkpoint, transaction, raw_commits[transaction_id], list(batch._new.values()),
                              revisions, batch._cycle, batch._gwt, self.current_knoxel_id,
                              max(self.current_tick_id, batch.tick_id), self._reserved_tick_id, published_inputs)
                for created in batch._new.values():
                    if created.embedding:
                        created.use_stored_embedding(created.embedding_model)
                self._pending_input_roots.difference_update(published_inputs)
                if transaction.recovery_root and transaction.manifest.get("kind") in {"stimulus_delivery", "input_triage"}:
                    self._pending_input_roots.add(transaction_id)
            for record_id in batch._superseded:
                self.embedding_index.remove(record_id)
                self._deindex_knoxel(self._all_knoxels[record_id])
                if isinstance(self._all_knoxels, RecordMembership):
                    del self._all_knoxels.members[record_id]
                else:
                    del self._all_knoxels[record_id]
            for record_id in set(batch._new) | set(batch._lifecycle):
                if record_id not in records:
                    continue
                record = records[record_id]
                freeze_record(record)
                previous = self._all_knoxels.get(record_id)
                if previous is not None:
                    self._deindex_knoxel(previous)
                record._owner = self
                if isinstance(self._all_knoxels, RecordMembership):
                    overlay = self._visible_history.members[record_id].lifecycle if record_id in self._visible_history else {}
                    member = StoredRecord(record_id, {**overlay, **batch._lifecycle.get(record_id, {})}, record)
                    self._all_knoxels.members[record_id] = member
                    self._visible_history.members[record_id] = member
                else:
                    self._all_knoxels[record_id] = record
                self._index_knoxel(record)
                if self.embedding_index.path is None:
                    self.embedding_index.update(record)
            self.states = cycles
            self.current_tick_id = max(self.current_tick_id, batch.tick_id)
            self.revisions = revisions
            self.gwt_turns = gwt
            self.applied_commits = {**self.applied_commits, batch.commit_id: receipt}
            self.managed_runs = {**self.managed_runs, **batch._runs}
            self.consolidations = {**self.consolidations, **batch._consolidations}
            self.causal_history = history
            if isinstance(self._history, RecordMembership):
                for key, record in batch._new.items():
                    self._history.members[key] = StoredRecord(key, {}, record)
                    self._visible_history.members.setdefault(key, self._history.members[key])
            else:
                self._history.update(batch._new)
            self._raw_gwt = raw_gwt
            self._raw_cycles = raw_cycles
            self._raw_commits = raw_commits
            self._live_transactions.add(transaction_id)
            self._subticks.observe(transaction)
            for record_id in transaction.created_ids:
                self._producer_sequences[record_id] = transaction.sequence
            if lifecycle_ids:
                # Older snapshots keep their exact delivery boundary.
                self._lifecycle_sequences = self._lifecycle_sequences.copy()
                for record_id in lifecycle_ids:
                    self._lifecycle_sequences[record_id] = transaction.sequence
            if not isinstance(self._visible_history, RecordMembership):
                self._visible_history = {**self._visible_history, **batch._new, **{key: records[key] for key in batch._lifecycle}}
            self.applied_commits = {**self.applied_commits, batch.commit_id: receipt}
            batch._closed = True
            self.embedding_index.visual.enqueue(records[key] for key in receipt.added_ids if key in records)
            import logging
            logging.getLogger(__name__).debug("Memory commit id=%s tick=%s added=%s updated=%s", receipt.commit_id,
                                              receipt.tick_id, len(receipt.added_ids), len(receipt.updated_ids))
            return receipt

    def _retain_caption(self, record: RecordBase) -> None:
        """Only reuse model descriptions of identical bytes. Keep the new frame's provenance."""
        media = metadata_media(record.metadata)
        changed = False
        for image in media.images:
            caption = self._model_captions.get(image.sha256)
            if caption and not image.alt_text:
                image.alt_text = caption
                image.alt_text_source = "model"
                changed = True
        if changed:
            record.metadata[MEDIA_KEY] = media.model_dump(mode="json")  # pm-lint: allow PM007 -- persisted media document

    def find_image(self, image_id: str) -> RecordImage | None:
        """Return the image with this id from the newest accepted record that holds it.

        Image ids are content addressed, so every record that holds the id
        holds the same bytes. The newest record has the newest alt text.
        Returns None when no accepted record holds the image.
        """
        with self.lock:
            for record_id in sorted(self._all_knoxels, reverse=True):
                metadata = self._all_knoxels[record_id].metadata
                if MEDIA_KEY not in metadata:
                    continue
                for image in metadata_media(metadata).images:
                    if image.id == image_id:
                        if image.sha256 and image.alt_text and image.alt_text_source == "model":
                            self._model_captions[image.sha256] = image.alt_text
                        return image
        return None

    def _finish_parked(self, batch: WriteBatch, invocation_id: str) -> None:
        """Append a completion receipt in the same transaction as the workflow result."""
        with self.lock:
            if batch.commit_id in self.applied_commits:
                return
            completed = {item.metadata.get("finished_invocation_id") for item in self._all_knoxels.values()
                         if isinstance(item, ModuleOutput)}
            if invocation_id in completed:
                return
            parked = [item for item in self._all_knoxels.values() if isinstance(item, ModuleOutput)
                      and item.metadata.get("parked_module", {}).get("run_id") == invocation_id]
            if not parked:
                return
            batch.create(ModuleOutput(content="The parked workflow reached a terminal outcome.",
                source_module=parked[-1].source_module, predecessor_output_ids=[item.id for item in parked],
                metadata={"finished_invocation_id": invocation_id, "memory_kind": "runtime_receipt"}))
            if batch._authority is None:
                batch.depend_on([item.id for item in parked], authority=parked[-1].id)

    def annotate_alt_text(self, image_id: str, alt_text: str, source: str, *, checkpoint: bool = True) -> list[int]:
        """Store an alt text in every accepted record that holds the image, and save.

        The alt text is a derived description, like an embedding: it does not
        change what the record says. The write therefore keeps the record
        revisions, so open write batches that read these records stay valid.
        Their later replacements keep this alt text (see ``commit``). An
        image that already has an alt text keeps it. A publication already
        holding the Ghost lock can include the change in its own checkpoint.
        """
        changed = []
        with self.lock:
            for record_id, record in self._all_knoxels.items():
                if MEDIA_KEY not in record.metadata:
                    continue
                media = metadata_media(record.metadata)
                hit = False
                for image in media.images:
                    if image.id == image_id and not image.alt_text:
                        image.alt_text, image.alt_text_source = alt_text, source
                        if source == "model" and image.sha256:
                            self._model_captions[image.sha256] = alt_text
                        hit = True
                if hit:
                    object.__setattr__(record, "metadata", {**record.metadata, MEDIA_KEY: media.model_dump(mode="json")})
                    freeze_record(record)
                    if isinstance(self._history, RecordMembership):
                        with closing(open_ghost_database(self._history.path)) as db, db:
                            payload, = db.execute("select payload from knoxels where id=?", (record_id,)).fetchone()
                            data = json.loads(payload)
                            for image_row in data["data"]["metadata"][MEDIA_KEY]["images"]:
                                if image_row["id"] == image_id:
                                    image_row.update(alt_text=alt_text, alt_text_source=source)
                            db.execute("update knoxels set payload=? where id=?", (json.dumps(data), record_id))
                    changed.append(record_id)
            if changed and checkpoint and self.checkpoint is not None:
                self.save()
        return changed

    def store_knoxel(self, knoxel: RecordBase) -> RecordBase:
        """Commit one trusted host input through the same batch boundary.

        The commit stays provisional: it is neither a main cycle nor a recovery
        root, so the accepted view admits it only when a later main cycle
        depends on it. A caller that must retain it without that dependency
        marks its own batch with ``preserve_on_recovery``.
        """
        batch = self.begin_batch(uuid4().hex)
        record = batch.create(knoxel)
        self.commit(batch)
        return self.get_knoxel_by_id(record.id)

    def source_matches(self, dependency: SourceDependency) -> bool:
        """Compare one inspected source to its current meaning under the commit lock."""
        with self.lock:
            key = dependency.record_id
            current = self._all_knoxels.get(key)
            if current is None:
                if dependency.current_head:
                    return False
                current = self._visible_history.get(key)
            return current is not None and dependency.matches(current)

    def get_knoxel_by_id(self, knoxel_id: int) -> RecordBase | None:
        """Return a live head or an exact historical record, and guard the read."""
        with self.lock:
            record = self._all_knoxels.get(knoxel_id) or self._visible_history.get(knoxel_id)
            if record is not None:
                self._observe_records([record])
            return record

    def add_knoxel(self, knoxel: RecordBase, generate_embedding: bool = True) -> RecordBase:
        raise NotImplementedError("Use store_knoxel or GhostWriteBatch.create to add memory.")

    def replace_knoxel(self, knoxel: RecordBase) -> RecordBase:
        raise NotImplementedError("Use GhostWriteBatch.replace to update memory.")

    def create_bash_environment(self, mode: str = "read",
                                visible_ids: Iterable[int] | None = None) -> MemoryBashTarget:
        """Expose this store's grant as a read-only virtual shell environment."""
        from pm.memory.bash_view import MemoryBashTarget
        return MemoryBashTarget(self, mode=mode, visible_ids=visible_ids)
