"""Reconstruct the read grant for one evaluation from a read-only checkpoint.

A compiler build limits memory to records created before that build. If the
compiler persisted a read grant, only its verified sources are eligible. An
output cannot authorize evidence for its own review. The accepted ledger
supplies immutable record bodies,
including predecessors later superseded. No live lifecycle overlay, vector index
or handle back to the full character store crosses into the guest.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Set
from contextlib import closing
from dataclasses import dataclass, field
from datetime import datetime
from hashlib import sha256
from pathlib import Path
import sqlite3
from types import MappingProxyType
from typing import Self

from pydantic import BaseModel

from pm.context_render.compiler.records import CommittedRecordKey, GrantedRecord, ReadGrant
from pm.context_render.compiler_trace import TraceStore
from pm.memory.bash_view import MemoryBashEnvironment
from pm.memory.causal import CausalHistory, Transaction
from pm.memory.dependencies import source_fingerprint
from pm.memory.references import referenced_ids
from pm.memory.retrieval import utc_time
from pm.memory.snapshot import Snapshot
from pm.memory.yaml_codec import RecordPayload
from pm.records.base import RecordBase, RecordScope
from pm.records.global_workspace import GwtTurnRecord
from pm.records.immutable import freeze_record  # pyright: ignore[reportUnknownVariableType] -- untyped PM freeze boundary
from simulation.studies.contracts import StudyCase
from simulation.studies.targets import StudyAgent


class Cutoff(BaseModel, frozen=True):
    source: str
    before: datetime | None = None
    feature_id: int | None = None
    grant: ReadGrant | None = None


def original_cutoff(
    db: sqlite3.Connection, archive: TraceStore, case: StudyCase, agent: StudyAgent, accepted: set[int]
) -> Cutoff:
    """Verify the original request. A simulated world clock cannot date a wall-clock memory write."""
    if case.packet is not None:
        return Cutoff(source="standalone packet without a verified memory boundary")
    if agent == StudyAgent.History:
        question = int(case.key)
        if question in accepted:
            row = db.execute(
                """SELECT payload ->> '$.data.timestamp_creation' FROM knoxels
                WHERE id=? AND subtype='Dialogue' AND payload ->> '$.__type__'='Feature'""",
                (question,),
            ).fetchone()
            if row and row[0]:
                return Cutoff(source="history question", before=utc_time(row[0]), feature_id=question)
        return Cutoff(source="no dated history question")
    build = db.execute(
        """SELECT created_utc,digest FROM compiler_builds
        WHERE build_id=? AND prompt_id=?""",
        (case.key, agent.value),
    ).fetchone()
    if not build or not build[0]:
        return Cutoff(source="no matching dated build")
    # Load through the same read transaction as the memory ledger. Never use
    # a repair, offline replay or output receipt to extend the original window.
    saved = archive.restore_build(db, build[1])
    if saved.built.build_id != case.key or saved.plan.contract.prompt_id != agent.value:
        raise ValueError(f"Original compiler receipt does not match {agent.value} case {case.key}.")
    if saved.built.parent_build_id is not None or saved.plan.binding.offline_experiment:
        return Cutoff(source="no original input build")
    if saved.snapshot.snapshot_id != saved.built.snapshot_id:
        raise ValueError(f"Original snapshot changed for build {case.key}.")
    saved.snapshot.validate_read_grant(saved.plan.contract)
    grant = saved.snapshot.grant
    source = "original compiler build and read grant" if grant is not None else "original compiler build"
    return Cutoff(source=source, before=utc_time(build[0]), grant=grant)


def visible_turn(turn: GwtTurnRecord, before: datetime, records: Set[int]) -> bool:
    """Reject undated broadcasts and summaries containing references beyond the same grant."""
    if "timestamp" not in turn.model_fields_set or utc_time(turn.timestamp) >= before or not turn.knoxel_ids:
        return False
    ids = set(turn.knoxel_ids) | set(turn.stimulus_ids)
    ids.update(key for key in (turn.decision_id, turn.experience_id) if key is not None)
    for change in turn.shard_changes:
        ids.update(change.kept_ids)
        ids.update(change.tail_ids)
        ids.update(item.record_id for item in change.entered)
        ids.update(item.structure_id for item in change.entered if item.structure_id is not None)
        ids.update(item.record_id for item in change.left)
    ids.update(turn.trace.echo_ids)
    ids.update(turn.trace.percept_ids)
    ids.update(turn.trace.structure_ids)
    ids.update(turn.trace.causal_percept_ids)
    return ids.issubset(records)


@dataclass(slots=True)
class Projection:
    """Keep record and broadcast grants identical for MCP and the virtual files."""

    records: dict[int, RecordBase] = field(default_factory=dict[int, RecordBase])  # pm-lint: allow PM004 -- visible knoxels by ID
    turns: dict[int, GwtTurnRecord] = field(default_factory=dict[int, GwtTurnRecord])  # pm-lint: allow PM004 -- visible broadcasts by tick

    def remove_unavailable(self, removed: set[int]) -> None:
        """A derived record cannot disclose a hidden source via its stored text."""
        for key in removed:
            self.records.pop(key, None)
        dependents: dict[int, set[int]] = {}  # pm-lint: allow PM004 -- source ID to dependent knoxel IDs
        unavailable: deque[int] = deque()
        for key, record in self.records.items():
            for source in referenced_ids(record):
                # The predecessor is deliberately absent from the head view.
                if source == record.supersedes_id:
                    continue
                if source not in self.records:
                    unavailable.append(key)
                    break
                dependents.setdefault(source, set()).add(key)
        while unavailable:
            hidden = unavailable.popleft()
            if self.records.pop(hidden, None) is not None:
                unavailable.extend(dependents.get(hidden, ()))

    def as_snapshot(self) -> Snapshot:
        revisions = dict.fromkeys(self.records, 1)
        return Snapshot(MappingProxyType(self.records), self.turns, revisions)  # pm-lint: allow PM005 -- revision-one grant by knoxel ID


@dataclass(frozen=True, slots=True)
class HistoricalView:
    """One case's immutable memory membership, shared by virtual files and scoped MCP."""

    snapshot: Snapshot
    cutoff: Cutoff
    digest: str

    @classmethod
    def open(cls, database: Path, case: StudyCase, agent: StudyAgent) -> Self:
        digest = sha256(f"guest-v3/{agent.value}/{case.key}".encode())
        projection = Projection()
        if agent in (StudyAgent.Actor, StudyAgent.Draft, StudyAgent.Stage):
            return cls(projection.as_snapshot(), Cutoff(source="participant or controller packet"), digest.hexdigest())
        with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            db.execute("BEGIN")
            header = db.execute("SELECT json_extract(state,'$.causal_history') FROM character").fetchone()
            if not header or not header[0]:
                return cls(projection.as_snapshot(), Cutoff(source="missing accepted ledger"), digest.hexdigest())
            history = CausalHistory.model_validate_json(header[0])
            for key, body in db.execute("SELECT id,causal FROM commits WHERE causal IS NOT NULL ORDER BY rowid"):
                history.transactions[key] = Transaction.model_validate_json(body)
            overlays = dict(
                db.execute("""SELECT CAST(l.key AS INTEGER),count(*)
                FROM commits, json_each(causal,'$.lifecycle') l GROUP BY l.key""")
            )
            membership = history.record_membership(history.accepted())
            accepted = set(membership.record_ids)
            archive = TraceStore(database, read_only=True)
            cutoff = original_cutoff(db, archive, case, agent, accepted)
            if cutoff.feature_id is not None:
                anchor = db.execute("SELECT revision FROM knoxels WHERE id=?", (cutoff.feature_id,)).fetchone()
                if not anchor or anchor[0] != 1 + overlays.get(cutoff.feature_id, 0):
                    cutoff = Cutoff(source="unverified cutoff feature revision")
            digest.update(cutoff.model_dump_json().encode())  # pm-lint: allow PM007 -- exact historical boundary digest
            if cutoff.before is None:
                return cls(projection.as_snapshot(), cutoff, digest.hexdigest())
            granted: dict[int, GrantedRecord] = {}  # pm-lint: allow PM004 -- authorized source revision by knoxel ID
            if cutoff.grant is not None:
                for source in cutoff.grant.records:
                    if isinstance(source.key, CommittedRecordKey) and source.key.ghost_id == cutoff.grant.ghost_id:
                        granted[source.key.record_id] = source
                # An explicit empty grant is different from an older capture with no grant.
                accepted.intersection_update(granted.keys())
            fingerprints: dict[int, bytes] = {}  # pm-lint: allow PM004 -- immutable record fingerprints by ID
            removed: set[int] = set()
            for key, body, revision in db.execute("SELECT id,payload,revision FROM knoxels ORDER BY id"):
                if key not in accepted:
                    continue
                record = RecordPayload.model_validate_json(body).root
                if record.id != key or revision < 1:
                    raise ValueError(f"Inconsistent guest record identity or revision at {key}.")
                # The immutable body is revision one. Each later revision must
                # be accounted for by a separate lifecycle receipt. Do not copy
                # those receipts or their present-day revision count to the guest.
                if revision != 1 + overlays.get(key, 0):
                    continue
                if (
                    "timestamp_creation" not in record.model_fields_set
                    or record.scope != RecordScope()
                    or utc_time(record.timestamp_creation) >= cutoff.before
                ):
                    continue
                if cutoff.grant is not None:
                    source = granted[key]
                    if (source.revision > revision or source.scope != record.scope
                            or source.fingerprint != source_fingerprint(record)):
                        continue
                if record.supersedes_id is not None:
                    removed.add(record.supersedes_id)
                if record.tombstone:
                    continue
                freeze_record(record)
                projection.records[key] = record
                fingerprints[key] = sha256(body.encode()).digest()
            projection.remove_unavailable(removed)
            for key in projection.records:
                digest.update(f"{key}/1/".encode())
                digest.update(fingerprints[key])
            for tick, body in db.execute("SELECT tick,payload FROM workspace ORDER BY tick"):
                if tick in membership.ticks:
                    turn = GwtTurnRecord.model_validate_json(body)
                    if turn.tick_id == tick and visible_turn(turn, cutoff.before, projection.records.keys()):
                        projection.turns[tick] = turn
                        digest.update(sha256(body.encode()).digest())
        return cls(projection.as_snapshot(), cutoff, digest.hexdigest())

    @property
    def summary(self) -> str:
        if self.cutoff.before is None:
            return f"Packet evidence only ({self.cutoff.source}). No character memory is available."
        latest = sorted(self.snapshot.gwt_turns)[-4:]
        return (
            f"Frozen in-world memory strictly before {self.cutoff.before.isoformat()} "
            f"({self.cutoff.source}). {len(self.snapshot.all_knoxels)} records. "
            "Use ghost_ghost_search(query), ghost_ghost_get(knoxel_id), ghost_ghost_gwt(tick_id), "
            "ghost_ghost_sources(knoxel_id), ghost_ghost_neighbors(knoxel_id), "
            "or read /work/ghost/index.yaml, /work/ghost/knoxels/<id>.yaml and /work/ghost/gwt/<tick>.yaml. "
            f"Recent available workspace ticks: {latest}. File contents are rendered evidence."
        )

    def visible(self, record_id: int) -> bool:
        return record_id in self.snapshot.all_knoxels

    def environment(self) -> MemoryBashEnvironment:
        return MemoryBashEnvironment(
            self.snapshot.all_knoxels, self.snapshot.gwt_turns, "read", ghost_view=self.snapshot
        )
