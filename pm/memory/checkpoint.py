"""SQLite character data and atomic causal receipts.

Invalid external snapshots fail validation. Filesystem errors propagate to
the debugger. This module does not retry a failed commit or publish memory.
"""
from __future__ import annotations

import json
import base64
import sqlite3
from contextlib import closing
from tempfile import TemporaryDirectory

import numpy as np
from pm.memory.database import open_ghost_database
from pm.records.base import RecordBase
from pm.records.cycle_state import CycleState
from pm.memory.causal import Transaction
from pathlib import Path
from threading import Event
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from pm.records.global_workspace import GwtTurnRecord
from pm.records.cycle_state import CycleStateModel
from pm.memory.yaml_codec import ghost_state_from_dict, ghost_state_to_dict
from pm.memory.causal import CausalHistory
from pm.memory.snapshot import GhostCancelled


class CommitReceipt(BaseModel):
    """The durable result of one accepted commit.

    ``added_ids`` are the records the commit created and ``updated_ids`` the
    heads it superseded. A repeated commit ID returns its original receipt, so
    these fields must describe the accepted state, not the retry.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)
    commit_id: str
    added_ids: tuple[int, ...]
    updated_ids: tuple[int, ...]
    tick_id: int


class Checkpoint(BaseModel):
    """One complete save of an accepted store.

    ``schema_id`` selects the reader for a legacy file. The counters, revisions,
    workspace turns, receipts, and causal history are saved together, so a
    restored store cannot mix two revisions of accepted memory.
    """

    model_config = ConfigDict(extra="forbid")
    schema_id: Literal["pm.ghost-snapshot.v1", "pm.ghost-snapshot.v2"] = "pm.ghost-snapshot.v2"
    state: CycleStateModel
    current_knoxel_id: int
    current_tick_id: int
    reserved_tick_id: int
    revisions: dict[int, int]
    gwt_turns: dict[int, GwtTurnRecord]
    applied_commits: dict[str, CommitReceipt]
    managed_runs: dict[str, dict] = Field(default_factory=dict)
    consolidations: dict[str, dict] = Field(default_factory=dict)
    causal_history: CausalHistory | None = None

    @field_validator("state", mode="before")
    @classmethod
    def read_legacy_state(cls, value: CycleStateModel | dict) -> CycleStateModel:
        """Parse legacy JSON state once. Typed pickle state keeps its records."""
        return ghost_state_from_dict(value) if isinstance(value, dict) else value


class JsonCheckpointSerializer:
    """Keep the existing JSON format and encode it in one allocation."""

    def dumps(self, checkpoint: Checkpoint) -> bytes:
        """Return UTF-8 JSON. Non-finite numbers raise ValueError."""
        data = checkpoint.model_dump(mode="json", exclude={"state"})
        data["state"] = ghost_state_to_dict(checkpoint.state)
        return json.dumps(data, ensure_ascii=False, allow_nan=False).encode("utf-8")

    def loads(self, data: bytes) -> Checkpoint:
        """Validate UTF-8 checkpoint JSON without changing the stored schema."""
        return Checkpoint.model_validate_json(data)


JSON_SERIALIZER = JsonCheckpointSerializer()


_SCHEMA = """
create table if not exists character(id integer primary key check(id=1), state text not null);
create table if not exists threads(id integer primary key, name text unique not null);
insert or ignore into threads values (1,'main_cognition'),(2,'inner_thought');
create table if not exists knoxels(id integer primary key, payload text not null, embedding blob, revision integer not null, subtype text, feature_subtype text, thread_id integer not null default 1);
create table if not exists media(id text primary key, content blob not null);
create table if not exists commits(id text primary key, receipt text not null, causal text);
create table if not exists cycles(tick integer primary key, payload text not null);
create table if not exists workspace(tick integer primary key, payload text not null);
create table if not exists prompts(hash text primary key, request text not null, completion blob);
"""


def store_position(db: sqlite3.Connection, knoxel_id: int, tick_id: int, reserved_tick_id: int) -> None:
    """Save allocation counters in the caller's transaction, including on a legacy database."""
    db.execute("""create table if not exists character_position(
        id integer primary key check(id=1), current_knoxel_id integer not null,
        current_tick_id integer not null, reserved_tick_id integer not null, persona text)""")
    db.execute("""insert into character_position values (1,?,?,?,null) on conflict(id) do update set
        current_knoxel_id=excluded.current_knoxel_id, current_tick_id=excluded.current_tick_id,
        reserved_tick_id=excluded.reserved_tick_id""", (knoxel_id, tick_id, reserved_tick_id))


def store_record(db: sqlite3.Connection, record: RecordBase, revision: int) -> None:
    payload = record.as_payload(include_embedding=False)
    for image in payload["data"]["metadata"].get("media", {}).get("images", []):
        content = base64.b64decode(image.pop("data_b64"), validate=True)
        db.execute("insert or ignore into media values (?,?)", (image["id"], content))
    embedding = np.asarray(record.embedding, dtype="<f2").tobytes() if record.embedding else None
    db.execute("insert into knoxels(id,payload,embedding,revision,subtype,feature_subtype) values (?,?,?,?,?,?)",
               (record.id, json.dumps(payload, separators=(",", ":")), embedding, revision, record.subtype.value, payload["data"].get("feature_subtype")))


def copy_database(source: Path, destination: Path) -> None:
    """Publish a complete, independent SQLite backup, including prompts and image bytes."""
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as directory:
        candidate = Path(directory) / "character.db"
        with closing(open_ghost_database(source.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            with closing(open_ghost_database(candidate)) as target:
                db.backup(target)
        candidate.rename(destination)


def check_legacy_character(path: Path) -> None:
    if path.name == "ghost.db" and not path.exists():
        legacy = path.with_suffix(".pickle")
        if legacy.is_file():
            raise FileNotFoundError(
                f'Convert the existing character first: uv run python -m dev.tools.convert_pickle_character "{legacy}" "{path}"')


def write_checkpoint(path: Path, checkpoint: Checkpoint, cancel: Event | None = None) -> None:
    """Initialize a character or explicitly save derived caches in one database transaction."""
    if cancel is not None and cancel.is_set():
        raise GhostCancelled(f"Checkpoint write to {path} was cancelled before replacement.")
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        # Only publish the filename after the initial character is complete.
        with TemporaryDirectory(dir=path.parent) as directory:
            candidate = Path(directory) / "character.db"
            _write_character_contents(candidate, checkpoint, cancel)
            candidate.rename(path)
        return
    _write_character_contents(path, checkpoint, cancel)


def _write_character_contents(path: Path, checkpoint: Checkpoint, cancel: Event | None) -> None:
    with closing(open_ghost_database(path)) as db, db:
        db.executescript("begin immediate;\n" + _SCHEMA)
        store_position(db, checkpoint.current_knoxel_id, checkpoint.current_tick_id, checkpoint.reserved_tick_id)
        db.execute("update character_position set persona=null where id=1")
        header = checkpoint.model_dump(mode="json", exclude={"state","gwt_turns","revisions","applied_commits","causal_history"})
        header["state"] = checkpoint.state.model_dump(mode="json", exclude={"knoxels","cycles"})
        history = checkpoint.causal_history
        header["causal_history"] = history.model_dump(mode="json", exclude={"transactions"}) if history else None
        db.execute("insert or replace into character values (1,?)", (json.dumps(header),))
        for table in ("knoxels","workspace","cycles","commits"):
            db.execute(f"delete from {table}")
        for record in checkpoint.state.knoxels:
            store_record(db, record, checkpoint.revisions[record.id])
        for key, receipt in checkpoint.applied_commits.items():
            transaction = history.transactions.get(key) if history else None
            if transaction is not None:
                assign_thread(db, transaction)
            db.execute("insert into commits values (?,?,?)", (key, receipt.model_dump_json(), transaction.model_dump_json() if transaction else None))
        db.executemany("insert into cycles values (?,?)", ((cycle.tick_id, cycle.model_dump_json()) for cycle in checkpoint.state.cycles))
        db.executemany("insert into workspace values (?,?)", ((tick, turn.model_dump_json()) for tick, turn in checkpoint.gwt_turns.items()))
        if cancel is not None and cancel.is_set():
            raise GhostCancelled(f"Cancelled character save to {path}")


def assign_thread(db: sqlite3.Connection, transaction: Transaction) -> None:
    db.execute("insert or ignore into threads(name) values (?)", (transaction.thread_name,))
    db.executemany("update knoxels set thread_id=(select id from threads where name=?) where id=?",
                   ((transaction.thread_name, key) for key in transaction.created_ids))


def promote_input_roots(db: sqlite3.Connection, commit_ids: set[str]) -> None:
    db.executemany("update commits set causal=json_set(causal,'$.recovery_root',json('true')) where id=?",
                   ((key,) for key in commit_ids))


def append_commit(path: Path, transaction: Transaction, receipt: CommitReceipt, records: list[RecordBase],
                  revisions: dict[int, int], cycle: CycleState | None, workspace: GwtTurnRecord | None,
                  knoxel_id: int, tick_id: int, reserved_tick_id: int,
                  published_inputs: set[str]) -> None:
    """Persist all outputs before publishing this commit to readers."""
    with closing(open_ghost_database(path)) as db, db:
        for record in records:
            store_record(db, record, revisions[record.id])
        assign_thread(db, transaction)
        for key in transaction.lifecycle:
            db.execute("update knoxels set revision=? where id=?", (revisions[key], key))
        durable = transaction
        if transaction.recovery_root and transaction.manifest.get("kind") in {"stimulus_delivery", "input_triage"}:
            # These roots are available to live triage immediately. An unanswered input
            # becomes durable when a main cycle consumes it or an explicit save occurs.
            durable = transaction.model_copy(update={"recovery_root": False})
        db.execute("insert into commits values (?,?,?)", (transaction.commit_id, receipt.model_dump_json(), durable.model_dump_json()))
        promote_input_roots(db, published_inputs)
        if cycle is not None:
            db.execute("insert into cycles values (?,?)", (cycle.tick_id,cycle.model_dump_json()))
        if workspace is not None:
            db.execute("insert into workspace values (?,?)", (transaction.tick_id,workspace.model_dump_json()))
        store_position(db, knoxel_id, tick_id, reserved_tick_id)


def read_checkpoint(path: Path, *, include_records: bool = True) -> Checkpoint:
    """Read a consistent database snapshot and restore the original typed causal history."""
    with closing(open_ghost_database(path.resolve().as_uri()+"?mode=ro", uri=True)) as db:
        db.execute("begin")
        header = json.loads(db.execute("select state from character").fetchone()[0])
        if db.execute("select 1 from sqlite_master where type='table' and name='character_position'").fetchone():
            knoxel_id, tick_id, reserved_tick_id, persona = db.execute(
                "select current_knoxel_id,current_tick_id,reserved_tick_id,persona from character_position where id=1"
            ).fetchone()
            header["current_knoxel_id"] = knoxel_id
            header["current_tick_id"] = tick_id
            header["reserved_tick_id"] = reserved_tick_id
            if persona is not None:
                header["state"] = json.loads(persona)
        state = header["state"]
        state["knoxels"] = []
        revisions = {}
        for key, payload, embedding, revision in (db.execute("select id,payload,embedding,revision from knoxels order by id") if include_records else ()):
            record = json.loads(payload)
            for image in record["data"]["metadata"].get("media", {}).get("images", []):
                content, = db.execute("select content from media where id=?", (image["id"],)).fetchone()
                image["data_b64"] = base64.b64encode(content).decode("ascii")
            record["data"]["embedding"] = np.frombuffer(embedding,dtype="<f2").tolist() if embedding else []
            state["knoxels"].append(record)
            revisions[key] = revision
        header["revisions"] = revisions if include_records else dict(db.execute("select id,revision from knoxels"))
        state["cycles"] = [json.loads(row[0]) for row in db.execute("select payload from cycles order by tick")]
        header["gwt_turns"] = {tick:json.loads(payload) for tick,payload in db.execute("select tick,payload from workspace")}
        receipts = {}
        transactions = {}
        for key, receipt, causal in db.execute("select id,receipt,causal from commits order by rowid"):
            receipts[key] = json.loads(receipt)
            if causal:
                transactions[key] = Transaction.model_validate_json(causal)
        header["applied_commits"] = receipts
        if header["causal_history"] is not None:
            header["causal_history"]["transactions"] = transactions
        return Checkpoint.model_validate(header)
