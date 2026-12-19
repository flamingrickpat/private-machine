"""Run fixed incoming messages through a real participant and capture branch points."""
from __future__ import annotations

import argparse
from contextlib import closing
from datetime import datetime
from pathlib import Path
from queue import Empty
from shutil import copyfile
import sqlite3
from threading import Event
from time import monotonic
from typing import Literal

from pydantic import BaseModel, JsonValue

from pm.app.character_home import CharacterHome
from pm.host.durable_files import atomic_json
from pm.memory.checkpoint import copy_database
from simulation.client import PMProcess


class ScriptMessage(BaseModel):
    kind: Literal["actor"]
    speaker: str
    content: str
    timestamp: datetime
    delivery_id: str


class PublicReply(BaseModel):
    speaker: str
    content: str
    timestamp: datetime
    correlation_id: str
    output_id: int


class PublicTurn(BaseModel):
    message: ScriptMessage
    reply: PublicReply | None
    elapsed_seconds: float
    last_call_before_input: int
    last_call_at_reply: int


class SourceRun(BaseModel):
    timeline: list[TimelineEntry]


class TimelineEntry(BaseModel):
    kind: str
    speaker: str
    content: str
    timestamp: datetime
    delivery_id: str | None = None

    def script_message(self) -> ScriptMessage:
        if self.kind != "actor" or self.delivery_id is None:
            raise ValueError("An actor message requires a delivery ID.")
        return ScriptMessage(kind="actor", speaker=self.speaker, content=self.content,
                             timestamp=self.timestamp, delivery_id=self.delivery_id)


class SnapshotResponse(BaseModel):
    path: Path


class SnapshotClock(BaseModel):
    now: datetime


class SnapshotReceipt(BaseModel):
    clock: SnapshotClock
    output_cursor: str = "0"


class DeliveryStatus(BaseModel):
    accepted: bool


class SendReceipt(BaseModel):
    stimulus_id: str


class ParticipantStatus(BaseModel):
    idle: bool
    clock: datetime
    next_due: datetime | None = None


def copy_character(source: CharacterHome, database: Path, destination: Path, clock: Path) -> CharacterHome:
    target = CharacterHome(destination)
    (target.root / "runtime").mkdir(parents=True)
    copyfile(source.character_yaml, target.character_yaml)
    copyfile(source.personality_json, target.personality_json)
    copy_database(database, target.ghost_db)
    copyfile(clock, target.root / "runtime" / "clock.json")
    return target


def latest_model_call(database: Path) -> int:
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True, timeout=30)) as db:
        if not db.execute("SELECT 1 FROM sqlite_master WHERE name='model_call_instances'").fetchone():
            return 0
        number, = db.execute("SELECT coalesce(max(rowid),0) FROM model_call_instances").fetchone()
        return number


class PublicReplay:
    """A local ghost clone, driven via the same speech and clock API as simulation."""

    def __init__(self, process: PMProcess, stop: Event, deadline: float) -> None:
        self.process = process
        self.stop = stop
        self.deadline = deadline
        self.database = CharacterHome(process.home).ghost_db

    def advance(self, instant: datetime) -> None:
        """Visit timer deadlines while polling for settled work from the controller."""
        state = self.wait_until_idle()
        if state.clock > instant:
            raise ValueError(f"Replay input at {instant} predates the participant clock {state.clock}.")
        while state.clock < instant:
            following = instant
            if state.next_due is not None and state.clock < state.next_due < instant:
                following = state.next_due
            body: dict[str, JsonValue] = {"to": following.isoformat()}  # pm-lint: allow PM004 -- control HTTP wire
            self.process.post("/control/advance-step", body)  # pm-lint: allow PM005 -- participant HTTP request
            state = self.wait_until_idle()

    def wait_until_idle(self) -> ParticipantStatus:
        quiet_since: float | None = None
        while not self.stop.is_set() and monotonic() < self.deadline:
            state = ParticipantStatus.model_validate(self.process.state())
            if state.idle:
                quiet_since = quiet_since or monotonic()
                if monotonic() - quiet_since > .25:
                    return state
            else:
                quiet_since = None
            self.stop.wait(.1)
        raise TimeoutError(f"Participant {self.process.id} never settled. Evidence: {self.process.home}")

    def send(self, message: ScriptMessage) -> PublicTurn:
        reply: PublicReply | None = None
        self.advance(message.timestamp)
        before = latest_model_call(self.database)
        started = monotonic()
        wire: dict[str, JsonValue] = {"text": message.content, "speaker": message.speaker,  # pm-lint: allow PM004 -- control HTTP wire
                                      "delivery_id": message.delivery_id}
        receipt = SendReceipt.model_validate(self.process.post("/control/send", wire))  # pm-lint: allow PM005 -- participant HTTP request
        quiet_since: float | None = None
        while not self.stop.is_set() and monotonic() < self.deadline:
            try:
                event = PublicReply.model_validate(self.process.events.get(timeout=.25))
            except Empty:
                if ParticipantStatus.model_validate(self.process.state()).idle:
                    quiet_since = quiet_since or monotonic()
                    if monotonic() - quiet_since > 1:
                        delivery_wire: dict[str, JsonValue] = {"delivery_id": message.delivery_id}  # pm-lint: allow PM004 -- control HTTP wire
                        delivery = DeliveryStatus.model_validate(self.process.post("/control/delivery", delivery_wire))  # pm-lint: allow PM005 -- participant HTTP request
                        if delivery.accepted:
                            break
                else:
                    quiet_since = None
                continue
            if event.correlation_id == receipt.stimulus_id:
                reply = event
                break
        else:
            raise TimeoutError(f"Waiting for committed speech or a settled delivery: {message.delivery_id}")
        return PublicTurn(message=message, reply=reply, elapsed_seconds=monotonic() - started,
                          last_call_before_input=before, last_call_at_reply=latest_model_call(self.database))


def capture(source_run: Path, destination: Path, config: Path, limit: int, max_minutes: float) -> None:
    script = SourceRun.model_validate_json((source_run / "state.json").read_bytes())
    messages = [entry.script_message() for entry in script.timeline if entry.kind == "actor"][:limit]
    source = CharacterHome(source_run / "participants" / "primary")
    initial = source.root / "runtime" / "snapshots" / "initial.db"
    if not messages or not initial.is_file():
        raise ValueError("The simulation needs recorded actor inputs and an initial checkpoint.")
    clock_path = initial.with_suffix(".json")
    clock = SnapshotReceipt.model_validate_json(clock_path.read_bytes())
    anchor = copy_character(source, initial, destination / "anchor", clock_path)
    process = PMProcess("anchor", anchor.root, str(config), destination / "anchor-endpoint.json")
    replay = PublicReplay(process, Event(), monotonic() + 60 * max_minutes)
    try:
        process.launch(clock.clock.now.isoformat())
        process.listen(clock.output_cursor)
        for index, message in enumerate(messages, 1):
            replay.advance(message.timestamp)
            snapshot_wire: dict[str, JsonValue] = {"name": f"case-{index:02}"}  # pm-lint: allow PM004 -- control HTTP wire
            snapshot = SnapshotResponse.model_validate(process.post("/control/snapshot", snapshot_wire))  # pm-lint: allow PM005 -- participant HTTP request
            payload = destination / f"case-{index:02}.json"
            payload.write_text(message.model_dump_json(indent=2), encoding="utf-8")  # pm-lint: allow PM007 -- replay input receipt
            print(f"Captured start state for input {index}: {snapshot.path}", flush=True)
            outcome = replay.send(message)
            atomic_json(destination / f"anchor-{index:02}.json", outcome.model_dump(mode="json"))  # pm-lint: allow PM007 -- replay outcome receipt
    finally:
        process.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--minutes", type=float, default=150)
    cli = parser.parse_args()
    capture(cli.source.resolve(strict=True), cli.destination.resolve(), cli.config.resolve(strict=True), cli.limit, cli.minutes)


if __name__ == "__main__":
    main()
