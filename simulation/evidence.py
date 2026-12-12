"""Freeze readable runtime evidence beside each simulation attempt.

``capture_participant`` copies one participant's ghost, logs, and runtime folder
into the attempt. After each home has an optimizer archive, ``package_participant``
writes the browser's conversation, private activity, raw branch history, one package per
cycle, and the transaction ledger. The caller fences routing and drains runnable
work first, so the copy is a quiescent instant rather than a moving target.

Embeddings stay out of the readable packages. A failed attempt is captured too,
because its evidence is what explains the failure. The package overview is in
``simulation/__init__.py``.
"""
from __future__ import annotations

from pathlib import Path
import shutil

from pydantic import BaseModel, JsonValue

from pm.host.durable_files import atomic_json
from pm.introspection.record_packages import capture_records, capture_cycle, dump_package
from pm.memory.store import MemoryStore
from pm.memory.checkpoint import copy_database
from simulation.study_archive import ControllerHistory


def capture_participant(home: Path, destination: Path, history: ControllerHistory) -> None:
    """Copy the participant data without the private model configuration or abandoned requests."""
    destination.mkdir(parents=True, exist_ok=False)
    copy_database(home / "ghost.db", destination / "ghost.db")
    for name in ("character.yaml", "personality.json"):
        if (home / name).is_file():
            shutil.copyfile(home / name, destination / name)
    # The participant writes a YAML with resolved credentials to runtime/.
    # Replayable decisions are recopied separately, bounded to this branch.
    packets = ("story-request", "terminal-report-case")
    ignored = shutil.ignore_patterns("snapshots", "*.lock", "model-config.yaml*", ".env*", "*credential*",
                                     "story-request.json", "story-request.utc",
                                     "terminal-report-case.json", "terminal-report-case.utc")
    for name in ("logs", "runtime"):
        source = home / name
        if source.exists():
            shutil.copytree(source, destination / name, ignore=ignored)
    kernel = home / "runtime" / "kernel"
    for stem in packets:
        for path in kernel.glob(f"*/{stem}.json"):
            if not history.includes_packet(path):
                continue
            target = destination / path.relative_to(home)
            shutil.copy2(path, target)
            if path.with_suffix(".utc").is_file():
                shutil.copyfile(path.with_suffix(".utc"), target.with_suffix(".utc"))


class CycleEvidence(BaseModel):
    tick_id: int
    slot: str
    summary: str
    path: str


class ParticipantEvidence(BaseModel):
    home: str
    chat: str = "chat.json"
    activity: str = "activity.json"
    cycles: list[CycleEvidence]
    transactions: str = "transactions.json"
    checkpoint: str = "ghost.db"
    study_archive: str = "study-archive.json"
    raw_activity: str = "raw-activity.json"
    prompt_files: list[str]
    telemetry: str = "runtime/telemetry.jsonl"


def package_participant(home: Path, destination: Path, first_record_id: int) -> ParticipantEvidence:
    """Capture chat, private activity, exact cycle inputs, logs, and raw history.

    The caller first fences routing and drains runnable work. Failed runtime
    checkpoints remain inspectable. Embeddings stay outside readable packages.
    ``first_record_id`` is the run's baseline record ID: records below it belong
    to the forked source and stay out of the participant's activity packages.
    Returns the relative paths of the captured evidence, using forward
    slashes for the browser.
    """
    raw = MemoryStore.from_checkpoint(destination / "ghost.db", raw=True)
    accepted = MemoryStore.from_checkpoint(destination / "ghost.db")
    if raw.causal_history is None:
        raise ValueError("The simulation checkpoint has no transaction ledger.")
    clean = raw.causal_history.accepted()
    # The browser needs superseded evidence too. Grant the full history,
    # including predecessors that a head-only read would omit.
    visible = accepted.snapshot(accepted.snapshot(capture=False).revisions, capture=False)
    new_ids = [key for key in visible.revisions if key >= first_record_id]
    dialogue = [row["id"] for row in accepted.dialogue_history() if row["id"] >= first_record_id]
    dump_package(capture_records(visible, dialogue, title="Public conversation", view="chat", perspective="Jesse"),
                 destination / "chat.json")
    dump_package(capture_records(visible, new_ids, title="Private activity and runtime records"),
                 destination / "activity.json")
    raw_view = raw.snapshot(raw.snapshot(capture=False).revisions, capture=False)
    dump_package(capture_records(raw_view, [key for key in raw_view.revisions if key >= first_record_id],
                                 title="Raw branch history for debugging"), destination / "raw-activity.json")
    cycles: list[CycleEvidence] = []
    for index, state in enumerate(accepted.states):
        turn = accepted.gwt_turns.get(state.tick_id)
        if turn is None or not any(key >= first_record_id for key in turn.knoxel_ids):
            continue
        package = capture_cycle(visible, state, previous=accepted.states[index - 1] if index else None)
        path = destination / "cycles" / f"{state.tick_id}.json"
        dump_package(package, path)
        cycles.append(CycleEvidence(tick_id=state.tick_id, slot=turn.slot_id, summary=turn.summary,
                                    path=path.relative_to(destination).as_posix()))
    transactions: list[JsonValue] = [
        {**item.model_dump(mode="json"), "accepted": key in clean}  # pm-lint: allow PM007 -- ledger receipt
        for key, item in raw.causal_history.transactions.items()
    ]
    atomic_json(destination / "transactions.json", {"transactions": transactions})  # pm-lint: allow PM005 -- JSON ledger envelope
    files = [path.relative_to(destination).as_posix() for path in (destination / "logs").rglob("*.md")]
    return ParticipantEvidence(home=str(home), cycles=cycles, prompt_files=files)
