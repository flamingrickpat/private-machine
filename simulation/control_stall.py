"""Diagnose an unresponsive simulation control inside its owning participant.

A slow generation has no deadline. The participant records stack locations after
one control has held the lock for ten minutes. Only repeated evidence of the
publication / caption lock cycle can promote that observation to failure. The
controller still owns the attempt and any resume uses the standard run lock.
"""

from __future__ import annotations

import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

from pydantic import BaseModel

from pm.host.durable_files import atomic_json

INSPECT_AFTER_SECONDS = 600
CONFIRM_AFTER_SECONDS = 60


class ThreadStack(BaseModel):
    """Innermost frame first. Keep locations only, without arguments or locals."""

    thread: int
    functions: tuple[str, ...]
    locations: tuple[str, ...]


class StallReport(BaseModel):
    """Local traceback evidence for the attempt owner, even for an unexplained wait."""

    utc: datetime
    control_seconds: float
    confirmed_publication_wait: bool
    previous_wait: tuple[int, int, int] | None
    threads: list[ThreadStack]


def participant_stacks() -> list[ThreadStack]:
    """Collect traceback locations without requesting a lock from a blocked worker."""
    stacks: list[ThreadStack] = []
    # CPython exposes this diagnostic specifically for uncooperative threads.
    frames_by_thread = sys._current_frames()  # pyright: ignore[reportPrivateUsage]
    for thread, current in frames_by_thread.items():
        frames = list(traceback.walk_stack(current))
        stacks.append(ThreadStack(thread=thread,
            functions=tuple(frame.f_code.co_qualname for frame, _ in frames),
            locations=tuple(f"{Path(frame.f_code.co_filename).name}:{line}" for frame, line in frames)))
    return stacks


def publication_wait(stacks: list[ThreadStack]) -> tuple[int, int, int] | None:
    """Identify a blocked controller, locked embedding commit and worker reading that store."""
    control = publisher = reader = None
    for row in stacks:
        names = row.functions
        if names[:1] == ("event_cursor",) and "Participant.control" in names:
            control = row.thread
        if all(name in names for name in ("commit_public_reply", "MemoryStore.commit", "run_embedding_work")):
            publisher = row.thread
        if (names[:1] == ("MemoryStore.find_image",) and "complete_alt_text" in names
                and "_WorkItem.run" in names):
            reader = row.thread
    if control is None or publisher is None or reader is None or len({control, publisher, reader}) != 3:
        return None
    return control, publisher, reader


class ControlStall:
    """Track only one uninterrupted request, irrespective of launcher or world activity."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.request: float | None = None
        self.inspected: float | None = None
        self.waiting: tuple[int, int, int] | None = None

    def inspect(self, started: float, now: float) -> bool:
        """Save evidence before escalating the same three blocked threads twice."""
        if self.request != started:
            self.request = started
            self.inspected = None
            self.waiting = None
        if now - started < INSPECT_AFTER_SECONDS:
            return False
        if self.inspected is not None and now - self.inspected < CONFIRM_AFTER_SECONDS:
            return False
        return self.record(started, now, participant_stacks())

    def record(self, started: float, now: float, stacks: list[ThreadStack]) -> bool:
        """Only identical waits on one uninterrupted control can authorize a failure."""
        waiting = publication_wait(stacks)
        confirmed = (waiting is not None and self.waiting == waiting and self.request == started
                     and now - started >= INSPECT_AFTER_SECONDS and self.inspected is not None
                     and now - self.inspected >= CONFIRM_AFTER_SECONDS)
        report = StallReport(utc=datetime.now(timezone.utc), control_seconds=now - started,
            confirmed_publication_wait=confirmed, previous_wait=self.waiting, threads=stacks)
        atomic_json(self.path, report.model_dump(mode="json"))  # pm-lint: allow PM007 -- diagnostic file
        self.request = started
        self.waiting = waiting
        self.inspected = now
        return confirmed
