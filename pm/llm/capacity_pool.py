"""Schedule finite inference slots across local processes.

The capacity lock serializes short queue updates. Each participant owns a
reusable OS liveness lock while queued or active. The admitted process also
holds the actual serving slot through its HTTP request. The next queue visit
reclaims rows whose liveness locks the operating system has released.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from time import monotonic

from pydantic import BaseModel, ConfigDict, Field

from pm.host.durable_files import BodyBusy, ProcessLock
from pm.llm.config import PoolScheduling


class InferenceRole(StrEnum):
    Triage = "triage"
    Critical = "critical"
    Interaction = "interaction"
    ActiveGameplay = "active_gameplay"
    Cognition = "cognition"
    Planner = "planner"
    Private = "private"
    Optimization = "optimization"
    Reconsolidation = "reconsolidation"

    @property
    def priority(self) -> int:
        match self:
            case InferenceRole.Triage: return 0
            case InferenceRole.Critical: return 1
            case InferenceRole.Interaction: return 2
            case InferenceRole.ActiveGameplay: return 3
            case InferenceRole.Optimization | InferenceRole.Reconsolidation: return 5
            case _: return 4

    @property
    def background(self) -> bool:
        return self in (InferenceRole.Private, InferenceRole.Optimization, InferenceRole.Reconsolidation)


class AdmissionRequest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    invocation_id: str = Field(min_length=1)
    character_id: str | None
    role: InferenceRole
    cancellation_id: str = Field(min_length=1)
    deadline_monotonic: float | None = None


class QueueEntry(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    ticket_id: str
    request: AdmissionRequest
    enqueued: float
    sequence: int
    guard_index: int
    slot_index: int | None = None
    reserved_context_tokens: int | None = None


class PoolJournal(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    slots: int
    shared_context_tokens: int | None
    scheduling: PoolScheduling
    entries: tuple[QueueEntry, ...]
    sequence: int


@dataclass(slots=True)
class PoolVisit:
    ticket_id: str
    request: AdmissionRequest
    guard: ProcessLock | None = None
    slot: ProcessLock | None = None

    def release(self) -> None:
        if self.slot is not None:
            self.slot.close()
        if self.guard is not None:
            self.guard.close()


class ProcessCapacityPool:
    def __init__(self, directory: Path, slots: int, scheduling: PoolScheduling = PoolScheduling(),
                 shared_context_tokens: int | None = None, single_slot_lock: Path | None = None) -> None:
        self.directory = directory
        self.slots = slots
        self.scheduling = scheduling
        self.shared_context_tokens = shared_context_tokens
        self.single_slot_lock = single_slot_lock
        self.journal = directory / "queue.json"

    def slot_lock(self, index: int) -> ProcessLock:
        return ProcessLock(self.single_slot_lock or self.directory / f"slot-{index}.lock")

    def guard_lock(self, index: int) -> ProcessLock:
        return ProcessLock(self.directory / f"participant-{index}.lock")

    def write_journal(self, state: PoolJournal) -> None:
        temporary = self.journal.with_suffix(".tmp")
        temporary.write_text(state.model_dump_json(indent=2), encoding="utf-8")  # pm-lint: allow PM007 -- typed scheduling journal
        temporary.replace(self.journal)

    def withdraw(self, visit: PoolVisit) -> None:
        """Drop a released ticket while preserving any replacement in its former guard."""
        coordinator = ProcessLock(self.directory / "capacity.lock")
        coordinator.acquire(wait=True)
        try:
            if not self.journal.exists():
                return
            state = PoolJournal.model_validate_json(self.journal.read_bytes())
            remaining = tuple(row for row in state.entries if row.ticket_id != visit.ticket_id)
            if remaining != state.entries:
                self.write_journal(state.model_copy(update={"entries": remaining}))  # pm-lint: allow PM005 -- exact remaining queue
        finally:
            coordinator.close()

    def can_admit(self, waiter: AdmissionRequest, active: tuple[QueueEntry, ...]) -> bool:
        policy = self.scheduling
        if policy.max_per_character is not None:
            occupied = sum(row.request.character_id == waiter.character_id for row in active)
            if occupied >= policy.max_per_character:
                return False
        if waiter.role.background and policy.max_background is not None:
            if sum(row.request.role.background for row in active) >= policy.max_background:
                return False
        limit: int | None = None
        if waiter.role is InferenceRole.Optimization:
            limit = policy.max_optimization
        elif waiter.role is InferenceRole.Reconsolidation:
            limit = policy.max_reconsolidation
        return limit is None or sum(row.request.role is waiter.role for row in active) < limit

    def choose(self, entries: list[QueueEntry], now: float) -> QueueEntry | None:
        active = tuple(row for row in entries if row.slot_index is not None)
        if len(active) >= self.slots:
            return None
        best: QueueEntry | None = None
        best_priority = 0
        for row in entries:
            deadline = row.request.deadline_monotonic
            if row.slot_index is not None or (deadline is not None and deadline <= now):
                continue
            if not self.can_admit(row.request, active):
                continue
            priority = -1 if now - row.enqueued >= self.scheduling.aging_seconds else row.request.role.priority
            if best is None or (priority, row.sequence) < (best_priority, best.sequence):
                best, best_priority = row, priority
        return best

    def reconcile_capacity(self, previous: PoolJournal, live: list[QueueEntry]) -> None:
        descriptor = self.directory / "capacity.txt"
        previous_slots = int(descriptor.read_text(encoding="ascii")) if descriptor.exists() else previous.slots
        changed = (previous_slots != self.slots or previous.scheduling != self.scheduling
                   or previous.shared_context_tokens != self.shared_context_tokens)
        if changed:
            if live:
                raise ValueError(f"Pool {self.directory} has live tickets under a different capacity or scheduling policy.")
            # A pre-journal process can already hold a numbered slot.
            leases: list[ProcessLock] = []
            try:
                for index in range(previous_slots):
                    try:
                        leases.append(self.slot_lock(index).acquire())
                    except BodyBusy as error:
                        raise ValueError(f"Cannot resize occupied pool {self.directory}.") from error
            finally:
                for lease in leases:
                    lease.close()
        if previous_slots != self.slots or not descriptor.exists():
            temporary = descriptor.with_suffix(".tmp")
            temporary.write_text(str(self.slots), encoding="ascii")
            temporary.replace(descriptor)

    def advance(self, visit: PoolVisit) -> bool:
        """Register once and claim a slot only when this ticket wins the shared queue."""
        coordinator = ProcessLock(self.directory / "capacity.lock")
        try:
            coordinator.acquire()
        except BodyBusy:
            return False
        try:
            before = PoolJournal(slots=self.slots, scheduling=self.scheduling,
                                 shared_context_tokens=self.shared_context_tokens, entries=(), sequence=0)
            if self.journal.exists():
                before = PoolJournal.model_validate_json(self.journal.read_bytes())
            live: list[QueueEntry] = []
            for existing in before.entries:
                if existing.ticket_id == visit.ticket_id and visit.guard is not None:
                    live.append(existing)
                    continue
                probe = self.guard_lock(existing.guard_index)
                try:
                    probe.acquire()
                except BodyBusy:
                    live.append(existing)
                else:
                    probe.close()
            self.reconcile_capacity(before, live)
            sequence = before.sequence
            now = monotonic()
            if visit.guard is None:
                used = {row.guard_index for row in live}
                index = 0
                while index in used:
                    index += 1
                visit.guard = self.guard_lock(index).acquire()
                sequence += 1
                live.append(QueueEntry(ticket_id=visit.ticket_id, request=visit.request, enqueued=now,
                                       sequence=sequence, guard_index=index))
            winner = self.choose(live, now)
            if winner is not None and winner.ticket_id == visit.ticket_id:
                for index in range(self.slots):
                    try:
                        visit.slot = self.slot_lock(index).acquire()
                    except BodyBusy:
                        continue
                    position = live.index(winner)
                    allowance = self.shared_context_tokens // self.slots if self.shared_context_tokens is not None else None
                    live[position] = winner.model_copy(update={"slot_index": index, "reserved_context_tokens": allowance})  # pm-lint: allow PM005 -- captured slot and its fixed KV share
                    break
            after = PoolJournal(slots=self.slots, scheduling=self.scheduling, shared_context_tokens=self.shared_context_tokens,
                                entries=tuple(live), sequence=sequence)
            if after != before:
                self.write_journal(after)
            return visit.slot is not None
        finally:
            coordinator.close()
