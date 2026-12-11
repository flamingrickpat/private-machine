"""Verify finite inference admission using independent Python processes and real file locks.

Each child waits for a start signal, acquires the normal connection's slot and
holds it until release. The parent observes the persisted queue under the same
coordinator lock used by writers. No HTTP request or model output is simulated.
"""
from __future__ import annotations

import asyncio
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic, sleep
import unittest
from uuid import uuid4

from pydantic import BaseModel

from pm.host.durable_files import ProcessLock
from pm.llm.capacity_pool import AdmissionRequest, InferenceRole, PoolJournal, QueueEntry
from pm.llm.concurrency import connection_admission
from pm.llm.config import Connection, InferenceIO, PoolScheduling
from pm.utils.operating_system import OperatingSystem


class Participant(BaseModel):
    pool_id: str
    directory: Path
    name: str
    slots: int
    policy: PoolScheduling
    role: InferenceRole
    character: str
    timeout_seconds: float | None = None

    def connection(self) -> Connection:
        return Connection(base_url="http://scheduler.test", model="scheduling-test", capacity_pool_id=self.pool_id,
            max_concurrent_requests=self.slots, pool_scheduling=self.policy, io=InferenceIO(cache_directory=self.directory))

    def signal(self, name: str) -> Path:
        return self.directory / f"{self.name}.{name}"


async def watch_interrupts(actor: Participant, cancel: Event) -> None:
    while True:
        if actor.signal("crash").exists():
            OperatingSystem.exit_immediately(17)  # Deliberately omit Python cleanup while holding the native liveness lock.
        if actor.signal("cancel").exists():
            cancel.set()
            return
        await asyncio.sleep(.01)


async def participate(actor: Participant) -> None:
    admission = connection_admission(actor.connection())
    actor.signal("ready").touch()
    while not actor.signal("start").exists():
        await asyncio.sleep(.01)
    cancel = Event()
    interrupts = asyncio.create_task(watch_interrupts(actor, cancel))
    deadline = monotonic() + actor.timeout_seconds if actor.timeout_seconds is not None else None
    request = AdmissionRequest(invocation_id=actor.name, character_id=actor.character, role=actor.role,
                               cancellation_id=f"cancel-{actor.name}", deadline_monotonic=deadline)
    try:
        async with admission.slot(cancel, request):
            actor.signal("entered").touch()
            while not actor.signal("release").exists():
                await asyncio.sleep(.01)
    except TimeoutError:
        if deadline is None:
            raise
        actor.signal("expired").touch()
    except asyncio.CancelledError:
        if not cancel.is_set():
            raise
        actor.signal("cancelled").touch()
    finally:
        interrupts.cancel()
        with suppress(asyncio.CancelledError):
            await interrupts


@dataclass(slots=True)
class Worker:
    actor: Participant
    process: subprocess.Popen[bytes]

    def wait_signal(self, name: str) -> None:
        end = monotonic() + 30
        while not self.actor.signal(name).exists():
            if self.process.poll() is not None or monotonic() >= end:
                log = self.actor.signal("log").read_text(encoding="utf-8", errors="replace")
                raise AssertionError(f"{self.actor.name} failed to signal {name}: exit {self.process.poll()}, {log}")
            sleep(.01)

    def start(self) -> None:
        self.wait_signal("ready")
        self.actor.signal("start").touch()

    def release(self) -> None:
        self.actor.signal("release").touch()
        if self.process.wait(timeout=30) != 0:
            raise AssertionError(self.actor.signal("log").read_text(encoding="utf-8", errors="replace"))


class ProcessPoolScenario:
    def __init__(self, directory: Path, slots: int, policy: PoolScheduling) -> None:
        self.directory = directory
        self.pool_id = uuid4().hex
        self.slots = slots
        self.policy = policy
        self.workers: list[Worker] = []

    def launch(self, name: str, role: InferenceRole, character: str, *, timeout_seconds: float | None = None) -> Worker:
        actor = Participant(directory=self.directory, name=name, pool_id=self.pool_id, slots=self.slots, policy=self.policy,
                            role=role, character=character, timeout_seconds=timeout_seconds)
        settings = actor.signal("json")
        settings.write_text(actor.model_dump_json(), encoding="utf-8")  # pm-lint: allow PM007 -- typed cross-process test inputs
        with actor.signal("log").open("wb") as log:
            command = [sys.executable, "-m", "tests.unit.pm.llm.test_capacity_pool", "--participant", str(settings)]
            process = OperatingSystem.start_binary_process(command, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, hidden=True)
        worker = Worker(actor, process)
        self.workers.append(worker)
        return worker

    def journal(self) -> PoolJournal:
        pool = connection_admission(self.workers[0].actor.connection()).process_pool
        assert pool is not None
        coordinator = ProcessLock(pool.directory / "capacity.lock").acquire(wait=True)
        try:
            return PoolJournal.model_validate_json(pool.journal.read_bytes())
        finally:
            coordinator.close()

    def queued(self, worker: Worker) -> QueueEntry:
        worker.start()
        end = monotonic() + 30
        while monotonic() < end and worker.process.poll() is None:
            for entry in self.journal().entries:
                if entry.request.invocation_id == worker.actor.name:
                    if entry.slot_index is not None:
                        raise AssertionError(f"{worker.actor.name} obtained a supposedly unavailable slot.")
                    return entry
            sleep(.01)
        raise AssertionError(f"Missing queued participant {worker.actor.name}, exit {worker.process.poll()}.")

    def close(self) -> None:
        for worker in self.workers:
            if worker.process.poll() is None:
                OperatingSystem.kill_process_tree(worker.process)
                worker.process.wait(timeout=30)


class WindowsCapacityPoolTests(unittest.TestCase):
    def scenario(self, slots: int, policy: PoolScheduling) -> ProcessPoolScenario:
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        pool = ProcessPoolScenario(Path(folder.name), slots, policy)
        self.addCleanup(pool.close)
        return pool

    def test_priority_then_fifo_across_processes(self) -> None:
        pool = self.scenario(1, PoolScheduling(aging_seconds=300))
        holding = pool.launch("holding", InferenceRole.Cognition, "a")
        background = pool.launch("background", InferenceRole.Optimization, "b")
        first = pool.launch("first", InferenceRole.Triage, "c")
        second = pool.launch("second", InferenceRole.Triage, "d")
        holding.start()
        holding.wait_signal("entered")
        arrivals = [pool.queued(worker) for worker in (background, first, second)]
        sequences = [entry.sequence for entry in arrivals]
        self.assertEqual(sequences, sorted(sequences))
        holding.release()
        for winner in (first, second, background):
            winner.wait_signal("entered")
            active = [entry.request.invocation_id for entry in pool.journal().entries if entry.slot_index is not None]
            self.assertEqual(active, [winner.actor.name])
            winner.release()
        self.assertEqual(pool.journal().entries, ())

    def test_dead_cancelled_and_expired_processes_release_their_places(self) -> None:
        pool = self.scenario(1, PoolScheduling())
        holding = pool.launch("holding", InferenceRole.Cognition, "a")
        dead = pool.launch("dead", InferenceRole.Triage, "b")
        cancelled = pool.launch("cancelled", InferenceRole.Triage, "c")
        timed = pool.launch("timed", InferenceRole.Triage, "e", timeout_seconds=0)
        survivor = pool.launch("survivor", InferenceRole.Optimization, "d")
        holding.start()
        holding.wait_signal("entered")
        pool.queued(dead)
        dead.actor.signal("crash").touch()
        self.assertEqual(dead.process.wait(timeout=30), 17)
        pool.queued(cancelled)
        self.assertNotIn("dead", [row.request.invocation_id for row in pool.journal().entries])
        cancelled.actor.signal("cancel").touch()
        cancelled.wait_signal("cancelled")
        self.assertEqual(cancelled.process.wait(timeout=30), 0)
        self.assertFalse(cancelled.actor.signal("entered").exists())
        timed.start()
        timed.wait_signal("expired")
        self.assertEqual(timed.process.wait(timeout=30), 0)
        self.assertFalse(timed.actor.signal("entered").exists())
        self.assertEqual([row.request.invocation_id for row in pool.journal().entries], ["holding"])
        pool.queued(survivor)
        holding.release()
        survivor.wait_signal("entered")
        survivor.release()
        self.assertEqual(pool.journal().entries, ())

    def test_aged_background_precedes_a_new_triage_request(self) -> None:
        policy = PoolScheduling(aging_seconds=.6)
        pool = self.scenario(1, policy)
        holding = pool.launch("holding", InferenceRole.Cognition, "a")
        old = pool.launch("old", InferenceRole.Optimization, "b")
        triage = pool.launch("new", InferenceRole.Triage, "c")
        holding.start()
        holding.wait_signal("entered")
        triage.wait_signal("ready")
        entry = pool.queued(old)
        sleep(max(0.0, entry.enqueued + policy.aging_seconds - monotonic()))
        newer = pool.queued(triage)
        self.assertGreaterEqual(newer.enqueued - entry.enqueued, policy.aging_seconds)
        holding.release()
        old.wait_signal("entered")
        self.assertFalse(triage.actor.signal("entered").exists())
        old.release()
        triage.wait_signal("entered")
        triage.release()
        self.assertEqual(pool.journal().entries, ())

    def test_character_and_background_caps_leave_other_slots_usable(self) -> None:
        pool = self.scenario(3, PoolScheduling(max_per_character=1, max_background=1))
        private = pool.launch("private", InferenceRole.Private, "A")
        same = pool.launch("same", InferenceRole.Triage, "A")
        background = pool.launch("study", InferenceRole.Optimization, "B")
        other = pool.launch("game", InferenceRole.ActiveGameplay, "C")
        private.start()
        private.wait_signal("entered")
        pool.queued(same)
        pool.queued(background)
        other.start()
        other.wait_signal("entered")
        active = {row.request.invocation_id for row in pool.journal().entries if row.slot_index is not None}
        self.assertEqual(active, {"private", "game"})
        private.release()
        same.wait_signal("entered")
        background.wait_signal("entered")
        occupants = [row for row in pool.journal().entries if row.slot_index is not None]
        self.assertEqual({row.slot_index for row in occupants}, {0, 1, 2})
        self.assertEqual({row.request.character_id for row in occupants}, {"A", "B", "C"})
        self.assertEqual(sum(row.request.role.background for row in occupants), 1)
        for worker in (same, background, other):
            worker.release()
        self.assertEqual(pool.journal().entries, ())


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--participant":
        asyncio.run(participate(Participant.model_validate_json(Path(sys.argv[2]).read_bytes())))
    else:
        unittest.main()
