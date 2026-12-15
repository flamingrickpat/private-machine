from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from threading import Event
from typing import TYPE_CHECKING, Generator, TypedDict
from pm.memory.agent_tools import guard_source_meanings
from pm.memory.dependencies import SourceDependency

if TYPE_CHECKING:
    from pm.runs.supervisor import ManagedRunSupervisor
    from pm.runs.visual_observation import VisualObservation


class InstructionRevisionChanged(RuntimeError):
    pass


class BoundaryInstructions(TypedDict):
    instruction: str
    revision: int


@dataclass(frozen=True, slots=True)
class BoundaryReadSettings:
    wait: bool = False
    close: bool = False
    expected_revision: int | None = None


@dataclass(frozen=True, slots=True)
class LeafBoundarySettings:
    instruction: str
    expected_revision: int


@dataclass(frozen=True, slots=True)
class ManagedRunBoundary:
    supervisor: ManagedRunSupervisor
    run_id: str
    epoch: int
    cancel: Event
    leaf: LeafBoundarySettings | None = None

    def read(self, settings: BoundaryReadSettings = BoundaryReadSettings()) -> BoundaryInstructions:
        current = self.supervisor.instructions_at_boundary(self.run_id, wait=settings.wait, close=settings.close, epoch=self.epoch,
                                                            expected_revision=settings.expected_revision)
        if self.leaf is not None:
            if current["revision"] != self.leaf.expected_revision:
                raise InstructionRevisionChanged("The project instruction changed. Replan from retained world effects.")
            return BoundaryInstructions(instruction=self.leaf.instruction, revision=current["revision"])
        return current

    def instructions(self, wait: bool = False, close: bool = False) -> BoundaryInstructions:
        return self.read(BoundaryReadSettings(wait=wait, close=close))

    def milestone(self, key: str, summary: str, evidence: str, observed_at: datetime | None = None) -> None:
        self.supervisor.milestone(self.run_id, self.epoch, key, summary, evidence, observed_at)

    def publish_observation(self, folder: Path, capture: VisualObservation) -> int | None:
        """Publish the result of a completed tool call without emitting a progress stimulus."""
        if self.cancel.is_set() or capture.run_id != self.run_id or capture.execution_epoch != self.epoch:
            return None
        if self.leaf is not None and capture.instruction_revision != self.leaf.expected_revision:
            return None
        return self.supervisor.publish_observation(folder, capture)

    def wait_for_stop(self) -> None:
        self.supervisor.wait_for_stop(self.cancel)

    def cancelled(self) -> bool:
        return self.supervisor.cancelled_at_boundary(self.run_id, self.epoch)

    @contextmanager
    def authorize(self, revision: int) -> Generator[bool, None, None]:
        with self.supervisor.dispatch_authorization(self.run_id, self.epoch, revision) as accepted:
            yield accepted

    @contextmanager
    def memory_guard(self, sources: tuple[SourceDependency, ...]) -> Generator[None, None, None]:
        with guard_source_meanings(self.supervisor.ghost, sources, self.cancel):
            yield

    def for_leaf(self, settings: LeafBoundarySettings) -> ManagedRunBoundary:
        return ManagedRunBoundary(self.supervisor, self.run_id, self.epoch, self.cancel, settings)
