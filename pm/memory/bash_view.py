"""Read-only memory view as a virtual Bash environment.

The view exposes the memory store as ``/work/ghost/knoxels/<id>.yaml`` files
inside a fresh in-memory BashMachine, plus writable ``/work/inbox``,
``/work/outbox``, and ``/work/scratch``. The store stays in RAM; ``cat``
resolves each record lazily from the snapshot instead of copying it.
"""
from __future__ import annotations

import logging
import posixpath
import shlex
import time
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypedDict

from pm.records.base import RecordBase
from pm.context_render.memory_tool import MemoryIndexEntry, MemoryIndexInput, render_memory_index
from pm.records.global_workspace import GwtTurnRecord
from pm.memory.snapshot import Snapshot, RecordPayloads
from pm.memory.yaml_codec import RecordPayload

from pm_bash_machine import Access, BashMachine
from pm_workflows.working_target import AgentTarget, CommandResult, WorkingEnvironment, WorkingTarget

if TYPE_CHECKING:
    from pm.memory.store import MemoryStore


class _LazyRecordFile:
    """Render a shared record as JSON when a tool reads the virtual file."""

    def __init__(self, data: RecordBase | GwtTurnRecord | MemoryIndexInput) -> None:
        self._data = data

    def content(self) -> str:
        data = self._data
        if isinstance(data, RecordBase):
            from pm.context_render.records import render_record_file
            return render_record_file(data)
        elif isinstance(data, GwtTurnRecord):
            from pm.context_render.memory_tool import render_workspace_turn
            return render_workspace_turn(data)
        return render_memory_index(data)


def _index_entry(knoxel_id: int, record: RecordBase) -> MemoryIndexEntry:
    """Describe one visible record in the virtual ``index.yaml`` listing."""
    summary = record.content
    if len(summary) > 80:
        summary = summary[:77] + "..."
    return MemoryIndexEntry(knoxel_id, record.type.value, summary)



class MemoryBashEnvironment(WorkingEnvironment):
    """One read-only MemoryStore projection inside a fresh in-memory BashMachine."""

    records: dict[int, RecordBase]
    turns: dict[int, GwtTurnRecord]
    visible_knoxels: RecordPayloads
    visible_gwt: dict[int, dict]
    ghost_view: Snapshot | None

    def agent_target(self, artifact_workspace: Path) -> AgentTarget:
        return AgentTarget(artifact_workspace, self.machine, "workflow")

    def __init__(
        self,
        visible_knoxels: Mapping[int, RecordBase | dict[str, Any]],
        visible_gwt: Mapping[int, GwtTurnRecord | dict[str, Any]],
        mode: str,
        *, ghost_view: Snapshot | None = None,
    ) -> None:
        _materialize_started = time.monotonic()
        self.records = {key: record if isinstance(record, RecordBase) else RecordPayload.model_validate(record).root
                        for key, record in visible_knoxels.items()}
        self.turns = {key: turn if isinstance(turn, GwtTurnRecord) else GwtTurnRecord.model_validate(turn)
                      for key, turn in visible_gwt.items()}
        materialize_seconds = time.monotonic() - _materialize_started
        self.visible_knoxels = RecordPayloads(self.records)
        self.visible_gwt = {key: turn.model_dump(mode="json") for key, turn in self.turns.items()}
        self.ghost_view = ghost_view
        self.machine = BashMachine()

        # Host-only skeleton setup in one bash call. The workflow user's first
        # ``cd /work`` needs /work to exist; inbox/outbox/scratch hold traffic.
        result = self.machine.exec("user",
            "mkdir -p /work/inbox /work/outbox /work/scratch "
            "/work/ghost/knoxels /work/ghost/gwt /work/ghost/history"
        )
        if result.exit_code != 0:
            raise RuntimeError(result.stderr)

        index_entries: list[MemoryIndexEntry] = []
        files = {}
        logging.getLogger(__name__).info(
            "Memory bash index build knoxels=%s turns=%s materialize_seconds=%.3f",
            len(self.records), len(self.turns), materialize_seconds)
        for knoxel_id in sorted(self.records):
            record = self.records[knoxel_id]
            path = f"/work/ghost/knoxels/{knoxel_id}.yaml"
            files[path] = _LazyRecordFile(record)
            index_entries.append(_index_entry(knoxel_id, record))
        for tick in sorted(self.turns):
            path = f"/work/ghost/gwt/{tick}.yaml"
            files[path] = _LazyRecordFile(self.turns[tick])
        if ghost_view is not None:
            for record_id, record in ghost_view.historical_records.items():
                files[f"/work/ghost/history/{record_id}.yaml"] = _LazyRecordFile(record)
        files["/work/ghost/index.yaml"] = _LazyRecordFile(MemoryIndexInput(mode, tuple(index_entries)))
        self.machine.write_texts(files, access=Access.R)

        self.machine.add_user("workflow", cwd="/work")

    @staticmethod
    def _abs(path: str) -> str:
        from pm_workflows.inputs import relative_path
        return posixpath.join("/work", relative_path(path, folder=True))

    def read_text(self, path: str) -> str:
        # Use the user's view so missing data keeps its distinct INVALID cause.
        if not self.machine.is_file_as("workflow", self._abs(path)):
            raise FileNotFoundError(path)
        result = self.exec(f"cat -- {shlex.quote(self._abs(path))}")
        if result.exit_code != 0:
            raise RuntimeError(result.stderr or f"read failed: {path}")
        return result.stdout

    def write_text(self, path: str, text: str) -> None:
        # Write through the user's filesystem view directly. Routing arbitrary
        # model text through a shell ``printf`` mangles backticks and nested
        # quotes; the direct write keeps the exact text and still enforces the
        # read-only projection through ``_need_write``.
        self.machine.write_text_as("workflow", self._abs(path), text)

    def move(self, source: str, destination: str) -> None:
        src = self._abs(source)
        dst = self._abs(destination)
        command = (
            f"mkdir -p -- {shlex.quote(posixpath.dirname(dst))} && "
            f"mv -- {shlex.quote(src)} {shlex.quote(dst)}"
        )
        result = self.exec(command)
        if result.exit_code != 0:
            raise RuntimeError(result.stderr or f"move failed: {source} -> {destination}")

    def write_binary(self, path: str, data: bytes) -> None:
        """Write exact bytes through the same read-only-projected view."""
        target = self._abs(path)
        self.machine.write_text_as("workflow", target, "")  # enforces write ACL
        self.machine.write_binary(target, data)

    def list_files(self, directory: str) -> list[str]:
        target = self._abs(directory)
        command = f"find {shlex.quote(target)} -maxdepth 1 -type f"
        result = self.exec(command)
        if result.exit_code != 0:
            raise RuntimeError(result.stderr)
        out: list[str] = []
        for line in result.stdout.splitlines():
            line = line.strip()
            if not line or not line.startswith("/work"):
                continue
            out.append(posixpath.relpath(line, "/work").replace("\\", "/"))
        return sorted(out)

    def exec(self, command: str) -> CommandResult:
        result = self.machine.exec("workflow", command, strip_output=False)
        return CommandResult(
            stdout=result.stdout, stderr=result.stderr, exit_code=result.exit_code,
        )


class MemoryBashTarget(WorkingTarget):
    """Opens a fresh read-only MemoryStore Bash environment per invocation."""

    def __init__(self, ghost: MemoryStore, mode: str = "read",
                 visible_ids: Iterable[int] | None = None, *, recovery_only: bool = False) -> None:
        """Select live memory or the accepted recovery view for each invocation."""
        self.ghost = ghost
        self.mode = mode
        self.visible_ids = visible_ids
        self.recovery_only: bool = recovery_only

    def open(self, invocation_id: str) -> MemoryBashEnvironment:
        logger = logging.getLogger(__name__)
        started = time.monotonic()
        view = (self.ghost.recovery_snapshot(self.visible_ids) if self.recovery_only
                else self.ghost.snapshot(self.visible_ids))
        logger.info("Memory bash snapshot target=%s knoxels=%s gwt=%s seconds=%.3f",
                    type(self).__name__, len(view.all_knoxels), len(view._gwt), time.monotonic() - started)
        started = time.monotonic()
        environment = MemoryBashEnvironment(view.all_knoxels, view._gwt, self.mode, ghost_view=view)
        logger.info("Memory bash environment ready knoxels=%s seconds=%.3f",
                    len(environment.records), time.monotonic() - started)
        return environment


__all__ = ["MemoryBashEnvironment", "MemoryBashTarget"]
