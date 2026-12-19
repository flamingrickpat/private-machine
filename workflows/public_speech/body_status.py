"""Ground an idle player's body report in the previous task's server returns.

The managed run identifies the earlier exchange and its journal. The journal
can establish past actions only. The Assistant obtains current state separately.
"""
from __future__ import annotations

from pathlib import Path

from pm.memory.store import MemoryStore
from pm.records.memory_records import Feature
from pm.runs.run_receipt import ManagedRunReceipt
from workflows.public_speech.dependencies import is_public_player_dialogue
from workflows.public_speech.task_receipts import TaskReceipt, recent_body_effects


def idle_body_receipt(ghost: MemoryStore, source_id: int) -> TaskReceipt:
    """Select the latest admitted body task for this user in this reality and frame.

    A busy rejection never acquired the body. If the selected task has no
    journal, don't substitute actions from an older task. Release the memory
    lock before inspecting the task directory.
    """
    latest: ManagedRunReceipt | None = None
    with ghost.lock:
        source = ghost.get_knoxel_by_id(source_id)
        if not isinstance(source, Feature) or not is_public_player_dialogue(source):
            raise ValueError(f"A body report needs a public player exchange, got {source_id}.")
        exchanges: set[str] = set()
        for item in ghost.all_features:
            correlation = item.metadata.get("exchange_correlation")
            if (correlation and item.id < source.id and item.scope == source.scope
                    and item.entity_id == source.entity_id and item.source == source.source
                    and is_public_player_dialogue(item)):
                exchanges.add(correlation)
        for row in ghost.read_run_receipts().values():
            if (row["workflow_name"] not in {"minecraft", "minecraft_project"} or row.get("blocked_by_run_id")
                    or row.get("parent_correlation") not in exchanges):
                continue
            run = ManagedRunReceipt.from_dict(row)
            if run.admitted_through_id >= source.id or (run.authority_record_id or 0) >= source.id:
                continue
            if latest is None or run.created_at >= latest.created_at:
                latest = run

    receipt = TaskReceipt(workflow_name="minecraft", state="idle", status_source_id=source_id,
                          summary="Read-only body report. Use a fresh observation for current state. "
                                  "This request did not stop or resume any task.")
    if latest is not None:
        receipt.run_id = latest.run_id
        receipt.workflow_name = latest.workflow_name
        if latest.artifact_path:
            receipt.evidence = recent_body_effects(Path(latest.artifact_path).resolve())
    if not receipt.evidence:
        receipt.summary += " No server returns are available for the latest actions."
    return receipt
