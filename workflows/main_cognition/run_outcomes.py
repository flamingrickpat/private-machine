"""Pair a finished assignment with its own visible, dated report."""

from __future__ import annotations

from pydantic import AliasPath, BaseModel, Field

from pm.memory.snapshot import Snapshot
from pm.memory.store import MemoryStore
from pm.records.base import RecordBase, RecordScope
from pm.records.enums import SourceKind
from pm.records.media import IMAGE_TAG
from pm.records.memory_records import ActionSchemaRecord, Feature
from workflows.main_cognition.schemas import ManagedRunView


class RunAudience(BaseModel):
    """Read only the audience, even for an older dispatch payload."""

    partner: int | None = Field(
        default=None,
        validation_alias=AliasPath("dispatch_payload", "partner_entity_id"),
    )


def managed_history(store: MemoryStore, view: Snapshot) -> list[ManagedRunView]:
    """Bind the audience and reality of each run to the original action in this grant."""
    runs: list[ManagedRunView] = []
    for row in store.read_run_receipts().values():
        run = ManagedRunView.model_validate(row)
        authority_id = row["arguments"].get("_public_action_schema_id")
        if isinstance(authority_id, int):
            authority = view.get_knoxel_by_id(authority_id)
            if isinstance(authority, ActionSchemaRecord):
                run.audience_id = RunAudience.model_validate(authority.metadata).partner
                run.authority_scope = authority.scope
        runs.append(run)
    return runs


def partner_runs(
    store: MemoryStore,
    partner_entity_id: int | None,
    scope: RecordScope,
    view: Snapshot,
) -> list[ManagedRunView]:
    """Include older authorized runs for historical questions about completed work."""
    if partner_entity_id is None:
        return []
    return [
        run
        for run in managed_history(store, view)
        if run.audience_id == partner_entity_id and run.authority_scope == scope
    ]


def recent_runs(runs: list[ManagedRunView]) -> list[ManagedRunView]:
    """Retain the latest sixteen and every older task still under way."""
    active = [
        run
        for run in runs[:-16]
        if run.state in {"accepted", "running", "waiting_for_input"}
    ]
    return [*active, *runs[-16:]]


def hidden_report(record: RecordBase, permitted_runs: frozenset[str] | None) -> bool:
    """Keep wait bookkeeping and another listener's task records out of speech history."""
    if record.metadata.get("control_kind") == "inference_wait":
        return True
    if permitted_runs is None or not isinstance(record, Feature):
        return False
    if (
        record.metadata.get("memory_kind") == "artifact_report"
        or record.metadata.get("origin") == "workflow.event"
    ):
        run_id = record.metadata.get("run_id")
        return bool(run_id) and run_id not in permitted_runs
    return False


def report_excerpt(record: Feature) -> str:
    """Keep opening and conclusion, including qualifications at the end."""
    text = IMAGE_TAG.sub("", record.content).strip()
    run_id = record.metadata.get("run_id")
    text = text.removeprefix(f"Task {run_id} outcome: ").strip()
    # Keep room for the inspection and its negative result, which often
    # follow a much longer description of the scene.
    if len(text) > 2200:
        return text[:950] + " […] " + text[-1200:]
    return text


def include_outcomes(
    view: Snapshot, runs: list[ManagedRunView], scope: RecordScope | None = None
) -> list[ManagedRunView]:
    """Only join already authorized runs. Prefer the actual report to a completion notice."""
    finished = {
        run.run_id: run for run in runs if run.run_id and run.state in {"completed", "failed"}
    }
    if not finished:
        return runs
    latest: dict[str, Feature] = {}  # pm-lint: allow PM004 -- by run ID
    for record in view.features():
        run_id = record.metadata.get("run_id")
        if (
            not isinstance(run_id, str)
            or run_id not in finished
            or not record.causal
            or record.provenance is None
            or record.provenance.source_kind != SourceKind.Workflow
            or scope is not None
            and record.scope != scope
            or finished[run_id].authority_scope not in (None, record.scope)
        ):
            continue
        is_report = (
            record.metadata.get("memory_kind") == "artifact_report"
            and record.metadata.get("kind") == "outcome"
        )
        # A failed task may have useful inspections. Its raw failure event
        # can contain private diagnostics, so expose only an actual report.
        terminal = (
            finished[run_id].state == "completed"
            and record.metadata.get("origin") == "workflow.event"
            and record.metadata.get("event") == "completed"
        )
        if not (is_report or terminal):
            continue
        previous = latest.get(run_id)
        if previous is not None:
            was_report = previous.metadata.get("memory_kind") == "artifact_report"
            if (is_report, view.commit_order(record.id)) <= (
                was_report,
                view.commit_order(previous.id),
            ):
                continue
        latest[run_id] = record
    # Keep a completed result even when several later inspections failed.
    # Both the choice and subsequent speech share this two-report budget.
    ordered = sorted((record.id for record in latest.values()), key=view.commit_order)
    completed = {record.id for run_id, record in latest.items() if finished[run_id].state == "completed"}
    selected = ordered[-2:]
    if completed and completed.isdisjoint(selected):
        selected[0] = max(completed, key=view.commit_order)
    for key in selected:
        record = view.get(key)
        assert isinstance(record, Feature)
        run = finished[str(record.metadata["run_id"])]
        run.outcome_id = record.id
        run.outcome = (f"Task {run.state}. Reported at {record.timestamp_world_end.isoformat()} (world time). "
                       + report_excerpt(record))
    return runs
