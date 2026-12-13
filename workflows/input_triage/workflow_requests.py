"""Stage an explicit partner task using the original exchange as its authority.

See :mod:`workflows.input_triage.host` for classification and dispatch ordering.
"""
from __future__ import annotations

from dataclasses import dataclass

from pm.memory.snapshot import Snapshot
from pm.memory.store import MemoryStore
from pm.memory.write_batch import WriteBatch
from pm.records.enums import ActionType, FeatureType
from pm.records.lineage import RecordLineage
from pm.records.memory_records import ActionSchemaRecord, Feature
from pm.records.workspace import SELF_SHARD, ShardKey
from workflows.input_triage.schemas import BodyRunTarget, EarlyTriageAssessment
from workflows.main_cognition.catalogue import WorkflowCatalogue
from workflows.main_cognition.schemas import ActionArguments, ActionRequest, RecordMetadataView, Stimulus, TriageItem
from workflows.public_speech.dependencies import is_public_player_dialogue, latest_partner_input
from workflows.public_speech.reply_recovery import attach_task_workspace
from workflows.public_speech.task_receipts import TaskReceipt


@dataclass(frozen=True, slots=True)
class RequestedControl:
    """A possible control before checking the live source and committing any action."""
    workflow: str
    arguments: ActionArguments


def select_control(item: TriageItem, target: BodyRunTarget | None, enabled: set[str], *,
                   allow_start: bool, allow_idle_status: bool = False) -> RequestedControl | None:
    """Resolve the control offered by the catalogue or an existing body run."""
    if item.body_operation == "reminder":
        return None
    if item.body_operation == "status" and allow_idle_status and (target is None or target.state == "cancelled"):
        return RequestedControl("dialogue_assistant", ActionArguments(minecraft_read="state"))
    if item.body_operation and target:
        if item.body_operation == "resume" and target.state != "cancelled":
            return None
        if item.body_operation in {"stop", "update"} and target.state == "cancelled":
            return None
        operation = "terminate" if item.body_operation in {"stop", "yield"} else item.body_operation
        arguments = ActionArguments(operation=operation, run_id=target.run_id, expected_epoch=target.execution_epoch,
                                    yield_body=item.body_operation == "yield")
        return RequestedControl("self_management", arguments)
    task = item.workflow_task
    if allow_start and task is not None and task.workflow_name in enabled:
        return RequestedControl(task.workflow_name, ActionArguments(constraints=list(task.constraints)))
    return None


def stage_workflow_requests(ghost: MemoryStore, view: Snapshot, batch: WriteBatch,
                            assessment: EarlyTriageAssessment,
                            catalogue: WorkflowCatalogue, *, allow_start: bool = True) -> dict[int, int]:  # pm-lint: allow PM004 -- action IDs indexed by source knoxel ID
    """Commit one dispatch per current, explicitly authorized source with its triage receipt.

    The caller holds the store lock and has fenced unknown or Critical input.
    The supervisor owns worker admission and resource conflicts.
    """
    admitted: dict[int, int] = {}  # pm-lint: allow PM004 -- action IDs indexed by source knoxel ID
    enabled = {option.name for option in catalogue.direct_request_options()}
    for item in assessment.result.items:
        control = select_control(item, assessment.body_target, enabled, allow_start=allow_start,
                                 allow_idle_status=assessment.allow_idle_status)
        if control is None:
            continue
        name = control.workflow
        arguments = control.arguments
        source = view.get(item.knoxel_id)
        if not isinstance(source, Feature) or source.feature_type != FeatureType.Dialogue:
            raise TypeError(f"Workflow request {item.knoxel_id} requires a dialogue input.")
        if not is_public_player_dialogue(source):
            continue
        if RecordMetadataView.model_validate(source.metadata).exchange_status != "pending":
            continue
        partner_id = source.entity_id or ghost.get_entity_id(source.source)
        latest = latest_partner_input(view, partner_entity_id=partner_id, partner_name=source.source,
                                      scopes=[source.scope])
        if latest != source.id:
            continue
        correlation = str(source.metadata["exchange_correlation"])
        action_id = f"workflow-request:{source.id}"
        group = ShardKey(kind="entity", ref=str(partner_id)) if partner_id is not None else SELF_SHARD
        read_only = bool(arguments.minecraft_read)
        arguments.instructions = source.content
        intent = ("Answer briefly in my own voice. Give the requested facts first. Use the fresh reading "
                  "for current facts and the dated action history for prior work. If the read fails, say what "
                  "I cannot check. Never start or resume work."
                  if read_only else source.content)
        request = ActionRequest(
            action_id=action_id, workflow_name=name, content=intent,
            task_receipt=TaskReceipt(workflow_name="minecraft", state="idle", status_source_id=source.id)
                         if read_only else None,
            arguments=arguments,
            group=group, partner_entity_id=partner_id, partner_name=source.source,
            stimuli=[Stimulus(knoxel_id=source.id, source="user_input", text=source.content,
                              entity_id=partner_id, correlation_id=correlation)],
            action_origin="task_reply" if read_only else "input_triage",
        )
        attach_task_workspace(ghost, view, request)
        action = batch.create(ActionSchemaRecord(
            content=intent, action_type=ActionType.Reply if read_only else ActionType.ToolCallAndReply, scope=source.scope,
            lineage=RecordLineage(episode_id=action_id, operation="workflow_request", source_event_ids=[source.id]),
            metadata={"action_id": action_id, "workflow_name": name,  # pm-lint: allow PM005 -- serialized action record metadata
                      "dispatch_target": name, "dispatch_status": "pending",
                      "dispatch_correlation": correlation, "evidence_ids": [source.id]},
        ))
        request.knoxel_id = action.id
        action.metadata["dispatch_payload"] = request.payload()
        admitted[source.id] = action.id
    return admitted  # pm-lint: allow PM005 -- action IDs indexed by source knoxel ID
