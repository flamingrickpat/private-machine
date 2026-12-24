"""Check the model's worker arguments while the router can still repair them.

The host adds identities, grants, the current persona and operator controls
after routing. Validating a fully assembled worker request here would require
inventing those fields. These projections cover only what a model may supply.
Persisted dispatches and direct operator requests retain their own contracts.
"""
from __future__ import annotations

from typing import Literal

from pydantic import ConfigDict, StrictBool

from pm.memory.reconsolidation.coordination import ReconsolidationMode
from pm.runs.review import ReviewMode
from workflows.main_cognition.schemas import ActionArguments, RouteCheck, RouteChoice
from workflows.note_task.contracts import NoteSpec
from workflows.self_management.schemas import ManagementArguments


class WorkerStart(ActionArguments):
    """Only public start fields are writable. Test switches belong to the host."""

    model_config = ConfigDict(extra="forbid")


class NoteStart(WorkerStart):
    """An omitted specification delegates extraction to the note selector."""

    note_spec: NoteSpec | None = None


class ToolStart(WorkerStart):
    """An optional short goal supplements the original decision."""

    tool_goal: str = ""


class BodyStart(WorkerStart):
    """A normal body assignment has no authority to inject a specialist or a test action."""

    goal: str = ""
    body_id: str = "body"
    include_image: StrictBool = True
    mode: Literal["whole_goal"] = "whole_goal"


class ProjectStart(WorkerStart):
    """The project worker owns tree creation and review."""

    goal: str = ""
    body_id: str = "body"
    include_image: StrictBool = False
    plan_only: StrictBool = False
    review_mode: ReviewMode = "flexible"


def validate_worker_arguments(route: RouteChoice, check: RouteCheck) -> None:
    """Check direct and managed starts against the same effective payload.

    A self-management start passes only its nested arguments to the worker.
    A direct start passes its supplied fields. Apply this boundary even if the
    router later relaxes presentation rules to recover an otherwise valid vote.
    """
    workflow = route.workflow_name
    if workflow in {"focus_management", "theory_of_mind"}:
        return
    args = ManagementArguments.model_validate(route.arguments.payload())
    if args.model_fields_set.intersection({"parent_correlation", "request_id", "action_id"}):
        raise ValueError("The host assigns action, request and correlation IDs.")
    operation = args.operation or ("update" if args.run_id else "start")
    if operation != "start" and (args.model_extra or args.arguments):
        raise ValueError("A control operation cannot carry new worker options.")
    if operation != "answer" and (args.answer or args.question_id):
        raise ValueError("Only an answer uses question_id and answer.")
    if args.yield_body and operation != "terminate":
        raise ValueError("Only a stop can release body ownership.")
    if operation == "list" and args.run_id:
        raise ValueError("List all workers without choosing a run ID.")
    if operation in {"status", "terminate", "answer", "resume"}:
        if not args.run_id or args.run_id not in check.visible_run_ids:
            raise ValueError("Choose a visible run ID for this operation.")
        if operation == "answer" and (not args.question_id.strip() or not args.answer.strip()):
            raise ValueError("Answer needs the worker's question_id and a nonempty answer.")
        return
    if operation in {"list", "update"}:
        return  # The route checks update authority and revision freshness separately.
    if operation != "start" or args.run_id:
        raise ValueError("A new worker needs a start without a run ID.")
    if workflow == "self_management":
        workflow = args.workflow_name
        if workflow not in check.workflow_names or workflow in {"self_management", "focus_management", "theory_of_mind"}:
            raise ValueError("A start needs an available managed workflow.")
        if args.model_extra:
            raise ValueError("Put worker-specific options inside arguments.arguments for a self-management start.")
        payload = args.arguments
    else:
        payload = route.arguments.payload()
    if workflow == "note_task":
        start = NoteStart.model_validate(payload)
    elif workflow in {"assistant", "tool_call"}:
        start = ToolStart.model_validate(payload)
    elif workflow == "minecraft":
        start = BodyStart.model_validate(payload)
    elif workflow == "minecraft_project":
        start = ProjectStart.model_validate(payload)
    elif workflow in {"local_task", "local_task_question", "memory_reconsolidation"}:
        start = WorkerStart.model_validate(payload)
    else:
        return  # A separate workflow can own an extension to ActionArguments.
    if start.operation not in {"", "start"} or start.run_id or start.workflow_name not in {"", workflow}:
        raise ValueError("Worker arguments cannot change the selected start target.")
    if start.yield_body or start.expected_epoch is not None or start.change_source_id is not None:
        raise ValueError("A start cannot carry controls for an existing worker.")
    if start.reconsolidation_mode is ReconsolidationMode.Sleep and route.workflow_name != "memory_reconsolidation":
        raise ValueError("Choose memory_reconsolidation directly for sleep.")
    if start.related_run_id and (workflow not in {"assistant", "tool_call"}
                                 or start.related_run_id not in check.visible_run_ids):
        raise ValueError("A related tool inquiry needs a run ID from the supplied receipts.")
    if workflow == "assistant" and route.action_type != "ToolCall":
        raise ValueError("The assistant action is private and requires ToolCall.")
