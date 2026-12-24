"""Order eligible routes before the cycle reserves a turn or a body.

Each group saw its own evidence. Compare the authority of the resulting
public moves without exposing another group's thoughts to any writer.
Only the selected move can answer its questions. A separate private action
has no claim to speech and still competes for its own resource.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum

from pm.records.cycle_records import StimulusGroup
from workflows.main_cognition.cycle_work import CycleRequest
from workflows.main_cognition.phases.commit import SPOKEN_ACTIONS
from workflows.main_cognition.schemas import ActionDispatch


class TurnPriority(IntEnum):
    """Lower values go first. Equally grounded choices keep group order."""

    REQUESTED_TASK = 0
    ANSWER = 1
    PARTNER = 2
    WORKER_QUESTION = 3
    SPONTANEOUS = 4


def turn_priority(dispatch: ActionDispatch, request: CycleRequest | None) -> TurnPriority:
    """A partner's request outranks an unsolicited comment about the same conversation."""
    events: set[str] = set()
    if request is not None:
        events = {item.kind for item in request.stimuli if item.knoxel_id in dispatch.stimulus_ids}
    if "user.input" in events and dispatch.action_type == "ToolCallAndReply":
        return TurnPriority.REQUESTED_TASK
    if dispatch.answer_ids or "user.input" in events:
        return TurnPriority.ANSWER
    if dispatch.group.kind == "entity":
        return TurnPriority.PARTNER
    if "workflow.question" in events:
        return TurnPriority.WORKER_QUESTION
    return TurnPriority.SPONTANEOUS


@dataclass(frozen=True, order=True, slots=True)
class DispatchPriority:
    """The proposal's original index identifies it even when two groups chose identical words."""

    starts_sleep: bool
    independent_activity: bool
    turn: TurnPriority
    group_position: int
    index: int
    predecessors: tuple[int, ...] = field(compare=False)


def dispatch_order(dispatches: list[ActionDispatch], groups: list[StimulusGroup],
                   request: CycleRequest | None) -> list[DispatchPriority]:
    """Rank ready proposals while preserving every same-cycle ordering edge.

    Ordering resolution has already bound each dependency to an earlier
    proposal ID. A later veto or conflict may still remove that proposal, so
    let the conflict check see its final status before considering a dependent.
    """
    group_order = {group.key: position for position, group in enumerate(groups)}
    earlier: dict[str, int] = {}  # pm-lint: allow PM004 -- proposal indices by action ID
    pending: dict[int, DispatchPriority] = {}  # pm-lint: allow PM004 -- priorities by proposal index
    for index, dispatch in enumerate(dispatches):
        if dispatch.status == "dispatched":
            # Private primary actions keep their order alongside direct work.
            turn = TurnPriority.REQUESTED_TASK
            if dispatch.action_type in SPOKEN_ACTIONS:
                turn = turn_priority(dispatch, request)
            pending[index] = DispatchPriority(
                starts_sleep=dispatch.starts_memory_sleep(), independent_activity=dispatch.independent_activity,
                turn=turn, group_position=group_order[dispatch.group], index=index,
                predecessors=tuple(earlier[key] for key in dispatch.depends_on))
        earlier[dispatch.action_id] = index

    ordered: list[DispatchPriority] = []
    while pending:
        ready = min(item for item in pending.values() if all(key not in pending for key in item.predecessors))
        ordered.append(pending.pop(ready.index))
    return ordered
