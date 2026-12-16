"""Intake phase: start the cycle from the request and the previous state.

The phase changes the previous cycle state in place. It does not rebuild it.
It decays the CSM and the codelet activations by one cycle, groups the
stimuli, creates the workspace shards of new groups, and sets the shard
tails. It makes no model call.

The tails come first because they do not depend on attention: a tail is the
newest stream of its shard. So the codelets of this cycle already read the
latest dialogue in the shared story prefix.
"""
from __future__ import annotations

from copy import deepcopy

from pm import shard_constants
from pm.records.cycle_records import StimulusGroup
from pm.records.cycle_state import CycleState
from pm.records.workspace import SELF_SHARD, GlobalWorkspace, ShardKey

from workflows.main_cognition.codelet_registry import decay_registry
from workflows.main_cognition.csm_view import record_tokens
from workflows.main_cognition.cycle_work import CycleRequest, CycleWork
from workflows.main_cognition.schemas import Stimulus
from workflows.main_cognition.workspace_selection import select_tail


def group_key(stimulus: Stimulus, request: CycleRequest) -> ShardKey:
    """Return the key of the stimulus group that owns one stimulus.

    - A message from a known entity other than the companion belongs to the
      group of that entity (``stimulus.entity_id``). A second companion is
      an entity like the user.
    - A user message belongs to the entity group of the user. A persona
      without an entity record for the user has no entity shard, so its
      messages stay in the self group.
    - A Minecraft observation belongs to the ``minecraft`` workflow group.
    - A workflow event or question belongs to the workflow group of the
      module that reported it.
    - An own thought or a system event belongs to the self group.
    """
    if stimulus.entity_id is not None:
        return ShardKey(kind="entity", ref=str(stimulus.entity_id))
    if stimulus.source == "user_input" and request.user_entity_id is not None:
        return ShardKey(kind="entity", ref=str(request.user_entity_id))
    if stimulus.kind == "minecraft.world":
        return ShardKey(kind="workflow", ref="minecraft")
    if stimulus.kind.startswith("workflow."):
        return ShardKey(kind="workflow", ref=stimulus.source)
    return SELF_SHARD


def group_stimuli(request: CycleRequest) -> list[StimulusGroup]:
    """Put every stimulus into exactly one group, in order of first arrival.

    A deferred action carries the exchange that originally selected it. Use
    that exchange only when the group has no other correlated stimulus.
    """
    groups: dict[ShardKey, StimulusGroup] = {}
    deferred_exchanges: dict[ShardKey, str] = {}
    for stimulus in request.stimuli:
        key = group_key(stimulus, request)
        group = groups.setdefault(key, StimulusGroup(key=key))
        group.stimulus_ids.append(stimulus.knoxel_id)
        if not stimulus.correlation_id:
            continue
        if stimulus.kind == "entity.action_reconsider":
            deferred_exchanges[key] = stimulus.correlation_id
        else:
            group.correlation_id = stimulus.correlation_id
    for key, correlation in deferred_exchanges.items():
        if not groups[key].correlation_id:
            groups[key].correlation_id = correlation
    return list(groups.values())


def start(request: CycleRequest) -> CycleWork:
    """Create the shared state of a new cycle.

    The previous state keeps its CSM, workspace, codelet state, and
    broadcasts. The per-cycle fields (groups, decisions, dispatches, stimuli,
    qualia channels) start empty for this cycle. The host sets the tick at
    commit.
    """
    # Copy, so the request keeps the previous state for the appraise phase.
    previous = request.previous_state
    state = deepcopy(previous) if previous is not None else CycleState(tick_id=0)
    # Fast turns refresh dialogue tails separately and retain this main-cycle boundary.
    for shard in state.workspace.all_shards():
        shard.latest_screenshot = request.latest_screenshot
    state.csm.decay_step()
    decay_registry(state.codelets)
    state.stimulus_groups = group_stimuli(request)
    for group in state.stimulus_groups:
        state.workspace.ensure_shard(group.key)
    state.decisions = []
    state.dispatches = []
    state.qualia_channels = {}
    work = CycleWork(request=request, state=state, state_summary=request.state_summary,
                     records=dict(request.records))
    set_tails(work)
    work.receipt("intake", f"{len(request.stimuli)} stimuli in {len(state.stimulus_groups)} groups")
    return work


def set_tails(work: CycleWork) -> None:
    """Set the tail of each shard from the streams of the request.

    Each tail is the newest stretch of its stream within
    ``WORKSPACE_TAIL_TOKENS``. The current stimuli are not part of a tail,
    because the prompt shows them as new. A stream for a shard that does not
    exist yet creates the shard.
    """
    refresh_workspace_tails(work.state.workspace, work.request)


def refresh_workspace_tails(workspace: GlobalWorkspace, request: CycleRequest) -> None:
    """Update the named workspace from this selection's frozen streams."""
    # A previous main snapshot can predate a withdrawal or a local answer.
    # Never carry its projection into a different scope or read grant.
    for existing in workspace.entity_shards.values():
        existing.conversation = None
    for conversation in request.conversations:
        # One entity shard has no scope axis. A mixed-frame batch keeps its
        # separate contexts on the request instead of exposing a merged view.
        if sum(item.partner_entity_id == conversation.partner_entity_id for item in request.conversations) != 1:
            continue
        key = ShardKey(kind="entity", ref=str(conversation.partner_entity_id))
        shard = workspace.ensure_shard(key)
        shard.conversation = conversation
    exclude = {item.knoxel_id for item in request.stimuli}
    for stream in request.streams:
        shard = workspace.ensure_shard(stream.key)
        token_costs = {record_id: record_tokens(request.records, record_id) for record_id in stream.record_ids}
        shard.tail_ids = select_tail(stream.record_ids, token_costs, shard_constants.WORKSPACE_TAIL_TOKENS, exclude)


__all__ = ["group_key", "group_stimuli", "set_tails", "start"]
