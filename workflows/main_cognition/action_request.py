"""Build the typed action request of one routed decision.

Main cognition publishes one :class:`~workflows.main_cognition.schemas.ActionRequest`
for each released dispatch. The public workflows answer the partner of the
request and read the workspace shards that it carries. Task replies build a
request without a cycle and use the same helpers on the newest cycle state.
"""
from __future__ import annotations

from copy import deepcopy

from collections.abc import Iterable

from pm.records.workspace import SELF_SHARD, GlobalWorkspace, ShardKey

from workflows.main_cognition.schemas import RequestShard


def partner_key(group: ShardKey, user_entity_id: int | None) -> ShardKey | None:
    """Return the entity shard key of the partner that a reply to ``group`` addresses.

    A reply to an entity group addresses that entity. A reply to the self
    group or to a workflow group addresses the user. Without an entity
    record for the user, the partner has no shard and the result is None.
    """
    if group.kind == "entity":
        return group
    return ShardKey(kind="entity", ref=str(user_entity_id)) if user_entity_id is not None else None


def prepare_request_workspace(workspace: GlobalWorkspace, group: ShardKey,
                              partner: ShardKey | None) -> GlobalWorkspace:
    """Open newly encountered groups on a producer-owned copy of an accepted workspace.

    Only producers that can be the first to encounter an entity or workflow
    do this. After intake the deciding cycle must already have every shard.
    """
    prepared = deepcopy(workspace)
    prepared.ensure_shard(group)
    if partner is not None:
        prepared.ensure_shard(partner)
    return prepared


def request_shards(workspace: GlobalWorkspace, group: ShardKey, partner: ShardKey | None,
                   labels: dict[ShardKey, str], hidden: Iterable[int] = ()) -> list[RequestShard]:
    """Return the shards that a request carries: self, the partner, and a workflow group.

    The shards are copies, so a later cycle cannot change a stored request.
    The producer must initialize each partner and group before dispatch.
    ``labels`` holds the
    story name of a shard key. ``hidden`` holds the record ids that the
    copies leave out of every tail: the experiences of this cycle that
    belong to other groups (``ExperienceResult.hidden_for``). So the reply
    to one group does not read the content of another group.
    """
    left_out = set(hidden)
    keys = [SELF_SHARD, *([partner] if partner is not None else []),
            *([group] if group.kind == "workflow" else [])]
    shards: list[RequestShard] = []
    for key in dict.fromkeys(keys):
        if not workspace.has_shard(key):
            raise KeyError(f"Action dispatch for {group} requires missing workspace shard {key}.")
        shard = deepcopy(workspace.shard(key))
        shard.tail_ids = [record_id for record_id in shard.tail_ids if record_id not in left_out]
        shards.append(RequestShard(name=labels[key], shard=shard))
    return shards


__all__ = ["partner_key", "prepare_request_workspace", "request_shards"]
