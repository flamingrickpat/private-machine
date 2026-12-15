"""Anchor accepted main guidance within Story's actual dialogue history.

See :mod:`workflows.dialogue_story.host` for speech ownership. This projection
reads the exact accepted main state and original action records. It does not
consume intentions or invent a new decision for a conversational continuation.
The main snapshot frontier, rather than its later completion time, determines
where its private context belongs. The opening character frame draws on the
stable records already selected for the writer. Current observations belong
to the director at their recorded time.
"""
from __future__ import annotations

from collections.abc import Sequence

from pm.context_render.window import ShardContextWindow
from pm.memory.snapshot import CommitOrder, Snapshot
from pm.memory.store import MemoryStore
from pm.memory.dependencies import capture_source
from pm.records.base import RecordBase
from pydantic import AliasPath, BaseModel, Field
from pm.records.cognitive_records import Intention
from pm.records.enums import FeatureType
from pm.records.memory_records import ActionSchemaRecord, DeclarativeFactRecord, Feature, Narrative, SemanticRecord
from pm.records.taxonomy import MemoryVolatility, RecordStatus, TruthStatus
from pm.records.workspace import SELF_SHARD, ShardKey
from workflows.dialogue_story.schemas import StoryGuidance
from workflows.main_cognition.affect import regulation_mode
from workflows.main_cognition.action_request import prepare_request_workspace, request_shards
from workflows.main_cognition.schemas import ActionRequest, PendingDispatch
from workflows.public_speech.public_context import EvidenceItem, feelings_in_words
from workflows.public_speech.shard_context import shard_context


def opening_reference_ids(view: Snapshot, evidence: Sequence[EvidenceItem], companion_name: str) -> tuple[int, ...]:
    """Identify the selected self-narratives and stable facts appropriate to the character frame."""
    selected: list[int] = []
    for item in evidence:
        if item.historical:
            continue
        record = view.get(item.knoxel_id)
        if isinstance(record, Narrative):
            if record.target_name == companion_name:
                selected.append(record.id)
        elif isinstance(record, DeclarativeFactRecord) and record.time_dependent == 0:
            selected.append(record.id)
        elif isinstance(record, SemanticRecord) and record.volatility == MemoryVolatility.Stable:
            if record.status == RecordStatus.Active and record.truth_status == TruthStatus.Truth:
                selected.append(record.id)
    return tuple(selected)


class MinecraftLifeTransition(BaseModel):
    previous_session: str | None = Field(default=None, validation_alias=AliasPath("previous_conditions", "life", "body_session"))
    previous_deaths: int | None = Field(default=None, validation_alias=AliasPath("previous_conditions", "life", "death_count"))
    observed_session: str | None = Field(default=None, validation_alias=AliasPath("evidence", "body_session"))
    observed_deaths: int | None = Field(default=None, validation_alias=AliasPath("evidence", "death_count"))


def death_after_guidance(view: Snapshot, later_ids: frozenset[int], scope_source_id: int) -> int | None:
    """Check only life changes already visible to this reply, including delayed producers."""
    scope = view.get(scope_source_id).scope
    for record_id in sorted(later_ids, key=view.commit_order, reverse=True):
        record = view.get(record_id)
        if not isinstance(record, Feature) or record.feature_type != FeatureType.WorldEvent or record.scope != scope:
            continue
        if record.metadata.get("origin") != "minecraft.world":
            continue
        life = MinecraftLifeTransition.model_validate(record.metadata)
        if (life.previous_session and life.previous_session == life.observed_session
                and life.previous_deaths is not None and life.observed_deaths is not None
                and life.observed_deaths > life.previous_deaths):
            return record.id
    return None


def accepted_story_guidance(ghost: MemoryStore, request: ActionRequest, window: ShardContextWindow,
                            view: Snapshot, permitted_runs: frozenset[str],
                            outcome_ids: tuple[int, ...]) -> StoryGuidance | None:
    """Project this reply's main frame, with only its still-valid speech choice.

    Task receipts and standalone situations keep their existing current
    directive. Runtime main/interaction replies require their actual GWT state;
    missing state or a missing snapshot frontier is an internal contract error.
    """
    if request.action_origin == "task_reply" or request.gwt_tick is None:
        return None
    with ghost.lock:
        state = ghost.main_state_at(view, request.gwt_tick)
        frontier = state.interval_reviewed_through
        if frontier is None:
            raise ValueError("Story guidance requires the accepted main snapshot frontier.")
        action: ActionSchemaRecord | None = None
        historical_request: ActionRequest | None = None
        scopes = {view.get(item.knoxel_id).scope for item in request.stimuli}
        for dispatch in state.dispatches:
            if dispatch.workflow != "dialogue_story":
                continue
            if dispatch.action_id is None:
                raise ValueError("An accepted main dispatch requires its committed action id.")
            candidate = view.get(dispatch.action_id)
            if not isinstance(candidate, ActionSchemaRecord):
                raise TypeError("A main Story dispatch must name an ActionSchemaRecord.")
            metadata = PendingDispatch.model_validate(candidate.metadata)
            original = metadata.dispatch_payload
            if original.partner_entity_id != request.partner_entity_id:
                continue
            original_scopes = {view.get(item.knoxel_id).scope for item in original.stimuli}
            if scopes and not scopes.intersection(original_scopes or {candidate.scope}):
                continue
            if metadata.dispatch_status == "deferred":
                continue
            action = candidate
            historical_request = original
        if historical_request is None:
            partner = (ShardKey(kind="entity", ref=str(request.partner_entity_id))
                       if request.partner_entity_id is not None else None)
            labels: dict[ShardKey, str] = {}
            for key in (SELF_SHARD, request.group, partner):
                if key is None:
                    continue
                if key.kind == "self":
                    labels[key] = ghost.get_companion_name()
                elif key.kind == "entity":
                    labels[key] = view.get_entity_name(int(key.ref))
                else:
                    labels[key] = key.ref
            workspace = prepare_request_workspace(state.workspace, request.group, partner)
            shards = request_shards(workspace, request.group, partner, labels)  # pm-lint: allow PM005 -- labels keyed by ShardKey
            for item in shards:
                item.shard.items = [entry for entry in item.shard.items
                                    if (not scopes or view.get(entry.record_id).scope in scopes)
                                    and not _subjective_experience(view.get(entry.record_id))]
                item.shard.tail_ids = [key for key in item.shard.tail_ids
                                       if (not scopes or view.get(key).scope in scopes)
                                       and not _subjective_experience(view.get(key))]
            historical_request = request.model_copy(update={"shards": shards, "entity_contexts": [], "workspace": ""})
        planned = shard_context(view, historical_request, ghost.get_companion_name(),
                                window=window, historical_frame=True, permitted_runs=permitted_runs,
                                outcome_ids=outcome_ids)
        goals: list[str] = []
        source_ids = {frontier}
        for item in historical_request.shards:
            source_ids.update(item.shard.item_ids())
            source_ids.update(item.shard.tail_ids)
        if action is not None:
            source_ids.add(action.id)
            for intention_id in action.intention_ids:
                intention = view.get(intention_id)
                if not isinstance(intention, Intention):
                    raise TypeError("A governing intention must name an Intention record.")
                goals.append(intention.content)
                source_ids.add(intention_id)
        sequence = state.interval_reviewed_sequence
        if sequence is None:
            sequence = view.commit_order(frontier).sequence
        boundary = CommitOrder(sequence, frontier)
        later_ids = frozenset(key for key in view.revisions if view.commit_order(key) > boundary)
        return StoryGuidance(tick_id=state.tick_id, through_record_id=frontier, later_ids=later_ids,
            observed_at_utc=view.get(frontier).timestamp_world_begin,
            shard_story=planned.story, shard_story_ids=planned.story_ids, shard_lines=planned.shard_lines,
            workspace=historical_request.workspace,
            feelings=feelings_in_words(state.mental_state),
            regulation=regulation_mode(state.mental_state, state.mental_state),
            goals=tuple(goals), selected_action=action.content if action is not None else "",
            sources=tuple(capture_source(view, record_id, current_head=False) for record_id in sorted(source_ids)))


def _subjective_experience(record: RecordBase) -> bool:
    """Recognize group-private experience that requires its original dispatch projection."""
    return isinstance(record, Feature) and record.feature_type == FeatureType.SubjectiveExperience
