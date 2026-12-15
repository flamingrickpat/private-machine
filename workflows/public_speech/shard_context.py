"""Freeze one partner's live context while retaining the deciding workspace.

The dispatch owns its original action and shard items. A writer reads a new
window once, at the beginning of a reply. This refreshes both dialogue and
private activity without changing past guidance. Only the writer sees these
private thoughts. They supply neither public evidence nor deception intent.
"""
from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime

from pydantic import BaseModel

from pm import shard_constants
from pm.context_render.story import story_line
from pm.context_render.window import (
    ShardContextRequest, ShardContextWindow, capture_shard_context, native_private_feature, private_thought_text,
)
from pm.records.base import RecordScope
from pm.memory.retrieval import candidate
from pm.memory.snapshot import Snapshot
from pm.records.enums import FeatureType, SourceKind
from pm.records.memory_records import Feature
from pm.records.workspace import SELF_SHARD, ShardKey
from workflows.entity_context.projection import render_entity_context
from workflows.main_cognition.csm_view import record_view
from workflows.main_cognition.phases.model import phase_prompts
from workflows.main_cognition.schemas import ActionRequest, RecordView
from workflows.main_cognition.story_prefix import shard_block
from workflows.public_speech.context_planning import PlannedContext
from workflows.public_speech.context_trace import (
    ContextPlanningTrace,
    ContextShardTrace,
)
from workflows.public_speech.public_context import DialogueTurn, EvidenceItem, ShardStoryLine, order_dialogue


#: Feature types of the self tail that the Story transcript shows as thoughts.
THOUGHT_TYPES = frozenset({FeatureType.Thought, FeatureType.InnerMonologue})
#: The text between two rendered shard blocks.
BLOCK_SEPARATOR = chr(10) * 2


def exchange_thoughts(dialogue: list[Feature], thoughts: list[Feature]) -> list[Feature]:
    """Return the thoughts that belong to the exchange of ``dialogue``, oldest first.

    A thought belongs to the exchange when it is not older than the oldest
    line of ``dialogue``. Of these, the newest ``DIALOGUE_THOUGHT_LIMIT``
    remain. Without dialogue, only the newest thoughts remain.
    """
    ordered = sorted(thoughts, key=lambda record: (record.timestamp_world_begin, record.id))
    if dialogue:
        start = min(record.timestamp_world_begin for record in dialogue)
        ordered = [record for record in ordered if record.timestamp_world_begin >= start]
    return ordered[-shard_constants.DIALOGUE_THOUGHT_LIMIT:]


class ReplyLink(BaseModel):
    """The committed utterance names the exchanges that it answered."""

    responding_to_ids: tuple[int, ...] = ()


def reply_scopes(view: Snapshot, request: ActionRequest) -> tuple[RecordScope, ...]:
    """Use the accepted stimuli or the original action when there is no stimulus."""
    scopes = tuple(dict.fromkeys(view.get(item.knoxel_id).scope for item in request.stimuli))
    if scopes:
        return scopes
    if request.knoxel_id is not None:
        return (view.get(request.knoxel_id).scope,)
    return (RecordScope(),)


def capture_reply_window(view: Snapshot, request: ActionRequest, companion_name: str,
                         user_name: str, as_of_utc: datetime, main_tick: int | None,
                         late_ids: Sequence[int] = ()) -> ShardContextWindow:
    """Capture a directed conversation and the companion's current private window.

    A task result reports on an earlier question. Later conversation about
    unrelated work stays out. An already committed reply to the *same*
    exchange belongs after the question. Identity, never the wording of an
    admission, establishes this connection.
    """
    input_ids = {item.knoxel_id for item in request.stimuli}
    before_id: int | None = None
    acknowledgements: set[int] = set()
    if request.action_origin == "task_reply" and input_ids:
        before_id = min(input_ids)
        if request.task_receipt is not None and not request.task_receipt.admission_only:
            for record in view.all_knoxels.values():
                if record.id <= before_id or not isinstance(record, Feature):
                    continue
                if (record.feature_type != FeatureType.Dialogue or record.provenance is None
                        or record.provenance.source_kind != SourceKind.Self):
                    continue
                link = ReplyLink.model_validate(record.metadata)
                if input_ids.intersection(link.responding_to_ids):
                    acknowledgements.add(record.id)
    return capture_shard_context(view, ShardContextRequest(
        companion_name=companion_name, user_name=user_name,
        partner_entity_id=request.partner_entity_id, partner_name=request.partner_name or user_name,
        as_of_utc=as_of_utc, main_tick=main_tick, scopes=reply_scopes(view, request),
        excluded_ids=frozenset(input_ids.union(late_ids)), native_entity=request.partner_entity_id is not None,
        dialogue_before_id=before_id, dialogue_after_ids=frozenset(acknowledgements)))


def _views(view: Snapshot, request: ActionRequest, *, workflow_only: bool) -> dict[int, RecordView]:  # pm-lint: allow PM004 -- knoxel ID index
    """Require the producer's shards and resolve every reference at the read boundary."""
    required = {request.group}
    consumer = "workflow" if workflow_only else "speech"
    main_tick = request.workspace_receipt.request.main_tick if request.workspace_receipt else request.gwt_tick
    if not workflow_only:
        required.add(SELF_SHARD)
        if request.partner_entity_id is not None:
            required.add(ShardKey(kind="entity", ref=str(request.partner_entity_id)))
    present = {item.shard.key for item in request.shards}
    for key in required:
        if key not in present:
            raise KeyError(f"{consumer} at main tick {main_tick} requires missing shard {key}.")
    records: dict[int, RecordView] = {}  # pm-lint: allow PM004 -- knoxel ID index
    for item in request.shards:
        for record_id in [*item.shard.item_ids(), *item.shard.tail_ids]:
            if record_id in records:
                continue
            try:
                records[record_id] = record_view(view.get(record_id))
            except KeyError as error:
                raise KeyError(f"{consumer} at main tick {main_tick} requires missing "
                               f"record {record_id} in shard {item.shard.key}.") from error
    for context in request.entity_contexts:
        if context.head_receipt_id in records:
            records[context.head_receipt_id].content = render_entity_context(context)
    return records


def shard_story(view: Snapshot, request: ActionRequest, companion_name: str) -> str:
    """Render a managed workflow's pinned items and its one live window."""
    records = _views(view, request, workflow_only=True)
    window = request.shard_window
    if window is None:
        raise ValueError(f"Workflow {request.group} at main tick {request.gwt_tick} requires a shard window.")
    seen = set(window.source_ids) | set(window.request.excluded_ids)
    companion_id = view.entity_id_for_content(companion_name)
    for key in records:
        record = view.get(key)
        if not window.request.visible(record) or (
                isinstance(record, Feature) and not native_private_feature(record, companion_name, companion_id)):
            seen.add(key)
    prompts = phase_prompts("story")
    blocks: list[str] = []
    for item in request.shards:
        items = [key for key in item.shard.item_ids() if key not in seen
                 and records[key].feature_type != FeatureType.Dialogue.value]
        seen.update(items)
        tail = [key for key in item.shard.tail_ids if key not in seen
                and records[key].feature_type != FeatureType.Dialogue.value]
        seen.update(tail)
        if items or tail:
            blocks.append(shard_block(prompts, item.shard.key, item.name, companion_name, records, items, tail))
    if window.source_ids:
        blocks.append(window.render())
    return BLOCK_SEPARATOR.join(blocks)


def shard_context(view: Snapshot, request: ActionRequest, companion_name: str, *,
                  window: ShardContextWindow, late_ids: Sequence[int] = (),
                  historical_frame: bool = False, permitted_runs: frozenset[str] | None = None,
                  outcome_ids: tuple[int, ...] = ()) -> PlannedContext:
    """Use current speech exactly once and keep older guidance at the original frame.

    A historical frame consumes only its dispatch items. The same fresh IDs
    serve as exclusions there, so a thought or line cannot appear at two times.
    Selected native self memories remain available even with the extra window
    disabled. A missing referenced record fails before generation.
    """
    records = _views(view, request, workflow_only=False)
    dialogue: list[DialogueTurn] = []
    prior_speech: list[Feature] = []
    if not historical_frame:
        for line in window.dialogue:
            record = view.get(line.record_id)
            if not isinstance(record, Feature):
                raise TypeError(f"Dialogue record {line.record_id} is not a feature.")
            prior_speech.append(record)
            dialogue.append(DialogueTurn(speaker=line.speaker, text=line.text, knoxel_id=line.record_id,
                                        timestamp=line.timestamp.isoformat()))
    from workflows.main_cognition.run_outcomes import hidden_report
    hidden = set(window.source_ids) | set(window.request.excluded_ids) | set(outcome_ids)
    empty: set[int] = set()
    thoughts: list[Feature] = []
    native_items = {key for item in request.shards for key in item.shard.item_ids()}
    companion_id = view.entity_id_for_content(companion_name)
    for item in request.shards:
        for record_id in [*item.shard.item_ids(), *item.shard.tail_ids]:
            record = view.get(record_id)
            if not window.request.visible(record) or hidden_report(record, permitted_runs):
                hidden.add(record_id)
            if not isinstance(record, Feature):
                continue
            if not native_private_feature(record, companion_name, companion_id):
                hidden.add(record_id)
            if record.feature_type == FeatureType.Dialogue or record.feature_type in THOUGHT_TYPES:
                if not record.content.strip():
                    empty.add(record_id)
                if record.feature_type == FeatureType.Dialogue:
                    hidden.add(record_id)
            if (item.shard.key == SELF_SHARD and record_id in item.shard.tail_ids
                    and record.feature_type in THOUGHT_TYPES and record_id not in hidden
                    and record_id not in native_items):
                hidden.add(record_id)
                if record_id not in empty and not historical_frame:
                    thoughts.append(record)
    retained = exchange_thoughts(prior_speech, thoughts)
    for thought in retained:
        dialogue.append(DialogueTurn(speaker=companion_name, text=private_thought_text(thought, companion_name),
                                     knoxel_id=thought.id, timestamp=thought.timestamp_world_begin.isoformat(),
                                     kind="thought"))
    hidden.update(empty)
    prompts = phase_prompts("story")
    blocks: list[str] = []
    story_ids: list[int] = []
    shard_lines: list[ShardStoryLine] = []
    evidence: list[EvidenceItem] = []
    transcript_ids = {turn.knoxel_id for turn in dialogue}
    supplied: set[int] = set()
    for item in request.shards:
        items = [key for key in item.shard.item_ids() if key not in hidden]
        hidden.update(items)
        tail = [key for key in item.shard.tail_ids if key not in hidden]
        hidden.update(tail)
        story_ids.extend([*items, *tail])
        incumbents = {entry.record_id: entry for entry in item.shard.items}
        for key in [*items, *tail]:
            source = records[key]
            incumbent = incumbents.get(key)
            shard_lines.append(ShardStoryLine(
                timestamp=view.get(key).timestamp_world_begin, record_id=key, text=story_line(source, with_id=False),
                activation=incumbent.activation_at_entry if incumbent else 0.0,
                required=bool(incumbent and incumbent.required_by), feature_type=source.feature_type))
        if items or tail:
            blocks.append(shard_block(prompts, item.shard.key, item.name, companion_name, records,
                                      items, tail, verbatim_tail=len(tail) < len(item.shard.tail_ids)))
        for key in [*item.shard.item_ids(), *item.shard.tail_ids]:
            if key in supplied or (key not in story_ids and key not in transcript_ids and key not in empty):
                continue
            supplied.add(key)
            entry = candidate(view, key, view.get(key))
            if any(context.head_receipt_id == key for context in request.entity_contexts):
                entry.text = records[key].content
            entry.lane = f"shard:{item.name}"
            evidence.append(entry)
    trace = ContextPlanningTrace(source="shards",
        shards=tuple(ContextShardTrace(name=item.name, key=item.shard.key,
            items=len(item.shard.items), tail=len(item.shard.tail_ids)) for item in request.shards),
        transcript=len(dialogue), empty_transcript_ids=tuple(sorted(empty)), late_ids=tuple(sorted(late_ids)))
    return PlannedContext(dialogue=order_dialogue(dialogue), evidence=evidence, shard_window=window,
                          story_ids=tuple(story_ids), story=BLOCK_SEPARATOR.join(blocks), trace=trace,
                          shard_lines=tuple(shard_lines))
