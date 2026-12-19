"""Plan retrieved memory for standalone and runtime public replies.

A runtime reply retains the workspace shards of its deciding cycle and adds
retrieval from this planner. A standalone situation has no cycle and uses the
plan directly. Final Story prompt fitting belongs to
``workflows.dialogue_story.context``. The focus decides what the plan looks for:

- a workspace text of the situation,
- the current message,
- optional attention texts,
- the active goals,

each as a weighted query. Required ids enter the ``focus`` lane. The lanes
and budgets come from ``context_plans.yaml``.

Network work embeds the temporary focus queries. Record vectors come from the
store's vector index, because a record body read from the database keeps its
vector on disk. Application startup embeds every missing record.
An explicitly absent encoder leaves direct planning on lexical scoring.
A configured encoder owns transport retries. Its permanent errors and internal
planning errors propagate instead of producing a partial reply context.
Cancellation propagates.
"""
from __future__ import annotations

from workflows.public_speech.context_trace import ContextPlanningTrace, ContextLaneTrace, SemanticContextTrace
from workflows.public_speech.public_context import order_dialogue

from pm import vclock
from pm.context_render.window import (
    ShardContextRequest, ShardContextWindow, WindowIdentities,
    native_private_feature, private_thought_text, public_line,
)

from array import array
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from threading import Event
from typing import TYPE_CHECKING, NamedTuple

import tiktoken
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, JsonValue
from pm.utils import yaml_util

from pm.records.base import RecordBase
from pm.records.memory_records import ActionSchemaRecord, Feature
from pm.memory.context_plan import Focus, PlanSpec, WeightedFocusText, WeightedFocusVector, plan_context
from pm.memory.temporal_context import TemporalHistoryInput, TemporalHistoryItem
from pm.memory.observations import CameraContinuity, VisualQuery, plan_observations
from pm.memory.cluster_membership import ClusterMembership, is_episode_cluster
from pm.records.memory_records import MemoryClusterRecord
from pm.records.enums import FeatureType, ClusterType
from pm.memory.references import referenced_ids
from pm.context_render.memory_tool import render_memory_record, MemoryRecordRenderSettings
from pm.context_render.tokens import text_tokens
from pm.memory.retrieval import candidate, memory_kind, record_text, scoped_records, utc_time
from pm.memory.evidence import evidence_role
from workflows.public_speech.public_context import DialogueTurn, EvidenceItem, ShardStoryLine
from workflows.public_speech.utterances import public_utterance

if TYPE_CHECKING:
    from pm.memory.embeddings import EmbeddingService
    from pm.memory.snapshot import Snapshot

PLANS_FILE = Path(__file__).resolve().parent / "context_plans.yaml"
_ENCODING = tiktoken.get_encoding("o200k_base")


class FocusInput(BaseModel):
    """The texts and ids that a standalone context plan looks for."""

    workspace: str = ""
    current_message: str = ""
    attention_texts: list[str] = Field(default_factory=list[str])
    goals: list[str] = Field(default_factory=list[str])
    required_ids: list[int] = Field(default_factory=list[int])
    exclude_ids: list[int] = Field(default_factory=list[int])
    current_ids: tuple[int, ...] = ()
    selected_action_id: int | None = None
    audience: ShardContextRequest | None = None
    camera: CameraContinuity | None = None
    permitted_runs: frozenset[str] | None = None
    outcome_ids: tuple[int, ...] = ()


class PlannedContext(BaseModel):
    """The dialogue window, the lane-tagged evidence, and the trace of one reply context.

    ``story`` is the rendered workspace shards of the cycle, or empty for a
    standalone plan. ``trace`` is the diagnostic trace of the plan or the
    shard selection. Prompts never read it.
    """

    model_config = ConfigDict(extra="forbid")

    dialogue: list[DialogueTurn] = Field(default_factory=list[DialogueTurn])
    evidence: list[EvidenceItem] = Field(default_factory=list[EvidenceItem])
    observations: tuple[EvidenceItem, ...] | None = None
    story: str = ""
    story_ids: tuple[int, ...] = ()
    shard_lines: tuple[ShardStoryLine, ...] = ()
    shard_window: ShardContextWindow | None = None
    trace: ContextPlanningTrace = Field(default_factory=ContextPlanningTrace)
    temporal_history: TemporalHistoryInput | None = None


def load_plan(name: str, path: Path | None = None) -> PlanSpec:
    """Return one typed named plan from the selected YAML file."""
    data = TypeAdapter(dict[str, dict[str, JsonValue]]).validate_python(
        yaml_util.safe_load((path or PLANS_FILE).read_text(encoding="utf-8")))
    return PlanSpec.model_validate({"name": name, **data[name]})


def focus_queries(focus: FocusInput) -> list[WeightedFocusText]:
    """Weight the workspace parts. The experience and the message weigh most."""
    queries = [WeightedFocusText(weight=1.0, text=focus.workspace),
        WeightedFocusText(weight=1.0, text=focus.current_message)]
    queries += [WeightedFocusText(weight=0.7, text=text) for text in focus.attention_texts]
    queries += [WeightedFocusText(weight=0.3, text=text) for text in focus.goals]
    return [WeightedFocusText(weight=query.weight, text=query.text.strip()) for query in queries if query.text.strip()]


def _scopes(view: Snapshot, ids: Sequence[int]) -> set[tuple[int, str]]:
    """Return the reality scopes of the current stimuli, or the in-world default."""
    scopes: set[tuple[int, str]] = set()
    for key in ids:
        if key in view.revisions:
            record = view.get(key)
            scopes.add((record.scope.reality_id, record.scope.frame.value))
    return scopes or {(-1, "in_world")}


class EmbeddedFocus(NamedTuple):
    """The existing weighted vector contract and its named trace boundary."""

    vectors: list[WeightedFocusVector]
    trace: SemanticContextTrace


async def _embed_focus(
    embeddings: EmbeddingService | None,
    queries: list[WeightedFocusText],
    cancel: Event | None,
) -> EmbeddedFocus:
    """Embed each query. Configured encoder errors retain their real failure."""
    if embeddings is None:
        return EmbeddedFocus([], SemanticContextTrace(status="disabled"))
    vectors: list[WeightedFocusVector] = []
    for query in queries:
        vector = await embeddings.query_vector(query.text, cancel=cancel)
        vectors.append(WeightedFocusVector(weight=query.weight, vector=vector))
    return EmbeddedFocus(vectors, SemanticContextTrace(status="ready", model=embeddings.config.model))


def freeze_temporal_history(view: Snapshot, records: dict[int, RecordBase], focus: FocusInput,
                            embedded: EmbeddedFocus, stored_vectors: Mapping[int, Sequence[float] | None] | None = None) -> TemporalHistoryInput:
    """Freeze source membership beside citations for the final Story prompt fitter."""
    items: list[TemporalHistoryItem] = []
    membership = ClusterMembership.from_snapshot(view)
    # Score a source by the vector memory holds for it. A record body read from the
    # database keeps that vector on disk, so read the group in one query here.
    if stored_vectors is None:
        stored_vectors = view.vectors(records) if embedded.vectors else {}
    anchors = set(focus.current_ids)
    intention_ids: set[int] = set()
    direct_causes: set[int] = set()
    if focus.selected_action_id is not None:
        anchors.add(focus.selected_action_id)
    for anchor_id in anchors:
        if anchor_id not in view.revisions:
            continue
        anchor = view.get(anchor_id)
        if isinstance(anchor, ActionSchemaRecord):
            intention_ids.update(anchor.intention_ids)
        if anchor.lineage is not None:
            direct_causes.update(anchor.lineage.parent_record_ids)
            direct_causes.update(anchor.lineage.source_event_ids)
            intention_ids.update(anchor.lineage.intention_ids)
    for record_id, record in records.items():
        if record_id in focus.current_ids:
            continue
        covered_feature_ids: tuple[int, ...] = ()
        public_dialogue = False
        if isinstance(record, Feature):
            if not record.causal:
                continue
            kind = "feature"
            level = 0
            feature_type = record.feature_type
            source = record.override_source or ""
            if not source and record.entity_id in view.revisions:
                source = view.get(record.entity_id).content
            if record.feature_type == FeatureType.Dialogue:
                utterance = public_utterance(view, record)
                if utterance is not None:
                    public_dialogue = True
                    source = utterance.speaker
            content = record.content if record.feature_type == FeatureType.Dialogue else render_memory_record(
                record, MemoryRecordRenderSettings(include_identity=False))
            if memory_kind(record) == "internal_state":
                content = record_text(record)
            if record.feature_type == FeatureType.InnerMonologue:
                companion = focus.audience.companion_name if focus.audience is not None else record.source
                content = private_thought_text(record, companion)
            evidence_ids = referenced_ids(record)
        elif isinstance(record, MemoryClusterRecord) and (
                record.cluster_type == ClusterType.Temporal or is_episode_cluster(record)):
            kind = "summary"
            level = record.level
            feature_type = None
            source = record.type.value
            content = render_memory_record(record, MemoryRecordRenderSettings(include_identity=False))
            covered_feature_ids = tuple(sorted(membership.source_ids(record)))
            evidence_ids = membership.evidence_ids(record)
        else:
            continue
        relevance = 0.0
        vector = stored_vectors.get(record_id) or record.embedding
        if vector:
            for query in embedded.vectors:
                if len(query.vector) != len(vector):
                    raise ValueError(f"History source {record_id} embedding dimension differs from focus.")
                similarity = sum(left * right for left, right in zip(query.vector, vector, strict=True))
                relevance = max(relevance, query.weight * similarity)
        if isinstance(record, Feature):
            linked = record_id in direct_causes
            lineage = record.lineage
            if lineage is not None:
                linked = (linked or not anchors.isdisjoint(lineage.parent_record_ids)
                          or not anchors.isdisjoint(lineage.source_event_ids)
                          or not intention_ids.isdisjoint(lineage.intention_ids))
            if linked:
                relevance += 0.10
        items.append(TemporalHistoryItem(record_id=record_id, started_at=utc_time(record.timestamp_world_begin),
            ended_at=utc_time(record.timestamp_world_end), kind=kind, level=level, content=content, source=source,
            feature_type=feature_type, evidence_role=evidence_role(view, record),
            public_utterance=public_dialogue, source_ids=tuple(sorted(evidence_ids)), covered_feature_ids=covered_feature_ids, relevance=relevance,
            token_cost=max(1, text_tokens(content))))
    return TemporalHistoryInput(items=tuple(items))


async def plan_reply_context(view: Snapshot, plan_name: str, focus: FocusInput,
                             embeddings: EmbeddingService | None = None, *,
                             now: datetime | None = None, cancel: Event | None = None,
                             total_tokens: int | None = None) -> PlannedContext:
    """Plan one reply's context from a frozen MemoryStore view.

    Scope comes from the current stimuli, so imagined or other-reality records
    never enter. The current stimuli themselves are excluded from every lane;
    the prompt shows them as the current line.
    """
    spec = load_plan(plan_name)
    # Shard dialogue already on the page belongs in exclude_ids. Only the
    # current stimuli establish which realities and frames may supply history.
    scope_ids = focus.current_ids or focus.exclude_ids
    records, _ = scoped_records(view, scopes=_scopes(view, scope_ids))
    if focus.audience is not None:
        # The lifetime catalog and the ranked lanes must honor the same
        # addressee boundary as the transcript, including mixed summaries.
        identities = WindowIdentities.from_view(view, focus.audience)
        hidden: set[int] = set(focus.outcome_ids)
        from workflows.main_cognition.run_outcomes import hidden_report
        for key, record in records.items():
            if hidden_report(record, focus.permitted_runs):
                hidden.add(key)
            if not isinstance(record, Feature):
                continue
            if record.feature_type == FeatureType.Dialogue:
                if public_line(view, record, focus.audience, identities) is None:
                    hidden.add(key)
            elif record.feature_type in (FeatureType.InnerMonologue, FeatureType.Thought):
                if (not focus.audience.visible(record)
                        or not native_private_feature(record, focus.audience.companion_name, identities.companion_id)):
                    hidden.add(key)
        membership = ClusterMembership.from_snapshot(view)
        for key, record in records.items():
            if isinstance(record, MemoryClusterRecord) and not hidden.isdisjoint(membership.source_ids(record)):
                hidden.add(key)
        for key in hidden:
            records.pop(key)
    from pm.llm.token_estimate import record_tokens
    token_costs = {key: record_tokens(record_text(record)) for key, record in records.items()}
    # The optimizer needs one entry per candidate and tolerates a missing vector,
    # so build the complete map here. A record written in this process still holds
    # its own vector; a body read from the database keeps it in the vector index.
    vectors: dict[int, Sequence[float] | None] = {}
    keys = list(records)
    for start in range(0, len(keys), 256):
        group = keys[start:start + 256]
        stored = view.vectors(group)
        for key in group:
            vector = records[key].embedding or stored.get(key)
            vectors[key] = array("f", vector) if vector else None

    queries = focus_queries(focus)
    embedded_focus = await _embed_focus(embeddings, queries, cancel)
    temporal_history = None
    if any(lane.name == "history" for lane in spec.lanes):
        temporal_history = freeze_temporal_history(view, records, focus, embedded_focus, vectors)
        spec.lanes = [lane for lane in spec.lanes if lane.name != "history"]
        spec.priority = [name for name in spec.priority if name != "history"]
    focus_model = Focus(texts=queries, vectors=embedded_focus.vectors, required_ids=focus.required_ids, exclude_ids=focus.exclude_ids)
    now = now or vclock.utcnow()
    plan = plan_context(records, spec, focus_model, vectors=vectors, token_costs=token_costs, now=now,
                        total_tokens=total_tokens)
    embedded = 0
    dialogue: list[DialogueTurn] = []
    evidence: list[EvidenceItem] = []
    for lane in plan.lanes:
        for key in lane.ids:
            rec = records[key]
            if isinstance(rec, Feature):
                utterance = public_utterance(view, rec)
                if utterance is not None:
                    dialogue.append(utterance)
                    continue
            item = candidate(view, key, rec, score=lane.scores.get(key, 0.0))
            item.lane = lane.name
            evidence.append(item)
    dialogue = order_dialogue(dialogue)
    trace = ContextPlanningTrace(plan=plan.spec, semantic=embedded_focus.trace, new_embeddings=embedded,
        rounds=tuple(plan.rounds), lanes=tuple(ContextLaneTrace(name=lane.name, budget=lane.budget,
            used=lane.used, selected=len(lane.ids), candidates=lane.candidates, exhausted=lane.exhausted,
            competing=tuple(lane.competing[:4])) for lane in plan.lanes))
    result = PlannedContext(dialogue=dialogue, evidence=evidence, trace=trace, temporal_history=temporal_history)
    if focus.audience is not None and view.embedding_index is not None and view.embedding_index.visual.profile:
        # Reuse the planner's existing current-message vector. The writer
        # and its reviewer receive this fixed selection across retries.
        vector_index = 1 if focus.workspace.strip() and focus.current_message.strip() else 0
        vector = embedded_focus.vectors[vector_index].vector if embedded_focus.vectors else []
        result.observations = plan_observations(view, VisualQuery(
            permitted=records.keys(), audience=focus.audience, text=focus.current_message, vector=vector,
            selected=frozenset(item.knoxel_id for item in evidence), camera=focus.camera))
    return result


__all__ = ["FocusInput", "PlannedContext", "focus_queries", "load_plan", "plan_reply_context"]
