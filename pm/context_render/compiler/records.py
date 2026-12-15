"""Freeze record identity and task-relevant typed fields under the memory owner's read grant.

Projections copy immutable values out of the live record. The original source
fingerprint covers its meaning. Each capture keeps scope, provenance, causal
time and lineage even when a printer displays only the body. Pending keys
belong to one invocation and cannot authorize reads in a later invocation.
"""
from __future__ import annotations

from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field
from pm.memory.dependencies import source_fingerprint
from pm.records import enums, taxonomy
from pm.records.base import Provenance, RecordBase, RecordKind, RecordScope, uses_physical_tick
from pm.records.lineage import RecordLineage
from pm.records.codelet_records import CodeletPercept, ModuleOutput, Structure
from pm.records.cognitive_records import (
    AttentionFrameRecord, AttentionRecord, BeliefRecord, BeliefShiftRecord, ExpectationRecord,
    Intention, OntologyBindingRecord, OntologyTermRecord,
)
from pm.records.graph_records import ConceptNode, GraphEdge, GraphNode
from pm.records.memory_records import (
    Action, ActionSchemaRecord, CauseEffectRecord, CoversTicksEventsRecord, DeclarativeFactRecord, Entity,
    Feature, MemoryClusterRecord, Narrative, RealityRecord, SemanticRecord, Stimulus,
)
from pm.records.qualia_records import QualeRecord
from pm.records.world_records import BodyEpisodeRecord, ExecutableSkillRecord, WorldObjectRecord, WorldPlaceRecord


class Projection(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", from_attributes=True)


class CommittedRecordKey(Projection):
    kind: Literal["committed"] = "committed"
    ghost_id: str = Field(min_length=1)
    record_id: int = Field(gt=0)


class PendingRecordKey(Projection):
    kind: Literal["pending"] = "pending"
    invocation_id: str = Field(min_length=1)
    record_id: int = Field(lt=0)


RecordKey = Annotated[CommittedRecordKey | PendingRecordKey, Field(discriminator="kind")]


class GrantedRecord(Projection):
    key: RecordKey
    revision: int = Field(ge=1)
    fingerprint: str = Field(min_length=1)
    scope: RecordScope


class ReadGrant(Projection):
    ghost_id: str = Field(min_length=1)
    invocation_id: str = Field(min_length=1)
    records: tuple[GrantedRecord, ...]


class FeatureFields(Projection):
    kind: Literal["Feature"] = "Feature"
    feature_type: enums.FeatureType
    entity_id: int
    addressee_entity_id: int
    causal: bool
    interlocus: enums.InterlocusType


class EntityFields(Projection):
    kind: Literal["Entity"] = "Entity"
    aliases: tuple[str, ...]
    entity_class: enums.EntityClass


class DeclarativeFactFields(Projection):
    kind: Literal["DeclarativeFactRecord"] = "DeclarativeFactRecord"
    source_cluster_id: int | None
    category: tuple[str, ...]
    epistemic_status: taxonomy.EpistemicStatus
    confidence: float | None
    record_type: taxonomy.RecordType
    subject_entity_id: int
    importance: float


class SemanticFields(Projection):
    kind: Literal["SemanticRecord"] = "SemanticRecord"
    subject_entity_id: int
    importance: float
    epistemic_status: taxonomy.EpistemicStatus
    truth_status: taxonomy.TruthStatus
    volatility: taxonomy.MemoryVolatility
    confidence: float | None
    source_knoxel_ids: tuple[int, ...]
    related_record_ids: tuple[int, ...]
    supports_record_ids: tuple[int, ...]
    contradicted_by_record_ids: tuple[int, ...]


class ActionSchemaFields(Projection):
    kind: Literal["ActionSchemaRecord"] = "ActionSchemaRecord"
    action_type: enums.ActionType
    status: enums.ActionSchemaStatus
    intention_ids: tuple[int, ...]
    execution_mode: enums.ActionSchemaExecutionMode
    verbalized_by: enums.ActionSchemaVerbalization


class NarrativeFields(Projection):
    kind: Literal["Narrative"] = "Narrative"
    narrative_type: enums.NarrativeTypes
    entity_id: int
    last_refined_with_tick: int | None


class MemoryClusterFields(Projection):
    kind: Literal["MemoryClusterRecord"] = "MemoryClusterRecord"
    level: int
    cluster_type: enums.ClusterType
    included_event_ids: str | None
    included_cluster_ids: str | None
    temporal_key: str | None


class IntentionFields(Projection):
    kind: Literal["Intention"] = "Intention"
    entity_id: int
    urgency: float
    incentive_salience: float
    precursor_ids: tuple[int, ...]
    status: str


class ExpectationFields(Projection):
    kind: Literal["ExpectationRecord"] = "ExpectationRecord"
    expected_outcome: str
    status: str
    evidence_ids: tuple[int, ...]
    observation_ids: tuple[int, ...]
    about_entity_ids: tuple[int, ...]
    uncertainty: float
    urgency: float


class OntologyBindingFields(Projection):
    kind: Literal["OntologyBindingRecord"] = "OntologyBindingRecord"
    term_id: int
    bound_knoxel_ids: tuple[int, ...]
    fit_score: float


class OntologyTermFields(Projection):
    kind: Literal["OntologyTermRecord"] = "OntologyTermRecord"
    term: str
    term_kind: str
    definition: str
    usage_rule: str
    related_term_ids: tuple[int, ...]


class GraphEdgeFields(Projection):
    kind: Literal["GraphEdge"] = "GraphEdge"
    label: str
    source_id: int
    target_id: int
    fact_text: str
    confidence: float | None
    valid_at: datetime | None
    invalid_at: datetime | None


class GraphNodeFields(Projection):
    kind: Literal["GraphNode"] = "GraphNode"
    name: str
    labels: tuple[str, ...]
    concept_id: int


class ConceptNodeFields(Projection):
    kind: Literal["ConceptNode"] = "ConceptNode"
    description: str
    entity_id: int | None
    parent_concept_id: int | None


class StructureFields(Projection):
    kind: Literal["Structure"] = "Structure"
    internal_knoxel_ids: tuple[int, ...]
    structure_ids: tuple[int, ...]
    predecessor_id: int | None


class CodeletPerceptFields(Projection):
    kind: Literal["CodeletPercept"] = "CodeletPercept"
    codelet_name: str
    internal_knoxel_ids: tuple[int, ...]
    causal: bool


class BodyEpisodeFields(Projection):
    kind: Literal["BodyEpisodeRecord"] = "BodyEpisodeRecord"
    body_id: str
    goal: str | None
    outcome: str
    action_count: int


class ActionFields(Projection):
    kind: Literal["Action"] = "Action"
    action_type: enums.ActionType
    generated_expectation_ids: tuple[int, ...]


class StimulusFields(Projection):
    kind: Literal["Stimulus"] = "Stimulus"
    source: str
    entity_id: int
    stimulus_type: enums.StimulusType
    based_on_tick: int
    async_sub_tick: int
    async_tick_source_order: int


class BeliefFields(Projection):
    kind: Literal["BeliefRecord"] = "BeliefRecord"
    belief_key: str
    belief_kind: str
    confidence: float
    certainty: float
    importance: float
    active: bool
    about_entity_ids: tuple[int, ...]
    supporting_knoxel_ids: tuple[int, ...]
    contradicting_knoxel_ids: tuple[int, ...]


class BeliefShiftFields(Projection):
    kind: Literal["BeliefShiftRecord"] = "BeliefShiftRecord"
    target_belief_id: int | None
    proposed_belief_key: str
    shift_type: str
    reason: str
    causal_knoxel_ids: tuple[int, ...]
    accepted: bool


class AttentionFields(Projection):
    kind: Literal["AttentionRecord"] = "AttentionRecord"
    target_knoxel_ids: tuple[int, ...]
    attention_kind: str
    score: float
    novelty: float
    urgency: float
    goal_relevance: float
    reportability: float
    selected: bool


class AttentionFrameFields(Projection):
    kind: Literal["AttentionFrameRecord"] = "AttentionFrameRecord"
    focus_knoxel_ids: tuple[int, ...]
    winning_attention_ids: tuple[int, ...]
    active_goal_ids: tuple[int, ...]
    control_mode: str
    expires_after_ticks: int


class QualeFields(Projection):
    kind: Literal["QualeRecord"] = "QualeRecord"
    channel_id: str
    position: float
    velocity: float
    acceleration: float
    driver_ids: tuple[int, ...]
    reportable: bool


class ModuleOutputFields(Projection):
    kind: Literal["ModuleOutput"] = "ModuleOutput"
    source_module: str
    status: str
    produced_structure_ids: tuple[int, ...]
    primary_structure_id: int | None
    predecessor_output_ids: tuple[int, ...]


class WorldPlaceFields(Projection):
    kind: Literal["WorldPlaceRecord"] = "WorldPlaceRecord"
    body_id: str
    place_key: str
    dimension: str
    landmarks: tuple[str, ...]
    confidence: float
    source_event_ids: tuple[int, ...]


class WorldObjectFields(Projection):
    kind: Literal["WorldObjectRecord"] = "WorldObjectRecord"
    body_id: str
    object_key: str
    object_kind: str
    dimension: str
    confidence: float
    source_event_ids: tuple[int, ...]


class ExecutableSkillFields(Projection):
    kind: Literal["ExecutableSkillRecord"] = "ExecutableSkillRecord"
    name: str
    body_kinds: tuple[str, ...]
    description: str
    entrypoint: str
    success_criteria: str
    version: int
    enabled: bool


class CauseEffectFields(Projection):
    kind: Literal["CauseEffectRecord"] = "CauseEffectRecord"
    situation: str
    cause: str
    effect: str
    source_cluster_id: int | None


class CoversTicksEventsFields(Projection):
    kind: Literal["CoversTicksEventsRecord"] = "CoversTicksEventsRecord"
    min_tick_id: int | None
    max_tick_id: int | None
    min_event_id: int | None
    max_event_id: int | None


class RealityFields(Projection):
    kind: Literal["RealityRecord"] = "RealityRecord"
    reality_kind: enums.RealityKind


RecordFields = Annotated[
    FeatureFields | EntityFields | DeclarativeFactFields | SemanticFields |
    ActionSchemaFields | NarrativeFields | MemoryClusterFields | IntentionFields |
    ExpectationFields | OntologyBindingFields | OntologyTermFields | GraphEdgeFields |
    GraphNodeFields | ConceptNodeFields | StructureFields | CodeletPerceptFields |
    BodyEpisodeFields |
    ActionFields | StimulusFields | BeliefFields | BeliefShiftFields |
    AttentionFields | AttentionFrameFields | QualeFields | ModuleOutputFields |
    WorldPlaceFields | WorldObjectFields | ExecutableSkillFields | CauseEffectFields |
    CoversTicksEventsFields | RealityFields,
    Field(discriminator="kind"),
]


class CapturedLineage(Projection):
    episode_id: str
    operation: str
    sequence: int
    parent_record_ids: tuple[int, ...]
    source_event_ids: tuple[int, ...]
    intention_ids: tuple[int, ...]
    topic_hints: tuple[str, ...]
    reality: str


class RecordEnvelope(Projection):
    identity: GrantedRecord
    record_kind: RecordKind
    subtype: str
    content: str
    tick_id: int
    basis_tick_id: int | None = Field(default=None, ge=0, exclude_if=uses_physical_tick)
    sub_tick_id: int
    supersedes_id: int | None
    tombstone: bool
    created_at: datetime
    event_start: datetime | None
    event_end: datetime | None
    provenance: Provenance | None
    lineage: CapturedLineage | None
    fields: RecordFields

    @classmethod
    def capture(cls, record: RecordBase, identity: GrantedRecord, *, event_time_known: bool) -> RecordEnvelope:
        if record.id != identity.key.record_id or record.scope != identity.scope:
            raise ValueError(f"Record {record.id} falls outside its granted identity or scope.")
        if source_fingerprint(record) != identity.fingerprint:
            raise ValueError(f"Record {record.id} changed after its source grant was captured.")
        fields: RecordFields
        if isinstance(record, Feature):
            fields = FeatureFields.model_validate(record)
        elif isinstance(record, Entity):
            fields = EntityFields.model_validate(record)
        elif isinstance(record, DeclarativeFactRecord):
            fields = DeclarativeFactFields.model_validate(record)
        elif isinstance(record, SemanticRecord):
            fields = SemanticFields.model_validate(record)
        elif isinstance(record, ActionSchemaRecord):
            fields = ActionSchemaFields.model_validate(record)
        elif isinstance(record, Narrative):
            fields = NarrativeFields.model_validate(record)
        elif isinstance(record, MemoryClusterRecord):
            fields = MemoryClusterFields.model_validate(record)
        elif isinstance(record, Intention):
            fields = IntentionFields.model_validate(record)
        elif isinstance(record, ExpectationRecord):
            fields = ExpectationFields.model_validate(record)
        elif isinstance(record, OntologyBindingRecord):
            fields = OntologyBindingFields.model_validate(record)
        elif isinstance(record, OntologyTermRecord):
            fields = OntologyTermFields.model_validate(record)
        elif isinstance(record, GraphEdge):
            fields = GraphEdgeFields.model_validate(record)
        elif isinstance(record, GraphNode):
            fields = GraphNodeFields.model_validate(record)
        elif isinstance(record, ConceptNode):
            fields = ConceptNodeFields.model_validate(record)
        elif isinstance(record, Structure):
            fields = StructureFields.model_validate(record)
        elif isinstance(record, CodeletPercept):
            fields = CodeletPerceptFields.model_validate(record)
        elif isinstance(record, BodyEpisodeRecord):
            fields = BodyEpisodeFields.model_validate(record)
        elif isinstance(record, Action):
            fields = ActionFields.model_validate(record)
        elif isinstance(record, Stimulus):
            fields = StimulusFields.model_validate(record)
        elif isinstance(record, BeliefRecord):
            fields = BeliefFields.model_validate(record)
        elif isinstance(record, BeliefShiftRecord):
            fields = BeliefShiftFields.model_validate(record)
        elif isinstance(record, AttentionRecord):
            fields = AttentionFields.model_validate(record)
        elif isinstance(record, AttentionFrameRecord):
            fields = AttentionFrameFields.model_validate(record)
        elif isinstance(record, QualeRecord):
            fields = QualeFields.model_validate(record)
        elif isinstance(record, ModuleOutput):
            fields = ModuleOutputFields.model_validate(record)
        elif isinstance(record, WorldPlaceRecord):
            fields = WorldPlaceFields.model_validate(record)
        elif isinstance(record, WorldObjectRecord):
            fields = WorldObjectFields.model_validate(record)
        elif isinstance(record, ExecutableSkillRecord):
            fields = ExecutableSkillFields.model_validate(record)
        elif isinstance(record, CauseEffectRecord):
            fields = CauseEffectFields.model_validate(record)
        elif isinstance(record, CoversTicksEventsRecord):
            fields = CoversTicksEventsFields.model_validate(record)
        elif isinstance(record, RealityRecord):
            fields = RealityFields(reality_kind=record.kind)
        else:
            raise ValueError(f"No record projection for {type(record).__name__} {record.id} in envelope schema 1.")
        lineage: RecordLineage | None = record.lineage
        return cls(
            identity=identity,
            record_kind=record.type,
            subtype=record.subtype.value,
            content=record.content,
            tick_id=record.tick_id,
            basis_tick_id=record.basis_tick_id,
            sub_tick_id=record.sub_tick_id,
            supersedes_id=record.supersedes_id,
            tombstone=record.tombstone,
            created_at=record.timestamp_creation,
            event_start=record.timestamp_world_begin if event_time_known else None,
            event_end=record.timestamp_world_end if event_time_known else None,
            provenance=record.provenance,
            lineage=CapturedLineage.model_validate(lineage) if lineage is not None else None,
            fields=fields,
        )
