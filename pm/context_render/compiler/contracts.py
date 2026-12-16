"""Versioned inputs for deterministic prompt compilation.

A workflow captures each authorized view as a Candidate. A record's storage
identity, display key and field-specific citation grant have distinct fields.
The source owns the projection from a domain object into a typed Turn.
"""
from __future__ import annotations

from enum import StrEnum
from datetime import datetime
from hashlib import sha256
from operator import not_
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from pm.context_render.compiler.records import CommittedRecordKey, ReadGrant, RecordEnvelope
from pm.context_render.provenance import CodeSite
from pm.context_render.compiler.display_fields import DisplayFields, DisplayGroupReceipt, FieldLayout, PresentationStyle as PresentationStyle
from pm.context_render.compiler.citation_paths import Detail
from pm.context_render.identity import IdentityContext, IdentityPolicy
from pm.context_render.prompt import RenderSettings
from pm.context_render.compiler.step_contracts import ChainRetryPolicy, StepDeclaration, StepIdentity
from pm.context_render.turns import Role, Turn
from pm.llm.generation import GenerationSettings, ResponseFormat
from pm.memory.dependencies import SourceDependency
from pm.memory.reconsolidation.cluster_artifact import ClusterArtifact, ClusterWindow
from pm.utils.yaml_text import LiteralTextDumper


class CompilerRecord(BaseModel):
    """Persist a named contract, including original binary media, in UTF-8 JSON."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False,
                              ser_json_bytes="base64", val_json_bytes="base64")

    def fingerprint(self) -> str:
        # A newly introduced optional field at its versioned default has no
        # effect on input identity. Changing a default requires a compiler version.
        serialized = self.model_dump_json(exclude_defaults=True)  # pm-lint: allow PM007 -- immutable artifact content identity
        return sha256(serialized.encode("utf-8")).hexdigest()


class ReplayCoverageError(ValueError):
    """A requested selection requires observations outside the frozen artifact."""


class TaskContract(CompilerRecord):
    prompt_id: str = Field(min_length=1)
    contract_version: str = Field(min_length=1)
    required_sources: tuple[str, ...]
    optional_sources: tuple[str, ...]
    citation_fields: tuple[str, ...]
    pending_citation_fields: tuple[str, ...] = ()
    use_local_aliases: bool = False
    condition_names: tuple[str,...] = ()
    step_outputs: tuple[StepIdentity, ...] = ()


class SelectionParameters(CompilerRecord):
    candidate_cap: int = Field(default=24, ge=0)
    minimum_score: float | None = None
    salience_weight: float = Field(default=1, ge=0)
    lexical_weight: float = Field(default=1, ge=0)
    presentation: PresentationStyle = PresentationStyle.Compact


class RankCombination(StrEnum):
    Weighted = "weighted"
    ReciprocalRank = "rrf"


class CitationPriorPolicy(CompilerRecord):
    """Rank an artifact's smoothed citation frequency among previously exposed views."""

    revision: str = Field(min_length=1)
    weight: float = Field(default=1, ge=0)


class CitationHistory(CompilerRecord):
    key: str
    revision: str
    exposures: int = Field(ge=1)
    cited_exposures: int = Field(ge=0)

    @model_validator(mode="after")
    def check_counts(self) -> CitationHistory:
        if self.cited_exposures > self.exposures:
            raise ValueError(f"{self.key}: citations exceed exposed calls.")
        return self


class CitationPriorArtifact(CompilerRecord):
    """A model- and scope-specific slice of historical counts for this authorized population."""

    revision: str = Field(min_length=1)
    prompt_id: str
    scope: str
    ghost_id: str | None
    model_profile: str
    history_build_ids: tuple[str, ...] = Field(min_length=1)
    rows: tuple[CitationHistory, ...]


class MmrPolicy(CompilerRecord):
    kind: Literal["mmr"] = "mmr"
    evidence: Literal["snapshot_window", "prepared_embedding"] = "snapshot_window"
    similarity_profile: str = Field(min_length=1)
    relevance_weight: float = Field(default=0.5, ge=0, le=1)


class ExplorationPolicy(CompilerRecord):
    """Promote one uniform draw from the tail, then apply the ordinary packing rules."""

    kind: Literal["uniform_one"] = "uniform_one"
    seed: int
    keep_top: int = Field(default=1, ge=0)
    frame_cap: int = Field(default=8, ge=1, le=32)


class PoolRanking(CompilerRecord):
    combine: RankCombination = RankCombination.Weighted
    rank_constant: float = Field(default=60, gt=0)
    lexical_weight: float = Field(default=0, ge=0)
    ontology_weight: float = Field(default=0, ge=0)
    salience_weight: float = Field(default=0, ge=0)
    graph_weight: float = Field(default=0, ge=0)
    citation_prior: CitationPriorPolicy | None = None
    candidate_cap: int | None = Field(default=None, ge=0)


class PoolRecipe(CompilerRecord):
    name: str
    # A leaf reads named native pools; a union reads previously authorized recipe memberships.
    origins: tuple[str, ...] = ()
    parents: tuple[str, ...] = ()
    predicate: Predicate | None = None


class Interleave(CompilerRecord):
    """Place a fill source around chronological groups of the owning spine source."""

    fill_source: str
    max_spine_items: int = Field(default=1, ge=1)
    split_on_day: bool = True
    split_gap_seconds: float | None = Field(default=None, gt=0)
    inside: Literal["before", "after"] = "after"
    leading: bool = True
    trailing: bool = True
    max_fill_items: int | None = Field(default=None, ge=0)
    max_fill_tokens: int | None = Field(default=None, ge=0)
    priority: Literal["recent_first","chronological"] = "chronological"
    spine_role: Role | None = None
    fill_role: Role | None = None


class ProtectedLiteral(CompilerRecord):
    field: str = Field(min_length=1)
    text: str = Field(min_length=1)


class BriefRecipe(CompilerRecord):
    """Source-authorized extractive preparation with an independently pinned writer."""

    version: Literal["extractive-spans-v1"] = "extractive-spans-v1"
    selector: Literal["lead", "model"] = "lead"
    writer_profile: str = Field(default="local-extractive-v1", min_length=1)
    max_source_chars: int = Field(default=12000, ge=1, le=48000)
    max_sentences: int = Field(default=128, ge=2, le=256)
    max_selected: int = Field(default=3, ge=1, le=32)
    protect: tuple[ProtectedLiteral, ...] = ()

    @model_validator(mode="after")
    def require_writer_identity(self) -> BriefRecipe:
        if (self.selector == "lead") != (self.writer_profile == "local-extractive-v1"):
            raise ValueError("A local lead selector requires its local profile; model selection requires a pinned model profile.")
        return self


class SourcePolicy(CompilerRecord):
    """Optional packing limits and cross-source priorities for one source."""

    source: str = Field(min_length=1)
    cap: int | None = Field(default=None, ge=0)
    weight: float = Field(default=1, ge=0)
    cluster_cap: int | None = Field(default=None, gt=0)
    predicate: Predicate | None = None
    recency_half_life_seconds: float | None = Field(default=None, gt=0)
    recency_weight: float = Field(default=1, ge=0)
    interleave: Interleave | None = None
    max_tokens: int | None = Field(default=None, ge=0)
    preferred_detail: Literal["full", "brief", "title"] = "full"
    alternatives: tuple[Literal["full", "brief", "title"], ...] = ("brief", "title")
    order: Literal["capture", "selection"] = "capture"
    label: str = ""
    field_layout: FieldLayout | None = None
    brief: BriefRecipe | None = None
    ranking: PoolRanking | None = None
    diversity: MmrPolicy | None = None
    explore: ExplorationPolicy | None = None


class PredicateField(StrEnum):
    Source = "source"
    Revision = "revision"
    Salience = "salience"
    RecordId = "record_id"
    ClaimId = "claim_id"
    Cluster = "cluster_id"
    RecordType = "record_type"
    AgeSeconds = "age_seconds"
    Kind = "record.kind"
    Subtype = "record.subtype"
    RealityId = "scope.reality_id"
    Frame = "scope.frame"
    Tick = "record.tick"
    Origin = "provenance.source_kind"
    SubjectId = "fields.subject_entity_id"
    EntityId = "fields.entity_id"
    FeatureType = "fields.feature_type"
    Confidence = "fields.confidence"
    Importance = "fields.importance"
    EpistemicStatus = "fields.epistemic_status"
    Status = "fields.status"
    Urgency = "fields.urgency"
    TermKind = "fields.term_kind"


class Comparison(StrEnum):
    Eq = "eq"
    Ne = "ne"
    In = "in"
    Lt = "lt"
    Le = "le"
    Gt = "gt"
    Ge = "ge"
    Exists = "exists"
    Absent = "absent"


class FieldTest(CompilerRecord):
    field: PredicateField
    op: Comparison
    value: str | float | int | tuple[str | float | int, ...] | None = None


class Predicate(CompilerRecord):
    kind: Literal["all", "any", "not", "test"]
    children: tuple[Predicate, ...] = ()
    test: FieldTest | None = None


class InstructionBlock(CompilerRecord):
    source: str = Field(min_length=1)
    text: str = Field(min_length=1)
    role: Role = Role.System


class BoundText(CompilerRecord):
    name: str
    text: str


class OntologyExpansion(CompilerRecord):
    """Authorized vocabulary projection. Only terms matching query anchors expand it."""

    term_id: str
    revision: str
    anchors: tuple[str, ...]
    query_terms: tuple[str, ...]


class FrameSegment(CompilerRecord):
    kind: Literal["literal", "source", "contract_required", "input", "resource", "now", "block"]
    value: str = ""
    reuse: Literal["global", "snapshot", "call"]


class MessageFrame(CompilerRecord):
    role: Role
    segments: tuple[FrameSegment, ...]
    kind: Literal["message","protocol","interleave","shared","chronological","citations"] = "message"
    when: str | None = None


class SharedDeclaration(CompilerRecord):
    sources: tuple[str,...]
    compatibility_group: str = Field(min_length=1)
    input_ceiling: int = Field(gt=0)


class ConditionFlag(CompilerRecord):
    name: str
    value: bool


class ParameterReceipt(CompilerRecord):
    name: str
    type: Literal["int", "float", "duration", "bool", "enum"]
    default: bool | int | float | str
    resolved: bool | int | float | str
    domain_min: float | None = None
    domain_max: float | None = None
    domain_step: float | None = None
    domain_options: tuple[str, ...] = ()
    log_scale: bool = False
    tune: bool


class OracleKind(StrEnum):
    Embedding = "embedding"
    Rerank = "cross_encoder"
    Decisions = "classifier"
    Generative = "llm"


class UtilityLabel(StrEnum):
    Useful = "useful"
    Background = "background"
    Related = "related"
    Irrelevant = "irrelevant"
    Stale = "stale"
    Uncertain = "uncertain"


def no_prefilter(value: Literal["bm25"] | None) -> bool:
    """Omitted in old recipes so their artifact hashes continue to match."""
    return value is None


class OracleSpec(CompilerRecord):
    """One bounded preparation request. Its revision identifies the evaluation recipe."""

    kind: OracleKind
    model: str = Field(min_length=1)
    profile_revision: str = Field(min_length=1)
    sources: tuple[str, ...]
    rubric: str = Field(min_length=1)
    max_candidates: int = Field(default=24, gt=0)
    prefilter: Literal["bm25"] | None = Field(default=None, exclude_if=no_prefilter)
    max_output_tokens: int = Field(default=2048, gt=0)
    dimensions: int | None = Field(default=None, gt=0)
    rank_weight: float = Field(default=1, ge=0)
    admitted_labels: tuple[UtilityLabel, ...] = (UtilityLabel.Useful, UtilityLabel.Background)
    admission_threshold: float | None = None
    calibration_revision: str | None = None

    def recipe_hash(self) -> str:
        # Selection can vary weights and admission using the same raw assessment.
        text = self.model_dump_json(exclude={"rank_weight", "admitted_labels", "admission_threshold", "calibration_revision"})  # pm-lint: allow PM007 -- immutable preparation recipe identity
        return sha256(text.encode("utf-8")).hexdigest()


class ExpansionDirection(StrEnum):
    Incoming = "incoming"
    Outgoing = "outgoing"


class GraphExpansion(CompilerRecord):
    seed_sources: tuple[str, ...]
    target_source: str
    edge_kinds: tuple[str, ...]
    direction: ExpansionDirection
    hops: int = Field(default=1, ge=1)
    per_anchor_cap: int = Field(default=8, ge=1)
    total_cap: int = Field(default=24, ge=1)


class GraphEdge(CompilerRecord):
    head: str
    tail: str
    kind: str = Field(min_length=1)


class SourceLayerValue(CompilerRecord):
    """The YAML layer that supplied a resolved scalar or replaced a sequence."""

    path: tuple[str, ...]
    revision: str


def unspecified_projection(value: str | None) -> bool:
    """Keep deployment identities from recipes authored before named projections."""
    return value is None


class ResolvedSpec(CompilerRecord):
    spec_version: Literal[2] = 2
    identity: IdentityPolicy | None = None
    prompt_id: str = Field(min_length=1)
    contract_version: str = Field(min_length=1)
    projection: str | None = Field(default=None, exclude_if=unspecified_projection,  # pm-lint: allow PM003 -- Pydantic serialization predicate preserves older recipe identities
        description="Workflow-owned evidence projection. Omission selects the original projection.")
    layout: tuple[str, ...]
    params: SelectionParameters = SelectionParameters()
    instructions: tuple[InstructionBlock, ...] = ()
    sources: tuple[SourcePolicy, ...] = ()
    combine: RankCombination = RankCombination.Weighted
    rank_constant: float = Field(default=60, gt=0)
    oracles: tuple[OracleSpec, ...] = ()
    expansions: tuple[GraphExpansion, ...] = ()
    tunables: tuple[Literal["candidate_cap", "minimum_score", "lexical_weight", "salience_weight"], ...] = ()
    steps: tuple[StepDeclaration, ...] = ()
    retry: ChainRetryPolicy = ChainRetryPolicy()
    frames: tuple[MessageFrame, ...] = ()
    declarations: tuple[ParameterReceipt, ...] = ()
    input_cap: int | None = Field(default=None, gt=0)
    output_cap: int | None = Field(default=None, gt=0)
    source_layers: tuple[str, ...] = ()
    authored_values: tuple[SourceLayerValue, ...] = ()
    pools: tuple[PoolRecipe, ...] = ()
    shared_prefix: SharedDeclaration | None = None

    def export_yaml(self) -> str:
        """Serialize the complete portable recipe used by ghost exports and version comparisons."""
        document = self.model_dump(mode="json", exclude_defaults=True)  # pm-lint: allow PM007 -- recipe YAML serialization
        document["spec_version"] = self.spec_version
        return yaml.dump(document, Dumper=LiteralTextDumper, allow_unicode=True, sort_keys=False, width=100)  # pm-lint: allow PM005 -- final PyYAML serialization boundary

    @classmethod
    def load(cls, path: Path) -> ResolvedSpec:
        from pm.context_render.compiler.specification import SpecificationLoader
        return SpecificationLoader().load(path)


class ExecutionBinding(CompilerRecord):
    """Resolved non-secret serving identity and budget, pinned for the invocation."""

    endpoint_id: str = Field(min_length=1)
    model_profile: str = Field(min_length=1)
    bundle_id: str = Field(min_length=1)
    render_settings: RenderSettings
    generation: GenerationSettings
    seed: int = 0
    offline_experiment: bool = False
    response_schema_hash: str = ""
    model_id: str = ""
    provider_id: str | None = None
    banned_providers: tuple[str, ...] = Field(default=(), exclude_if=not_)
    require_reasoning: bool = False
    activation_generation: int = Field(default=0, ge=0)
    serving_window: int = Field(default=0, ge=0)
    max_concurrent_requests: int = 1
    prompt_id: str = ""
    pool_id: str = ""
    load_group_id: str = ""
    operator_revision: str | None = None
    catalog_fingerprint: str = ""
    counter_version: str = ""
    context_source: str = ""
    load_epoch: int = 0
    rejected_routes: tuple[str, ...] = ()


class PreparedView(CompilerRecord):
    """A source-owned reduced view with an explicit preservation and citation contract."""

    detail: Detail
    turn: Turn
    preserved_fields: tuple[str, ...]
    cite_fields: tuple[str, ...]
    artifact_id: str = Field(min_length=1)


class BriefAvailability(CompilerRecord):
    candidate_key: str
    source: str
    recipe_id: str
    artifact_id: str | None = None
    status: Literal["missing", "ineligible", "pending", "ready", "rejected"]
    diagnostic: str = ""
    view: PreparedView | None = None
    selected_indices: tuple[int, ...] = ()


class Candidate(CompilerRecord):
    key: str = Field(min_length=1)
    source: str = Field(min_length=1)
    turn: Turn
    required: bool = False
    identity: IdentityContext | None = None
    identity_source_ids: tuple[int, ...] = ()
    record_id: int | None = None
    claim_id: str | None = None
    revision: str = Field(default="1", min_length=1)
    salience: float = 0
    cite_fields: tuple[str, ...] = ()
    dependencies: tuple[str, ...] = ()
    label: str = ""
    cluster_id: str | None = None
    protected_fields: tuple[str, ...] = ()
    views: tuple[PreparedView, ...] = ()
    membership: tuple[str, ...] = ()
    record_type: str | None = None
    event_time: datetime | None = None
    display_fields: DisplayFields | None = None
    pool_eligible: bool = True

    def full_view_fingerprint(self) -> str:
        # A caller's field grants can narrow without changing shared visible content.
        encoded = self.model_dump_json(exclude={"cite_fields", "views"}, exclude_defaults=True)  # pm-lint: allow PM007 -- immutable source projection identity
        return sha256(encoded.encode()).hexdigest()


class BuildSnapshot(CompilerRecord):
    invocation_id: str = Field(min_length=1)
    phase: str = Field(min_length=1)
    state_revision: int = Field(ge=0)
    scope: str = Field(min_length=1)
    candidates: tuple[Candidate, ...]
    records: tuple[RecordEnvelope, ...] = ()
    grant: ReadGrant | None = None
    query: str = ""
    dependencies: tuple[SourceDependency, ...] = ()
    edges: tuple[GraphEdge, ...] = ()
    event_anchor: datetime | None = None
    frontier: str | None = None
    cluster_windows: tuple[ClusterWindow, ...] = ()
    citation_priors: tuple[CitationPriorArtifact, ...] = ()
    inputs: tuple[BoundText, ...] = ()
    resources: tuple[BoundText, ...] = ()
    ontology: tuple[OntologyExpansion, ...] = ()
    conditions: tuple[ConditionFlag,...] = ()

    def validate_read_grant(self, contract: TaskContract) -> None:
        grant = self.grant
        if grant is None:
            if self.records:
                raise ValueError("A captured record universe must have an explicit read grant.")
            if any(row.record_id is not None and row.record_id < 0 for row in self.candidates):
                raise ValueError("Pending records require an invocation-scoped read grant.")
            return
        if grant.invocation_id != self.invocation_id:
            raise ValueError("The read grant belongs to a different invocation.")
        allowed = {row.key: row for row in grant.records}
        granted_count = len(grant.records)
        if len(allowed) != granted_count:  # pm-lint: allow PM005 -- cardinality of domain identity map
            raise ValueError("The read grant repeats an identity.")
        by_id = {row.identity.key.record_id: row for row in self.records}
        if len(by_id) != len(self.records):  # pm-lint: allow PM005 -- cardinality of domain identity map
            raise ValueError("The captured universe repeats a record ID.")
        for row in self.records:
            identity = row.identity
            key = identity.key
            if allowed.get(key) != identity:
                raise ValueError(f"Record {key.record_id} has no grant for this scope and revision.")
            if isinstance(key, CommittedRecordKey):
                if key.ghost_id != grant.ghost_id:
                    raise ValueError("A committed record belongs to a different ghost.")
            elif key.invocation_id != grant.invocation_id:
                raise ValueError("A pending record belongs to a different invocation.")
        for candidate in self.candidates:
            if candidate.identity is not None:
                missing = candidate.identity.source_ids() - by_id.keys()
                if missing:
                    raise ValueError(f"{candidate.key}: identity outside the captured grant: {sorted(missing)}.")
            if candidate.record_id is None:
                continue
            envelope = by_id.get(candidate.record_id)
            if envelope is None or envelope.identity.fingerprint != candidate.revision:
                raise ValueError(f"Candidate {candidate.key} has no authorized source revision.")
            if candidate.display_fields is not None and candidate.display_fields.scope != envelope.identity.scope:
                raise ValueError(f"Candidate {candidate.key} declares display fields in a different record scope.")
            if candidate.record_id < 0 and set(candidate.cite_fields) - set(contract.pending_citation_fields):
                raise ValueError(f"Candidate {candidate.key} grants a pending reference outside the task contract.")

    @property
    def snapshot_id(self) -> str:
        return self.fingerprint()


class CandidateFeatures(CompilerRecord):
    key: str
    salience: float
    bm25: float
    lexical: float = Field(ge=0, le=1, description="BM25 divided by one plus BM25.")
    matched_terms: tuple[str, ...]
    ontology_bm25: float = 0
    ontology_matches: tuple[str, ...] = ()


class EmbeddingRow(BaseModel):
    """One indexed vector in the provider response retained for exact replay."""

    model_config = ConfigDict(allow_inf_nan=False)
    index: int = Field(ge=0)
    embedding: tuple[float, ...] = Field(min_length=1)


class EmbeddingReply(BaseModel):
    """Wire fields shared by live embedding preparation and offline MMR ranking."""

    model: str
    data: tuple[EmbeddingRow, ...]


class OracleValue(CompilerRecord):
    key: str
    score: float | None = None
    label: UtilityLabel | None = None
    status: Literal["scored", "unscored", "refused"]
    explanation: str = ""


class OracleArtifact(CompilerRecord):
    """Response bytes and matched candidate results for one actual external execution."""

    recipe_hash: str
    snapshot_id: str
    endpoint: str
    requested_model: str
    response_model: str
    kind: OracleKind
    request_json: str
    response_json: str
    elapsed_seconds: float = Field(ge=0)
    values: tuple[OracleValue, ...]


class ExpansionPath(CompilerRecord):
    target_key: str
    seed_key: str
    edges: tuple[GraphEdge, ...]


class PreparedInputs(CompilerRecord):
    """Raw features of every eligible candidate within the captured source universe."""

    snapshot_id: str
    contract_hash: str
    feature_version: Literal["bm25-v1"] = "bm25-v1"
    features: tuple[CandidateFeatures, ...]
    captured_sources: tuple[str, ...]
    oracle_artifacts: tuple[OracleArtifact, ...] = ()
    briefs: tuple[BriefAvailability, ...] = ()
    clusters: tuple[ClusterArtifact, ...] = ()


class MmrScore(CompilerRecord):
    profile: str
    relevance: float
    redundancy: float
    nearest_selected_key: str | None
    utility: float


class PriorScore(CompilerRecord):
    artifact_revision: str
    exposures: int
    cited_exposures: int
    estimated_rate: float
    contribution: float


class ExposureProbability(CompilerRecord):
    key: str
    displayed_branches: int
    probability: float


class ExplorationReceipt(CompilerRecord):
    design: Literal["uniform_one"] = "uniform_one"
    source: str
    seed: int
    retained: tuple[str, ...]
    frame: tuple[str, ...]
    drawn: str | None
    branch_count: int
    exposures: tuple[ExposureProbability, ...]


class SelectionDecision(CompilerRecord):
    key: str
    source: str
    score: float
    included: bool
    reason: str
    detail: Detail | None = None
    mmr: MmrScore | None = None
    citation_prior: PriorScore | None = None


class DisplayAlias(CompilerRecord):
    key: str
    display: str
    record_id: int | None
    claim_id: str | None


class AliasMap(CompilerRecord):
    entries: tuple[DisplayAlias, ...]


class FieldCitations(CompilerRecord):
    field: str
    targets: tuple[DisplayAlias, ...]


class CitationMap(CompilerRecord):
    fields: tuple[FieldCitations, ...]

    def targets(self, field: str) -> tuple[DisplayAlias, ...]:
        for grant in self.fields:
            if grant.field == field:
                return grant.targets
        raise KeyError(f"No citation contract for {field!r}.")

    def record_ids(self, field: str) -> tuple[int, ...]:
        return tuple(sorted({entry.record_id for entry in self.targets(field) if entry.record_id is not None}))

    def claim_ids(self, field: str) -> tuple[str, ...]:
        return tuple(sorted({entry.claim_id for entry in self.targets(field) if entry.claim_id is not None}))


class MessageNode(CompilerRecord):
    """A layout slot. The producer composes slots without writing or mutating evidence."""

    source: str = Field(min_length=1)


class FrozenPrefix(CompilerRecord):
    compatibility_group: str = Field(min_length=1)
    source_layout: tuple[MessageNode, ...]
    model_profile: str
    protocol_hash: str
    scope: str
    compiler_version: str
    frontier: str | None
    dependency_hashes: tuple[str, ...]
    turns: tuple[Turn, ...]
    alias_map: AliasMap
    input_ceiling: int = Field(gt=0)
    estimated_tokens: int = Field(ge=0)


class SemanticDocument(CompilerRecord):
    occurrences: tuple[Candidate, ...]
    decisions: tuple[SelectionDecision, ...]
    expansions: tuple[ExpansionPath, ...] = ()
    frozen_prefix: FrozenPrefix | None = None
    exploration: ExplorationReceipt | None = None


class RenderSpan(CompilerRecord):
    """Character offsets in the displayed message. Attachments occupy one object replacement character."""

    message: int
    start: int
    end: int
    rule: str
    source: str
    keys: tuple[str, ...] = ()
    site: CodeSite | None = None
    field: str = ""


class PresentationDocument(CompilerRecord):
    messages: tuple[Turn, ...]
    layout: tuple[MessageNode, ...]
    style: PresentationStyle
    displayed_keys: tuple[str, ...]
    field_groups: tuple[DisplayGroupReceipt, ...] = ()


class TokenReceipt(CompilerRecord):
    counter: str
    context_window: int
    input_ceiling: int
    reserved_output_tokens: int
    correction_tokens: int
    protocol_tokens: int
    mandatory_tokens: int
    estimated_tokens: int
    fitting_trials: int


class ContinuationState(CompilerRecord):
    """Append-only prior model/tool results and typed repair instructions."""

    parent_build_id: str
    appended: tuple[Turn, ...]
    seed: int | None = None
    step_name: str | None = None
    step_generation: GenerationSettings | None = None
    step_schema_hash: str | None = None
    step_limits: RenderSettings | None = None
    preceding_attempt: str | None = None
    validation_format: ResponseFormat | None = None
