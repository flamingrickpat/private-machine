"""Scoped retrieval and activity queries over one accepted read snapshot.

sqlite-vector ranks stored record vectors outside the MemoryStore lock. Each
result keeps its original ID, revision, scope, and evidence links. Background
and simulated events remain available with explicit attribution.

Inputs are a :class:`pm.memory.snapshot.Snapshot` plus the caller's frontier,
scope, and record-type filters. Outputs are JSON-ready ranking results that a
workflow renders or a tool returns; nothing here writes a record or a vector.
The stages stay separate on purpose: scope filtering, then lexical and
semantic scoring, then evidence attribution in :func:`candidate`.
"""
from __future__ import annotations

from collections import Counter, deque
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from itertools import chain
import math
import re
from threading import Event
from typing import TYPE_CHECKING, Any, NamedTuple, TypedDict, Literal
from pydantic import BaseModel, ConfigDict

from pm import vclock
from pm.memory.references import referenced_ids
from pm.memory.entity_history import ENTITY_CONTEXT_RECEIPT, EntityContextProposal, read_entity_receipt
from pm.memory.cluster_membership import ClusterMembership, cluster_source_links, episode_participant_ids, is_episode_cluster
from pm.memory.evidence import memory_kind as memory_kind, evidence_role as evidence_role
from pm.records.base import RecordBase
from pm.records.memory_records import DeclarativeFactRecord, Entity, Feature, MemoryClusterRecord, Narrative, SemanticRecord, Stimulus
from pm.records.enums import ClusterType, FeatureType, SourceKind
from pm.records.cognitive_records import Intention, BeliefRecord, ExpectationRecord, OntologyBindingRecord
from pm.memory.evidence import EvidenceItem, EvidenceScoreComponents
from pm.records.graph_records import GraphNode, GraphEdge, ConceptNode
from pm.memory.snapshot import Snapshot
from pm.llm.http_client import ModelError

if TYPE_CHECKING:
    from pm.memory.embeddings import EmbeddingService


_WORD = re.compile(r"[a-zA-Z][a-zA-Z'-]+")

_STOPWORDS = frozenset({
    "about", "again", "also", "and", "any", "are", "because", "been", "but",
    "can", "could", "did", "does", "doing", "dont", "for", "from", "get",
    "going", "got", "had", "has", "have", "her", "here", "him", "his", "how",
    "into", "its", "just", "like", "made", "make", "more", "much", "not",
    "now", "off", "one", "only", "other", "our", "out", "over", "really",
    "right", "said", "same", "she", "should", "some", "still", "such", "than",
    "that", "the", "their", "them", "then", "there", "these", "they", "this",
    "those", "through", "too", "under", "very", "want", "was", "were", "what",
    "when", "where", "which", "while", "who", "will", "with", "would", "your",
    "youre", "youve", "well", "yeah", "okay", "even", "ever", "much", "back",
    "thing", "things", "know", "think", "thought", "tell", "said",
})


def distinctive_terms(text: str) -> list[str]:
    """Stable, lowercase, long-enough words used only as a pre-filter."""
    seen: dict[str, None] = {}
    for match in _WORD.finditer(text.casefold()):
        word = match.group(0)
        if len(word) < 4 or word in _STOPWORDS:
            continue
        seen.setdefault(word, None)
    return list(seen)


MEMORY_TYPES = frozenset({
    "Feature", "DeclarativeFactKnoxel", "SemanticRecordKnoxel", "Narrative",
    "MemoryClusterKnoxel", "CauseEffectKnoxel", "BeliefKnoxel",
    "WorldPlaceKnoxel", "WorldObjectKnoxel", "BodyEpisodeKnoxel",
})

GRAPH_TYPES = frozenset({"GraphNode", "GraphEdge", "ConceptNode"})


class RetrievalTextMetadata(BaseModel):
    model_config = ConfigDict(extra="ignore")
    affect_summary: str = ""


def record_text(raw: RecordBase) -> str:
    if memory_kind(raw) == "internal_state":
        metadata = RetrievalTextMetadata.model_validate(raw.metadata)
        return metadata.affect_summary or "Accepted internal state; no prepared affect summary."
    if isinstance(raw, GraphNode):
        fields = [raw.name, raw.content]
    elif isinstance(raw, GraphEdge):
        fields = [raw.fact_text, raw.content]
    elif isinstance(raw, ConceptNode):
        fields = [raw.description, raw.content]
    else:
        fields = [raw.content]
    return "\n".join(dict.fromkeys(text for text in fields if text))


def episode_search_text(view: Snapshot, cluster: MemoryClusterRecord, frontier: tuple[int, int] | None,
                        *, through_sequence: int | None = None) -> str:
    """Index a shared episode under visible participant identities, including their aliases."""
    terms = [record_text(cluster)]
    for participant_id in episode_participant_ids(cluster):
        participant = view.get_knoxel_by_id(participant_id)
        if not isinstance(participant, Entity) or participant.scope != cluster.scope:
            continue
        if through_sequence is not None and view.commit_order(participant.id).sequence > through_sequence:
            continue
        if frontier is not None and participant.is_beyond_frontier(frontier[0], frontier[1]):
            continue
        terms.append(participant.content)
        terms.extend(participant.aliases)
    return "\n".join(terms)


class ScopedRecords(NamedTuple):
    """Current candidates and exclusion reasons for the granted records."""

    records: dict[int, RecordBase]  # pm-lint: allow PM004 -- admitted records keyed by knoxel ID
    rejected: dict[int, str]  # pm-lint: allow PM004 -- exclusion reasons keyed by knoxel ID


def scoped_records(view: Snapshot, *, frontier: tuple[int, int] | None = None,
                   through_sequence: int | None = None,
                   scopes: set[tuple[int, str]] | None = None,
                   record_types: Iterable[str] = MEMORY_TYPES) -> ScopedRecords:
    """Filter before indexing. A scope contains a reality ID and a frame name.

    Linked summaries are eligible only when every original record is visible
    and within the frontier. This prevents a summary from exposing hidden data.
    Main recall ends at the entire transaction containing the newest stimulus.
    Logical tick limits remain available for explicit tool grants.
    """
    # A current claim cites prior occurrences. Their canonical back-pointers
    # still name the exact version published with each occurrence. Historical
    # records in this grant can validate those links without entering results.
    requested_types = frozenset(record_types)
    evidence_types = MEMORY_TYPES | requested_types
    eligible: dict[int, RecordBase] = {}  # pm-lint: allow PM004 -- visible source records keyed by knoxel ID
    rejected: dict[int, str] = {}  # pm-lint: allow PM004 -- exclusion reason by knoxel ID
    for key, raw in chain(view.all_knoxels.items(), view.historical_records.items()):
        scope = raw.scope
        if ((through_sequence is not None and view.commit_order(key).sequence > through_sequence)
                or (frontier is not None and raw.is_beyond_frontier(frontier[0], frontier[1]))):
            rejected[key] = "beyond_frontier"
        elif scopes is not None and (scope.reality_id, scope.frame.value) not in scopes:
            rejected[key] = "different_scope"
        else:
            eligible[key] = raw
    from pm.memory.reconsolidation.entity_claims import outdated_entity_memories
    outdated = outdated_entity_memories(view, eligible, vclock.utcnow())  # pm-lint: allow PM005 -- granted sources indexed by ID
    records: dict[int, RecordBase] = {}  # pm-lint: allow PM004 -- eligible current results by knoxel ID
    dependents: dict[int, set[int]] = {}  # pm-lint: allow PM004 -- derived records keyed by their source ID
    for key, raw in eligible.items():
        if key in outdated:
            rejected[key] = "entity_claim_changed"
            continue
        if raw.type.value not in evidence_types:
            continue
        # Legacy references can be incomplete. Such abstractions cannot supply
        # evidence in this invocation, but their visible originals still can.
        refs = referenced_ids(raw)
        if not refs.issubset(eligible):
            rejected[key] = "unavailable_evidence"
            continue
        if isinstance(raw, MemoryClusterRecord) and (raw.cluster_type == ClusterType.Temporal or is_episode_cluster(raw)):
            if any(eligible[link].scope != raw.scope for link in cluster_source_links(raw)):
                rejected[key] = "different_source_scope"
                continue
        for source_id in refs:
            if source_id == raw.supersedes_id:
                continue
            if isinstance(raw, DeclarativeFactRecord) and source_id == raw.semantic_record_id:
                continue  # The canonical owner is a back-pointer, not evidence for the occurrence.
            dependents.setdefault(source_id, set()).add(key)
        if key in view.all_knoxels and raw.type.value in requested_types and record_text(raw).strip():
            records[key] = raw
    unavailable = deque(rejected.keys())
    while unavailable:
        for key in dependents.get(unavailable.popleft(), ()):
            if key in rejected:
                continue
            records.pop(key, None)
            rejected[key] = "unavailable_evidence"
            unavailable.append(key)
    rejected_heads = {key: reason for key, reason in rejected.items() if key in view.all_knoxels}
    return ScopedRecords(records, rejected_heads)  # pm-lint: allow PM005 -- named result contains two knoxel ID indexes


def excerpt(text: str, terms: Iterable[str], limit: int = 1200) -> str:
    """Keep a matching passage rather than always truncating the record head."""
    if len(text) <= limit:
        return text
    positions = [(text.casefold().count(term), text.casefold().find(term))
                 for term in terms if term in text.casefold()]
    match = min(positions, default=(0, 0))[1]
    start = max(0, match - limit // 4)
    return ("…" if start else "") + text[start:start + limit] + ("…" if start + limit < len(text) else "")


class CandidateMetadata(BaseModel):
    model_config = ConfigDict(extra="ignore")
    stale: bool = False
    seed_sha256: str | None = None
    executed_at: str | datetime | None = None
    deception_intent_id: int | None = None


def evidence_sources(view: Snapshot, raw: RecordBase) -> set[int]:
    """Resolve evidence through canonical claims without treating an entire episode as support for one fact."""
    return _walk_evidence(view, raw, None)


def _walk_evidence(view: Snapshot, raw: RecordBase,
                   direct_links: dict[int, set[int]] | None) -> set[int]:  # pm-lint: allow PM004 -- outgoing record IDs by knoxel in one filter pass
    """Event recall can reuse direct links across overlapping paths in one frozen view.

    Every root keeps its own visited set and citations. Each traversal still reads
    its sources through the snapshot, including historical records.
    """
    membership = ClusterMembership.from_snapshot(view)
    source_ids: set[int] = set()
    visited = {raw.id}
    pending = [raw]
    while pending:
        current = pending.pop()
        if isinstance(current, MemoryClusterRecord) and (
                current.cluster_type == ClusterType.Temporal or is_episode_cluster(current)):
            source_ids.update(membership.evidence_ids(current))
            continue
        if isinstance(current, DeclarativeFactRecord):
            if current.lineage is not None and current.lineage.source_event_ids:
                source_ids.update(current.lineage.source_event_ids)
            elif current.source_cluster_id is not None and current.source_cluster_id > 0:
                # A legacy filing may cite only its parent topic. Its whole
                # cast of participants cannot substantiate this specific fact.
                source_ids.add(current.source_cluster_id)
            continue
        if direct_links is not None and current.id in direct_links:
            links = direct_links[current.id]
        else:
            links = set(current.source_knoxel_ids) if isinstance(current, SemanticRecord) else referenced_ids(current)
            if direct_links is not None:
                direct_links[current.id] = links
        for source_id in links - visited:
            visited.add(source_id)
            source_ids.add(source_id)
            if source_id in view.revisions:
                pending.append(view.get(source_id))
    return source_ids


def candidate(view: Snapshot, key: int, raw: RecordBase, *, terms: Iterable[str] | None = None,
              score: float = 0.0, reasons: Iterable[str] = (), passage: str | None = None) -> EvidenceItem:
    metadata = CandidateMetadata.model_validate(raw.metadata)
    source_ids = evidence_sources(view, raw)
    stale = key not in view.all_knoxels or metadata.stale
    if isinstance(raw, (Intention, BeliefRecord, OntologyBindingRecord)):
        stale = stale or not raw.active
    if isinstance(raw, (Intention, ExpectationRecord)):
        stale = stale or raw.status in {"superseded", "retracted"}
    if isinstance(raw, GraphEdge) and raw.invalid_at is not None:
        stale = stale or utc_time(raw.invalid_at) <= datetime.now(timezone.utc)
    if raw.type.value in {"WorldPlaceKnoxel", "WorldObjectKnoxel", "BodyEpisodeKnoxel"}:
        stale = True
    kind = memory_kind(raw)
    imported_history = kind == "background" and bool(metadata.seed_sha256)
    speaker = raw.override_source if isinstance(raw, Feature) else ""
    entity_id = raw.entity_id if isinstance(raw, (Feature, Narrative, Stimulus, Intention, ConceptNode)) else None
    if not speaker and entity_id is not None and entity_id in view.revisions:
        speaker = view.get(entity_id).content
    text = excerpt(passage if passage is not None else record_text(raw), terms or [])
    label = f"[{kind}; source={speaker or raw.type.value}; evidence={key}"
    recorded_at = metadata.executed_at or raw.timestamp_world_begin
    label += f"; recorded_at={utc_time(recorded_at).isoformat()}"
    if isinstance(raw, BeliefRecord) and raw.belief_key:
        label += f"; belief_key={raw.belief_key}"
    if stale:
        label += "; historical, reobserve or use the correction"
    elif imported_history:
        label += "; imported history, not a current observation"
    label += "] "
    return EvidenceItem(knoxel_id=key, text=label + text, revision=view.revisions[key], memory_kind=kind,
        scope=raw.scope, provenance=raw.provenance, source_ids=sorted(source_ids),
        timestamp=raw.timestamp_world_begin.isoformat(), historical=stale or imported_history,
        score=score, reasons=list(reasons), deception_intent_id=metadata.deception_intent_id,
        evidence_role=evidence_role(view, raw))


class RetrievalCoverage(BaseModel):
    indexed: int
    total: int
    missing: int


class RetrievalSemantic(BaseModel):
    status: str
    reason: str | None = None
    error: str | None = None
    fallback: str | None = None
    base_url: str | None = None
    model: str | None = None


class RetrievalRejection(BaseModel):
    id: int
    reason: str


class RetrievalCompetitor(BaseModel):
    id: int
    score: float
    reason: str


class RetrievalQueryRewrite(BaseModel):
    query: str
    evidence_use: Literal["event", "utterance", "general"] = "general"
    status: str = "rewritten"

    def for_input(self, original: str) -> RetrievalQueryRewrite:
        """Use the original text if the rewriter found no search terms."""
        if self.query.strip():
            return self
        return RetrievalQueryRewrite(query=original, evidence_use=self.evidence_use, status="original")


class RetrievalTrace(BaseModel):
    requested_method: str
    effective_method: str
    query: str
    frontier: tuple[int, int] | None
    through_sequence: int | None = None
    scopes: tuple[tuple[int, str], ...] | None
    coverage: RetrievalCoverage
    semantic: RetrievalSemantic
    selected_ids: tuple[int, ...]
    rejected_counts: dict[str, int]
    rejected: tuple[RetrievalRejection, ...]
    competing: tuple[RetrievalCompetitor, ...]
    original_query: str = ""
    query_rewrite: RetrievalQueryRewrite | None = None
    speech_only_excluded_ids: tuple[int, ...] = ()
    current_event_ids: tuple[int, ...] = ()
    preferred_source_ids: tuple[int, ...] = ()
    fitted_ids: tuple[int, ...] = ()
    context_selected_ids: tuple[int, ...] = ()
    retained_ids: tuple[int, ...] = ()
    pruned_ids: tuple[int, ...] = ()
    goal_context_ids: tuple[int, ...] = ()
    activated_goals: tuple[str, ...] = ()


class RetrievalResult(BaseModel):
    matches: tuple[EvidenceItem, ...]
    trace: RetrievalTrace


@dataclass(frozen=True, slots=True)
class RecallPolicy:
    """Additional restrictions of a cognition cycle, independent of direct search."""

    current_event_ids: frozenset[int]
    observer_entity_id: int | None
    event_evidence: bool
    through_sequence: int | None = None


@dataclass(slots=True)
class RecallSources:
    """Short list of primary evidence from the already authorized record set."""

    preferred: dict[int, str] = field(default_factory=dict[int, str])  # pm-lint: allow PM004 -- reason by record ID
    corrected: set[int] = field(default_factory=set[int])
    speech_only: set[int] = field(default_factory=set[int])
    receipts: dict[int, EntityContextProposal] = field(default_factory=dict[int, EntityContextProposal])  # pm-lint: allow PM004 -- visible family receipts by event ID

    def filter(self, view: Snapshot, scoped: ScopedRecords, policy: RecallPolicy) -> None:
        """Filter before ranking so every excluded candidate frees its slot."""
        for key in policy.current_event_ids:
            if scoped.records.pop(key, None) is not None:
                scoped.rejected[key] = "current_event"
        for key, raw in list(scoped.records.items()):
            if ENTITY_CONTEXT_RECEIPT in raw.metadata:
                receipt = read_entity_receipt(raw).receipt.proposal
                if receipt.key.observer_entity_id != policy.observer_entity_id:
                    scoped.rejected[key] = "different_observer"
                    del scoped.records[key]
                else:
                    self.receipts[key] = receipt
            elif (isinstance(raw, Feature) and raw.feature_type == FeatureType.Dialogue
                    and policy.observer_entity_id is not None and raw.entity_id != policy.observer_entity_id
                    and raw.addressee_entity_id not in {0, policy.observer_entity_id}):
                scoped.rejected[key] = "different_addressee"
                del scoped.records[key]
        if not policy.event_evidence:
            return
        roles = {key: evidence_role(view, raw) for key, raw in scoped.records.items()}
        originals = {key for key, role in roles.items() if role in {"user_report", "runtime_event", "world_observation"}}
        direct_links: dict[int, set[int]] = {}  # pm-lint: allow PM004 -- outgoing record IDs in this snapshot only
        for key, role in roles.items():
            if (role in {"companion_utterance", "intent", "imagined", "interpretation"}
                    or role == "derived" and originals.isdisjoint(
                        _walk_evidence(view, scoped.records[key], direct_links))):  # pm-lint: allow PM005 -- direct links keyed by knoxel ID
                self.speech_only.add(key)
                scoped.rejected[key] = "speech_only"
                del scoped.records[key]

    def prefer(self, view: Snapshot, scoped: ScopedRecords, relevant: set[int], ranked: list[int]) -> None:
        """Pair a matching report with its replacement even when wording changed."""
        records = scoped.records
        reports: list[int] = []
        workflows: list[tuple[datetime, int]] = []
        claim_sources: dict[str, set[int]] = {}  # pm-lint: allow PM004 -- evidence IDs indexed by immutable claim ID
        replacements: list[tuple[list[str], set[int]]] = []
        for key in sorted(self.receipts):
            proposal = self.receipts[key]
            for claim in proposal.claims:
                claim_sources[claim.claim_id] = {item.source.record_id for item in claim.evidence}
            if proposal.retract_claim_ids:
                replacements.append((proposal.retract_claim_ids,
                                     {item.source.record_id for item in proposal.correction_evidence}))
        for key in ranked:
            raw = records[key]
            if key not in relevant or not isinstance(raw, Feature):
                continue
            if raw.feature_type == FeatureType.Dialogue and evidence_role(view, raw) == "user_report":
                reports.append(key)
            elif (raw.provenance is not None and raw.provenance.source_kind == SourceKind.Workflow
                    and memory_kind(raw) == "executed_event" and evidence_role(view, raw) == "runtime_event"):
                workflows.append((raw.timestamp_world_begin, key))
        corrections: set[int] = set()
        # Follow chains in publication order, without reading future or hidden
        # receipts. A retracted source remains visible as a historical report.
        for targets, sources in replacements:
            previous = {key for target in targets for key in claim_sources.get(target, ()) if key in records}
            self.corrected.update(previous)
            if previous.intersection(relevant) or previous.intersection(corrections) or sources.intersection(relevant):
                corrections.update(key for key in sources if key in records and evidence_role(view, records[key]) == "user_report")
        for key in sorted(corrections - self.corrected, reverse=True)[:2]:
            self.preferred[key] = "correction_source"
        if workflows:
            _, latest = max(workflows)
            self.preferred[latest] = "workflow_outcome"
        if reports:
            for key in (reports[0], max(reports)):
                self.preferred.setdefault(key, "original_report")



async def retrieve(view: Snapshot, query: str, embeddings: EmbeddingService | None = None, *,
                   frontier: tuple[int, int] | None = None, scopes: set[tuple[int, str]] | None = None,
                   limit: int = 24, cancel: Event | None = None,
                   record_types: Iterable[str] = MEMORY_TYPES,
                   method: str = "combined", reserve_context: bool = True,
                   recall: RecallPolicy | None = None) -> RetrievalResult:
    """Rank visible evidence with stored record vectors and lexical terms.

    Returns ``matches`` (see :func:`candidate`) and ``trace``: the requested and
    effective method, the query, coverage counts, the semantic service status,
    the selected and competing IDs, and the rejected records with reasons.

    Missing vectors are embedded in full. Provider failures retain lexical
    results. Cancellation propagates. No embedding files or chunk caches exist.
    """
    if not 1 <= limit <= 64:
        raise ValueError("The retrieval limit must be between 1 and 64.")
    if method not in {"lexical", "semantic", "combined"}:
        raise ValueError("Search method must be lexical, semantic, or combined.")
    through_sequence = recall.through_sequence if recall is not None else None
    scoped = scoped_records(view, frontier=frontier, through_sequence=through_sequence,
                            scopes=scopes, record_types=record_types)
    sources = RecallSources()
    if recall is not None:
        sources.filter(view, scoped, recall)
    records, rejected = scoped
    terms = distinctive_terms(query)
    if not reserve_context:
        # Direct queries need short names such as oak, tea, and API.
        # The older cognition path retains its broad-context word filter.
        terms = list(dict.fromkeys(match.group(0).casefold() for match in _WORD.finditer(query)
                                   if match.group(0).casefold() not in _STOPWORDS))
    texts: dict[int, str] = {}  # pm-lint: allow PM004 -- indexed search text by visible knoxel ID
    for key, raw in records.items():
        if isinstance(raw, MemoryClusterRecord) and is_episode_cluster(raw):
            texts[key] = episode_search_text(view, raw, frontier, through_sequence=through_sequence)
        else:
            texts[key] = record_text(raw)
    # Inverse document frequency over the visible set, so a term that appears
    # everywhere adds almost nothing and a rare term dominates the lexical leg.
    frequency = Counter(term for term in terms for text in texts.values() if term in text.casefold())
    lexical = {key: sum(math.log(1 + len(texts) / (1 + frequency[term]))
                        for term in terms if term in text.casefold()) for key, text in texts.items()}
    recent = sorted(records, key=lambda key: (records[key].tick_id, key), reverse=True)[:6]
    semantic: dict[int, float] = {}
    semantic_status = RetrievalSemantic(status="disabled")
    if method != "lexical" and embeddings is None and not reserve_context:
        semantic_status = RetrievalSemantic(status="unavailable", reason="embedding_service_not_configured", fallback="lexical")
    coverage = RetrievalCoverage(indexed=0, total=len(texts), missing=len(texts))
    if method != "lexical" and not query.strip():
        # A nonverbal event can have no search text even before rewriting.
        # Keep the ordinary recent-context selection without an empty POST.
        semantic_status = RetrievalSemantic(status="disabled", reason="empty_query",
                                            fallback="lexical_and_recent" if reserve_context else "lexical")
    elif method != "lexical" and embeddings is not None and texts:
        typed = records
        try:
            ranked = await embeddings.search(excerpt(query, terms, limit=2000), typed,
                                             index=view.embedding_index, cancel=cancel)
            semantic_status = RetrievalSemantic(status="ready", base_url=embeddings.config.base_url, model=embeddings.config.model)
        except ModelError as error:
            ranked = []
            semantic_status = RetrievalSemantic(status="unavailable", base_url=embeddings.config.base_url,
                model=embeddings.config.model, error=str(error), fallback="lexical_and_recent" if reserve_context else "lexical")
        semantic = dict(ranked)
        # Count from the store when it has one: a disk-loaded body carries no
        # vector of its own, so asking its body would report memory as unindexed.
        if view.embedding_index is not None:
            indexed = view.embedding_index.count_vectors(typed.keys())
        else:
            indexed = sum(1 for record in typed.values() if record.embedding)
        coverage = RetrievalCoverage(indexed=indexed, total=len(texts), missing=len(texts) - indexed)
    lex_max = max(lexical.values(), default=1) or 1
    semantic_ready = semantic_status.status == "ready"
    # Prompt context keeps a semantic bias (0.65) with lexical terms as the
    # tie-breaker. A direct tool query uses the method it asked for, and drops
    # the semantic leg entirely when the provider is unavailable.
    scores = {key: (0.65 * semantic.get(key, 0) + 0.35 * lexical[key] / lex_max if reserve_context else
                    semantic.get(key, 0) if method == "semantic" and semantic_ready else
                    lexical[key] / lex_max if method == "lexical" or not semantic_ready else
                    0.65 * semantic.get(key, 0) + 0.35 * lexical[key] / lex_max) for key in records}
    ranked_ids = sorted(records, key=lambda key: (-scores[key], -key))
    if not reserve_context:
        ranked_ids = [key for key in ranked_ids if scores[key] > 0]
    # Reserve recent context without allowing it to consume the older pool.
    reserve = min(4, limit // 4) if reserve_context else 0
    # Repeated generated answers can outrank their original reports. Reserve
    # a separate source pool so recall can escape that feedback loop.
    source_reserve = min(8, limit // 3) if reserve_context else 0
    archive_ids: list[int] = []
    for key in ranked_ids:
        provenance = records[key].provenance
        if provenance is not None and provenance.source_kind == "Migration":
            archive_ids.append(key)
    original_ids = [key for key in archive_ids if evidence_role(view, records[key]) == "user_report"]
    episode_ids = [key for key in archive_ids if records[key].type.value in {"MemoryClusterKnoxel", "CauseEffectKnoxel"}]
    if recall is not None and reserve_context:
        sources.prefer(view, scoped, {key for key in ranked_ids if lexical[key]}, ranked_ids)
        source_reserve = max(source_reserve, min(limit - reserve, len(sources.preferred)))
    source_pool = list(dict.fromkeys([*sources.preferred, *episode_ids[:source_reserve // 2], *original_ids]))[:source_reserve]
    # Selection order is part of the result: ranked heads first, then the
    # source pool and the recent reserve that keep recall out of a feedback
    # loop, then the remaining ranked IDs to fill the limit.
    selected = list(dict.fromkeys([*ranked_ids[:limit - reserve - source_reserve], *source_pool,
                                   *recent[:reserve], *ranked_ids]))[:limit]
    matches = [candidate(view, key, records[key], terms=terms, score=scores[key], reasons=[
        *( ["semantic"] if key in semantic else []),
        *( ["lexical"] if lexical[key] else []),
        *( ["recent"] if key in recent else []),
    ]) for key in selected]
    for match in matches:
        key = match.knoxel_id
        if key in sources.preferred:
            match.reasons.append(sources.preferred[key])
        if key in sources.corrected:
            match.reasons.append("contains_corrected_claim")
            match.text = "[An assertion in this report was later corrected.] " + match.text
        match.score_components = EvidenceScoreComponents(lexical=lexical[key] / lex_max, semantic=semantic.get(key))
    trace = RetrievalTrace(requested_method=method,
        effective_method=method if semantic_ready or method == "lexical" else "lexical",
        query=query, frontier=frontier, through_sequence=through_sequence,
        scopes=tuple(sorted(scopes)) if scopes is not None else None,
        coverage=coverage, semantic=semantic_status, selected_ids=tuple(selected),
        speech_only_excluded_ids=tuple(sorted(sources.speech_only, reverse=True)[:40]),
        current_event_ids=tuple(sorted(recall.current_event_ids)) if recall is not None else (),
        preferred_source_ids=tuple(key for key in sources.preferred if key in selected),
        rejected_counts=dict(Counter(rejected.values())),
        rejected=tuple(RetrievalRejection(id=key, reason=reason) for key, reason in list(rejected.items())[:40]),
        competing=tuple(RetrievalCompetitor(id=key, score=round(scores[key], 6), reason="below_limit")
                        for key in ranked_ids if key not in selected)[:16])
    return RetrievalResult(matches=tuple(matches), trace=trace)


def utc_time(value: str | datetime) -> datetime:
    """Normalize legacy naive timestamps as UTC, never as machine local time."""
    when = datetime.fromisoformat(value) if isinstance(value, str) else value
    return when.replace(tzinfo=timezone.utc) if when.tzinfo is None else when.astimezone(timezone.utc)


class ActivityEvent(TypedDict):
    """One record that shows executed work at a known UTC instant."""

    id: int
    executed_at: str
    kind: str
    text: str
    provenance: dict[str, Any] | None


class ActivitySummary(TypedDict):
    """Executed activity of one half-open UTC interval, in time order."""

    start: str
    end: str
    events: list[ActivityEvent]
    source_ids: list[int]
    summary: str


def activity(view: Snapshot, start: str | datetime, end: str | datetime) -> ActivitySummary:
    """Return actual atomic activity within the half-open UTC interval.

    Background, predictions, and simulations cannot establish executed work.
    Summaries keep the original IDs and do not extend events into offline time.
    """
    lower, upper = utc_time(start), utc_time(end)
    if lower >= upper:
        raise ValueError("The activity interval must have an increasing start and end.")
    events: list[ActivityEvent] = []
    for key, raw in view.serialize_knoxels().items():
        data = raw["data"]
        kind = memory_kind(raw)
        if kind not in {"utterance", "executed_event", "internal_state", "observation"}:
            continue
        if raw["__type__"] != "Feature":
            continue
        when = utc_time(data.get("metadata", {}).get("executed_at") or data["timestamp_creation"])
        if lower <= when < upper:
            events.append({"id": key, "executed_at": when.isoformat(), "kind": kind,
                           "text": data.get("metadata", {}).get("affect_summary", data["content"])
                           if kind == "internal_state" else data["content"],
                           "provenance": data.get("provenance")})
    events.sort(key=lambda item: (item["executed_at"], item["id"]))
    return {"start": lower.isoformat(), "end": upper.isoformat(), "events": events,
            "source_ids": [item["id"] for item in events],
            "summary": "\n".join(f"[{item['id']}] {item['executed_at']}: {item['text']}" for item in events)}
