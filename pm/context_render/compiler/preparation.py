"""Prepare task-conditioned lexical features over the entire authorized capture.

The BM25 corpus excludes mandatory instructions and required inputs. Preparation
records the resulting raw scores before ranking so a replay can change weights
and packing without reading live memory. Salience comes from the source owner.
"""
from __future__ import annotations

import asyncio
from collections import Counter
from dataclasses import dataclass
from math import log1p
import re
from threading import Event
from time import monotonic
from typing import TYPE_CHECKING

from pm.context_render.compiler.contracts import (
    BuildSnapshot, Candidate, CandidateFeatures, Detail, OracleArtifact, OracleSpec, PreparedInputs, SourcePolicy,
)
from pm.context_render.turns import Text
from pm.context_render.compiler.eligibility import eligible_source
from pm.context_render.compiler.pools import project_pools
from pm.memory.reconsolidation.cluster_artifact import ClusterArtifact

if TYPE_CHECKING:
    from pm.context_render.compiler.plan import Plan
    from pm.llm.compiler_assessment import CompilerAssessmentService


@dataclass(frozen=True, slots=True)
class RequestControl:
    cancel: Event | None = None
    deadline_monotonic: float | None = None

    def check(self) -> None:
        if self.cancel is not None and self.cancel.is_set():
            raise asyncio.CancelledError
        if self.deadline_monotonic is not None and monotonic() >= self.deadline_monotonic:
            raise TimeoutError("Prompt preparation exceeded its request deadline.")


@dataclass(frozen=True, slots=True)
class LexicalDocument:
    candidate: Candidate
    counts: Counter[str]
    word_count: int


def words(text: str) -> list[str]:
    return re.findall(r"[^\W_]+", text.casefold())


@dataclass(frozen=True, slots=True, order=True)
class EmbeddingPriority:
    negative_bm25: float
    negative_salience: float
    key: str


def oracle_candidates(oracle: OracleSpec, projected: BuildSnapshot, sources: tuple[SourcePolicy, ...],
                      prepared: PreparedInputs) -> tuple[Candidate, ...]:
    """Reconstruct the exact authorized population submitted to a bounded scorer."""
    eligible = [row for row in projected.candidates if row.pool_eligible and not row.required
                and row.source in oracle.sources and eligible_source(row, sources, projected)]
    if oracle.prefilter is None:
        return tuple(eligible[:oracle.max_candidates])
    by_key = {row.key: row for row in eligible}
    priorities = sorted(EmbeddingPriority(-feature.bm25, -feature.salience, feature.key)
                        for feature in prepared.features if feature.key in by_key)
    return tuple(by_key[entry.key] for entry in priorities[:oracle.max_candidates])


class PromptInputs:
    """Validate the adapter's authorization boundary and freeze selection features."""

    def __init__(self, assessment: CompilerAssessmentService | None = None) -> None:
        self.assessment = assessment

    async def prepare(self, plan: Plan, snapshot: BuildSnapshot, control: RequestControl) -> PreparedInputs:
        # A clustering window can occupy a CPU for seconds. The event loop
        # continues to service cancellation and other HTTP requests meanwhile.
        local = await asyncio.to_thread(self.lexical_features, plan, snapshot, control)  # pm-lint: allow PM003 -- standard asyncio CPU-work boundary
        control.check()
        artifacts: list[OracleArtifact] = []
        projected = project_pools(plan.spec, snapshot)
        for oracle in plan.spec.oracles:
            offered = oracle_candidates(oracle, projected, plan.spec.sources, local)
            if not offered:
                continue
            if self.assessment is None:
                raise ValueError(f"{oracle.kind} requires a configured CompilerAssessmentService.")
            artifact = await self.assessment.assess(oracle, plan.contract, snapshot, offered, control)
            artifacts.append(artifact)
        return PreparedInputs(snapshot_id=local.snapshot_id, contract_hash=local.contract_hash,
            features=local.features, captured_sources=local.captured_sources, oracle_artifacts=tuple(artifacts),
            clusters=local.clusters)

    def capture(self, plan: Plan, snapshot: BuildSnapshot,
                control: RequestControl = RequestControl()) -> PreparedInputs:
        if plan.spec.oracles:
            raise ValueError("This plan requires external preparation; use await PromptInputs.prepare().")
        return self.lexical_features(plan, snapshot, control)

    def lexical_features(self, plan: Plan, snapshot: BuildSnapshot, control: RequestControl) -> PreparedInputs:
        control.check()
        self.validate_capture(plan, snapshot)
        query_terms = sorted(set(words(snapshot.query)))
        expanded_terms: set[str] = set()
        for entry in snapshot.ontology:
            if any(set(words(anchor)).issubset(query_terms) and words(anchor) for anchor in entry.anchors):
                for phrase in entry.query_terms:
                    expanded_terms.update(words(phrase))
        expanded_terms.difference_update(query_terms)
        documents: list[LexicalDocument] = []
        document_frequency: Counter[str] = Counter()
        population = 0
        total_words = 0
        for candidate in snapshot.candidates:
            control.check()
            body = " ".join(part.text for part in candidate.turn.content.parts if isinstance(part, Text))
            terms = words(body)
            counts = Counter(terms)
            documents.append(LexicalDocument(candidate, counts, len(terms)))
            if not candidate.required:
                document_frequency.update(counts.keys())
                population += 1
                total_words += len(terms)
        average_length = total_words / population if population else 0
        features: list[CandidateFeatures] = []
        for document in documents:
            control.check()
            bm25 = 0.0
            ontology_score = 0.0
            matches = tuple(term for term in query_terms if term in document.counts)
            ontology_matches = tuple(sorted(expanded_terms.intersection(document.counts)))
            if average_length and not document.candidate.required:
                for term in matches + ontology_matches:
                    frequency = document.counts[term]
                    df = document_frequency[term]
                    idf = log1p((population - df + 0.5) / (df + 0.5))
                    # Robertson/Sparck Jones BM25, k1=1.2 and b=0.75.
                    length_factor = 1.2 * (0.25 + 0.75 * document.word_count / average_length)
                    impact = idf * frequency * 2.2 / (frequency + length_factor)
                    if term in expanded_terms:
                        ontology_score += impact
                    else:
                        bm25 += impact
            features.append(CandidateFeatures(key=document.candidate.key, salience=document.candidate.salience,
                bm25=bm25, lexical=bm25 / (1 + bm25), matched_terms=matches,
                ontology_bm25=ontology_score,ontology_matches=ontology_matches))
        cluster_sources = {p.source for p in plan.spec.sources if p.cluster_cap is not None}
        clustered: list[ClusterArtifact] = []
        if cluster_sources:
            projected = project_pools(plan.spec, snapshot)
            eligible = {c.key for c in projected.candidates if c.pool_eligible and c.source in cluster_sources}
            for window in snapshot.cluster_windows:
                if any(member.key in eligible for member in window.members):
                    control.check()
                    clustered.append(window.partition())
        coverage = plan.contract.required_sources + plan.contract.optional_sources if plan.spec.pools else plan.spec.layout
        return PreparedInputs(snapshot_id=snapshot.snapshot_id, contract_hash=plan.contract.fingerprint(),
                              features=tuple(features), captured_sources=coverage, clusters=tuple(clustered))

    def validate_capture(self, plan: Plan, snapshot: BuildSnapshot) -> None:
        snapshot.validate_read_grant(plan.contract)
        sources = set(plan.contract.required_sources + plan.contract.optional_sources)
        required_present = {block.source for block in plan.spec.instructions}
        if plan.spec.frames:
            required_present = {segment.value for frame in plan.spec.frames if frame.when is None
                                for segment in frame.segments if segment.kind == "block"}
        keys = {candidate.key for candidate in snapshot.candidates}
        if len(keys) != len(snapshot.candidates):
            raise ValueError("A snapshot must provide one candidate per key; use membership for multiple origins.")
        for candidate in snapshot.candidates:
            if candidate.source not in sources or set(candidate.membership) - sources:
                raise ValueError(f"{candidate.key}: source or membership outside the task contract.")
            if candidate.required:
                required_present.add(candidate.source)
            if set(candidate.dependencies) - keys:
                raise ValueError(f"{candidate.key}: missing dependencies {set(candidate.dependencies) - keys}.")
            if candidate.key in candidate.dependencies:
                raise ValueError(f"{candidate.key} depends on itself.")
            if set(candidate.cite_fields) - set(plan.contract.citation_fields):
                raise ValueError(f"{candidate.key} grants an undeclared citation field.")
            if candidate.cite_fields and (candidate.claim_id is None) == (candidate.record_id is None):
                raise ValueError(f"{candidate.key}: citations require one typed record or claim identity.")
            available_details = {view.detail for view in candidate.views}
            if Detail.Full in available_details or len(available_details) != len(candidate.views):
                raise ValueError(f"{candidate.key} has duplicate detail variants.")
            for view in candidate.views:
                if view.turn.role != candidate.turn.role or set(view.cite_fields) - set(candidate.cite_fields):
                    raise ValueError(f"{candidate.key}: reduced view changes role or broadens citation authority.")
                if (candidate.turn.tool_calls or candidate.turn.tool_call_id or candidate.turn.provider_state
                        or candidate.turn.name or any(not isinstance(p, Text) for p in candidate.turn.content.parts)):
                    raise ValueError(f"{candidate.key}: reduced views cannot replace tool, provider or media state.")
        missing = set(plan.contract.required_sources) - required_present
        if missing:
            raise ValueError(f"Snapshot {snapshot.invocation_id} lacks mandatory source(s) {sorted(missing)}.")
        for edge in snapshot.edges:
            if edge.head not in keys or edge.tail not in keys:
                raise ValueError(f"Graph edge {edge.kind} references an identity outside captured authority.")
        revisions = {c.key: c.revision for c in snapshot.candidates}
        clustered_keys: set[str] = set()
        for window in snapshot.cluster_windows:
            if window.scope != snapshot.scope or window.frontier != snapshot.frontier:
                raise ValueError("Clustering window and snapshot scope or frontier differ.")
            for member in window.members:
                if revisions.get(member.key) != member.revision or member.key in clustered_keys:
                    raise ValueError(f"{member.key}: duplicate, unauthorized or stale cluster member.")
                clustered_keys.add(member.key)
