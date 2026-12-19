"""Use frozen citation counts and compatible vectors for optional source ranking.

The citation estimate counts exposed calls, once per call, with a Beta(1,1)
prior. MMR scales the source's relevance range to [0,1] and compares vectors
only with already displayed members of the same pool. Neither operation grants
read authority or makes a network request.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from math import dist, sumprod
from typing import TYPE_CHECKING

from pm.context_render.compiler.contracts import (
    BuildSnapshot, Candidate, CitationHistory, CitationPriorArtifact, CompilerRecord, EmbeddingReply, ExecutionBinding, MmrPolicy, MmrScore, PriorScore,
    OracleKind, PreparedInputs, RankCombination, ReplayCoverageError, SourcePolicy, TaskContract,
)
from pm.context_render.compiler.eligibility import eligible_source

if TYPE_CHECKING:
    from pm.context_render.compiler.plan import BuiltPrompt


class CitableExposure(CompilerRecord):
    key: str
    revision: str
    cited: bool


class CitationObservation(CompilerRecord):
    build_id: str
    invocation_id: str
    prompt_id: str
    scope: str
    ghost_id: str | None
    model_profile: str
    exposures: tuple[CitableExposure, ...]

    @classmethod
    def from_accepted_output(cls, snapshot: BuildSnapshot, built: BuiltPrompt,
                             resolved_cited_keys: frozenset[str]) -> CitationObservation:
        """The workflow must resolve its accepted output's field-specific aliases first."""
        if built.snapshot_id != snapshot.snapshot_id:
            raise ValueError("The cited output and recorded snapshot differ.")
        permitted = {entry.key for field in built.citations.fields for entry in field.targets}
        if resolved_cited_keys - permitted:
            raise ValueError("The accepted output contains a key without a displayed citation grant.")
        exposures = tuple(CitableExposure(key=c.key, revision=c.revision, cited=c.key in resolved_cited_keys)
                          for c in snapshot.candidates if c.key in permitted)
        return cls(build_id=built.build_id, invocation_id=snapshot.invocation_id, prompt_id=built.rendered.operation,
            scope=snapshot.scope, ghost_id=snapshot.grant.ghost_id if snapshot.grant else None,
            model_profile=built.binding.model_profile, exposures=exposures)


def capture_citation_prior(snapshot: BuildSnapshot, contract: TaskContract, binding: ExecutionBinding, revision: str,
                           history: tuple[CitationObservation, ...]) -> CitationPriorArtifact:
    """Project earlier accepted calls onto the current grant and exact content revisions."""
    snapshot.validate_read_grant(contract)
    ghost = snapshot.grant.ghost_id if snapshot.grant else None
    authorized = {c.key: c.revision for c in snapshot.candidates}
    counts: dict[str, int] = {}  # pm-lint: allow PM004 -- exposure count indexed by authorized candidate key
    cited: dict[str, int] = {}  # pm-lint: allow PM004 -- cited exposure count indexed by authorized candidate key
    invocations = {snapshot.invocation_id}
    for call in history:
        if call.invocation_id in invocations:
            raise ValueError("Citation history repeats an invocation or includes the current invocation.")
        invocations.add(call.invocation_id)
        if (call.prompt_id, call.scope, call.ghost_id, call.model_profile) != (contract.prompt_id, snapshot.scope, ghost, binding.model_profile):
            raise ValueError("Citation history requires the same prompt, scope, ghost and model profile.")
        if len({item.key for item in call.exposures}) != len(call.exposures):
            raise ValueError(f"{call.build_id}: repeated exposure in one accepted call.")
        for item in call.exposures:
            if authorized.get(item.key) == item.revision:
                counts[item.key] = counts.get(item.key, 0) + 1
                cited[item.key] = cited.get(item.key, 0) + int(item.cited)
    rows = tuple(CitationHistory(key=key, revision=authorized[key], exposures=counts[key], cited_exposures=cited[key])
                 for key in sorted(counts.keys()))
    return CitationPriorArtifact(revision=revision, prompt_id=contract.prompt_id, scope=snapshot.scope,
        ghost_id=ghost, model_profile=binding.model_profile, history_build_ids=tuple(c.build_id for c in history), rows=rows)


def citation_prior_scores(snapshot: BuildSnapshot, contract: TaskContract, binding: ExecutionBinding,
                          source: SourcePolicy) -> dict[str, PriorScore]:  # pm-lint: allow PM004 -- estimated citation rate per candidate key
    recipe = source.ranking
    assert recipe is not None and recipe.citation_prior is not None
    policy = recipe.citation_prior
    ghost = snapshot.grant.ghost_id if snapshot.grant else None
    matching = [a for a in snapshot.citation_priors if a.revision == policy.revision and a.prompt_id == contract.prompt_id
                and a.model_profile == binding.model_profile and a.scope == snapshot.scope and a.ghost_id == ghost]
    if len(matching) != 1:
        raise ReplayCoverageError(f"{source.source}: expected one citation prior {policy.revision!r} for this prompt, model and scope.")
    artifact = matching[0]
    by_key = {row.key: row for row in artifact.rows}
    authorized = {c.key: c.revision for c in snapshot.candidates}
    if len(by_key.keys()) != len(artifact.rows) or len(set(artifact.history_build_ids)) != len(artifact.history_build_ids):
        raise ReplayCoverageError("Citation prior repeats an observation key or historical build.")
    for row in artifact.rows:
        if authorized.get(row.key) != row.revision or row.exposures > len(artifact.history_build_ids):
            raise ReplayCoverageError(f"{row.key}: citation prior includes a stale revision, inaccessible key or impossible exposure count.")
    rates: dict[str, float] = {}  # pm-lint: allow PM004 -- smoothed frequency per exposed or unseen candidate key
    for candidate in snapshot.candidates:
        if candidate.required or candidate.source != source.source or not candidate.pool_eligible:
            continue
        if not eligible_source(candidate, (source,), snapshot):
            continue
        history = by_key.get(candidate.key)
        rates[candidate.key] = (1 + history.cited_exposures) / (2 + history.exposures) if history else 0.5
    order = sorted(set(rates.values()), reverse=True)
    results: dict[str, PriorScore] = {}  # pm-lint: allow PM004 -- auditable score contribution per candidate key
    for key, rate in rates.items():
        history = by_key.get(key)
        contribution = policy.weight * rate
        if recipe.combine is RankCombination.ReciprocalRank:
            contribution = policy.weight / (recipe.rank_constant + order.index(rate) + 1)
        results[key] = PriorScore(artifact_revision=artifact.revision, exposures=history.exposures if history else 0,
            cited_exposures=history.cited_exposures if history else 0, estimated_rate=rate, contribution=contribution)
    return results  # pm-lint: allow PM005 -- compiler scores indexed by candidate ID


@dataclass(slots=True)
class DiversitySpace:
    policy: MmrPolicy
    vectors: dict[str, tuple[float, ...]]  # pm-lint: allow PM004 -- normalized vector per eligible candidate
    relevance: dict[str, float]  # pm-lint: allow PM004 -- source-normalized relevance per eligible key

    @classmethod
    def capture(cls, snapshot: BuildSnapshot, prepared: PreparedInputs, candidates: tuple[Candidate, ...],
                scores: dict[str, float], policy: MmrPolicy) -> DiversitySpace:  # pm-lint: allow PM004 -- relevance by captured candidate ID
        population = {c.key: c.revision for c in candidates if c.key in scores}
        raw: dict[str, tuple[float, ...]] = {}  # pm-lint: allow PM004 -- frozen vector for each eligible identity
        if not population:
            return cls(policy, {}, {})  # pm-lint: allow PM005 -- empty vector and relevance maps for an empty authorized pool
        if policy.evidence == "prepared_embedding":
            # Use the transport's real response schema and stable request-index mapping.
            artifacts = [a for a in prepared.oracle_artifacts if a.kind is OracleKind.Embedding
                         and a.recipe_hash == policy.similarity_profile and a.snapshot_id == prepared.snapshot_id]
            if len(artifacts) != 1:
                raise ReplayCoverageError(f"MMR requires the recorded embedding recipe {policy.similarity_profile!r}.")
            artifact = artifacts[0]
            response = EmbeddingReply.model_validate_json(artifact.response_json)
            indexed = {row.index: row.embedding for row in response.data}
            if response.model != artifact.response_model or len(indexed.keys()) != len(response.data) or set(indexed.keys()) != set(range(len(artifact.values)+1)):
                raise ReplayCoverageError("MMR embedding response has incompatible model or index coverage.")
            if len({v.key for v in artifact.values}) != len(artifact.values):
                raise ReplayCoverageError("MMR embedding response repeats a candidate identity.")
            for index, value in enumerate(artifact.values, 1):
                if value.key in population and value.status == "scored":
                    raw[value.key] = indexed[index]
        else:
            for window in snapshot.cluster_windows:
                if window.embedding_profile != policy.similarity_profile:
                    continue
                if window.scope != snapshot.scope or window.frontier != snapshot.frontier:
                    raise ReplayCoverageError(f"MMR profile {policy.similarity_profile}: scope or frontier changed.")
                for member in window.members:
                    if member.key not in population:
                        continue
                    if population[member.key] != member.revision or member.key in raw:
                        raise ReplayCoverageError(f"{member.key}: duplicate or stale MMR vector.")
                    raw[member.key] = member.embedding
        vectors: dict[str, tuple[float, ...]] = {}  # pm-lint: allow PM004 -- unit vector per member in this space
        dimensions: set[int] = set()
        for key, vector in raw.items():
            norm = dist(vector, (0.0,) * len(vector))
            if not norm:
                raise ReplayCoverageError(f"{key}: MMR needs a nonzero vector.")
            vectors[key] = tuple(value / norm for value in vector)
            dimensions.add(len(vector))
        missing = population.keys() - vectors.keys()
        if missing or len(dimensions) > 1:
            raise ReplayCoverageError(f"MMR profile {policy.similarity_profile!r}: incompatible dimensions or missing vectors {sorted(missing)}.")
        values = tuple(scores.values())
        low = min(values, default=0.0)
        span = max(values, default=0.0) - low
        relevance = {key: (score - low) / span if span else 1.0 for key, score in scores.items()}
        return cls(policy, vectors, relevance)  # pm-lint: allow PM005 -- indexed unit-vector space


@dataclass(slots=True)
class DiversitySelection:
    """Keep the greatest observed redundancy per candidate during one packing branch."""

    space: DiversitySpace
    observed: set[str] = field(default_factory=set[str])
    redundancy: dict[str, float] = field(default_factory=dict[str, float])  # pm-lint: allow PM004 -- greatest cosine per remaining candidate
    nearest: dict[str, str] = field(default_factory=dict[str, str])  # pm-lint: allow PM004 -- selected neighbor responsible for that cosine

    def observe_admissions(self, selected_keys: frozenset[str]) -> None:
        admitted = selected_keys.intersection(self.space.vectors) - self.observed
        for selected in sorted(admitted):
            neighbor = self.space.vectors[selected]
            for key, vector in self.space.vectors.items():
                if key in selected_keys:
                    continue
                cosine = max(0.0, min(1.0, sumprod(vector, neighbor)))
                if cosine > self.redundancy.get(key, 0.0):
                    self.redundancy[key] = cosine
                    self.nearest[key] = selected
        self.observed.update(admitted)

    def score(self, key: str) -> MmrScore:
        relevance = self.space.relevance[key]
        weight = self.space.policy.relevance_weight
        redundancy = self.redundancy.get(key, 0.0)
        return MmrScore(profile=self.space.policy.similarity_profile, relevance=relevance, redundancy=redundancy,
            nearest_selected_key=self.nearest.get(key), utility=weight * relevance - (1 - weight) * redundancy)
