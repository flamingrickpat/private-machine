"""Bind authored retrieval recipes to the ghost's configured embedding model.

The recipe carries the non-secret service identity. Its read scope comes from
the owning prompt. A study may compare these ranked sources on the same frozen
inputs and keep the exact proposal with the selection.
"""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path

from pm.context_render.compiler.contracts import CompilerRecord, OracleKind, OracleSpec, ParameterReceipt, PoolRanking, ResolvedSpec
from pm.context_render.compiler.specification import ParameterOverride, ServiceProfile, SpecificationLoader


class EmbeddingProfile(CompilerRecord):
    endpoint: str
    model: str
    response_model: str | None
    dimensions: int
    revision: str | None

    def identity(self) -> str:
        return "configured-embedding:" + self.fingerprint()

    def binding(self, sources: tuple[str, ...]) -> ServiceProfile:
        oracle = OracleSpec(kind=OracleKind.Embedding, model=self.model, profile_revision=self.identity(),
                            sources=sources, dimensions=self.dimensions, rubric="Semantic similarity to incoming text")
        return ServiceProfile(name="embedding", oracle=oracle, admission="ranking")


class RankedSource(CompilerRecord):
    source: str
    ranking: PoolRanking


class ReviewedRetrieval(CompilerRecord):
    source_file: str
    source_sha256: str
    prompt_id: str
    contract_version: str
    projection: str | None
    layout: tuple[str, ...]
    profile: EmbeddingProfile
    retrieval_parameters: tuple[ParameterReceipt, ...]
    rank_constant: float
    ranked_sources: tuple[RankedSource, ...]
    oracles: tuple[OracleSpec, ...]

    @classmethod
    def from_repository(cls, source: Path, repository_root: Path, profile: EmbeddingProfile,
                        base: ResolvedSpec) -> ReviewedRetrieval:
        settings = base.params
        overrides = tuple(ParameterOverride(name=name, value=value) for name, value in (
            ("candidate_cap", settings.candidate_cap), ("salience_weight", settings.salience_weight),
            ("lexical_weight", settings.lexical_weight), ("minimum_score", settings.minimum_score))
            if name in base.tunables and value is not None)
        recipe = SpecificationLoader((profile.binding(base.layout),), overrides).load(source)
        if (recipe.prompt_id, recipe.contract_version, recipe.projection, recipe.layout) != (
                base.prompt_id, base.contract_version, base.projection, base.layout):
            raise ValueError(f"{source}: ranked retrieval requires the same prompt, projection and layout.")
        if not recipe.oracles or any(oracle.kind != OracleKind.Embedding for oracle in recipe.oracles):
            raise ValueError(f"{source}: a reviewed hybrid recipe must declare its embedding inputs.")
        ranked = tuple(RankedSource(source=policy.source, ranking=policy.ranking)
                       for policy in recipe.sources if policy.ranking is not None)
        inherited = {parameter.name for parameter in base.declarations}
        parameters = tuple(parameter for parameter in recipe.declarations if parameter.name not in inherited)
        return cls(source_file=source.relative_to(repository_root).as_posix(), source_sha256=sha256(source.read_bytes()).hexdigest(),
                   prompt_id=recipe.prompt_id, contract_version=recipe.contract_version, projection=recipe.projection,
                   layout=recipe.layout, ranked_sources=ranked, oracles=recipe.oracles, profile=profile,
                   rank_constant=recipe.rank_constant, retrieval_parameters=parameters)

    def apply(self, base: ResolvedSpec) -> ResolvedSpec:
        if (base.prompt_id, base.contract_version, base.projection, base.layout) != (
                self.prompt_id, self.contract_version, self.projection, self.layout):
            raise ValueError("This retrieval recipe belongs to a different prompt or evidence projection.")
        rankings = {row.source: row.ranking for row in self.ranked_sources}
        allowed = {policy.source for policy in base.sources}
        if any(source not in allowed for source in rankings):
            raise ValueError("A ranked source falls outside the active recipe.")
        sources = tuple(policy.model_copy(update={"ranking": rankings[policy.source]})  # pm-lint: allow PM005 -- set the reviewed source ranking on the frozen policy
                        if policy.source in rankings else policy for policy in base.sources)
        inherited = {parameter.name for parameter in base.declarations}
        parameters = tuple(parameter for parameter in self.retrieval_parameters if parameter.name not in inherited)
        return base.model_copy(update={"oracles": self.oracles, "sources": sources, "rank_constant": self.rank_constant,  # pm-lint: allow PM005 -- retain the reviewed retrieval settings on the frozen recipe
                                       "declarations": (*base.declarations, *parameters)})
