"""Compile a pinned plan and select a prompt without network or database reads.

Break in Plan.build_parts to inspect raw features and candidate priorities.
BuiltParts.finish owns the actual fitting pass for the requested layout. It
counts the reference guide, framing and attachments on every trial. A
dependency bundle enters as a unit or the candidate retains an omission reason.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from hashlib import sha256
from random import Random

from pm.context_render.budget import RequiredContextTooLarge, StoryTokenEstimator
from pm.context_render.compiler.contracts import (
    AliasMap, BuildSnapshot, Candidate, CandidateFeatures, CitationMap, CompilerRecord, ContinuationState,
    Detail, ExecutionBinding, ExpansionPath, FrameSegment, FrozenPrefix, GraphExpansion, MessageFrame, MessageNode, OracleKind, PreparedInputs, PresentationDocument, RankCombination,
    ExplorationReceipt, ExposureProbability, MmrScore, PriorScore, ReplayCoverageError, ResolvedSpec, SelectionDecision,
    RenderSpan, SemanticDocument, SourcePolicy, TaskContract, TokenReceipt,
)
from pm.context_render.compiler.ranking import DiversitySelection, DiversitySpace, citation_prior_scores
from pm.context_render.compiler.presentation import GapLimitExceeded, SelectedView, print_layout
from pm.context_render.compiler.graph import expand_neighbors
from pm.context_render.compiler.eligibility import eligible_source, event_age, validate_predicate
from pm.context_render.compiler.pools import order_pools, project_pools
from pm.context_render.compiler.preparation import oracle_candidates
from pm.context_render.compiler.briefs import available_briefs
from pm.context_render.prompt import EvidenceDecision, RenderSettings, RenderedPrompt, require_rendered_prompt
from pm.context_render.turns import Role
from pm.llm.generation import GenerationSettings
from pm.memory.dependencies import SourceDependency
from pm.memory.temporal_context import TemporalCoverageSelection  # Pydantic resolves RenderedPrompt's forward reference here.


COMPILER_VERSION = "pm-prompt-compiler/2.0"


class BuiltPrompt(CompilerRecord):
    spans: tuple[RenderSpan, ...] = ()
    rendered: RenderedPrompt
    semantic: SemanticDocument
    presentation: PresentationDocument
    generation: GenerationSettings
    binding: ExecutionBinding
    aliases: AliasMap
    citations: CitationMap
    budget: TokenReceipt
    build_id: str
    snapshot_id: str
    dependencies: tuple[SourceDependency, ...]
    parent_build_id: str | None = None

    @property
    def decisions(self) -> tuple[SelectionDecision, ...]:
        return self.semantic.decisions

    def same_model_input(self, other: BuiltPrompt) -> bool:
        """Debug coordinates can move between checkouts while all model-facing evidence remains identical."""
        return self.model_copy(update={"spans": ()}) == other.model_copy(update={"spans": ()})  # pm-lint: allow PM005 -- exclude debug spans from immutable model-input equality


# The shared RenderedPrompt dataclass imports temporal coverage only for type checking.
# Pydantic needs the real class here to deserialize an archived prompt.
BuiltPrompt.model_rebuild(_types_namespace={"TemporalCoverageSelection": TemporalCoverageSelection})  # pm-lint: allow PM005 -- resolve a foreign schema-builder forward reference


@dataclass(frozen=True, slots=True, order=True)
class RankedCandidate:
    negative_score: float
    key: str
    candidate: Candidate = field(compare=False)
    citation_prior: PriorScore | None = field(default=None, compare=False)


@dataclass(slots=True)
class RankingFrame:
    """Fixed pre-packing population after assessment, retrieval cap and dependency checks."""

    source: str
    eligible: tuple[RankedCandidate, ...]
    omitted: dict[str, str]  # pm-lint: allow PM004 -- immutable gate outcome by candidate identity
    space: DiversitySpace | None


@dataclass(frozen=True, slots=True)
class AdmissionGates:
    snapshot: BuildSnapshot
    sources: tuple[SourcePolicy, ...]
    expanded_sources: frozenset[str]
    reached_keys: frozenset[str]
    assessment: dict[str, str]  # pm-lint: allow PM004 -- recorded failure by candidate identity

    def evaluate(self, candidate: Candidate) -> str | None:
        if not candidate.pool_eligible:
            return "outside eligible source pools"
        if not eligible_source(candidate, self.sources, self.snapshot):
            return "source predicate"
        if candidate.source in self.expanded_sources and candidate.key not in self.reached_keys:
            return "unreached by graph expansion"
        return self.assessment.get(candidate.key)


class Plan(CompilerRecord):
    contract: TaskContract
    spec: ResolvedSpec
    binding: ExecutionBinding
    plan_hash: str
    compiler_version: str = COMPILER_VERSION

    def build(self, snapshot: BuildSnapshot, prepared: PreparedInputs,
              continuation: ContinuationState | None = None, *, frozen_prefix: FrozenPrefix | None = None) -> BuiltPrompt:
        parts = self.build_parts(snapshot, prepared)
        messages = tuple(MessageNode(source=source) for source in self.spec.layout)
        if self.spec.shared_prefix is not None and frozen_prefix is None:
            declaration = self.spec.shared_prefix
            leading = tuple(MessageNode(source=name) for name in declaration.sources)
            frozen_prefix = parts.freeze_prefix(leading,declaration.compatibility_group,declaration.input_ceiling)
        parent = parts.finish(messages, frozen_prefix)
        if continuation is None:
            return parent
        if parent.build_id != continuation.parent_build_id:
            raise ValueError(f"Continuation references {continuation.parent_build_id}, rendered {parent.build_id}.")
        # A repair consumes the reserve. Evidence and aliases already displayed stay identical.
        turns = parent.rendered.turns + continuation.appended
        limits = continuation.step_limits or self.binding.render_settings.without_correction_reserve()
        rendered = require_rendered_prompt(self.spec.prompt_id, turns, limits, parent.rendered.evidence)
        presentation = PresentationDocument(messages=turns, layout=messages, style=parent.presentation.style,
                                            displayed_keys=parent.presentation.displayed_keys,
                                            field_groups=parent.presentation.field_groups)
        budget = TokenReceipt(counter=parent.budget.counter, context_window=limits.context_window,
            input_ceiling=limits.input_ceiling, reserved_output_tokens=limits.reserved_output_tokens,
            correction_tokens=limits.correction_tokens, protocol_tokens=limits.protocol_tokens, mandatory_tokens=rendered.estimated_tokens,
            estimated_tokens=rendered.estimated_tokens, fitting_trials=1)
        identity = sha256((parent.build_id + continuation.fingerprint()).encode()).hexdigest()
        child_binding = self.binding if continuation.seed is None else self.binding.model_copy(
            update={"seed": continuation.seed})  # pm-lint: allow PM005 -- frozen child-request sampler
        generation = continuation.step_generation or parent.generation
        if continuation.step_name is not None:
            if continuation.step_schema_hash is None or continuation.step_limits is None or continuation.step_generation is None:
                raise ValueError(f"Step {continuation.step_name} requires its pinned sampler, schema and limits.")
            if limits.context_window != self.binding.render_settings.context_window or limits.input_fraction != self.binding.render_settings.input_fraction:
                raise ValueError("A continuation cannot change the bound model window or input fraction.")
            child_binding = child_binding.model_copy(update={"render_settings": limits, "generation": generation,  # pm-lint: allow PM005 -- typed step overrides on the immutable binding
                "response_schema_hash": continuation.step_schema_hash})
        return BuiltPrompt(rendered=replace(rendered, required_source_ids=parent.rendered.required_source_ids),
            semantic=parent.semantic, presentation=presentation, generation=generation, spans=parent.spans,
            binding=child_binding, aliases=parent.aliases, citations=parent.citations, budget=budget,
            build_id=identity, snapshot_id=parent.snapshot_id, dependencies=parent.dependencies,
            parent_build_id=parent.build_id)

    def build_parts(self, snapshot: BuildSnapshot, prepared: PreparedInputs) -> BuiltParts:
        snapshot.validate_read_grant(self.contract)
        if self.compiler_version != COMPILER_VERSION:
            raise ReplayCoverageError(f"Unsupported recorded compiler version {self.compiler_version}.")
        current_hash = plan_identity(self.contract, self.spec, self.binding)
        if self.plan_hash != current_hash:
            raise ValueError("Plan content differs from its pinned plan hash.")
        if snapshot.snapshot_id != prepared.snapshot_id or self.contract.fingerprint() != prepared.contract_hash:
            raise ReplayCoverageError("Prepared features belong to a different snapshot or task contract.")
        source_coverage = self.contract.required_sources + self.contract.optional_sources if self.spec.pools else self.spec.layout
        if set(source_coverage) != set(prepared.captured_sources):
            raise ReplayCoverageError("The requested layout needs a source outside recorded coverage.")
        feature_keys = tuple(row.key for row in prepared.features)
        if feature_keys != tuple(row.key for row in snapshot.candidates):
            raise ReplayCoverageError("Prepared feature keys and captured candidate identities differ.")
        projected = available_briefs(project_pools(self.spec,snapshot), prepared, self.spec)
        if any(row.identity is not None for row in projected.candidates):
            projected = self.with_identity(projected)
        paths: list[ExpansionPath] = []
        for expansion in self.spec.expansions:
            eligible_keys = frozenset(c.key for c in projected.candidates if c.pool_eligible and eligible_source(c, self.spec.sources, snapshot))
            paths.extend(expand_neighbors(projected, expansion, eligible_keys))
        priorities = self.rank_candidates(projected, prepared,tuple(paths))
        membership: dict[str, str] = {}  # pm-lint: allow PM004 -- versioned cluster ID per authorized candidate
        for artifact in prepared.clusters:
            if artifact.scope != snapshot.scope or artifact.frontier != snapshot.frontier:
                raise ReplayCoverageError("Clustering artifact belongs to another scope or frontier.")
            if not any(window.matches(artifact) for window in snapshot.cluster_windows):
                raise ReplayCoverageError("Cluster membership, source revision or embedding profile differs from its capture.")
            for row in artifact.memberships:
                if row.key in membership:
                    raise ReplayCoverageError(f"Duplicate cluster membership for {row.key}.")
                membership[row.key] = f"{artifact.window_hash}:{row.cluster_id}"
        for policy in self.spec.sources:
            if policy.cluster_cap is not None:
                for candidate in projected.candidates:
                    if (candidate.pool_eligible and candidate.source == policy.source
                            and candidate.cluster_id is None and candidate.key not in membership):
                        raise ReplayCoverageError(f"{candidate.key}: no cluster membership for source {policy.source}.")
        return BuiltParts(self, snapshot, prepared, priorities, tuple(paths), membership,projected.candidates)  # pm-lint: allow PM005 -- membership indexed by candidate ID

    def with_identity(self, snapshot: BuildSnapshot) -> BuildSnapshot:
        """Bind one frozen audience to its mandatory frame before fitting and tracing.

        A saved request without a capture stays exactly as recorded. A new
        capture cannot silently lose its frame through a recipe change.
        """
        frames = [row for row in snapshot.candidates if row.identity is not None]
        if len(frames) != 1 or not frames[0].required or self.spec.identity is None:
            raise ValueError(f"{self.contract.prompt_id}: expected one mandatory identity frame and an identity policy.")
        frame = frames[0]
        assert frame.identity is not None
        identity = frame.identity.render(self.spec.identity)
        turn = replace(frame.turn, content=identity.text + "\n\n" + frame.turn.content)
        bound = frame.model_copy(update={"turn": turn, "identity": None,  # pm-lint: allow PM005 -- bind the selected identity text to the required turn
                                         "identity_source_ids": identity.source_ids})
        rows = tuple(bound if row.key == frame.key else row for row in snapshot.candidates)
        return snapshot.model_copy(update={"candidates": rows})  # pm-lint: allow PM005 -- leave the captured evidence unchanged for future builds

    def rank_candidates(self, snapshot: BuildSnapshot, prepared: PreparedInputs,
                        expansion_paths: tuple[ExpansionPath,...] = ()) -> tuple[RankedCandidate, ...]:
        params = self.spec.params
        policies = {policy.source: policy for policy in self.spec.sources}
        optional: list[CandidateFeatures] = []
        for candidate, features in zip(snapshot.candidates, prepared.features, strict=True):
            if not candidate.required:
                optional.append(features)
        saliences = sorted({row.salience for row in optional}, reverse=True)
        lexicals = sorted({row.lexical for row in optional}, reverse=True)
        salience_ranks = {score: rank for rank, score in enumerate(saliences, 1)}
        lexical_ranks = {score: rank for rank, score in enumerate(lexicals, 1)}
        artifact_by_recipe = {a.recipe_hash: a for a in prepared.oracle_artifacts}
        oracle_boosts: dict[str, float] = {}  # pm-lint: allow PM004 -- ranking adjustment per candidate ID
        for oracle in self.spec.oracles:
            offered = oracle_candidates(oracle, snapshot, self.spec.sources, prepared)
            if not offered:
                continue
            artifact = artifact_by_recipe.get(oracle.recipe_hash())
            if artifact is None or artifact.snapshot_id != prepared.snapshot_id:
                raise ReplayCoverageError(f"Missing recorded {oracle.kind} artifact for recipe {oracle.recipe_hash()}.")
            expected_keys = tuple(candidate.key for candidate in offered)
            if tuple(row.key for row in artifact.values) != expected_keys:
                raise ReplayCoverageError(f"{oracle.kind} coverage differs from the requested eligible population.")
            measured = [row for row in artifact.values if row.score is not None]
            ranks = sorted({row.score for row in measured if row.score is not None}, reverse=True)
            rank_by_score = {score: rank for rank, score in enumerate(ranks, 1)}
            for value in measured:
                assert value.score is not None
                # Rank-normalization avoids adding incomparable reranker and cosine units.
                boost = oracle.rank_weight / (self.spec.rank_constant + rank_by_score[value.score])
                oracle_boosts[value.key] = oracle_boosts.get(value.key, 0) + boost
        ranked: list[RankedCandidate] = []
        prior_scores: dict[str, PriorScore] = {}  # pm-lint: allow PM004 -- captured history per projected candidate ID
        graph_distance = {p.target_key:len(p.edges) for p in expansion_paths}
        pool_scores: dict[str,float] = {}  # pm-lint: allow PM004 -- per-candidate output of the declared pool rank recipe
        for policy in self.spec.sources:
            recipe = policy.ranking
            if recipe is None:
                continue
            rows = [f for c,f in zip(snapshot.candidates,prepared.features,strict=True) if c.pool_eligible and c.source==policy.source and not c.required]
            if recipe.citation_prior is not None:
                prior_scores.update(citation_prior_scores(snapshot, self.contract, self.binding, policy))
            salience_order = sorted({f.salience for f in rows},reverse=True)
            lexical_order = sorted({f.lexical for f in rows},reverse=True)
            ontology_order = sorted({f.ontology_bm25 for f in rows},reverse=True)
            for row in rows:
                if recipe.combine is RankCombination.ReciprocalRank:
                    k = recipe.rank_constant
                    value = recipe.salience_weight/(k+salience_order.index(row.salience)+1)
                    if row.lexical:
                        value += recipe.lexical_weight/(k+lexical_order.index(row.lexical)+1)
                    if row.ontology_bm25:
                        value += recipe.ontology_weight/(k+ontology_order.index(row.ontology_bm25)+1)
                else:
                    value = recipe.salience_weight*row.salience + recipe.lexical_weight*row.lexical
                    value += recipe.ontology_weight*row.ontology_bm25/(1+row.ontology_bm25)
                distance = graph_distance.get(row.key)
                if distance is not None:
                    value += recipe.graph_weight/(1+distance)
                prior = prior_scores.get(row.key)
                if prior is not None:
                    value += prior.contribution
                pool_scores[row.key] = value
        for candidate, features in zip(snapshot.candidates, prepared.features, strict=True):
            if candidate.required:
                continue
            if self.spec.combine is RankCombination.ReciprocalRank:
                constant = self.spec.rank_constant
                score = params.salience_weight / (constant + salience_ranks[features.salience])
                if features.lexical > 0:
                    score += params.lexical_weight / (constant + lexical_ranks[features.lexical])
            else:
                score = params.salience_weight * features.salience + params.lexical_weight * features.lexical
            policy = policies.get(candidate.source)
            if policy is not None:
                score = pool_scores.get(candidate.key,score)
                if policy.recency_half_life_seconds is not None:
                    age = event_age(candidate, snapshot.event_anchor)
                    if age is not None:
                        score += policy.recency_weight * (0.5 ** (max(0, age) / policy.recency_half_life_seconds))
                score *= policy.weight
            score += oracle_boosts.get(candidate.key, 0)
            ranked.append(RankedCandidate(-score, candidate.key, candidate, prior_scores.get(candidate.key)))
        return tuple(sorted(ranked))


def plan_identity(contract: TaskContract, spec: ResolvedSpec, binding: ExecutionBinding) -> str:
    versions = COMPILER_VERSION + contract.fingerprint() + spec.fingerprint() + binding.fingerprint()
    return sha256(versions.encode()).hexdigest()


class PromptCompiler:
    def compile(self, contract: TaskContract, spec: ResolvedSpec, binding: ExecutionBinding) -> Plan:
        if binding.prompt_id and binding.prompt_id != contract.prompt_id:
            raise ValueError(f"Serving binding for {binding.prompt_id!r} cannot execute contract {contract.prompt_id!r}.")
        if "@required" in spec.layout:
            layout: list[str] = []
            for name in spec.layout:
                layout.extend(contract.required_sources if name == "@required" else (name,))
            frames: list[MessageFrame] = []
            for frame in spec.frames:
                segments: list[FrameSegment] = []
                for segment in frame.segments:
                    if segment.kind == "contract_required":
                        segments.extend(FrameSegment(kind="source",value=s,reuse=segment.reuse) for s in contract.required_sources)
                    else:
                        segments.append(segment)
                frames.append(MessageFrame(role=frame.role,segments=tuple(segments),kind=frame.kind,when=frame.when))
            spec = spec.model_copy(update={"layout":tuple(layout),"frames":tuple(frames)})  # pm-lint: allow PM005 -- bound required source slots
            if spec.shared_prefix is not None and "@required" in spec.shared_prefix.sources:
                prefix_sources: list[str] = []
                for source in spec.shared_prefix.sources:
                    prefix_sources.extend(contract.required_sources if source=="@required" else (source,))
                declaration = spec.shared_prefix.model_copy(update={"sources":tuple(prefix_sources)})  # pm-lint: allow PM005 -- bound prefix source identities
                spec = spec.model_copy(update={"shared_prefix":declaration})  # pm-lint: allow PM005 -- checked shared declaration
        if any("@required" in e.seed_sources for e in spec.expansions):
            expansions: list[GraphExpansion] = []
            for expansion in spec.expansions:
                seeds: list[str] = []
                for source in expansion.seed_sources:
                    seeds.extend(contract.required_sources if source=="@required" else (source,))
                expansions.append(expansion.model_copy(update={"seed_sources":tuple(seeds)}))  # pm-lint: allow PM005 -- bound graph anchor projection
            spec = spec.model_copy(update={"expansions":tuple(expansions)})  # pm-lint: allow PM005 -- resolved expansion anchors
        if spec.output_cap is not None:
            limits = binding.render_settings
            if spec.output_cap > limits.reserved_output_tokens:
                raise ValueError(f"Declared output cap {spec.output_cap} exceeds binding allowance {limits.reserved_output_tokens}.")
            reserved = RenderSettings(context_window=limits.context_window,input_fraction=limits.input_fraction,
                reserved_output_tokens=spec.output_cap,protocol_tokens=limits.protocol_tokens,correction_tokens=limits.correction_tokens,
                estimate_factor=limits.estimate_factor)
            binding = binding.model_copy(update={"render_settings":reserved,  # pm-lint: allow PM005 -- negotiated output reservation
                "generation":binding.generation.for_request(output_tokens=spec.output_cap)})
        if spec.prompt_id != contract.prompt_id or spec.contract_version != contract.contract_version:
            raise ValueError(f"{spec.prompt_id}/{spec.contract_version} cannot run contract "
                             f"{contract.prompt_id}/{contract.contract_version}.")
        sources = contract.required_sources + contract.optional_sources
        if len(set(sources)) != len(sources) or len(set(contract.citation_fields)) != len(contract.citation_fields):
            raise ValueError("Source and citation names must each be unique in the task contract.")
        if spec.pools:
            ordered = order_pools(spec.pools,contract)
            spec = spec.model_copy(update={"pools":ordered})  # pm-lint: allow PM005 -- checked topological source order
            sources = contract.required_sources + tuple(p.name for p in ordered)
            if set(contract.required_sources) - set(spec.layout) or set(spec.layout) - set(sources):
                raise ValueError("Pool layout hides required sources or displays an undeclared source.")
        if len(set(spec.layout)) != len(spec.layout) or (not spec.pools and set(spec.layout) != set(sources)):
            raise ValueError(f"Layout must place every declared source exactly once: {sources}.")
        if len({policy.source for policy in spec.sources}) != len(spec.sources):
            raise ValueError("A source has multiple packing policies.")
        experiments = [p for p in spec.sources if p.explore is not None]
        if experiments and not binding.offline_experiment:
            raise ValueError("Seeded exploration requires an explicit offline experiment binding.")
        if len(experiments) > 1:
            raise ValueError("One offline exploration pool per invocation supports exact exposure probabilities.")
        timeline_fills = {p.interleave.fill_source for p in spec.sources if p.interleave is not None}
        for policy in spec.sources:
            if policy.source not in sources:
                raise ValueError(f"Unknown source policy {policy.source!r}.")
            if policy.predicate is not None:
                validate_predicate(policy.predicate)
            if policy.diversity is not None or policy.explore is not None:
                if policy.source in contract.required_sources or policy.source in timeline_fills:
                    raise ValueError(f"{policy.source}: adaptive selection requires an optional, independently ranked pool.")
            if policy.explore is not None and policy.diversity is not None:
                raise ValueError(f"{policy.source}: declare one admission order, either MMR or seeded exploration.")
        fill_sources: set[str] = set()
        spine_sources = {p.source for p in spec.sources if p.interleave is not None}
        for policy in spec.sources:
            if policy.interleave is not None:
                fill = policy.interleave.fill_source
                if fill not in sources or fill in fill_sources or fill in spine_sources:
                    raise ValueError(f"{fill}: a timeline fill needs its own declared layout source.")
                if any(block.source == fill for block in spec.instructions):
                    raise ValueError(f"{fill}: instruction blocks cannot be stored in a timeline fill source.")
                fill_sources.add(fill)
        for oracle in spec.oracles:
            if not oracle.sources or set(oracle.sources) - set(sources):
                raise ValueError(f"Oracle {oracle.kind} has an undeclared source.")
            if oracle.admission_threshold is not None and (not oracle.calibration_revision or oracle.kind is not OracleKind.Rerank):
                raise ValueError("A score admission threshold requires a reranker and its calibration revision.")
            if oracle.dimensions is not None and oracle.kind is not OracleKind.Embedding:
                raise ValueError("Only embedding requests accept dimensions.")
        if len({o.recipe_hash() for o in spec.oracles}) != len(spec.oracles):
            raise ValueError("Each preparation recipe may run once per invocation.")
        for expansion in spec.expansions:
            if (not expansion.seed_sources or not expansion.edge_kinds or set(expansion.seed_sources) - set(sources)
                    or expansion.target_source not in sources or expansion.target_source in contract.required_sources):
                raise ValueError(f"Invalid expansion to source {expansion.target_source}.")
        for instruction in spec.instructions:
            if (not spec.frames and instruction.source not in sources) or instruction.role in (Role.Tool, Role.Assistant):
                raise ValueError(f"Invalid instruction source or role: {instruction.source}/{instruction.role}.")
        placed_guides = [frame for frame in spec.frames if frame.kind == "citations"]
        if len(placed_guides) > 1 or any(frame.segments or frame.when for frame in placed_guides):
            raise ValueError("The reference guide requires one empty, unconditional frame.")
        for frame in spec.frames:
            if frame.kind == "chronological":
                if not frame.segments or any(s.kind != "source" or s.value not in spec.layout for s in frame.segments):
                    raise ValueError("A chronological frame requires one or more declared evidence sources.")
                for segment in frame.segments:
                    if segment.value in spine_sources or segment.value in fill_sources:
                        raise ValueError(f"{segment.value} has conflicting chronological and interleave rules.")
                    placements = sum(s.kind == "source" and s.value == segment.value
                                     for other in spec.frames for s in other.segments)
                    if placements != 1:
                        raise ValueError(f"Chronological source {segment.value} must appear in exactly one frame.")
            if frame.when is not None:
                if frame.when not in contract.condition_names:
                    raise ValueError(f"Undeclared layout condition {frame.when}.")
                if any(s.kind=="source" and s.value in contract.required_sources for s in frame.segments):
                    raise ValueError("A conditional frame cannot hide a required task source.")
        if not sources or binding.render_settings.input_ceiling <= 0:
            raise ValueError("A prompt requires declared sources and positive input capacity.")
        return Plan(contract=contract, spec=spec, binding=binding, plan_hash=plan_identity(contract, spec, binding))


@dataclass(slots=True)
class BuiltParts:
    plan: Plan
    snapshot: BuildSnapshot
    prepared: PreparedInputs
    priorities: tuple[RankedCandidate, ...]
    expansions: tuple[ExpansionPath, ...]
    cluster_membership: dict[str, str]  # pm-lint: allow PM004 -- prepared cluster membership per candidate ID
    candidates: tuple[Candidate,...]

    def dependency_bundle(self, candidate: Candidate, by_key: dict[str, Candidate]) -> tuple[Candidate, ...]:  # pm-lint: allow PM004 -- authorized candidates indexed by snapshot key
        """Walk dependency keys iteratively, so cycles and deep chains are inspectable."""
        stack = [(candidate, False)]
        active: set[str] = set()
        complete: set[str] = set()
        members: list[Candidate] = []
        while stack:
            member, exiting = stack.pop()
            if member.key in complete:
                continue
            if exiting:
                active.remove(member.key)
                complete.add(member.key)
                members.append(member)
                continue
            if member.key in active:
                raise ValueError(f"{candidate.key}: cyclic dependency through {member.key}.")
            active.add(member.key)
            stack.append((member, True))
            for key in reversed(member.dependencies):
                stack.append((by_key[key], False))
        return tuple(members)

    def freeze_prefix(self, sources: tuple[MessageNode, ...], compatibility_group: str, input_ceiling: int) -> FrozenPrefix:
        """Build a self-contained prefix before any optional suffix enters the fit."""
        layout = tuple(node.source for node in sources)
        if not layout or self.plan.spec.layout[:len(layout)] != layout:
            raise ValueError("A frozen prefix must occupy a nonempty leading segment of the declared layout.")
        if input_ceiling > self.plan.binding.render_settings.input_ceiling:
            raise ValueError("A frozen prefix cannot reserve more than the invocation input ceiling.")
        candidates = tuple(c for c in self.candidates if c.source in layout)
        keys = {c.key for c in candidates}
        for candidate in candidates:
            if not candidate.required:
                raise ValueError(f"{candidate.key}: shared prefix candidates must be pinned by the source.")
            if set(candidate.dependencies) - keys:
                raise ValueError(f"{candidate.key}: a frozen prefix cannot reference a suffix dependency.")
        for policy in self.plan.spec.sources:
            if policy.interleave is not None and (policy.source in layout) != (policy.interleave.fill_source in layout):
                raise ValueError("Interleaved sources cannot straddle a frozen prefix.")
        estimator = StoryTokenEstimator(estimate_factor=self.plan.binding.render_settings.estimate_factor)
        selected = tuple(SelectedView.full(c) for c in candidates)
        if self.plan.spec.frames and self.plan.spec.frames[0].kind != "shared":
            raise ValueError("Frozen prefixes require independently framed source turns.")
        printed = print_layout(self.plan.contract,self.plan.spec,sources,selected,estimator,self.snapshot,
                               include_guide=False,compose_frames=False,frozen=True)
        messages = printed.presentation.messages
        prefix_tokens = estimator.estimate(messages)
        if prefix_tokens > input_ceiling:
            raise RequiredContextTooLarge(f"Frozen prefix requires {prefix_tokens} tokens, allowance {input_ceiling}.")
        # Changing a protocol schema can change wire tokens before the first message.
        binding = self.plan.binding
        generation = binding.generation.model_dump_json()  # pm-lint: allow PM007 -- identity of preceding generation protocol
        protocol_hash = sha256((binding.response_schema_hash + generation).encode()).hexdigest()
        return FrozenPrefix(compatibility_group=compatibility_group, source_layout=sources, model_profile=binding.model_profile,
            protocol_hash=protocol_hash, scope=self.snapshot.scope, frontier=self.snapshot.frontier, compiler_version=COMPILER_VERSION,
            dependency_hashes=tuple(c.full_view_fingerprint() for c in candidates), turns=messages, alias_map=printed.aliases,
            input_ceiling=input_ceiling, estimated_tokens=prefix_tokens)

    def finish(self, messages: tuple[MessageNode, ...], frozen_prefix: FrozenPrefix | None = None) -> BuiltPrompt:
        gates = AdmissionGates(self.snapshot, self.plan.spec.sources,
            frozenset(rule.target_source for rule in self.plan.spec.expansions),
            frozenset(path.target_key for path in self.expansions), self.oracle_omissions())
        frames = tuple(self.ranking_frame(p, gates) for p in self.plan.spec.sources if p.diversity is not None or p.explore is not None)
        policy = next((p for p in self.plan.spec.sources if p.explore is not None), None)
        if policy is None or policy.explore is None:
            return self._fit_layout(messages, frozen_prefix, gates, frames, None)
        experiment = policy.explore
        population = next(frame.eligible for frame in frames if frame.source == policy.source)
        retained = tuple(row.key for row in population[:experiment.keep_top])
        frame = tuple(row.key for row in population[experiment.keep_top:experiment.keep_top + experiment.frame_cap])
        drawn = Random(experiment.seed).choice(frame) if frame else None
        # Enumerate the finite design. Dependencies, caps, costs and conditional
        # frames can change the final exposure probability of any candidate.
        counts = {c.key: 0 for c in self.candidates}
        chosen: BuiltPrompt | None = None
        branches = frame or (None,)
        for key in branches:
            fitted = self._fit_layout(messages, frozen_prefix, gates, frames, key)
            for displayed in set(fitted.presentation.displayed_keys):
                counts[displayed] += 1
            if key == drawn:
                chosen = fitted
        assert chosen is not None
        exposures = tuple(ExposureProbability(key=key, displayed_branches=count, probability=count / len(branches))
                          for key, count in counts.items())
        receipt = ExplorationReceipt(source=policy.source, seed=experiment.seed, retained=retained, frame=frame,
            drawn=drawn, branch_count=len(branches), exposures=exposures)
        semantic = chosen.semantic.model_copy(update={"exploration": receipt})  # pm-lint: allow PM005 -- exact finite-design exposure receipt
        identity = sha256((chosen.build_id + receipt.fingerprint()).encode()).hexdigest()
        return chosen.model_copy(update={"semantic": semantic, "build_id": identity})  # pm-lint: allow PM005 -- include branch design in built identity

    def ranking_frame(self, policy: SourcePolicy, gates: AdmissionGates) -> RankingFrame:
        """Fix the eligible identities before an adaptive policy changes their order."""
        by_key = {c.key: c for c in self.candidates}
        pinned: set[str] = set()
        for candidate in self.candidates:
            if candidate.required:
                pinned.update(c.key for c in self.dependency_bundle(candidate, by_key))  # pm-lint: allow PM005 -- authorized records by candidate ID
        omitted: dict[str, str] = {}  # pm-lint: allow PM004 -- pre-packing filter decision per candidate ID
        eligible: list[RankedCandidate] = []
        retrieval_rank = 0
        for row in self.priorities:
            candidate = row.candidate
            if candidate.source != policy.source or candidate.key in pinned:
                continue
            rejection = gates.evaluate(candidate)
            if rejection is not None:
                omitted[row.key] = rejection
                continue
            retrieval_rank += 1
            if policy.ranking is not None and policy.ranking.candidate_cap is not None and retrieval_rank > policy.ranking.candidate_cap:
                omitted[row.key] = "source candidate cap"
                continue
            minimum = self.plan.spec.params.minimum_score
            if minimum is not None and -row.negative_score < minimum:
                omitted[row.key] = "below minimum score"
                continue
            bundle = self.dependency_bundle(candidate, by_key)  # pm-lint: allow PM005 -- authorized records by candidate ID
            if any(not c.pool_eligible or not eligible_source(c, self.plan.spec.sources, self.snapshot) for c in bundle):
                omitted[row.key] = "ineligible dependency"
                continue
            eligible.append(row)
        space: DiversitySpace | None = None
        if policy.diversity is not None:
            scores = {row.key: -row.negative_score for row in eligible}
            space = DiversitySpace.capture(self.snapshot, self.prepared, self.candidates, scores, policy.diversity)  # pm-lint: allow PM005 -- relevance indexed by eligible record ID
        return RankingFrame(policy.source, tuple(eligible), omitted, space)  # pm-lint: allow PM005 -- gate decisions indexed by candidate ID

    def _fit_layout(self, messages: tuple[MessageNode, ...], frozen_prefix: FrozenPrefix | None,
                    gates: AdmissionGates, frames: tuple[RankingFrame, ...], promoted_key: str | None) -> BuiltPrompt:
        spec = self.plan.spec
        layout = tuple(node.source for node in messages)
        if len(layout) != len(spec.layout) or set(layout) != set(spec.layout):
            raise ValueError("The supplied composition must place every declared source exactly once.")
        if spec.frames and layout != spec.layout:
            raise ValueError("Explicit frame segments fix source placement; change the authored layout to reorder them.")
        if frozen_prefix is not None:
            regenerated = self.freeze_prefix(frozen_prefix.source_layout, frozen_prefix.compatibility_group, frozen_prefix.input_ceiling)
            if regenerated != frozen_prefix or messages[:len(frozen_prefix.source_layout)] != frozen_prefix.source_layout:
                raise ValueError("The prefix's content, scope, profile, source order or preceding protocol changed.")
        contract = self.plan.contract
        candidates = self.candidates
        by_key = {candidate.key: candidate for candidate in candidates}
        policies = {p.source:p for p in spec.sources}
        display_order: list[Candidate] = []
        for candidate in candidates:
            policy = policies.get(candidate.source)
            if candidate.required or policy is None or policy.order == "capture":
                display_order.append(candidate)
        admission_order = list(self.priorities)
        mmr_scores: dict[str, MmrScore] = {}  # pm-lint: allow PM004 -- greedy diversity score at the candidate's actual decision
        ranking_frames = {frame.source: frame for frame in frames}
        diversity = {frame.source: DiversitySelection(frame.space) for frame in frames if frame.space is not None}
        if promoted_key is not None:
            for frame in frames:
                eligible_keys = [row.key for row in frame.eligible]
                if promoted_key not in eligible_keys:
                    continue
                experiment = policies[frame.source].explore
                assert experiment is not None
                positions = [i for i, row in enumerate(admission_order) if row.key in eligible_keys]
                ordered = list(frame.eligible)
                chosen_rank = eligible_keys.index(promoted_key)
                ordered.insert(experiment.keep_top, ordered.pop(chosen_rank))
                for position, row in zip(positions, ordered, strict=True):
                    admission_order[position] = row
        display_positions: dict[str, int] = {}  # pm-lint: allow PM004 -- current display index for explicitly rank-ordered rows
        for ranked in admission_order:
            policy = policies.get(ranked.candidate.source)
            if policy is not None and policy.order == "selection":
                display_positions[ranked.key] = len(display_order)
                display_order.append(ranked.candidate)
        for policy in spec.sources:
            timeline = policy.interleave
            if timeline is None:
                continue
            positions = [i for i,entry in enumerate(admission_order) if entry.candidate.source==timeline.fill_source]
            ordered_fill: list[tuple[float,str,int]] = []
            for index in positions:
                row = admission_order[index].candidate
                if row.event_time is None or row.event_time.utcoffset() is None:
                    raise ValueError(f"{row.key}: timeline fill requires a timezone-aware event time.")
                timestamp = row.event_time.timestamp()
                ordered_fill.append((-timestamp if timeline.priority=="recent_first" else timestamp,row.key,index))
            sorted_rows = [admission_order[index] for _,_,index in sorted(ordered_fill)]
            for index,entry in zip(positions,sorted_rows,strict=True):
                admission_order[index] = entry
        limits = self.plan.binding.render_settings
        estimator = StoryTokenEstimator(estimate_factor=limits.estimate_factor)
        selected: dict[str, SelectedView] = {}  # pm-lint: allow PM004 -- displayed view indexed by candidate identity
        reasons: dict[str, str] = {}  # pm-lint: allow PM004 -- fitting decision reason by candidate identity
        for candidate in candidates:
            if candidate.required:
                for member in self.dependency_bundle(candidate, by_key):  # pm-lint: allow PM005 -- captured records indexed by key
                    selected[member.key] = SelectedView.full(member)
                    reasons[member.key] = "required" if member.required else "required dependency"
        required_keys = frozenset(selected.keys())
        required_views = tuple(selected[c.key] for c in display_order if c.key in selected)
        mandatory = print_layout(contract, spec, messages, required_views, estimator, self.snapshot)
        mandatory_tokens = estimator.estimate(mandatory.presentation.messages)
        input_ceiling = min(limits.input_ceiling,spec.input_cap) if spec.input_cap is not None else limits.input_ceiling
        if mandatory_tokens > input_ceiling:
            raise RequiredContextTooLarge(f"{contract.prompt_id} mandatory inputs {sorted(required_keys)} require "
                f"{mandatory_tokens} estimated tokens, ceiling {input_ceiling}, window {limits.context_window}, "
                f"output {limits.reserved_output_tokens}, protocol {limits.protocol_tokens}, repair {limits.correction_tokens}.")
        trials = 1
        lane_positions: dict[str,int] = {}  # pm-lint: allow PM004 -- candidate rank position within a source
        for position in range(len(admission_order)):
            ranked = admission_order[position]
            frame = ranking_frames.get(ranked.candidate.source)
            if frame is not None and ranked.key not in selected:
                rejection = frame.omitted.get(ranked.key)
                if rejection is not None:
                    reasons[ranked.key] = rejection
                    continue
                if frame.space is not None:
                    # The next decision sees only members that survived the preceding fit.
                    alternatives: list[tuple[float, float, str, int]] = []
                    selected_keys = frozenset(selected.keys())
                    selector = diversity[frame.source]
                    selector.observe_admissions(selected_keys)
                    for index in range(position, len(admission_order)):
                        row = admission_order[index]
                        if row.key not in frame.space.vectors or row.key in selected:
                            continue
                        score = selector.score(row.key)
                        alternatives.append((-score.utility, row.negative_score, row.key, index))
                    winner = min(alternatives)[3]
                    displaced_key = ranked.key
                    ranked = admission_order[winner]
                    admission_order[winner], admission_order[position] = admission_order[position], ranked
                    if ranked.key in display_positions:
                        first = display_positions[displaced_key]
                        second = display_positions[ranked.key]
                        display_order[first], display_order[second] = display_order[second], display_order[first]
                        display_positions[displaced_key], display_positions[ranked.key] = second, first
                    mmr_scores[ranked.key] = selector.score(ranked.key)
            candidate = ranked.candidate
            if candidate.key in selected:
                continue
            source_policy = policies.get(candidate.source)
            score = -ranked.negative_score
            if frame is None:
                rejection = gates.evaluate(candidate)
                if rejection is not None:
                    reasons[candidate.key] = rejection
                    continue
                lane_positions[candidate.source] = lane_positions.get(candidate.source,0)+1
                if source_policy is not None and source_policy.ranking is not None:
                    lane_cap = source_policy.ranking.candidate_cap
                    if lane_cap is not None and lane_positions[candidate.source] > lane_cap:
                        reasons[candidate.key] = "source candidate cap"
                        continue
                threshold = spec.params.minimum_score
                if threshold is not None and score < threshold:
                    reasons[candidate.key] = "below minimum score"
                    continue
            bundle = self.dependency_bundle(candidate, by_key)  # pm-lint: allow PM005 -- captured records indexed by key
            if any(not member.pool_eligible or not eligible_source(member, spec.sources, self.snapshot) for member in bundle):
                reasons[candidate.key] = "ineligible dependency"
                continue
            proposed_keys = set(selected.keys()).union(member.key for member in bundle)
            optional_keys = proposed_keys - required_keys
            if len(optional_keys) > spec.params.candidate_cap:
                reasons[candidate.key] = "candidate cap"
                continue
            cap_reason = self.packing_limit(ordered=tuple(by_key[key] for key in optional_keys), bundle=bundle)
            if cap_reason is not None:
                reasons[candidate.key] = cap_reason
                continue
            available_views = {Detail.Full: SelectedView.full(candidate)}
            for view in candidate.views:
                if set(candidate.protected_fields).issubset(view.preserved_fields):
                    available_views[view.detail] = SelectedView(candidate, view.detail, view.turn, view.cite_fields)
            policy = policies.get(candidate.source)
            if policy is None:
                variants = list(available_views.values())
            else:
                allowed = (policy.preferred_detail,) + policy.alternatives
                variants = [available_views[Detail(d)] for d in allowed if Detail(d) in available_views]
                if not variants:
                    reasons[candidate.key] = "no permitted prepared detail"
                    continue
            reasons[candidate.key] = "input ceiling"
            for view in variants:
                proposed = selected.copy()
                for member in bundle:
                    # Preserve full supporting content if a new candidate depends on a reduced view.
                    proposed[member.key] = SelectedView.full(member)
                proposed[candidate.key] = view
                ordered_views = tuple(proposed[c.key] for c in display_order if c.key in proposed)
                try:
                    printed = print_layout(contract, spec, messages, ordered_views, estimator, self.snapshot)
                except GapLimitExceeded as limit:
                    reasons[candidate.key] = str(limit)
                    continue
                trials += 1
                if estimator.estimate(printed.presentation.messages) > input_ceiling:
                    continue
                selected = proposed
                for member in bundle:
                    if member.key not in required_keys:
                        reasons[member.key] = "admitted" if member.key == candidate.key else "dependency"
                break
        selected_views = tuple(selected[c.key] for c in display_order if c.key in selected)
        printed = print_layout(contract, spec, messages, selected_views, estimator, self.snapshot, trace=True)
        if frozen_prefix is not None and printed.presentation.messages[:len(frozen_prefix.turns)] != frozen_prefix.turns:
            raise ValueError("Fitting changed already-frozen prefix turns.")
        ranks = {entry.key: entry for entry in self.priorities}
        decisions: list[SelectionDecision] = []
        evidence: list[EvidenceDecision] = []
        for candidate in candidates:
            shown = selected.get(candidate.key)
            rank = ranks.get(candidate.key)
            score = -rank.negative_score if rank is not None else candidate.salience
            decision = SelectionDecision(key=candidate.key, source=candidate.source, score=score,
                included=shown is not None, reason=reasons[candidate.key], detail=shown.detail if shown else None,
                mmr=mmr_scores.get(candidate.key), citation_prior=rank.citation_prior if rank else None)
            decisions.append(decision)
            if candidate.record_id is not None:
                evidence.append(EvidenceDecision(candidate.record_id, score, decision.included, decision.reason))
        rendered = require_rendered_prompt(contract.prompt_id, printed.presentation.messages, limits, tuple(evidence),
                                           selected_groups=printed.presentation.displayed_keys)
        pinned_ids = tuple(sorted({c.record_id for c in candidates if c.key in required_keys and c.record_id is not None}))
        rendered = replace(rendered, required_source_ids=pinned_ids,input_ceiling=input_ceiling)
        receipt = TokenReceipt(counter=estimator.measurement_label(rendered.turns), context_window=limits.context_window,
            input_ceiling=input_ceiling, reserved_output_tokens=limits.reserved_output_tokens,
            protocol_tokens=limits.protocol_tokens, correction_tokens=limits.correction_tokens,
            mandatory_tokens=mandatory_tokens, estimated_tokens=rendered.estimated_tokens, fitting_trials=trials)
        identity = self.plan.plan_hash + self.prepared.fingerprint() + printed.presentation.fingerprint()
        if frozen_prefix is not None:
            identity += frozen_prefix.fingerprint()
        semantic = SemanticDocument(occurrences=candidates, decisions=tuple(decisions), expansions=self.expansions, frozen_prefix=frozen_prefix)  # pm-lint: allow PM003 -- decisions contains typed decision records
        return BuiltPrompt(rendered=rendered, semantic=semantic, spans=printed.spans,
            presentation=printed.presentation, generation=self.plan.binding.generation, binding=self.plan.binding,
            aliases=printed.aliases, citations=printed.citations, budget=receipt, snapshot_id=self.prepared.snapshot_id,
            build_id=sha256(identity.encode()).hexdigest(), dependencies=self.snapshot.dependencies)

    def oracle_omissions(self) -> dict[str, str]:  # pm-lint: allow PM004 -- admission rejection per scoped candidate key
        omissions: dict[str, str] = {}  # pm-lint: allow PM004 -- per-candidate rejection reason
        artifacts = {a.recipe_hash: a for a in self.prepared.oracle_artifacts}
        for oracle in self.plan.spec.oracles:
            artifact = artifacts.get(oracle.recipe_hash())
            if artifact is None:
                continue  # An empty eligible universe requires no external call.
            by_key = {value.key: value for value in artifact.values}
            for candidate in self.candidates:
                if candidate.required or candidate.source not in oracle.sources:
                    continue
                value = by_key.get(candidate.key)
                if value is None:
                    omissions[candidate.key] = f"{oracle.kind}: outside captured assessment cap"
                elif value.status != "scored":
                    omissions[candidate.key] = f"{oracle.kind}: {value.status}"
                elif value.label is not None and value.label not in oracle.admitted_labels:
                    omissions[candidate.key] = f"{oracle.kind}: {value.label}"
                elif oracle.admission_threshold is not None:
                    if value.score is None or value.score < oracle.admission_threshold:
                        omissions[candidate.key] = f"{oracle.kind}: below calibrated admission threshold"
        return omissions  # pm-lint: allow PM005 -- omission reasons indexed by candidate ID

    def packing_limit(self, ordered: tuple[Candidate, ...], bundle: tuple[Candidate, ...]) -> str | None:
        for policy in self.plan.spec.sources:
            members = [c for c in ordered if c.source == policy.source or policy.source in c.membership]
            if policy.cap is not None and len(members) > policy.cap:
                return f"source cap: {policy.source}"
            if policy.cluster_cap is not None:
                for candidate in bundle:
                    cluster = self.cluster_membership.get(candidate.key, candidate.cluster_id)
                    if cluster is None:
                        continue
                    if sum(self.cluster_membership.get(c.key, c.cluster_id) == cluster for c in members) > policy.cluster_cap:
                        return f"cluster cap: {cluster}"
        return None
