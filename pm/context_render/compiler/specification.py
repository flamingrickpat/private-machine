"""Resolve the version-two authoring language into the executable typed plan.

YAML mappings stay at this input boundary. Source slots, parameter domains,
layer hashes and message segments survive as named records in the plan.
"""
from __future__ import annotations

from decimal import Decimal
from hashlib import sha256
from pathlib import Path
import re
from typing import Literal

from pydantic import Field, JsonValue, RootModel, StrictBool, StrictFloat, StrictInt, StrictStr

from pm.context_render.compiler.contracts import (
    CitationPriorPolicy, ExplorationPolicy, MmrPolicy,
    BriefRecipe, CompilerRecord, FieldTest, FrameSegment, InstructionBlock, MessageFrame, OracleKind, OracleSpec, ParameterReceipt,
    ExpansionDirection, GraphExpansion, Interleave, PoolRanking, PoolRecipe, Predicate, PresentationStyle, RankCombination,
    ResolvedSpec, SelectionParameters, SharedDeclaration, SourceLayerValue, SourcePolicy,
)
from pm.context_render.identity import IdentityPolicy
from pm.context_render.turns import Role
from pm.context_render.compiler.display_fields import FieldLayout
from pm.context_render.compiler.step_contracts import ChainRetryPolicy, ContractOutput, StepAppend, StepDeclaration, StepMessage, StepSegment
from pm.utils.yaml_util import safe_load


type ParamValue = StrictBool | StrictInt | StrictFloat | StrictStr


class YamlNode(RootModel[JsonValue]):
    """A foreign YAML value while resolving single-parent inheritance."""

    def merge(self, child: YamlNode) -> YamlNode:
        if not isinstance(self.root, dict) or not isinstance(child.root, dict):
            return child
        merged = self.root.copy()
        for key, value in child.root.items():
            if key in merged:
                merged[key] = YamlNode(merged[key]).merge(YamlNode(value)).root
            else:
                merged[key] = value
        return YamlNode(merged)  # pm-lint: allow PM005 -- foreign document tree merged before schema validation


class ParameterRef(CompilerRecord):
    param: str = Field(min_length=1)


type ParamInput = ParamValue | ParameterRef
type SelectionField = Literal["candidate_cap", "minimum_score", "lexical_weight", "salience_weight"]


class ParameterDomain(CompilerRecord):
    min: int | float | str
    max: int | float | str
    step: int | float | str | None = None
    scale: Literal["linear", "log"] = "linear"


class ParameterDefinition(CompilerRecord):
    type: Literal["int", "float", "bool", "duration", "enum"]
    default: ParamValue
    domain: ParameterDomain | tuple[str | bool, ...]
    tune: bool = False


class ParameterOverride(CompilerRecord):
    name: str
    value: ParamValue


def numeric(value: ParamValue, kind: str) -> float | int:
    if kind == "duration":
        if not isinstance(value, str):
            raise ValueError(f"{value!r} must declare a duration unit.")
        duration = re.fullmatch(r"(\d+(?:\.\d+)?)(ms|s|m|h|d)", value)
        if duration is None:
            raise ValueError(f"Invalid parameter duration {value!r}.")
        units = {"ms":0.001, "s":1, "m":60, "h":3600, "d":86400}
        return float(duration.group(1)) * units[duration.group(2)]
    if isinstance(value, bool) or not isinstance(value, (int, float)) or kind == "int" and not isinstance(value, int):
        raise ValueError(f"{value!r} is not a {kind} parameter.")
    return value


def resolve_parameter(name: str, definition: ParameterDefinition, override: ParameterOverride | None) -> ParameterReceipt:
    domain = definition.domain
    if override is not None and not definition.tune:
        raise ValueError(f"Parameter {name} has no tunable domain.")
    chosen = definition.default if override is None else override.value
    if isinstance(domain, tuple):
        if definition.type not in ("enum", "bool") or not domain:
            raise ValueError(f"{name}: a finite enum or bool domain is required.")
        expected = bool if definition.type == "bool" else str
        if any(type(value) is not expected for value in domain):
            raise ValueError(f"{name}: invalid {definition.type} domain members.")
        if type(chosen) is not expected or type(definition.default) is not expected or chosen not in domain or definition.default not in domain:
            raise ValueError(f"{name}: value outside declared domain {domain}.")
        return ParameterReceipt(name=name, type=definition.type, default=definition.default, resolved=chosen,
                                domain_options=tuple(str(value) for value in domain), tune=definition.tune)
    if definition.type not in ("int", "float", "duration"):
        raise ValueError(f"{name}: only numeric and duration parameters use intervals.")
    low = numeric(domain.min, definition.type)
    high = numeric(domain.max, definition.type)
    step = numeric(domain.step, definition.type) if domain.step is not None else None
    if low > high or step is not None and step <= 0 or domain.scale == "log" and low <= 0:
        raise ValueError(f"{name}: invalid numeric domain bounds, scale or step.")
    default = numeric(definition.default, definition.type)
    resolved = numeric(chosen, definition.type)
    for coordinate in (default, resolved):
        if not low <= coordinate <= high:
            raise ValueError(f"{name}: {coordinate} outside [{low}, {high}].")
        if step is not None and (Decimal(str(coordinate)) - Decimal(str(low))) % Decimal(str(step)):
            raise ValueError(f"{name}: {coordinate} is off the {step} step grid.")
    return ParameterReceipt(name=name,type=definition.type,default=default,resolved=resolved,
        domain_min=low,domain_max=high,domain_step=step,log_scale=domain.scale=="log",tune=definition.tune)


class SourceOrigin(CompilerRecord):
    kind: Literal["contract_required", "authorized_records", "source_pool", "union"]
    pool: str | None = None
    source: str | None = None
    sources: tuple[str,...] = ()


class RankInput(CompilerRecord):
    kind: Literal["bm25", "embedding", "salience", "recency", "ontology", "graph_distance", "citation_prior"]
    revision: str | None = None
    anchor: Literal["task_query"] = "task_query"
    half_life: ParamInput | None = None
    prefilter: Literal["bm25"] | None = None
    max_candidates: ParamInput | None = None
    weight: ParamInput = 1


class RankSpec(CompilerRecord):
    combine: RankCombination = RankCombination.Weighted
    rank_constant: float = Field(default=60, gt=0)
    candidate_cap: ParamInput | None = None
    inputs: tuple[RankInput, ...] = Field(min_length=1)


class Assessment(CompilerRecord):
    kind: OracleKind
    profile: str
    rubric: str
    admission: str


class DependencyRule(CompilerRecord):
    policy: Literal["contract"]


class NoDiversity(CompilerRecord):
    kind: Literal["none"]


class ClusterDiversity(CompilerRecord):
    kind: Literal["cluster"]
    per_cluster_cap: int = Field(ge=1)
    representative: Literal["selection"] = "selection"


class Packing(CompilerRecord):
    max_items: ParamInput | None = None
    max_tokens: ParamInput | None = None
    allow_empty: Literal[True] = True
    preferred_detail: Literal["full", "brief", "title"] = "full"
    alternatives: tuple[Literal["full", "brief", "title"], ...] = ()
    diversity: NoDiversity | ClusterDiversity | MmrPolicy | None = None


class Order(CompilerRecord):
    by: Literal["contract", "selection"]


class Filter(CompilerRecord):
    every: tuple[Filter,...] = Field(default=(),alias="all")
    some: tuple[Filter,...] = Field(default=(),alias="any")
    negated: Filter | None = Field(default=None,alias="not")
    test: FieldTest | None = None

    def compile(self, depth: int = 0) -> Predicate:
        if depth > 16 or sum((bool(self.every),bool(self.some),self.negated is not None,self.test is not None)) != 1:
            raise ValueError("A source filter needs one predicate operation within the 16-level bound.")
        if self.test is not None:
            return Predicate(kind="test",test=self.test)
        if self.negated is not None:
            return Predicate(kind="not",children=(self.negated.compile(depth+1),))
        children = self.every or self.some
        return Predicate(kind="all" if self.every else "any",children=tuple(p.compile(depth+1) for p in children))


class ExpandRule(CompilerRecord):
    seed_sources: tuple[str,...] = ()
    directions: tuple[ExpansionDirection,...] = Field(min_length=1,max_length=2)
    edge_kinds: tuple[str,...] = Field(min_length=1)
    hops: int = Field(ge=1)
    per_anchor_cap: int = Field(ge=1)
    total_cap: int = Field(ge=1)


class AuthoredSource(CompilerRecord):
    origin: SourceOrigin = Field(alias="from")
    rank: RankSpec | None = None
    assess: Assessment | None = None
    dependencies: DependencyRule | None = None
    pack: Packing = Packing()
    order: Order
    label: str = ""
    field_layout: FieldLayout | None = None
    brief: BriefRecipe | None = None
    where: Filter | None = None
    expand: ExpandRule | None = None
    explore: ExplorationPolicy | None = None


class RestAllocation(CompilerRecord):
    rest: Literal[True]


class AuthoredBudget(CompilerRecord):
    input_max_tokens: ParamInput
    optional_allocations: dict[str, RestAllocation] = Field(default_factory=dict)  # pm-lint: allow PM004 -- named source allocations
    overflow: Literal["fit"]


class AuthoredSegment(CompilerRecord):
    reuse: Literal["global", "snapshot", "call"]
    text: str


class AuthoredMessage(CompilerRecord):
    role: Role
    segments: tuple[AuthoredSegment, ...] = Field(min_length=1)


class SpineGrouping(CompilerRecord):
    split_on_day: bool = True
    split_on_gap: str | None = None
    max_items: int = Field(default=1,gt=0)


class GapBudget(CompilerRecord):
    max_items: int | None = Field(default=None,ge=0)
    max_tokens: int | None = Field(default=None,ge=0)


class TimelineEntry(CompilerRecord):
    spine: str
    spine_role: Role
    grouping: SpineGrouping = SpineGrouping()
    fill: str
    fill_role: Role
    inside: Literal["before","after"] = "after"
    leading: Literal["omit","include"] = "include"
    trailing: Literal["omit","include"] = "include"
    per_gap: GapBudget = GapBudget()
    priority: Literal["recent_first","chronological"] = "chronological"
    empty_gap: Literal["omit"] = "omit"


class SharedEntry(CompilerRecord):
    sources: tuple[str,...] = Field(min_length=1)
    compatibility_group: str
    input_max_tokens: ParamInput


class ProtocolSlot(CompilerRecord):
    source: str


class ConditionInput(CompilerRecord):
    input: str


class ChronologicalEntry(CompilerRecord):
    sources: tuple[str, ...] = Field(min_length=1)


class SelectionInput(CompilerRecord):
    candidate_cap: ParamInput = 24
    minimum_score: ParamInput | None = None
    lexical_weight: ParamInput = 1
    salience_weight: ParamInput = 1


class LayoutEntry(CompilerRecord):
    message: AuthoredMessage | None = None
    protocol: ProtocolSlot | None = None
    interleave: TimelineEntry | None = None
    chronological: ChronologicalEntry | None = None
    citations: Literal[True] | None = None
    shared: SharedEntry | None = None
    when: ConditionInput | None = None


class Output(CompilerRecord):
    origin: Literal["task_contract"] = Field(alias="from")


class PresentationPolicy(CompilerRecord):
    format: ParamInput = "compact"


class RequestParameters(CompilerRecord):
    max_output_tokens: ParamInput | None = None


class SpecFile(CompilerRecord):
    spec_version: Literal[2]
    identity: IdentityPolicy | None = None
    prompt_id: str
    contract_version: str
    projection: str | None = None
    selection: SelectionInput = SelectionInput()
    extends: str | None = None
    abstract: bool = False
    description: str = ""
    params: dict[str, ParameterDefinition]  # pm-lint: allow PM004 -- parameters keyed by declaration name
    sources: dict[str, AuthoredSource]  # pm-lint: allow PM004 -- sources keyed by declaration name
    blocks: dict[str, str]  # pm-lint: allow PM004 -- instruction bodies keyed by block name
    budget: AuthoredBudget
    layout: tuple[LayoutEntry, ...]
    output: Output
    policies: PresentationPolicy
    request: RequestParameters
    steps: tuple[StepDeclaration, ...] = ()
    retry: ChainRetryPolicy = ChainRetryPolicy()


class ServiceProfile(CompilerRecord):
    name: str
    oracle: OracleSpec
    admission: str


class SharedInstruction(CompilerRecord):
    """Reusable follow-up text, resolved relative to its recipe at load time."""

    instruction: str = Field(pattern=r"\S")


class AuthoredStep(StepDeclaration):
    """Short form for one instruction following the accepted assistant answer."""

    output: ContractOutput = ContractOutput(source="task_contract")
    include: str | None = Field(default=None, pattern=r"\S")
    instruction: str | None = Field(default=None, pattern=r"\S")


class SpecificationLoader:
    def __init__(self, profiles: tuple[ServiceProfile, ...] = (), overrides: tuple[ParameterOverride, ...] = ()) -> None:
        self.profiles = profiles
        self.overrides = overrides

    def load(self, path: Path) -> ResolvedSpec:
        layers: list[str] = []
        provenance: dict[tuple[str, ...], str] = {}  # pm-lint: allow PM004 -- originating layer by authored field path
        node = self.read_layers(path.resolve(), (), layers, provenance)  # pm-lint: allow PM005 -- path-to-revision index
        body = node.root
        if not isinstance(body, dict):
            raise ValueError(f"{path}: expected a prompt specification mapping.")
        # Resolve follow-up files here so saved recipes never consult a changing checkout.
        steps = body.get("steps", [])
        if not isinstance(steps, list):
            raise ValueError(f"{path}: steps must be an ordered list.")
        for index, step in enumerate(steps):
            authored = AuthoredStep.model_validate(step)
            if authored.include is None and authored.instruction is None:
                steps[index] = authored.model_dump(mode="json", exclude={"include", "instruction"})  # pm-lint: allow PM007 -- expand the implicit output at YAML load
                continue
            if authored.append:
                raise ValueError(f"{path}: use either instruction or explicit append for {authored.name}.")
            fragments: list[str] = []
            if authored.include is not None:
                resource = path.parent / authored.include
                source = resource.read_bytes()
                shared = SharedInstruction.model_validate(safe_load(source))
                fragments.append(shared.instruction.strip())
                layers.append(f"{resource.name}:{sha256(source).hexdigest()}")
            if authored.instruction is not None:
                fragments.append(authored.instruction.strip())
            messages: list[StepAppend] = []
            if index:
                previous = StepSegment(text="{{ previous.output }}")
                messages.append(StepAppend(message=StepMessage(role=Role.Assistant, segments=(previous,))))
            instruction = StepSegment(text="\n\n".join(fragments))
            messages.append(StepAppend(message=StepMessage(role=Role.User, segments=(instruction,))))
            resolved_step = StepDeclaration(name=authored.name, output=authored.output,
                                            generation=authored.generation, append=tuple(messages))
            steps[index] = resolved_step.model_dump(mode="json")  # pm-lint: allow PM007 -- normalize the authored YAML before validating its complete schema
        if "blocks" not in body and "budget" not in body:
            if "extends" in body:
                raise ValueError("A layered authoring specification requires an explicit budget and layout.")
            return ResolvedSpec.model_validate(body)
        file = SpecFile.model_validate(body)
        if file.abstract:
            raise ValueError(f"Abstract prompt {file.prompt_id} cannot execute.")
        resolved = self.resolve(file, tuple(layers))
        values = tuple(SourceLayerValue(path=field, revision=revision) for field, revision in sorted(provenance.items()))
        return resolved.model_copy(update={"authored_values": values})  # pm-lint: allow PM005 -- immutable source map for the resolved plan

    def read_layers(self, path: Path, ancestors: tuple[Path, ...], layers: list[str],
                    provenance: dict[tuple[str, ...], str]) -> YamlNode:  # pm-lint: allow PM004 -- originating revision by path
        if path in ancestors or len(ancestors) > 3:
            raise ValueError(f"Cyclic or over-depth prompt inheritance: {ancestors} -> {path}")
        source = path.read_bytes()
        node = YamlNode.model_validate(safe_load(source))
        if not isinstance(node.root, dict):
            raise ValueError(f"{path}: expected a YAML mapping.")
        parent = node.root.get("extends")
        authored = node
        if parent is not None:
            if not isinstance(parent, str) or not parent.strip():
                raise ValueError("extends must name one parent YAML file.")
            inherited = self.read_layers((path.parent / parent).resolve(), ancestors + (path,), layers, provenance)
            node = inherited.merge(node)
        revision = f"{path.name}:{sha256(source).hexdigest()}"
        layers.append(revision)
        self.record_layer(authored, (), revision, provenance)
        return node

    def record_layer(self, node: YamlNode, path: tuple[str, ...], revision: str,
                     provenance: dict[tuple[str, ...], str]) -> None:  # pm-lint: allow PM004 -- originating revision by path
        if isinstance(node.root, dict):
            # A mapping merges its child fields. A prior leaf at the same path
            # was replaced with a mapping and no longer supplies a value here.
            provenance.pop(path, None)
            for name, value in node.root.items():
                self.record_layer(YamlNode(value), path + (name,), revision, provenance)
            return
        # A scalar or list replaces an entire subtree, including its provenance.
        for field in tuple(provenance):
            if field[:len(path)] == path:
                del provenance[field]
        provenance[path] = revision

    def profile(self, name: str, kind: OracleKind, source: str, rubric: str, admission: str | None) -> OracleSpec:
        for profile in self.profiles:
            if profile.name != name:
                continue
            if profile.oracle.kind != kind or admission is not None and profile.admission != admission:
                raise ValueError(f"Oracle profile {name} has incompatible kind or admission policy.")
            if source not in profile.oracle.sources:
                raise ValueError(f"Oracle profile {name} has no access to {source}.")
            return profile.oracle.model_copy(update={"sources": (source,), "rubric":rubric})  # pm-lint: allow PM005 -- pinned typed service recipe
        raise ValueError(f"Missing deployment binding for oracle profile {name!r}.")

    def resolve(self, file: SpecFile, layers: tuple[str, ...]) -> ResolvedSpec:
        supplied = {p.name: p for p in self.overrides}
        if set(supplied.keys()) - set(file.params) or len(supplied.keys()) != len(self.overrides):
            raise ValueError("Duplicate or unknown parameter override.")
        declarations = tuple(resolve_parameter(name, definition, supplied.get(name)) for name, definition in file.params.items())
        values = ParameterValues(declarations=declarations)
        policies: list[SourcePolicy] = []
        oracles: list[OracleSpec] = []
        recipes: list[PoolRecipe] = []
        expansions: list[GraphExpansion] = []
        source_names: dict[str, str] = {}  # pm-lint: allow PM004 -- source slot to its authorized source pool
        selection = file.selection
        params = SelectionParameters(candidate_cap=values.integer(selection.candidate_cap),
            minimum_score=values.number(selection.minimum_score) if selection.minimum_score is not None else None,
            lexical_weight=values.number(selection.lexical_weight), salience_weight=values.number(selection.salience_weight))
        tunables: list[SelectionField] = []
        parameters: dict[SelectionField, ParamInput | None] = {  # pm-lint: allow PM004 -- tunable selection parameters by declared field
            "candidate_cap": selection.candidate_cap,
            "minimum_score": selection.minimum_score,
            "lexical_weight": selection.lexical_weight,
            "salience_weight": selection.salience_weight,
        }
        for field, expression in parameters.items():
            if isinstance(expression, ParameterRef) and file.params[expression.param].tune:
                if expression.param != field:
                    raise ValueError(f"Tunable selection field {field} requires a parameter of the same name.")
                tunables.append(field)
        combine = RankCombination.Weighted
        constant = 60.0
        derived = any(s.origin.kind in ("source_pool","union") or s.where for s in file.sources.values())
        for name,source in file.sources.items():
            if source.origin.kind == "contract_required":
                source_names[name] = "@required"
            elif derived:
                source_names[name] = name
            elif source.origin.pool:
                source_names[name] = source.origin.pool
        for name, source in file.sources.items():
            if source.origin.kind == "contract_required":
                if (source.origin.pool is not None or source.rank or source.assess or source.pack != Packing()
                        or source.where or source.expand or source.explore or source.origin.sources or source.origin.source):
                    raise ValueError("Contract-required inputs cannot use optional eligibility or packing.")
                source_names[name] = "@required"
                continue
            origin = source.origin
            pool = source_names[name]
            where = source.where.compile() if source.where is not None else None
            if origin.kind == "authorized_records":
                if not origin.pool or origin.sources or origin.source:
                    raise ValueError(f"Authorized source {name} needs exactly one bound pool.")
                if derived:
                    recipes.append(PoolRecipe(name=pool,origins=(origin.pool,),predicate=where))
            else:
                references = (origin.source,) if origin.kind=="source_pool" and origin.source else origin.sources
                if not references or origin.pool or (origin.kind=="source_pool" and len(references)!=1):
                    raise ValueError(f"Invalid source pool inputs for {name}.")
                parents = tuple(source_names[target] for target in references)
                recipes.append(PoolRecipe(name=pool,parents=parents,predicate=where))
            if source.expand is not None:
                rule = source.expand
                seeds = tuple(source_names[s] for s in rule.seed_sources) or ("@required",)
                for direction in rule.directions:
                    expansions.append(GraphExpansion(seed_sources=seeds,target_source=pool,edge_kinds=rule.edge_kinds,
                        direction=direction,hops=rule.hops,per_anchor_cap=rule.per_anchor_cap,total_cap=rule.total_cap))
            packing = source.pack
            recency: float | None = None
            recency_weight = 1.0
            pool_ranking: PoolRanking | None = None
            if source.rank is not None:
                rank = source.rank
                combine, constant = rank.combine, rank.rank_constant
                lexical_weight = 0.0
                salience_weight = 0.0
                ontology_weight = 0.0
                graph_weight = 0.0
                citation_prior: CitationPriorPolicy | None = None
                if len({atom.kind for atom in rank.inputs}) != len(rank.inputs):
                    raise ValueError(f"{name}: each ranking input must have a unique kind.")
                for atom in rank.inputs:
                    weight = numeric(values.resolve_expression(atom.weight), "float")
                    if atom.kind != "embedding" and (atom.prefilter is not None or atom.max_candidates is not None):
                        raise ValueError(f"{atom.kind} has no embedding candidate prefilter.")
                    if weight < 0:
                        raise ValueError(f"{name}: rank weight must be nonnegative.")
                    if atom.revision is not None and atom.kind != "citation_prior":
                        raise ValueError(f"{atom.kind} cannot use a citation prior revision.")
                    if atom.kind == "bm25":
                        lexical_weight = weight
                    elif atom.kind == "salience":
                        salience_weight = weight
                    elif atom.kind == "ontology":
                        ontology_weight = weight
                    elif atom.kind == "graph_distance":
                        graph_weight = weight
                    elif atom.kind == "citation_prior":
                        if citation_prior is not None or not atom.revision:
                            raise ValueError("A source must declare one versioned citation prior atom.")
                        citation_prior = CitationPriorPolicy(revision=atom.revision, weight=weight)
                    elif atom.kind == "recency":
                        if atom.half_life is None:
                            raise ValueError("Recency requires a half-life.")
                        recency = values.number(atom.half_life)
                        recency_weight = weight
                    else:
                        oracle = self.profile("embedding",OracleKind.Embedding,pool,file.description or file.prompt_id,None)
                        cap = values.integer(atom.max_candidates) if atom.max_candidates is not None else oracle.max_candidates
                        if not 0 < cap <= oracle.max_candidates:
                            raise ValueError(f"{name}: embedding candidates must be within the bound service limit of {oracle.max_candidates}.")
                        oracles.append(oracle.model_copy(update={"rank_weight":weight, "prefilter":atom.prefilter,  # pm-lint: allow PM005 -- pin the validated embedding retrieval settings
                                                                 "max_candidates":cap}))
                cap = values.integer(rank.candidate_cap) if rank.candidate_cap is not None else params.candidate_cap
                pool_ranking = PoolRanking(combine=combine,rank_constant=constant,lexical_weight=lexical_weight,
                    salience_weight=salience_weight,ontology_weight=ontology_weight,graph_weight=graph_weight,candidate_cap=cap,
                    citation_prior=citation_prior)
            if source.assess is not None:
                assessor = source.assess
                rubric = file.blocks[assessor.rubric]
                oracles.append(self.profile(assessor.profile,assessor.kind,pool,rubric,assessor.admission))
            policies.append(SourcePolicy(source=pool,label=source.label,field_layout=source.field_layout,brief=source.brief,
                explore=source.explore, diversity=packing.diversity if isinstance(packing.diversity, MmrPolicy) else None,
                cluster_cap=packing.diversity.per_cluster_cap if isinstance(packing.diversity, ClusterDiversity) else None,
                cap=values.integer(packing.max_items) if packing.max_items is not None else None,
                max_tokens=values.integer(packing.max_tokens) if packing.max_tokens is not None else None,
                recency_half_life_seconds=recency, recency_weight=recency_weight, preferred_detail=packing.preferred_detail,
                alternatives=packing.alternatives, ranking=pool_ranking, order="selection" if source.order.by == "selection" else "capture"))
        for name in file.budget.optional_allocations:
            if name not in source_names or source_names[name] == "@required":
                raise ValueError(f"Unknown optional allocation {name}.")
        frames: list[MessageFrame] = []
        layout: list[str] = []
        parser = SegmentParser(file=file, source_names=source_names)  # pm-lint: allow PM005 -- authorized source names indexed by slot
        shared_prefix: SharedDeclaration | None = None
        for entry in file.layout:
            segments: list[FrameSegment] = []
            if sum((entry.message is not None,entry.protocol is not None,entry.interleave is not None,entry.shared is not None,entry.chronological is not None,entry.citations is not None)) != 1:
                raise ValueError("A layout entry requires exactly one operation.")
            role = Role.User
            frame_kind: Literal["message","protocol","shared","interleave","chronological","citations"] = "message"
            if entry.message is not None:
                role = entry.message.role
                for segment in entry.message.segments:
                    segments.extend(parser.parse(segment.text, segment.reuse, ()))
            elif entry.protocol is not None:
                frame_kind = "protocol"
                slot = source_names[entry.protocol.source]
                segments.append(FrameSegment(kind="contract_required" if slot=="@required" else "source",value=slot,reuse="call"))
            elif entry.citations is not None:
                if any(frame.kind == "citations" for frame in frames) or entry.when is not None:
                    raise ValueError("The reference guide requires one unconditional slot.")
                frame_kind = "citations"
            elif entry.chronological is not None:
                frame_kind = "chronological"
                for name in entry.chronological.sources:
                    slot = source_names[name]
                    if slot == "@required":
                        raise ValueError("Chronological sources must be individually named.")
                    segments.append(FrameSegment(kind="source", value=slot, reuse="snapshot"))
            elif entry.shared is not None:
                frame_kind = "shared"
                if frames or entry.when is not None:
                    raise ValueError("A shared prefix must be the first, unconditional frame.")
                shared_sources = tuple(source_names[name] for name in entry.shared.sources)
                shared_prefix = SharedDeclaration(sources=shared_sources,compatibility_group=entry.shared.compatibility_group,
                    input_ceiling=values.integer(entry.shared.input_max_tokens))
                for slot in shared_sources:
                    segments.append(FrameSegment(kind="contract_required" if slot=="@required" else "source",value=slot,reuse="snapshot"))
            else:
                assert entry.interleave is not None
                timeline = entry.interleave
                frame_kind = "interleave"
                spine,fill = source_names[timeline.spine],source_names[timeline.fill]
                if "@required" in (spine,fill):
                    raise ValueError("A timeline needs named timestamped pools, not the whole required-input group.")
                gap = timeline.grouping.split_on_gap
                interleaving = Interleave(fill_source=fill,spine_role=timeline.spine_role,fill_role=timeline.fill_role,
                    max_spine_items=timeline.grouping.max_items,split_on_day=timeline.grouping.split_on_day,
                    split_gap_seconds=numeric(gap,"duration") if gap is not None else None,inside=timeline.inside,
                    leading=timeline.leading=="include",trailing=timeline.trailing=="include",priority=timeline.priority,
                    max_fill_items=timeline.per_gap.max_items,max_fill_tokens=timeline.per_gap.max_tokens)
                for index,policy in enumerate(policies):
                    if policy.source == spine:
                        policies[index] = policy.model_copy(update={"interleave":interleaving})  # pm-lint: allow PM005 -- typed timeline declaration
                        break
                segments = [FrameSegment(kind="source",value=spine,reuse="snapshot"),FrameSegment(kind="source",value=fill,reuse="snapshot")]
            for parsed in segments:
                if parsed.kind in ("source","contract_required"):
                    layout.append(parsed.value)
            frames.append(MessageFrame(role=role,segments=tuple(segments),kind=frame_kind,
                                       when=entry.when.input if entry.when else None))
        if (not derived and set(layout) != set(source_names.values())) or len(layout) != len(set(layout)):
            raise ValueError("Each declared source requires exactly one layout slot.")
        style = PresentationStyle(values.resolve_expression(file.policies.format))
        params = params.model_copy(update={"presentation":style})  # pm-lint: allow PM005 -- validated presentation enum
        blocks = tuple(InstructionBlock(source=name,text=text) for name,text in file.blocks.items() if "{{" not in text)
        resolved = ResolvedSpec(spec_version=2,prompt_id=file.prompt_id,contract_version=file.contract_version,layout=tuple(layout),
            identity=file.identity,
            params=params,projection=file.projection,tunables=tuple(tunables),sources=tuple(policies),oracles=tuple(oracles),frames=tuple(frames),declarations=declarations,instructions=blocks,
            input_cap=values.integer(file.budget.input_max_tokens),output_cap=values.integer(file.request.max_output_tokens) if file.request.max_output_tokens is not None else None,
            source_layers=layers,combine=combine,rank_constant=constant,steps=file.steps,retry=file.retry,
            pools=tuple(recipes),expansions=tuple(expansions),shared_prefix=shared_prefix)
        return resolved


class ParameterValues(CompilerRecord):
    declarations: tuple[ParameterReceipt, ...]

    def resolve_expression(self, expression: ParamInput) -> ParamValue:
        if isinstance(expression, ParameterRef):
            for entry in self.declarations:
                if entry.name == expression.param:
                    return entry.resolved
            raise ValueError(f"Undefined parameter {expression.param!r}.")
        return expression

    def integer(self, expression: ParamInput) -> int:
        value = self.resolve_expression(expression)
        if isinstance(value,bool) or not isinstance(value,int):
            raise ValueError(f"Expected an integer parameter, received {value!r}.")
        return value

    def number(self, expression: ParamInput) -> float:
        value = self.resolve_expression(expression)
        if isinstance(value,str):
            return numeric(value,"duration")
        return numeric(value,"float")


class SegmentParser(CompilerRecord):
    file: SpecFile
    source_names: dict[str,str]  # pm-lint: allow PM004 -- resolved slot bindings by authored source name

    def parse(self, template: str, reuse: Literal["global","snapshot","call"], stack: tuple[str,...]) -> tuple[FrameSegment,...]:
        if len(stack) > 16 or len(template) > 100_000:
            raise ValueError("Block expansion exceeds the supported depth or size.")
        parts: list[FrameSegment] = []
        for token in re.split(r"(\{\{.*?\}\})",template,flags=re.DOTALL):
            if not token:
                continue
            if not token.startswith("{{"):
                if "{{" in token or "}}" in token:
                    raise ValueError(f"Invalid template delimiter in {token!r}.")
                parts.append(FrameSegment(kind="literal",value=token,reuse=reuse))
                continue
            slot = token[2:-2].strip()
            group, _, name = slot.partition(".")
            if group == "block" and name:
                if name in stack:
                    raise ValueError(f"Cyclic block reference {stack} -> {name}.")
                body = self.file.blocks[name]
                if "{{" in body:
                    parts.extend(self.parse(body,reuse,stack+(name,)))
                else:
                    parts.append(FrameSegment(kind="block",value=name,reuse=reuse))
            elif group == "source" and name:
                pool = self.source_names[name]
                parts.append(FrameSegment(kind="contract_required" if pool=="@required" else "source",value=pool,reuse=reuse))
            elif group == "input" and name:
                parts.append(FrameSegment(kind="input",value=name,reuse=reuse))
            elif group == "resource" and name:
                parts.append(FrameSegment(kind="resource",value=name,reuse=reuse))
            elif slot == "now":
                parts.append(FrameSegment(kind="now",reuse=reuse))
            else:
                raise ValueError(f"Unsupported layout slot {slot!r}.")
            if len(parts) > 1024:
                raise ValueError("Expanded message exceeds the 1024 segment bound.")
        return tuple(parts)
