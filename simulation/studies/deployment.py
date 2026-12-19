"""Measure and explicitly activate personal PM recipes in their real serving scope.

The production workflow owns the task, response model, generation settings and
identity on the pin. Recover those from the workflow input and today's code,
not from an older optimizer's profile. Discovery runs on a disposable journal.
Study selection may retain immutable proposals but never moves a live pointer.
Only the operator can adopt one, or restore its exact parent generation.
"""
from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from typing import Self

from pydantic import BaseModel

from pm.constants import Sampler
from pm.context_render.compiler import ResolvedSpec, TaskContract
from pm.context_render.compiler.retrieval import ReviewedRetrieval
from pm.context_render.compiler_deployment import (
    BundleService,
    DeploymentBinding,
    ReviewedLayout,
)
from pm.context_render.compiler_trace import TraceStore
from pm.llm.activation import ModelActivation
from pm.llm.config import (
    Connection,
    ModelConfig,
    compiler_route,
    load_config,
    resolve_connection,
)
from pm.llm.generation import GenerationSettings, ResponseFormat, ResponseSchema
from pm.llm.prompt_compiler import CompilerRuntime, schema_digest
from pm.llm.session import ModelSession
from pm.llm.stage_model import LazyStageModel
from pm.llm.workflow_sessions import WorkflowModels
from simulation.studies.contracts import Recipe, StudyCase, StudyServing
from simulation.studies.targets import StudyAgent
from workflows.input_triage import inspection
from workflows.input_triage.compiler import TRIAGE_SPEC, TriageTarget
from workflows.input_triage.schemas import InputTriageRequest
from workflows.main_cognition import needs_agent, percept_conversion, vignette
from workflows.main_cognition.needs_contract import NeedsPacket
from workflows.main_cognition.phases import (
    event_selection,
    memory_selection,
    move_review,
    structure_binder,
)
from workflows.main_cognition.phases.selection_input import (
    EVENT_TRIAGE,
    MEMORY_SELECTION,
    CycleDecisionInput,
)
from workflows.main_cognition.phases.triage import TRIAGE_CONTEXT_WINDOW_TOKENS
from workflows.minecraft.goal_handoff import (
    HANDOFF_RECIPE,
    HANDOFF_TASK,
    GoalHandoffRequest,
)
from workflows.minecraft_project.acceptance import GoalDecision
from workflows.public_speech.claim_review import (
    CLAIM_SPEC,
    CLAIM_TASK,
    ClaimAnswer,
    ClaimRequest,
    review_generation,
)
from workflows.tool_call.terminal_report import (
    TERMINAL_RECIPE,
    TERMINAL_TASK,
    TerminalAssessment,
    TerminalReportCase,
)


def optimizer_config(path: Path) -> ModelConfig:
    """Use reviewer limits while sharing the serving endpoint's actual capacity and context pool.

    The batch can limit its workers using optimizer.max_concurrent_requests. Changing the
    process-wide endpoint pool while a serving replay is in flight breaks both requests.
    """
    config = load_config(path)
    if config.optimizer is not None:
        limits = config.optimizer.model_copy(update={"max_concurrent_requests": None})  # pm-lint: allow PM005 -- preserve physical pool
        config.chat = {preset: limits.apply(endpoint) for preset, endpoint in config.chat.items()}
        config.compiler_endpoints = {key: limits.apply(endpoint) for key, endpoint in config.compiler_endpoints.items()}
    return config


@dataclass(frozen=True, slots=True)
class WorkflowRole:
    """Inputs to CompilerRuntime.bind and pin at the PM workflow, including per-role caps."""

    contract: TaskContract
    response: type[BaseModel]
    source: Path
    generation: GenerationSettings
    ghost_id: str
    context_cap: int | None = None
    triage_companion: str = ""

    @classmethod
    def from_case(cls, agent: StudyAgent, database: Path, case: StudyCase) -> Self:
        if case.packet is not None:
            if agent != StudyAgent.Terminal:
                raise ValueError(f"{agent} requires a captured compiler input.")
            packet = case.packet.read_bytes()
            if sha256(packet).hexdigest() != case.key:
                raise ValueError(f"Terminal report changed after selection: {case.packet}")
            body = packet.decode("utf-8")
        else:
            body = TraceStore(database, read_only=True).read_input(case.key)

        structured = GenerationSettings(response_format=ResponseFormat(type="json_object"))
        instruction = GenerationSettings(temperature=Sampler.TempInstruct)
        match agent:
            case StudyAgent.Triage:
                request = InputTriageRequest.model_validate_json(body)
                target = TriageTarget.for_request(request)
                sampler = GenerationSettings(temperature=Sampler.TempInstruct, enable_thinking=True)
                return cls(target.contract, target.response_schema, TRIAGE_SPEC, sampler, target.ghost_id,
                           TRIAGE_CONTEXT_WINDOW_TOKENS, request.cycle.companion_name)
            case StudyAgent.Binder:
                binder = structure_binder.BinderInput.model_validate_json(body)
                return cls(structure_binder.CONTRACT, structure_binder.BinderAnswer, structure_binder.SPEC,
                           structured, binder.ghost)
            case StudyAgent.Percept:
                percept = percept_conversion.PerceptRequest.model_validate_json(body)
                return cls(percept_conversion.PERCEPT_TASK, percept_conversion.PerceptAnswer,
                           percept_conversion.PERCEPT_SPEC, instruction, percept.ghost_id)
            case StudyAgent.Claim:
                claim = ClaimRequest.model_validate_json(body)
                return cls(CLAIM_TASK, ClaimAnswer, CLAIM_SPEC, review_generation(), claim.character)
            case StudyAgent.Handoff:
                handoff = GoalHandoffRequest.model_validate_json(body)
                sampler = GenerationSettings(temperature=0.1, enable_thinking=True)
                return cls(HANDOFF_TASK, GoalDecision, HANDOFF_RECIPE, sampler, handoff.character)
            case StudyAgent.Terminal:
                report = TerminalReportCase.model_validate_json(body)
                return cls(TERMINAL_TASK, TerminalAssessment, TERMINAL_RECIPE, structured, report.companion)
            case StudyAgent.Move:
                move = move_review.MoveCase.model_validate_json(body)
                wire = ResponseSchema(name="MoveAnswer", schema_body=move_review.MoveAnswer.model_json_schema())
                sampler = GenerationSettings(enable_thinking=False, max_tokens=1024,
                    response_format=ResponseFormat(type="json_schema", json_schema=wire))
                return cls(move_review.MOVE_TASK, move_review.MoveAnswer, move_review.MOVE_SPEC, sampler, move.ghost)
            case StudyAgent.Event:
                cycle = CycleDecisionInput.model_validate_json(body)
                return cls(EVENT_TRIAGE, event_selection.EventRatings, event_selection.SPEC, structured, cycle.ghost,
                           context_cap=32768)
            case StudyAgent.Memory:
                cycle = CycleDecisionInput.model_validate_json(body)
                return cls(MEMORY_SELECTION, memory_selection.RecallAnswer, memory_selection.SPEC, structured, cycle.ghost)
            case StudyAgent.Vignette:
                scene = vignette.VignetteRequest.model_validate_json(body)
                return cls(vignette.VIGNETTE_TASK, vignette.VignetteAnswer, vignette.VIGNETTE_SPEC, instruction, scene.ghost_id)
            case StudyAgent.Needs:
                needs = NeedsPacket.model_validate_json(body)
                return cls(needs_agent.NEEDS_TASK, needs_agent.GroundedNeedsAnswer, needs_agent.NEEDS_SPEC,
                           needs_agent.NEEDS_GENERATION, needs.ghost_id)
            case _:
                raise ValueError(f"{agent} is exported for review by its own workflow.")

    def discover(self, config: ModelConfig, stop: Event) -> StudyServing:
        """Mirror companion startup. Only triage is given a character-specific compiler model."""
        with TemporaryDirectory(prefix="pm-study-serving-") as directory:
            journal = Path(directory) / "discovery.db"
            owner = ModelActivation(journal)
            stage = LazyStageModel(resolve_connection(config), owner)
            if self.triage_companion:
                stage = WorkflowModels(config, owner).compiler_model(self.contract.prompt_id, self.triage_companion, stage)
            runtime = CompilerRuntime(ModelSession(stage, stop), journal, embedding=config.embedding)
            binding = runtime.bind(self.contract.prompt_id, self.response, self.generation, context_cap=self.context_cap)
            return StudyServing(config, runtime.session.model.connection, binding, self.contract)

    def lookup(self, service: BundleService, profile: str, source: ResolvedSpec) -> DeploymentBinding:
        if not service.read_only:
            raise ValueError("An optimization lookup must leave the live deployment untouched.")
        return service.pin(self.contract.prompt_id, profile, self.ghost_id, source,
                           contract_hash=self.contract.fingerprint(), response_schema_hash=schema_digest(self.response))


class ServingRoute(BaseModel, frozen=True, extra="forbid"):
    """Non-secret identity used by status polling. Adoption also rediscovers the actual server."""

    endpoint: str
    model: str
    provider: str | None
    revision: str | None
    require_reasoning: bool
    limits_hash: str
    sampler_hash: str

    @classmethod
    def observed(cls, role: WorkflowRole, connection: Connection) -> Self:
        limits = connection.model_dump_json(include={  # pm-lint: allow PM007 -- hash only request and serving policy
            "context_window", "context_input_fraction", "override_context", "shared_context_tokens",
            "completion_token_limit", "retry_completion_token_limit", "max_concurrent_requests"})
        sampler = role.generation.with_default_effort(connection.io.reasoning_effort)
        sampler_data = sampler.model_dump_json()  # pm-lint: allow PM007 -- workflow sampling and schema identity
        policy = f"{limits}|{role.context_cap}|{connection.io.validation_attempts}"
        if connection.banned_providers:
            policy += f"|{connection.banned_providers}"
        return cls(endpoint=connection.base_url, model=connection.model, provider=connection.provider,
                   revision=connection.profile_revision, require_reasoning=connection.require_reasoning,
                   limits_hash=sha256(policy.encode()).hexdigest(), sampler_hash=sha256(sampler_data.encode()).hexdigest())

    def configured(self, role: WorkflowRole, config: ModelConfig) -> bool:
        if role.triage_companion:
            route = compiler_route(config.compiler_routes, role.contract.prompt_id, role.triage_companion)
            if route is not None:
                endpoints = (route.endpoint_id, *route.fallback_endpoint_ids)
                return any(self.observed(role, config.compiler_endpoints[key].resolve()) == self for key in endpoints)
        return self.observed(role, resolve_connection(config)) == self


@dataclass(frozen=True, slots=True)
class Incumbent:
    """The recipe a new real call would use, frozen before the optimizer sees the cases."""

    agent: StudyAgent
    database: Path
    case: StudyCase
    role: WorkflowRole
    serving: StudyServing
    source: ResolvedSpec
    baseline: DeploymentBinding
    warning: str = ""

    @classmethod
    def resolve(cls, agent: StudyAgent, database: Path, config_path: Path,
                cases: list[StudyCase], stop: Event) -> Self | None:
        if agent in (StudyAgent.Actor, StudyAgent.Story, StudyAgent.History, StudyAgent.Draft, StudyAgent.Stage):
            return None
        if not cases:
            raise ValueError(f"No {agent} captures are available to identify a companion.")
        first = next((case for case in cases if case.packet is None), cases[0])
        role = WorkflowRole.from_case(agent, database, first)
        for case in cases:
            if case != first and WorkflowRole.from_case(agent, database, case) != role:
                raise ValueError(f"{agent} captures mix companions or response contracts at {case.key}.")
        config = load_config(config_path)
        config.optimizer = None  # The workflow must never enable study-only output or context overrides.
        serving = role.discover(config, stop)
        source = ResolvedSpec.load(role.source)
        service = BundleService(database, read_only=True)
        baseline = role.lookup(service, serving.binding.model_profile, source)
        other = service.other_overlays(baseline.scope)
        warning = ""
        if other:
            warning = (f"Other {agent} overlays belong to a different source, contract or model and remain untouched: "
                       + ", ".join(other))
        return cls(agent, database, first, role, serving, source, baseline, warning)

    def recipes(self, authored: list[Recipe]) -> list[Recipe]:
        """Seed search from the live recipe and retain a distinct repository control exactly once."""
        active = Recipe.compiled("Active recipe", self.baseline.spec, authored[0].editable)
        source = Recipe.compiled("Repository recipe", self.source, authored[0].editable)
        recipes = [active]
        seen = {active.fingerprint()}
        for recipe in (source, *authored):
            if recipe.spec().prompt_id != self.role.contract.prompt_id:
                raise ValueError(f"Recipe {recipe.title} belongs to another role.")
            key = recipe.fingerprint()
            if key not in seen:
                recipes.append(recipe)
                seen.add(key)
        return recipes  # pm-lint: allow PM003 -- typed ordered recipe list

    def propose(self, winner: Recipe, run_id: str, yaml_path: str) -> DeploymentSelection:
        """Retain a qualified winner as an immutable child. The YAML is only an export."""
        candidate = winner.spec()
        base = self.baseline.spec
        if candidate == base:
            raise ValueError("The incumbent needs no adoption.")
        service = BundleService(self.database)
        service.retain_baseline(self.baseline)
        parent = self.baseline.bundle_id
        layout: ReviewedLayout | None = None
        hybrid: ReviewedRetrieval | None = None
        if candidate == self.source:
            child = service.propose_repository(parent, candidate, run_id)
        elif self.agent == StudyAgent.Triage and candidate.projection != base.projection:
            path = inspection.layout_recipe(candidate.projection)
            layout = ReviewedLayout.from_repository(path, TRIAGE_SPEC.parents[2])
            child = service.propose_reviewed_layout(parent, candidate, run_id, layout)
        elif self.agent == StudyAgent.Triage and candidate.oracles != base.oracles:
            path = inspection.hybrid_recipe(base.projection)
            profile = self.serving.config.embedding.compiler_profile()
            hybrid = ReviewedRetrieval.from_repository(path, TRIAGE_SPEC.parents[2], profile, base)
            child = service.propose_reviewed_retrieval(parent, candidate, run_id, hybrid)
        else:
            child = service.propose(parent, candidate, run_id)
        return DeploymentSelection(agent=self.agent, source_build=self.case.key, packet=self.case.packet,
            baseline_bundle=parent, baseline_generation=self.baseline.generation, candidate_bundle=child,
            selected=winner.fingerprint(), yaml_path=yaml_path, route=ServingRoute.observed(self.role, self.serving.connection),
            reviewed_layout=layout, reviewed_retrieval=hybrid)


@dataclass(frozen=True, slots=True)
class DeploymentStatus:
    adopted: bool = False
    can_adopt: bool = False
    can_rollback: bool = False
    route_warning: str = ""


class DeploymentSelection(BaseModel, frozen=True, extra="forbid"):
    """Run-owned candidate and exact predecessor. Never trust a mutable YAML file for activation."""

    agent: StudyAgent
    source_build: str
    packet: Path | None = None
    baseline_bundle: str
    baseline_generation: int
    candidate_bundle: str
    selected: str
    yaml_path: str
    route: ServingRoute
    reviewed_layout: ReviewedLayout | None = None
    reviewed_retrieval: ReviewedRetrieval | None = None

    def status(self, database: Path, config_path: Path | None, run_id: str) -> DeploymentStatus:
        """Check eligibility without activating a model, creating a bundle or writing a pointer."""
        service = BundleService(database, read_only=True)
        with closing(service.connect()) as db:
            row = db.execute("SELECT selection,agent,state FROM ghost_optimizations WHERE run_id=?", (run_id,)).fetchone()
        if (row is None or row["state"] != "completed" or row["agent"] != self.agent or not row["selection"]
                or self.model_validate_json(row["selection"]) != self):
            return DeploymentStatus(route_warning="This run has no completed selection for this agent.")
        candidate = service.load_bundle(self.candidate_bundle)
        parent = service.load_bundle(self.baseline_bundle)
        if (candidate.parent_bundle != self.baseline_bundle or candidate.provenance != run_id
                or candidate.scope != parent.scope or candidate.spec.fingerprint() != self.selected):
            raise ValueError(f"Retained bundles disagree with the selection of run {run_id}.")
        if config_path is None or not config_path.is_file():
            return DeploymentStatus(route_warning="Configure the serving model to check this selection.")
        case = StudyCase(key=self.source_build, packet=self.packet)
        try:
            config = load_config(config_path)
            role = WorkflowRole.from_case(self.agent, database, case)
            source = ResolvedSpec.load(role.source)
        except (ValueError, KeyError, OSError) as error:
            return DeploymentStatus(route_warning=f"Cannot verify the original workflow or model configuration ({type(error).__name__}).")
        if not self.route.configured(role, config):
            return DeploymentStatus(route_warning=f"{self.agent} was measured with different serving settings "
                                    f"on {self.route.model} at {self.route.endpoint}.")
        current = role.lookup(service, candidate.scope.profile_id, source)
        if current.scope != candidate.scope:
            return DeploymentStatus(route_warning=f"{self.agent} source, companion or contract changed since selection.")
        if self.reviewed_layout is not None:
            layout = inspection.layout_recipe(self.reviewed_layout.projection)
            if sha256(layout.read_bytes()).hexdigest() != self.reviewed_layout.source_sha256:
                return DeploymentStatus(route_warning="The reviewed triage layout changed after selection.")
        if self.reviewed_retrieval is not None:
            hybrid = inspection.hybrid_recipe(self.reviewed_retrieval.projection)
            if (config.embedding.compiler_profile() != self.reviewed_retrieval.profile
                    or sha256(hybrid.read_bytes()).hexdigest() != self.reviewed_retrieval.source_sha256):
                return DeploymentStatus(route_warning="The reviewed retrieval recipe or embedding model changed after selection.")
        unchanged = current.bundle_id == self.baseline_bundle and current.generation == self.baseline_generation
        adopted = current.bundle_id == self.candidate_bundle
        return DeploymentStatus(adopted=adopted, can_adopt=unchanged,
                                can_rollback=adopted and current.generation == self.baseline_generation + 1)

    def verify_current(self, database: Path, config_path: Path, run_id: str, *, rollback: bool) -> DeploymentBinding:
        status = self.status(database, config_path, run_id)
        if status.route_warning:
            raise ValueError(status.route_warning)
        if rollback and not status.can_rollback:
            raise ValueError(f"Cannot roll back {run_id}: its adoption is no longer the active generation.")
        if not rollback and not (status.can_adopt or status.adopted):
            raise ValueError(f"Cannot adopt {run_id}: its baseline generation changed.")
        case = StudyCase(key=self.source_build, packet=self.packet)
        active = Incumbent.resolve(self.agent, database, config_path, [case], Event())
        if active is None:
            raise ValueError(f"{self.agent} is export-only.")
        if ServingRoute.observed(active.role, active.serving.connection) != self.route:
            raise ValueError("The live endpoint differs from the measured serving route.")
        service = BundleService(database, read_only=True)
        if active.baseline.scope != service.load_bundle(self.candidate_bundle).scope:
            raise ValueError("The actual serving profile, companion, source or response contract changed.")
        return active.baseline

    def adopt(self, database: Path, config_path: Path, run_id: str) -> DeploymentBinding:
        """Revalidate the live model and apply only this run's measured child via compare-and-swap."""
        current = self.verify_current(database, config_path, run_id, rollback=False)
        if current.bundle_id == self.candidate_bundle:
            return current
        return BundleService(database).adopt_on_ghost(self.baseline_bundle, self.baseline_generation,
                                                      self.candidate_bundle, run_id)

    def rollback(self, database: Path, config_path: Path, run_id: str) -> DeploymentBinding:
        """Restore the exact prior bundle, including any earlier personal optimization."""
        self.verify_current(database, config_path, run_id, rollback=True)
        return BundleService(database).rollback(self.candidate_bundle, self.baseline_generation + 1, self.baseline_bundle)
