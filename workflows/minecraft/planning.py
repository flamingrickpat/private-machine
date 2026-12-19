"""Read-only planning roles for ordinary play. See host for the managed body boundary.

The kernel selects a guide for ordinary play and asks a specialist to develop
complex work from live observations. The same planner can be consulted
mid-session without giving a second agent access to the body.
"""
from __future__ import annotations

from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from pm_workflows.python_role import RoleContext
from pm_workflows.runtime import AgentModel
from pydantic import BaseModel, ConfigDict, Field, model_validator

from pm.context_render.compiler import BuildSnapshot, Candidate, ResolvedSpec, TaskContract
from pm.context_render.images import ImageCatalog, resolve_media
from pm.context_render.turns import Role, Turn
from pm.host.durable_files import atomic_json
from pm.host.folder_target import FolderEnvironment
from pm.llm.concurrency import InferenceRole, inference_role
from pm.llm.generation import GenerationSettings
from pm.llm.prompt_compiler import CompilerRuntime
from pm.llm.structured import agent_report_session
from workflows.minecraft.runtime import MinecraftWorkflowRuntime, require_minecraft_runtime
from workflows.minecraft.skill_catalog import DEFAULT_SKILL, SkillCatalog
from workflows.minecraft.schemas import MinecraftRequest, PlanningResult, render_goal
from workflows.minecraft_body.world_text import WorldObservation, render_world_observation

ROOT = Path(__file__).parent
PLAN_PATH = "scratch/play-plan.json"


def plan_path(runtime: MinecraftWorkflowRuntime) -> Path:
    """Keep the plan with the host-owned journal, including after a worker restart."""
    if not isinstance(runtime.environment, FolderEnvironment):
        raise TypeError("Ordinary Minecraft sessions require a managed task folder.")
    return runtime.environment.root / PLAN_PATH


BRIEF = TaskContract(prompt_id="minecraft_play_brief", contract_version="2",
                     required_sources=("task",), optional_sources=(), citation_fields=())
STRATEGY = TaskContract(prompt_id="minecraft_strategy", contract_version="2",
                        required_sources=("task",), optional_sources=(), citation_fields=())


def gameplay_model(runtime: MinecraftWorkflowRuntime) -> AbstractContextManager[AgentModel]:
    """Activate the configured gameplay connection once per kernel role."""
    if runtime.agent_model is not None:
        return nullcontext(runtime.agent_model)
    if runtime.classification_session is None:
        raise ValueError("Minecraft gameplay needs a configured model session.")
    return runtime.classification_session("Default", False, runtime.stop_event)


class PlayBrief(BaseModel):
    """Select effort and skill independently of the shape of the goal."""
    model_config = ConfigDict(extra="forbid")
    approach: Literal["adhoc", "short", "complex"]
    skills: list[str] = Field(max_length=4)
    objective: str = Field(min_length=1)
    steps: list[str] = Field(min_length=1, max_length=3)
    success: str = Field(min_length=1)

    @model_validator(mode="after")
    def consistent(self) -> PlayBrief:
        if self.approach != "short" and len(self.steps) != 1:
            raise ValueError("Give one step for an immediate action or a handoff to the strategist.")
        if self.approach != "adhoc" and not self.skills:
            raise ValueError("Choose at least one relevant skill for planned work.")
        valid = SkillCatalog.discover().names()
        if (len(set(self.skills)) != len(self.skills) or DEFAULT_SKILL in self.skills
                or any(name not in valid for name in self.skills)):
            raise ValueError(f"Select distinct gameplay skills from {valid}, omitting {DEFAULT_SKILL}.")
        return self

    def instructions(self) -> str:
        return "\n".join([self.objective, *self.steps, "Check: " + self.success])


class Strategy(BaseModel):
    """A specialist's proposed milestones for any complex job."""
    prerequisites: str = Field(min_length=1)
    milestones: list[str] = Field(min_length=2, max_length=10)
    adaptation: str = Field(min_length=1)
    proof: str = Field(min_length=1)


class PlayPlan(BaseModel):
    """Advisory steps and selected guide for one player revision."""
    revision: int
    goal: str
    brief: PlayBrief
    strategy: Strategy | None = None

    def needs_strategy(self) -> bool:
        return self.brief.approach == "complex" and self.strategy is None

    def save(self, runtime: MinecraftWorkflowRuntime) -> None:
        """Save before exposing instructions, so a restart can inspect the same plan."""
        atomic_json(plan_path(runtime), self.model_dump(mode="json"))  # pm-lint: allow PM007 -- durable plan receipt

    def instructions(self) -> str:
        """Supply one coherent plan. The initial outline cannot compete with the specialist."""
        titles = ", ".join(self.brief.skills) or "ordinary play"
        opening = f"Current revision {self.revision}. Apply the selected skills ({titles}) to this plan.\n"
        if self.needs_strategy():
            raise ValueError("The complex plan is missing its specialist strategy.")
        if self.strategy is None:
            return opening + self.brief.instructions()
        return opening + "\n".join([self.brief.objective, self.strategy.prerequisites, *self.strategy.milestones,
                                    self.strategy.adaptation, self.strategy.proof,
                                    "Check the original requirements even if the strategy missed one: " + self.brief.success])


class PlanningInput(BaseModel):
    """Capture the exact authorized context separately from execution receipts."""
    owner: str
    revision: int
    character: str
    goal: str
    guidance: str
    context: str
    task: str

    def snapshot(self, phase: str) -> BuildSnapshot:
        # Planning receives text without an image catalog. Mark references whose pixels are unavailable.
        guidance_turn, context_turn, task_turn = resolve_media(
            (Turn(Role.User, self.guidance), Turn(Role.User, self.context), Turn(Role.User, self.task)),
            ImageCatalog(),
        )
        guidance = Candidate(key="guidance", source="task", required=True, turn=guidance_turn)
        # Conversation and prior reports inform the plan but cannot authorize actions.
        context = Candidate(key="context", source="task", turn=context_turn)
        task = Candidate(key="task", source="task", required=True, turn=task_turn)
        return BuildSnapshot(invocation_id=self.owner, phase=phase, scope=self.character, state_revision=self.revision,
                             query=self.goal, candidates=(guidance, context, task))


@dataclass
class PlayPlanner:
    """Only choose an approach. No gameplay mutations or body lease acquisition."""
    runtime: MinecraftWorkflowRuntime
    model: AgentModel
    trace_dir: Path
    request: MinecraftRequest
    catalog: SkillCatalog = field(default_factory=SkillCatalog.discover)

    def compiler(self) -> CompilerRuntime:
        session = agent_report_session(self.model, self.runtime.stop_event)
        trace = session.model.owner.database or self.trace_dir / "minecraft-planning.sqlite"
        embedding = self.runtime.embedding_service
        return CompilerRuntime(session, trace, embedding=embedding.config if embedding is not None else None)

    def planning_input(self, revision: int, goal: str, background: str) -> PlanningInput:
        """The accepted revision takes precedence over history or operator suggestions."""
        persona = self.request.persona_context
        task = ("Constraints\n" + "\n".join(self.request.constraints) + "\n"
                + render_goal(goal, revision, self.request.original_request))
        return PlanningInput(owner=self.runtime.body_lease.owner, revision=revision,
                             character=persona.companion_name or self.request.body_id, goal=goal,
                             guidance=background, context=persona.orientation(), task=task)

    def plan(self, revision: int, goal: str, discovery: str = "") -> PlayPlan:
        """Read the default skill and the complete catalog before choosing effort and skills."""
        background = "Operator's latest observation or proposed next step, for context only:\n" + discovery if discovery else ""
        task = self.planning_input(revision, goal, self.catalog.for_planner() + "\n" + background)
        compiler = self.compiler()
        binding = compiler.bind(BRIEF.prompt_id, PlayBrief, GenerationSettings(temperature=0.15, enable_thinking=True))
        recipe = compiler.pin(BRIEF, ResolvedSpec.load(ROOT / "play_brief.yaml"), binding, task.character)
        built = compiler.build(recipe, task.snapshot("play-brief"))
        compiler.record_input(built, task)
        brief = compiler.complete(built, PlayBrief, task, include_failed_output=True)
        return PlayPlan(revision=revision, goal=goal, brief=brief)

    def develop(self, plan: PlayPlan, observation: WorldObservation, discovery: str = "") -> None:
        """Develop the complex job against measured stock before sending the player."""
        guide = self.catalog.selected(plan.brief.skills)
        background = (guide + "\nAccepted objective, outline and completion check\n"
                      + plan.brief.instructions() + "\n" + discovery
                      + "\nLive observation\n" + render_world_observation(observation))
        task = self.planning_input(plan.revision, plan.goal, background)
        compiler = self.compiler()
        binding = compiler.bind(STRATEGY.prompt_id, Strategy, GenerationSettings(temperature=0.3, enable_thinking=True))
        recipe = compiler.pin(STRATEGY, ResolvedSpec.load(ROOT / "strategy.yaml"), binding, task.character)
        built = compiler.build(recipe, task.snapshot("strategy"))
        compiler.record_input(built, task)
        plan.strategy = compiler.complete(built, Strategy, task, include_failed_output=True)


def prepare(context: RoleContext, request: MinecraftRequest) -> PlanningResult:
    """Use a saved plan on restart. The operator rechecks revisions before acting."""
    runtime = require_minecraft_runtime(context.runtime)
    current = runtime.instructions()
    revision = current["revision"]
    goal = current["instruction"] or request.goal or request.instruction
    path = plan_path(runtime)
    current_plan = PlayPlan.model_validate_json(path.read_bytes()) if path.is_file() else None
    # Each kernel phase reloads the launch request, even when the previous
    # phase already saved a brief for the new player instruction.
    if revision:
        from workflows.minecraft.host import MinecraftContextOwner
        request.persona_context = MinecraftContextOwner("minecraft").refresh(runtime, request.persona_context)
    with inference_role(InferenceRole.ActiveGameplay), gameplay_model(runtime) as model:
        planner = PlayPlanner(runtime, model, context.kernel_data, request)
        if current_plan is None or current_plan.revision != revision:
            current_plan = planner.plan(revision, goal)
            current_plan.save(runtime)
        if current_plan.needs_strategy():
            if context.phase == "plan":
                return PlanningResult(status="strategize", summary=current_plan.brief.objective)
            transport = runtime.minecraft_transport
            with transport.leases.command(transport.settings.endpoint, runtime.stop_event):
                reply = transport.call("minecraft_observe", {"include_image": False})  # pm-lint: allow PM005 -- exact MCP arguments
            if not reply["ok"]:
                raise RuntimeError(f"Failed to observe inventory before planning: {reply}")
            planner.develop(current_plan, WorldObservation.model_validate(reply["result"]))
            current_plan.save(runtime)
    return PlanningResult(status="play", summary=current_plan.brief.objective)
