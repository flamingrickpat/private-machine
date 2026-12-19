"""Local Minecraft reference tools and revision-aware planning for pm-coder.

Only the original body gateway dispatches world commands. Helpers can read the
journal, calculate geometry or request ordinary observations within the grant.
The operator can always use the underlying gameplay tools directly.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field

from fastmcp import FastMCP
from fastmcp.server.middleware import CallNext, Middleware, MiddlewareContext
from fastmcp.tools import Tool, ToolResult
from mcp.types import CallToolRequestParams, TextContent
from pm_coder import SkillLibrary
from pydantic import BaseModel, JsonValue

from pm.llm.concurrency import InferenceRole, inference_role
from workflows.minecraft.host import MinecraftContextOwner
from workflows.minecraft.skill_catalog import SkillCatalog
from workflows.shared_skills.skill_library import LibraryId, skill_library
from workflows.minecraft_project.acceptance import GoalEvidence
from workflows.minecraft.planning import PLAN_PATH, PlayPlan, PlayPlanner
from workflows.minecraft_body.gateway import BodyGateway, READ_TOOLS
from workflows.minecraft.house import house_layout
from workflows.minecraft.traversal import RouteCheck
from workflows.minecraft_body.spatial import Point
from workflows.minecraft_body.world_text import WorldObservation, coordinates


class ReadReply(BaseModel):
    """The local boundary can reject a command before there is an upstream result."""
    ok: bool
    result: JsonValue = None
    reason: str = ""

    def problem(self) -> str:
        if self.reason:
            return self.reason
        if isinstance(self.result, dict):
            return str(self.result.get("message") or self.result.get("reason"))
        return "Read failed."


class BlockCount(BaseModel):
    block_name: str
    count: int


class PlotSurvey(BaseModel):
    """The area scan can only report visible cells, even on a flat plot."""
    blocks: list[BlockCount]
    unseen_cells: int
    solid_cells: int
    total_cells: int

    def describe(self) -> str:
        materials = ", ".join(f"{block.count} {block.block_name}" for block in self.blocks)
        return (f"{self.solid_cells}/{self.total_cells} solid, {self.unseen_cells} unseen. "
                f"Visible contents other than air: {materials or 'none'}.")


def repair_feedback(evidence: GoalEvidence, catalog: SkillCatalog) -> str:
    """Keep repair grounded in the host's actual checks without replaying large observations."""
    verdicts = evidence.checks()
    lines = [catalog.load_skill("verification"), "Previous attempt", evidence.outcome.summary]
    for criterion in evidence.outcome.conditions:
        if verdicts[criterion.id]:
            lines.append(f"Passed {criterion.id}: {criterion.description}")
            continue
        lines.append("Failed " + criterion.model_dump_json(exclude_defaults=True))  # pm-lint: allow PM007 -- exact failed expectation
        for reading in evidence.reads:
            if reading.criterion_id != criterion.id:
                continue
            result = reading.result
            if reading.tool == "minecraft_inspect_block" and isinstance(result, dict):
                position = reading.arguments.get("position")
                observed = result.get("block_name") or result.get("reason") or "unknown"
                lines.append(f"Read {position}: {observed}")
            elif reading.tool == "minecraft_analyze_area" and reading.ok and isinstance(result, dict):
                survey = PlotSurvey.model_validate(result)
                lines.append(f"Region: {survey.describe()} Air cells: {result.get('air_cells')}.")
                if survey.unseen_cells:
                    lines.append("Inconclusive. The host rejects any unseen cells. Missing counts can be hidden "
                                 "blocks. Inspect the intended cells directly before editing. Use exact block "
                                 "conditions or fully visible smaller regions.")
            elif not reading.ok:
                lines.append(f"Read failed for {reading.tool}. Observe again before deciding.")
    return "\n" + "\n".join(lines)


class AreaBounds(BaseModel):
    """Inclusive endpoints expected by minecraft_analyze_area."""
    start: Point
    end: Point


class AreaSurvey:
    """A read-only check for proposed footprints, bridges, fields and routes."""

    def __init__(self, gateway: BodyGateway) -> None:
        self.gateway = gateway

    def scan(self, start: Point, end: Point) -> ReadReply:
        operands = AreaBounds(start=start, end=end).model_dump(mode="json")  # pm-lint: allow PM007 -- external MCP arguments
        return ReadReply.model_validate(self.gateway.call("minecraft_analyze_area", operands))

    def survey(self, start: Point, end: Point, height: int = 2) -> str:
        """Survey support below a level rectangle and obstacles above it. Use inclusive feet cells and clearance height."""
        if start.y != end.y or not 1 <= height <= 16:
            return "Use feet cells on the same Y and a height between 1 and 16."
        floor = start.y - 1
        ground = self.scan(Point(x=start.x, y=floor, z=start.z), Point(x=end.x, y=floor, z=end.z))
        if not ground.ok:
            return "Ground not established. " + ground.problem()
        top = Point(x=end.x, y=end.y + height - 1, z=end.z)
        space = self.scan(start, top)
        if not space.ok:
            return "Clearance not established. " + space.problem()
        support = PlotSurvey.model_validate(ground.result)
        clearance = PlotSurvey.model_validate(space.result)
        holes = support.total_cells - support.solid_cells - support.unseen_cells
        message = (f"Support Y={floor}: {support.describe()}\n"
                   f"Volume {coordinates(start)} to {coordinates(top)}: {clearance.describe()}")
        if holes:
            message += (f"\nINCOMPLETE FLOOR. {holes} support cells are empty or replaceable. "
                        "For a level room shift the site and survey again, or repair the holes before starting. "
                        "A smaller survey can locate the gaps. Check the actual ground level.")
        if clearance.solid_cells:
            message += "\nOccupied volume. For new work survey a different site clear of existing structures."
        return message + "\nCheck hidden cells and the approach yourself. Preserve existing structures and crops."


def add_planning_tools(server: FastMCP, gateway: BodyGateway, allowed_tools: list[str]) -> None:
    """FastMCP registers local read-only helpers alongside the actor's current grant."""
    server.add_tool(Tool.from_function(RouteCheck(gateway).check, name="actor_check_route", output_schema=None))
    if not allowed_tools or "minecraft_analyze_area" in allowed_tools:
        server.add_tool(Tool.from_function(AreaSurvey(gateway).survey, name="actor_survey", output_schema=None))
    if not allowed_tools or "minecraft_build" in allowed_tools:
        server.add_tool(Tool.from_function(house_layout, name="actor_house_layout", output_schema=None))


@dataclass(frozen=True)
class OperatorLibrary(SkillLibrary):
    """Share the guides shown in one turn sequence with its MCP advice."""

    shown: set[str] = field(compare=False, repr=False)

    def load(self, name: str) -> str:
        content = super().load(name)
        self.shown.add(name)
        return content


class GameplayAdvice(Middleware):
    """Keep guide selection and an operator-initiated revision of the plan in one session."""

    def __init__(self, gateway: BodyGateway, planner: PlayPlanner) -> None:
        self.gateway = gateway
        self.planner = planner
        self.plan = PlayPlan.model_validate_json(gateway.environment.read_text(PLAN_PATH))
        self._serial = asyncio.Lock()
        self._shown: set[str] = set()

    def start_turns(self) -> OperatorLibrary:
        """Only offer new field notes after defaults and explicit native loads."""
        library = skill_library(LibraryId.GAMEPLAY, gameplay=self.planner.catalog.entries,
                                selected=self.plan.brief.skills)
        self._shown = {guide.name for guide in library.skills if guide.default}
        return OperatorLibrary(library.identifier, library.skills, self._shown)

    def refresh(self, world: WorldObservation, discovery: str = "") -> bool:
        """Discard superseded advice before the actor sees or uses it."""
        runtime = self.planner.runtime
        revision = self.gateway.revision
        goal = self.gateway.instruction or self.planner.request.goal
        if revision != self.plan.revision:
            request = self.planner.request
            request.persona_context = MinecraftContextOwner("minecraft").refresh(runtime, request.persona_context)
        with inference_role(InferenceRole.ActiveGameplay):
            plan = self.planner.plan(revision, goal, discovery)
            if plan.needs_strategy():
                self.planner.develop(plan, world, discovery)
        if runtime.instructions()["revision"] != revision:
            return False
        plan.save(runtime)
        self.plan = plan
        return True

    def observe(self) -> ReadReply:
        return ReadReply.model_validate(self.gateway.call("minecraft_observe", {"include_image": False}))  # pm-lint: allow PM005 -- exact MCP arguments

    def advise(self, discovery: str) -> str:
        """Call actor_plan after a redirect, discovery or obstacle. Describe the discovery and intended work."""
        observation = self.observe()
        if not observation.ok:
            return f"Read actor_instructions and observe again. {observation.problem()}"
        world = WorldObservation.model_validate(observation.result)
        if not self.refresh(world, discovery):
            return "The player redirected you. Read actor_instructions."
        additions = [name for name in self.plan.brief.skills if name not in self._shown]
        self._shown.update(additions)
        return self.planner.catalog.selected(additions) + "\n" + self.plan.instructions()

    def field_notes(self, message: CallToolRequestParams) -> str:
        """Deliver the short PM instructions once when play crosses into a new specialty."""
        action = message.name
        arguments = message.arguments or {}
        if action == "actor_guidance":
            self._shown.add(str(arguments.get("topic")))
            return ""
        if action == "actor_survey":
            topic = "architecture"
        elif action == "actor_house_layout":
            topic = "houses"
        elif action.startswith("minecraft_walk_to"):
            topic = "navigator"
        elif action in {"minecraft_mine_vein", "minecraft_staircase_down", "minecraft_mine_block"}:
            topic = "miner"
        elif action == "minecraft_harvest_tree" or (
                action == "minecraft_find_block" and "log" in str(arguments.get("pattern"))):
            topic = "forestry"
        elif action in {"minecraft_recipe_search", "minecraft_craft_item", "minecraft_craft_max", "minecraft_smelt_item"}:
            topic = "crafting"
        elif action in {"minecraft_chest_deposit", "minecraft_chest_withdraw"}:
            topic = "gatherer"
        elif action in {"minecraft_build", "minecraft_use_item_on_block"}:
            topic = "builder"
        elif action in {"minecraft_sleep", "minecraft_eat_best"}:
            topic = "recovery"
        else:
            return ""
        if topic in self._shown:
            return ""
        self._shown.add(topic)
        return f"Read before continuing. Private {topic} guidance follows.\n" + self.planner.catalog.load_skill(topic)

    async def on_call_tool(self, context: MiddlewareContext[CallToolRequestParams],
                           call_next: CallNext[CallToolRequestParams, ToolResult]) -> ToolResult:
        """Intercept only unplanned work. The leased gateway still gates every real mutation."""
        async with self._serial:
            message = context.message
            if (message.name.startswith("minecraft_") and message.name not in READ_TOOLS
                    and self.plan.revision != self.gateway.revision):
                return ToolResult(content=[TextContent(type="text", text=(
                    "No action sent. Call actor_plan with the changed player instruction before acting."))])
            result = await call_next(context)
            if result.is_error:
                return result
            notes = self.field_notes(message)
            if not notes:
                return result
            return ToolResult(content=[*result.content, TextContent(type="text", text=notes)], meta=result.meta)
