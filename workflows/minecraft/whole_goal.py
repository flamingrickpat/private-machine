"""Play one accepted player goal in a sustained native session on the persona's inference slot."""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import replace
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Literal

from fastmcp.tools import Tool
from pydantic import BaseModel, Field, ValidationError
from pm_workflows.drivers import PmCoderDriver
from pm_workflows.python_role import RoleContext

from pm.utils.llm_validation import format_error
from pm.host.durable_files import atomic_json
from pm.host.mcp_listeners import serve_services
from pm.llm.concurrency import InferenceRole, inference_role
from pm.llm.prompt_log import log_directory
from pm.runs.managed_boundary import BoundaryReadSettings
from pm.utils import yaml_util
from workflows.minecraft.runtime import require_minecraft_runtime
from workflows.minecraft.schemas import BodyRoleResult, MinecraftRequest
from workflows.minecraft.steps import build_world
from workflows.minecraft_body.gateway import BodyGateway, READ_TOOLS
from workflows.minecraft_body.world_text import InventoryDelta, MinedBlock, MinecraftToolResult, WorldObservation, coordinates, render_world_observation
from workflows.minecraft_project.acceptance import GoalEvidence, GoalOutcome, observe_conditions
from workflows.minecraft_project.planning.context_contracts import RecordedRead


class GoalProgress(BaseModel):
    revision: int
    sequences: list[int] = Field(min_length=1, max_length=8,
                                 description="Journal results supporting this milestone or obstacle.")


class InventoryCount(BaseModel):
    pattern: str
    total_matching_items: int


class AreaReading(BaseModel):
    air_cells: int
    unseen_cells: int
    total_cells: int


class VeinReading(BaseModel):
    block: str
    mined_count: int


class SearchReading(BaseModel):
    pattern: str
    total_matches: int
    results: list[MinedBlock]


class GoalSession:
    def __init__(self, gateway: BodyGateway) -> None:
        self.gateway: BodyGateway = gateway

    def observe_current_body(self) -> WorldObservation:
        """Read the current body again if a new player instruction superseded the read."""
        while True:
            reply = self.gateway.call("minecraft_observe", {"include_image": False})
            if reply["ok"]:
                return WorldObservation.model_validate(reply["result"])
            if reply.get("reason") != "instruction_changed":
                raise RuntimeError(f"Minecraft body observation failed: {reply}")

    def guidance(self, topic: Literal["navigator", "miner", "builder", "recovery", "gatherer"]) -> str:
        """Read the available survival guidance for a specific gameplay problem."""
        return (Path(__file__).with_name("resources") / f"{topic}.md").read_text(encoding="utf-8")

    def milestone(self, update: GoalProgress) -> str:
        """Tell the companion about a meaningful achievement or blocker supported by a body result."""
        boundary = self.gateway.runtime.managed_boundary
        if boundary is None:
            raise RuntimeError("Player progress requires a managed body run.")
        if boundary.read()["revision"] != update.revision:
            return "Read the changed player instruction first."
        cited = {row["seq"]: row for row in self.gateway.receipts if row["revision"] == update.revision}
        sequences = sorted(set(update.sequences))
        if any(seq not in cited for seq in sequences):
            return "Choose journal_sequence values from this instruction revision."
        facts: list[str] = []
        fact_sequences: list[int] = []
        for seq in sequences:
            receipt = cited[seq]
            tool = receipt["tool"]
            data = receipt["result"]
            if not receipt["ok"]:
                fact = str(data.get("reason") or "unsuccessful")
                if data.get("inventory_delta") is not None:
                    delta = InventoryDelta.model_validate(data["inventory_delta"])
                    for change in delta.changes:
                        fact += f", inventory {change.item} {change.before} -> {change.after}"
            elif tool == "minecraft_mine_vein":
                vein = VeinReading.model_validate(data)
                fact = f"Mined {vein.mined_count} blocks matching {vein.block}."
            elif tool == "minecraft_count_inventory":
                count = InventoryCount.model_validate(data)
                fact = f"Inventory holds {count.total_matching_items} matching {count.pattern}."
            elif tool == "minecraft_find_block":
                search = SearchReading.model_validate(data)
                locations = [f"{item.block_name} at {coordinates(item.position)}" for item in search.results[:3]]
                fact = f"{search.total_matches} matches for {search.pattern}: " + ", ".join(locations)
            elif tool == "minecraft_analyze_area":
                area = AreaReading.model_validate(data)
                fact = f"{area.air_cells} air cells in {area.total_cells} surveyed cells; {area.unseen_cells} unseen."
            elif tool == "minecraft_observe":
                observation = WorldObservation.model_validate(data)
                items = ", ".join(f"{item.count} {item.name}" for item in observation.inventory)
                fact = f"At {coordinates(observation.camera.feet_position)}, inventory {items or 'empty'}."
            else:
                fact = MinecraftToolResult.model_validate(data).facts()
                if fact == "ok=True":
                    continue
            facts.append(f"#{seq} {tool}: {fact}")
            fact_sequences.append(seq)
        if not facts:
            return "Choose a receipt that records an item count, position, search, block change, or obstacle."
        last_sequence = fact_sequences[-1]
        observed_at = datetime.fromtimestamp(cited[last_sequence]["time"], timezone.utc)
        path = f"scratch/actor-journal.jsonl#{last_sequence}"
        key = f"gameplay-{update.revision}-" + "-".join(str(seq) for seq in fact_sequences)
        boundary.milestone(key, " ".join(facts), path, observed_at)
        return "Delivered the cited world facts to the companion."


class GoalCheckpoint(BaseModel):
    """Latest durable instruction and last observed effect for a replacement body session."""

    goal: str
    revision: int
    last_sequence: int
    last_tool: str


class GoalReport(BaseModel):
    schema_version: Literal["pm.minecraft-goal-report.v1"] = Field(default="pm.minecraft-goal-report.v1", serialization_alias="schema")
    goal: str
    accepted: bool
    verified: bool
    summary: str
    rejection_reason: str
    images: list[str]
    journal: str = "scratch/actor-journal.jsonl"


def play_goal(context: RoleContext, request: MinecraftRequest) -> BodyRoleResult:
    runtime = require_minecraft_runtime(context.runtime)
    environment = runtime.environment
    gateway = BodyGateway(runtime.minecraft_transport.settings.endpoint, runtime.body_lease.owner, environment, runtime)
    native = runtime.agent_model
    if native is None and runtime.classification_session is None:
        raise ValueError("Minecraft gameplay needs a configured model session.")
    session = nullcontext(native) if native is not None else runtime.classification_session("Default", False, runtime.stop_event)
    with runtime.body_lease.acquire(), inference_role(InferenceRole.ActiveGameplay), session as model:
        try:
            progress = GoalSession(gateway)
            initial = progress.observe_current_body()
            request.goal = gateway.instruction or request.goal or request.instruction
            uncertainty = gateway.reconcile([], uncertain_only=True)["uncertain_world_effects"] if gateway.previous else []
            gateway.gameplay.resume_after_respawn = True
            allowed = [schema for schema in gateway.tool_schemas
                       if not request.allowed_tools or schema["name"] in request.allowed_tools]
            server = gateway.server(allowed)
            server.add_tool(Tool.from_function(progress.guidance, name="actor_guidance"))
            server.add_tool(Tool.from_function(progress.milestone, name="actor_milestone"))
            instructions = (
                "Carry out the player's current request as the companion's Minecraft body. "
                "Treat praise and descriptions of finished work as context. When asked to leave something "
                "in place and watch, observe from the requested spot. Change the world only if the "
                "current request calls for it or a player-specified condition for action occurs. "
                "The host journals actions and handles reports. Use Minecraft tools for gameplay. "
                "When a history question accompanies a world action, do the action first unless the player "
                "asks otherwise or it depends on the answer. Use the supplied context, "
                "Minecraft memory and observed results. If those leave the event unexplained, say so. "
                "Leave filesystem searches through past runs and chat logs to the host. "
                "If a player redirects you, follow the new revision. Report meaningful changes through actor_milestone. "
                "After a failed route or death observe your position, inventory and hazards and choose a reachable alternative. "
                "Use actor_guidance for a specific survival problem. Use actor_diagnose when a guard requests it. "
                "For uncertain earlier effects inspect before repeating. Start from the owned inventory. "
                "For iron with empty hands, reach wood, craft a pick, then upgrade to stone before mining the ore. "
                "If a resource search finds nothing nearby, travel to promising terrain before repeating it. "
                "Once the player's requested outcomes hold, return the completion JSON immediately. "
                "A partial tool result can satisfy the goal if its world or inventory change meets the request. "
                "Leave bonus harvesting, extra exploration and journal writing for a later goal. "
                "The host checks the world and sends the result to the companion for the player. "
                "Choose checks covering every promised world outcome. "
                "A block inspection locates material. To claim you dug down to it, verify the open descent "
                "or the body's position at the landing. "
                "For a shelter verify walls, roof, usable entrance and interior. If blocked, describe the concrete blocker.\n"
                + json.dumps(GoalOutcome.model_json_schema()) + "\nGoal: " + request.goal
                + f"\nInstruction revision: {gateway.revision}\nChat partner: {request.persona_context.user_name}"
                + "\nIdentify nearby players by their observed Minecraft usernames. A chat partner can be outside the world."
                + "\nConstraints: " + json.dumps(request.constraints)
                + "\nCompanion: " + request.persona_context.companion_name
                + "\nCurrent companion context: " + request.persona_context.workspace
                + "\nObserved world: " + render_world_observation(initial)
                + "\nUncertain actions: " + json.dumps(uncertainty)
            )
            avatar = runtime.minecraft_transport.avatar_identity
            if avatar is not None:
                instructions += f"\nYou control the Minecraft player {avatar.username}."
            checkpoint = environment._path("scratch/body-checkpoint.json")
            if checkpoint.exists():
                prior = GoalCheckpoint.model_validate_json(checkpoint.read_bytes())
                instructions += "\nPrevious session checkpoint: " + prior.model_dump_json()
            opening_prompt = instructions
            with serve_services({"minecraft_actor": server}) as servers:
                servers["minecraft_actor"]["requestTimeoutMs"] = 660000
                config = context.kernel_data / "actor-mcp.json"
                config.write_text(json.dumps({"mcpServers": servers}), encoding="utf-8")
                actor_runtime = replace(runtime, agent_model=replace(model, enable_thinking=True), mcp_servers=servers)
                driver = PmCoderDriver(log_root=log_directory() / "agents")
                attempt = 1
                while True:
                    runtime.check_cancelled()
                    turn_revision = gateway.revision
                    result = driver.run_session(run_id=context.task_id + "-body", attempt=attempt,
                        skill="", prompt=instructions, work_dir=context.workspace, runtime=actor_runtime,
                        mcp_config=config, trace_file=context.kernel_data / "body-agent-trace.jsonl")
                    if result.exit_code:
                        raise RuntimeError(f"Minecraft body session failed: {result.error}")
                    ending = runtime.instructions()
                    request.goal = ending["instruction"] or request.goal
                    try:
                        outcome = GoalOutcome.model_validate(result.result_json)
                    except ValidationError as error:
                        current = progress.observe_current_body()
                        request.goal = gateway.instruction or request.goal
                        instructions = (
                            f"Continue your existing Minecraft session at instruction revision {gateway.revision}. "
                            f"The player goal is {request.goal}\nCurrent body: {render_world_observation(current)}\n"
                            "Your last message had no valid final goal report. Use your tool receipts and inspect "
                            "uncertain effects before taking further action. If the goal already holds, return the "
                            "completion JSON now. For a real blocker, report the observed obstacle.\n"
                            f"Report errors: {format_error(error)}"
                        )
                        continue
                    if ending["revision"] == turn_revision and outcome.revision != turn_revision:
                        instructions = (
                            f"Your report names instruction revision {outcome.revision}. The player's instruction "
                            f"stayed at revision {turn_revision}: {request.goal}\n"
                            "The host has not run the world checks. Compare your report with this instruction and "
                            "your existing tool receipts. If it describes this goal, correct the revision and return "
                            "the report now. Inspect uncertain effects before acting again."
                        )
                        continue
                    reads: list[RecordedRead] = []
                    if outcome.status == "complete" and ending["revision"] == outcome.revision:
                        reads = [RecordedRead.model_validate(row) for row in observe_conditions(context, outcome.conditions)]
                    evidence = GoalEvidence(goal=request.goal, outcome=outcome, revision=ending["revision"], reads=reads)
                    environment.write_text(f"scratch/goal-check-{attempt}.json", evidence.model_dump_json())
                    if ending["revision"] == outcome.revision and (outcome.status == "blocked" or evidence.verified()):
                        ending = runtime.instructions(BoundaryReadSettings(close=True, expected_revision=outcome.revision))
                        if ending["revision"] == outcome.revision:
                            break
                    request.goal = ending["instruction"] or request.goal
                    gateway.instruction = request.goal
                    gateway.revision = ending["revision"]
                    current = progress.observe_current_body()
                    request.goal = gateway.instruction or request.goal
                    instructions = (opening_prompt + f"\nCurrent goal at revision {gateway.revision}: {request.goal}"
                                    + "\nLatest world: " + render_world_observation(current)
                                    + "\nPrevious attempt: " + outcome.summary + "\nWorld checks: "
                                    + json.dumps(evidence.checks()) + "\nContinue from the actual world.")
                    attempt += 1
            accepted = evidence.verified()
            summary = outcome.summary
            gateway.instruction = request.goal
            gateway.revision = ending["revision"]
            final = gateway.call("minecraft_observe", {"include_image": False}, close=True)
            if not final["ok"]:
                raise RuntimeError(f"Minecraft final observation failed: {final}")
            image_paths = [frame["path"] for receipt in gateway.receipts for frame in receipt["images"]]
            world = build_world(request, final, None, image_paths)
            world["outcome"] = world["episodes"][0]["outcome"] = "success" if accepted else "incomplete"
            world["episodes"][0]["action_count"] = sum(row["tool"] not in READ_TOOLS for row in gateway.receipts)
            environment.write_text("outbox/world.yaml", yaml_util.safe_dump(world, allow_unicode=True))
            environment.write_text("outbox/goal-evidence.json", evidence.model_dump_json())
            report = GoalReport(goal=request.goal, accepted=accepted, verified=accepted, summary=summary,
                                rejection_reason="" if accepted else outcome.blocker or summary, images=image_paths)
            environment.write_text("outbox/report.yaml", yaml_util.safe_dump(report.model_dump(by_alias=True), allow_unicode=True))
            return BodyRoleResult(status="done", summary=summary)
        finally:
            gateway.wait_idle()
            if gateway.receipts:
                last = gateway.receipts[-1]
                checkpoint_state = GoalCheckpoint(goal=gateway.instruction or request.goal, revision=gateway.revision,
                                                  last_sequence=last["seq"], last_tool=last["tool"])
                atomic_json(environment._path("scratch/body-checkpoint.json"), checkpoint_state.model_dump())
