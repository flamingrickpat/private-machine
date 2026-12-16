"""Play one accepted player goal in a sustained native session on the persona's inference slot."""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import replace
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Literal

from fastmcp.tools import Tool
from pydantic import BaseModel, Field, TypeAdapter, ValidationError
from pm_workflows.drivers import PmCoderDriver
from pm_workflows.python_role import RoleContext

from pm.utils.llm_validation import format_error
from pm.host.durable_files import atomic_json
from pm.host.mcp_listeners import serve_services
from pm.llm.concurrency import InferenceRole, inference_role
from pm.llm.prompt_compiler import CompilerRuntime
from pm.llm.structured import JsonOutputError, agent_report_session
from pm.llm.prompt_log import log_directory
from pm.runs.managed_boundary import BoundaryReadSettings
from pm.utils import yaml_util
from workflows.minecraft.runtime import require_minecraft_runtime
from workflows.minecraft.continuation import ActorUpdates
from workflows.minecraft.host import MinecraftContextOwner
from workflows.minecraft.schemas import BodyRoleResult, MinecraftRequest, render_goal
from workflows.minecraft.execution_contracts import UncertainWorldEffect
from workflows.minecraft.goal_handoff import GoalHandoffRequest, parse_goal_report
from workflows.minecraft.goal_site import site_summary
from workflows.minecraft.steps import build_world
from workflows.minecraft_body.gateway import BodyGateway, READ_TOOLS
from workflows.minecraft_body.episode_artifact import write_episode_world
from workflows.minecraft_body.world_text import BodyAttemptDelta, InventoryDelta, MinedBlock, MinecraftToolResult, WorldObservation, coordinates, render_world_observation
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

    @staticmethod
    def guidance(topic: Literal["navigator", "miner", "builder", "recovery", "gatherer"]) -> str:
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
    initial_observation: WorldObservation | None
    final_observation: WorldObservation
    body_attempt: BodyAttemptDelta


def play_goal(context: RoleContext, request: MinecraftRequest) -> BodyRoleResult:
    runtime = require_minecraft_runtime(context.runtime)
    environment = runtime.environment
    transport = runtime.minecraft_transport.settings
    gateway = BodyGateway(transport.endpoint, runtime.body_lease.owner, environment, runtime, visual=transport.worker_images)
    native = runtime.agent_model
    if native is not None:
        session = nullcontext(native)
    elif runtime.classification_session is not None:
        session = runtime.classification_session("Default", False, runtime.stop_event)
    else:
        raise ValueError("Minecraft gameplay needs a configured model session.")
    checkpoint = Path(gateway.journal_source).with_name("body-checkpoint.json")
    with runtime.body_lease.acquire(), inference_role(InferenceRole.ActiveGameplay), session as model:
        try:
            progress = GoalSession(gateway)
            initial = progress.observe_current_body()
            request.goal = gateway.instruction or request.goal or request.instruction
            uncertainty: tuple[UncertainWorldEffect, ...] = ()
            if gateway.previous:
                reconciled = gateway.reconcile([], uncertain_only=True)
                decoder: TypeAdapter[tuple[UncertainWorldEffect, ...]] = TypeAdapter(tuple[UncertainWorldEffect, ...])
                uncertainty = decoder.validate_python(reconciled["uncertain_world_effects"])
            gateway.gameplay.resume_after_respawn = True
            allowed = [schema for schema in gateway.tool_schemas
                       if not request.allowed_tools or schema["name"] in request.allowed_tools]
            server = gateway.server(allowed)
            updates = ActorUpdates(runtime.memory_store, request.persona_context)
            server.add_middleware(updates)
            server.add_tool(Tool.from_function(progress.guidance, name="actor_guidance", output_schema=None))
            server.add_tool(Tool.from_function(progress.milestone, name="actor_milestone", output_schema=None))
            worker_guidance = (
                "Carry out the player's current request as the companion's Minecraft body. "
                "Inspect the requested target before acting. Stop at the requested effect and record its post-check. "
                "A refusal is a blocked attempt. Do not retry a refused effect just to produce a report. "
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
                f"{gateway.camera_guidance()} "
                "For a visual inspection, give the findings in your summary and identify the journal sequences "
                "for the views you actually used. Include checks for the requested physical constraints, "
                "such as remaining at the viewing position. These checks cover position or other world state only. "
                "Choose checks covering every promised world outcome. "
                "A block inspection locates material. To claim you dug down to it, verify the open descent "
                "or the body's position at the landing. "
                "For a shelter verify walls, roof, usable entrance and interior. If blocked, describe the concrete blocker.\n"
                + json.dumps(GoalOutcome.model_json_schema())  # pm-lint: allow PM007 -- exact schema of the agent's required JSON output
                + "\nIdentify nearby players by their observed Minecraft usernames. A chat partner can be outside the world."
                + "\nConstraints: " + json.dumps(request.constraints)
                + "\nUncertain actions: " + "\n".join(effect.model_dump_json() for effect in uncertainty)
            )
            avatar = runtime.minecraft_transport.avatar_identity
            if avatar is not None:
                worker_guidance += f"\nYou control the Minecraft player {avatar.username}."
            if checkpoint.exists():
                prior = GoalCheckpoint.model_validate_json(checkpoint.read_bytes())
                worker_guidance += "\nPrevious session checkpoint: " + prior.model_dump_json()
            instructions = (render_goal(request.goal, gateway.revision, request.original_request)
                            + "\nObserved world: "
                            + render_world_observation(initial) + "\n" + worker_guidance)
            with serve_services({"minecraft_actor": server}, loopback_only=True) as servers:
                servers["minecraft_actor"]["requestTimeoutMs"] = 660000
                config = context.kernel_data / "actor-mcp.json"
                config.write_text(json.dumps({"mcpServers": servers}), encoding="utf-8")
                actor_runtime = replace(runtime, agent_model=replace(model, enable_thinking=True), mcp_servers=servers)
                driver = PmCoderDriver(log_root=log_directory() / "agents")
                attempt = 1
                while True:
                    runtime.check_cancelled()
                    # The next session opens with a refreshed persona. Inside
                    # a session, local tool responses carry only new activity.
                    if attempt > 1:
                        request.persona_context = MinecraftContextOwner("minecraft").refresh(runtime, request.persona_context)
                        updates.begin_session(request.persona_context)
                    persona = request.persona_context
                    environment.write_text(f"scratch/goal-persona-{attempt}.json", persona.model_dump_json())  # pm-lint: allow PM007 -- archived request on disk
                    prompt = instructions + "\n" + persona.orientation()
                    turn_revision = gateway.revision
                    gateway.worker_frames.clear()
                    result = driver.run_session(run_id=context.task_id + "-body", attempt=attempt,
                        skill="", prompt=prompt, work_dir=context.workspace, runtime=actor_runtime,
                        mcp_config=config, trace_file=context.kernel_data / "body-agent-trace.jsonl")
                    if result.exit_code:
                        raise RuntimeError(f"Minecraft body session failed: {result.error}")
                    ending = runtime.instructions()
                    request.goal = ending["instruction"] or request.goal
                    outcome: GoalOutcome | None
                    diagnostic = "The native report parsed successfully."
                    try:
                        outcome = parse_goal_report(result)
                        if outcome.revision != ending["revision"]:
                            diagnostic = f"Report revision {outcome.revision} differs from the current revision."
                            outcome = None
                    except (JsonOutputError, ValidationError) as error:
                        diagnostic = format_error(error)
                        outcome = None
                    if outcome is None and turn_revision != ending["revision"]:
                        current = progress.observe_current_body()
                        request.goal = gateway.instruction or request.goal
                        instructions = (f"The player changed the instruction to revision {gateway.revision}: {request.goal}\n"
                            f"Current body: {render_world_observation(current)}\n"
                            f"Reconcile the requested effect before acting. Return the report if it already holds.\n{worker_guidance}")
                        attempt += 1
                        continue
                    handoff = GoalHandoffRequest.from_terminal(gateway, request, ending["revision"], result, diagnostic,
                                                               uncertainty, include_frames=outcome is None)
                    environment.write_text(f"scratch/goal-handoff-{attempt}.json", handoff.model_dump_json())
                    if outcome is None:
                        runtime.check_cancelled()
                        report_session = agent_report_session(model, runtime.stop_event)
                        trace = report_session.model.owner.database or context.kernel_data / "goal-handoff.sqlite"
                        embedding = runtime.embedding_service.config if runtime.embedding_service is not None else None
                        outcome = handoff.decide(CompilerRuntime(report_session, trace, embedding=embedding))
                        ending = runtime.instructions()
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
                    instructions = (render_goal(request.goal, gateway.revision, request.original_request)
                                    + "\nLatest world: " + render_world_observation(current)
                                    + "\nPrevious attempt: " + outcome.summary + "\nWorld checks: "
                                    + json.dumps(evidence.checks()) + f"\nContinue from the actual world.\n{worker_guidance}")
                    attempt += 1
            accepted = evidence.verified()
            summary = outcome.summary
            checks = site_summary(handoff.journal)
            if checks:
                status = "Goal checks passed." if accepted else "Goal incomplete."
                summary += f"\n{status} {checks}"
            gateway.instruction = request.goal
            gateway.revision = ending["revision"]
            final = gateway.call("minecraft_observe", {"include_image": False}, close=True)
            if not final["ok"]:
                raise RuntimeError(f"Minecraft final observation failed: {final}")
            image_paths = [frame["path"] for receipt in gateway.receipts for frame in receipt["images"]]
            world = build_world(request, final, None, image_paths)
            world["outcome"] = world["episodes"][0]["outcome"] = "success" if accepted else "incomplete"
            world["episodes"][0]["action_count"] = sum(row["tool"] not in READ_TOOLS for row in gateway.receipts)
            write_episode_world(environment, world, revision=ending["revision"])
            environment.write_text("outbox/goal-evidence.json", evidence.model_dump_json())
            opening = handoff.opening_observation()
            closing = WorldObservation.model_validate(final["result"])
            report = GoalReport(schema_version="pm.minecraft-goal-report.v1", journal="scratch/actor-journal.jsonl",
                                goal=request.goal, accepted=accepted, verified=accepted, summary=summary,
                                rejection_reason="" if accepted else outcome.blocker or summary, images=image_paths,
                                initial_observation=opening, final_observation=closing, body_attempt=BodyAttemptDelta.between(opening, closing))
            environment.write_text("outbox/report.yaml", yaml_util.safe_dump(
                report.model_dump(mode="json", by_alias=True, exclude_unset=True), allow_unicode=True))
            return BodyRoleResult(status="done", summary=summary)
        finally:
            gateway.wait_idle()
            if gateway.receipts:
                last = gateway.receipts[-1]
                checkpoint_state = GoalCheckpoint(goal=gateway.instruction or request.goal, revision=gateway.revision,
                                                  last_sequence=last["seq"], last_tool=last["tool"])
                atomic_json(checkpoint, checkpoint_state.model_dump())
