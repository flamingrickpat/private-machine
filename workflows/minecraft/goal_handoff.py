"""Reconcile a Minecraft actor's terminal report without access to its body.

The managed worker owns the instruction revision and observes the proposed
conditions independently. Live repair and isolated replay share the compiled
decision request. The compiler journal records which body receipts were shown.
"""
from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, Self

from pm_workflows.protocol import AgentResult
from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator

from pm.context_render.compiler import (
    BuildSnapshot,
    Candidate,
    ResolvedSpec,
    TaskContract,
)
from pm.context_render.turns import Content, Media, MediaKind, Role, Text, Turn
from pm.llm.generation import GenerationSettings
from pm.llm.prompt_compiler import CompilerRuntime
from pm.llm.structured import extract_json
from workflows.minecraft.execution_contracts import UncertainWorldEffect
from workflows.minecraft.schemas import MinecraftRequest, render_goal
from workflows.minecraft_body.gateway import READ_TOOLS, BodyGateway, WorkerFrame
from workflows.minecraft_body.journal import read_actor_journal
from workflows.minecraft_body.world_text import (
    WorldObservation,
    foreign_operands_text,
    render_world_observation,
)
from workflows.minecraft_project.acceptance import GoalDecision, GoalOutcome

HANDOFF_RECIPE = Path(__file__).with_name("goal_handoff.yaml")
HANDOFF_TASK = TaskContract(prompt_id="minecraft_goal_handoff", contract_version="1",
    required_sources=("task", "reply", "limits"), optional_sources=("journal",), citation_fields=())


def terminal_reply(result: AgentResult) -> str:
    """Keep the original report, including prose needed to repair malformed JSON."""
    if result.stdout.strip() or result.result_json is None:
        return result.stdout
    return json.dumps(result.result_json, ensure_ascii=False)  # pm-lint: allow PM007 -- structured-only driver output


def parse_goal_report(result: AgentResult) -> GoalOutcome:
    """Validate the submitted object before consulting any repair model.

    Deployed drivers can extract a nested condition as their result_json. The
    raw response keeps the enclosing report, including Markdown-fenced JSON.
    """
    return GoalOutcome.model_validate(extract_json(terminal_reply(result)))


class BodyJournalResult(BaseModel):
    """One completed tool call from the body's append-only journal."""

    seq: int
    revision: int
    session: str
    tool: str
    time: float
    arguments: JsonValue
    ok: bool
    result: JsonValue

    def description(self) -> str:
        when = datetime.fromtimestamp(self.time, UTC)
        if self.tool == "minecraft_observe" and self.ok:
            world = WorldObservation.model_validate(self.result)
            facts = f"Observed at {when.isoformat()}\n" + render_world_observation(world, include_area_counts=False)
        else:
            facts = foreign_operands_text(self.result)
        return (f"#{self.seq} {self.tool}, call ok={self.ok}\n"
                f"Operands\n{foreign_operands_text(self.arguments)}\nResult\n{facts}")


class BodyGateRefusal(BaseModel):
    """The host refused these operands before sending a command to Minecraft."""

    event: Literal["arguments_rejected", "gameplay_rejected"]
    tool: str
    arguments: JsonValue
    reason: str = ""
    errors: JsonValue = None
    time: float

    def description(self) -> str:
        detail = self.reason if self.event == "gameplay_rejected" else foreign_operands_text(self.errors)
        return f"Body gate refused {self.tool} before dispatch: {detail}\n{foreign_operands_text(self.arguments)}"


class GoalHandoffRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    owner: str = Field(min_length=1)
    character: str = Field(min_length=1)
    revision: int
    goal: str = Field(min_length=1)
    original_request: str = ""
    constraints: tuple[str, ...]
    actor_reply: str
    diagnostic: str
    uncertain: tuple[UncertainWorldEffect, ...] = ()
    journal: tuple[BodyJournalResult, ...]
    refusals: tuple[BodyGateRefusal, ...] = ()
    frames: tuple[WorkerFrame, ...] = Field(default=(), max_length=2)

    @classmethod
    def from_terminal(cls, gateway: BodyGateway, request: MinecraftRequest, revision: int,
                      result: AgentResult, diagnostic: str,
                      uncertain: tuple[UncertainWorldEffect, ...], *, include_frames: bool = True) -> Self:
        token = gateway.token
        if token is None or token.owner != gateway.owner:
            raise RuntimeError("The terminal body report requires the worker's own claimed epoch.")
        history = read_actor_journal(Path(gateway.journal_source))
        journal = tuple(BodyJournalResult.model_validate(row) for row in history if row["event"] == "result"
                        and row["session"] == token.session and row["revision"] == revision)
        refusals = tuple(BodyGateRefusal.model_validate(row) for row in history
                         if row["event"] in {"arguments_rejected", "gameplay_rejected"}
                         and row.get("session") == token.session and row.get("revision") == revision)
        frames = tuple(frame for frame in gateway.worker_frames if frame.revision == revision) if include_frames else ()
        return cls(owner=token.owner, character=request.persona_context.companion_name or request.body_id,
                   revision=revision, goal=request.goal, constraints=tuple(request.constraints),
                   original_request=request.original_request if revision == 0 else "",
                   actor_reply=terminal_reply(result), diagnostic=diagnostic, uncertain=uncertain, journal=journal,
                   refusals=refusals, frames=frames)

    @model_validator(mode="after")
    def check_journal(self) -> Self:
        sequence = [row.seq for row in self.journal]
        if sequence != sorted(set(sequence)):
            raise ValueError("Body receipts must have unique, increasing sequence numbers.")
        if any(row.revision != self.revision for row in self.journal):
            raise ValueError("The body receipts must belong to this player instruction revision.")
        if len({row.session for row in self.journal}) > 1:
            raise ValueError("The body receipts must come from one claimed session.")
        if any(frame.revision != self.revision or frame.sequence not in sequence for frame in self.frames):
            raise ValueError("Each worker frame must refer to a journal result from this instruction revision.")
        return self

    def opening_observation(self) -> WorldObservation | None:
        for receipt in self.journal:
            if receipt.tool == "minecraft_observe" and receipt.ok:
                return WorldObservation.model_validate(receipt.result)
        return None

    def snapshot(self) -> BuildSnapshot:
        limits = [
            "Return JSON with status, summary, blocker and conditions. Status is complete or blocked.",
            "For blocked, describe the observed obstacle. For complete, propose an independent condition for each requested effect.",
            "Condition kinds: inventory, block, region, position, alive, food, health. Each needs id, description and kind.",
            ("Inventory needs names and minimum; position needs position {x,y,z} and radius; block needs exact names and "
             "position or positions; region needs position, end, names and minimum. Give dimension when relevant."),
            "A successful tool call alone cannot verify the goal. The host reads the world before accepting completion.",
        ]
        for effect in self.uncertain:
            limits.append(f"Unresolved dispatch #{effect.seq} from {effect.source}: {effect.tool}\n"
                          + foreign_operands_text(effect.arguments))
            for furnace in effect.candidate_furnaces:
                limits.append(f"Possible furnace from {furnace.source} #{furnace.seq}: {furnace.position}")
        constraints = "\n".join(self.constraints)
        task = render_goal(self.goal, self.revision, self.original_request) + f"\nPlayer constraints\n{constraints}"
        rows = [Candidate(key="task", source="task", required=True, turn=Turn(Role.User, task)),
                Candidate(key="limits", source="limits", required=True, turn=Turn(Role.User, "\n".join(limits)))]
        # Preserve the opening reading, last mutation and latest post-check under any retrieval mix.
        opening = next((row.seq for row in self.journal if row.tool == "minecraft_observe" and row.ok), None)
        last_view = next((row.seq for row in reversed(self.journal) if row.tool == "minecraft_observe" and row.ok), None)
        last_action = next((row.seq for row in reversed(self.journal) if row.tool not in READ_TOOLS), None)
        last_result = self.journal[-1].seq if self.journal else None
        for receipt in self.journal:
            required = receipt.seq in (opening, last_view, last_action, last_result)
            rows.append(Candidate(key=f"result-{receipt.seq}", source="limits" if required else "journal", required=required,
                event_time=datetime.fromtimestamp(receipt.time, UTC),
                turn=Turn(Role.User, receipt.description())))
        # Images are optional candidates so required instructions, measurements
        # and the full worker draft still fit a small model's context.
        for index, frame in enumerate(self.frames):
            receipt = next(row for row in self.journal if row.seq == frame.sequence)
            when = datetime.fromtimestamp(receipt.time, UTC)
            label = f"Image supplied to the worker by #{receipt.seq} {receipt.tool} at {when.isoformat()}\n"
            picture = Media(MediaKind.Image, frame.media_type, data=frame.data, name=f"frame-{receipt.seq}-{index}")
            rows.append(Candidate(key=f"image-{receipt.seq}-{index}", source="journal", salience=1,
                event_time=when, turn=Turn(Role.User, Content((Text(label), picture)))))
        for index, refusal in enumerate(self.refusals):
            latest = index + 1 == len(self.refusals)
            rows.append(Candidate(key=f"refusal-{index}", source="limits" if latest else "journal", required=latest,
                event_time=datetime.fromtimestamp(refusal.time, UTC), turn=Turn(Role.User, refusal.description())))
        rows.append(Candidate(key="draft", source="reply", required=True, turn=Turn(Role.Assistant, self.actor_reply or "(empty terminal answer)")))
        direction = "Assess the terminal report using only these observations."
        if self.frames:
            numbers = ", ".join(f"#{frame.sequence}" for frame in self.frames)
            direction += (f" The worker's recent image returns include {numbers}. "
                          "Inspect pictures present here. Attribute other visual findings to the worker. "
                          "A picture absent from this repair prompt can still have reached the worker.")
        if self.revision == 0 and self.original_request:
            direction += (" Check the player's actual request independently of the worker's interpretation. "
                          "A blocker must prevent a requested effect. Ignore extra tasks the worker inferred. "
                          "If the requested effects hold, propose checks for those effects alone.")
        rows.append(Candidate(key="diagnostic", source="reply", required=True, turn=Turn(Role.User,
            f"{direction}\nReport diagnostic\n{self.diagnostic}")))
        return BuildSnapshot(invocation_id=self.owner, phase="goal-handoff", scope=self.character,
                             state_revision=self.revision, query=self.goal, candidates=tuple(rows))

    def decide(self, runtime: CompilerRuntime, recipe: ResolvedSpec | None = None, *,
               seed: int | None = None, max_attempts: int | None = None) -> GoalOutcome:
        binding = runtime.bind(HANDOFF_TASK.prompt_id, GoalDecision, GenerationSettings(temperature=0.1,
                               enable_thinking=True), seed=seed)
        if recipe is None:
            plan = runtime.pin(HANDOFF_TASK, ResolvedSpec.load(HANDOFF_RECIPE), binding, self.character)
        else:
            plan = runtime.candidate_plan(HANDOFF_TASK, recipe, binding)
        built = runtime.build(plan, self.snapshot())
        runtime.record_input(built, self)
        decision = runtime.complete(built, GoalDecision, self, max_attempts=max_attempts, include_failed_output=True,
            max_attempts_before_disable_thinking=runtime.session.model.connection.io.max_attempts_before_disable_thinking)
        return GoalOutcome(status=decision.status, summary=decision.summary, blocker=decision.blocker,
                           conditions=decision.conditions, revision=self.revision)
