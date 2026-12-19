from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    ValidationError,
    field_validator,
)

from pm.context_render.budget import evidence_excerpt
from workflows.minecraft.execution_contracts import ActorAcceptance
from workflows.minecraft_body.call_outcomes import WALK_TOOLS
from workflows.minecraft_body.journal import read_actor_journal
from workflows.minecraft_body.spatial import WorldPosition
from workflows.minecraft_body.world_text import (
    BodyAttemptDelta,
    MinecraftToolResult,
    StopObservation,
    WorldItem,
    WorldObservation,
    coordinates,
)
from workflows.tool_call.report import FileCheck
from workflows.tool_call.schemas import ToolCallReport


class TaskNoteEvidence(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)
    path: str
    text: str


class TaskVerificationEvidence(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)
    verified: bool
    reason: str = ""
    scope: str = ""
    checks: dict[str, bool] = Field(default_factory=dict[str, bool])
    accepted_nodes: tuple[str, ...] = ()
    goal_id: str = ""
    tree_revision: int | None = None
    tree_bases: tuple[tuple[int, int, int], ...] = ()
    trees: int | None = None
    initial_logs: int | None = None
    final_logs: int | None = None
    maximum_travel: float | None = None
    return_distance: float | None = None


class TaskReportHeader(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True, populate_by_name=True, serialize_by_alias=True)
    schema_name: str = Field(default="", validation_alias="schema", serialization_alias="schema")


class TaskReportEvidence(TaskReportHeader):
    model_config = ConfigDict(extra="ignore", frozen=True)
    summary: str = ""
    goal: str = ""
    verified: bool = False
    plan_only: bool = False
    note_spec: TaskNoteEvidence | None = None
    original_request: str = ""
    journal: str = ""
    acceptance: ActorAcceptance | None = None
    expected_hex: str = ""
    actual_hex: str | None = None
    sha256: str | None = None
    original_request_id: int | None = None
    accepted: bool = False
    initial_observation: JsonValue = None
    final_observation: JsonValue = None
    body_attempt: BodyAttemptDelta | None = None


class AdmissionObservation(BaseModel):
    source_id: int
    observed_at: datetime
    text: str


class BodyJournalEntry(BaseModel):
    event: str


class JournalObservation(WorldObservation):
    """Some journals omit the status. An explicit failure never establishes a new sighting."""

    ok: Literal[True] = True


class BodyJournalReturn(BaseModel):
    seq: int
    tool: str
    result: JsonValue
    time: float | None = None
    revision: int | None = None

    @property
    def timestamp(self) -> str:
        return datetime.fromtimestamp(self.time, UTC).isoformat() if self.time is not None else "time unknown"

    def sighting(self, world: WorldObservation, journal_id: str) -> str:
        """Render a dated sample without treating the worker's interpretation as a server return."""
        feet = coordinates(world.camera.feet_position)
        parts = [f"Server observation #{self.seq} logged at {self.timestamp}, feet {feet} (journal {journal_id})."]
        if "nearby_entities" in world.model_fields_set:
            entities = sorted({entity.entity_type for entity in world.nearby_entities})
            parts.append(f"Entities in this sample: {', '.join(entities) or 'none'}.")
        if world.nearby_blocks:
            blocks = [f"{block.block_name} {coordinates(block.nearest)} ({block.distance:g} blocks)"
                      for block in world.nearby_blocks]
            parts.append("Nearest sampled positions, including underground blocks: " + ", ".join(blocks) + ".")
        return " ".join(parts)


@dataclass(frozen=True, order=True, slots=True)
class BodyJournalLine:
    """Keep append order across attempts even when sequence numbers restart or timestamps are absent."""

    order: int
    text: str


class AttackResult(MinecraftToolResult):
    entity_id: int
    entity_type: str | None = None
    hits: int
    killed: bool

    def facts(self) -> str:
        target = self.entity_type or f"entity {self.entity_id}"
        return f"{super().facts()}, target {target}, hits {self.hits}, killed={self.killed}"


class VitalChanges(BaseModel):
    food_before: int
    food_after: int
    health_before: float
    health_after: float


class ItemUseResult(MinecraftToolResult):
    action: Literal["ate", "drank", "threw", "activated", "nothing"] | None = None
    item: WorldItem | None = None
    stat_delta: VitalChanges | None = None

    def facts(self) -> str:
        fields = [super().facts()]
        if self.action:
            fields.append(f"action {self.action}")
        if self.item:
            fields.append(f"item {self.item.name}")
        if self.stat_delta:
            change = self.stat_delta
            fields.append(f"food {change.food_before} -> {change.food_after}")
            fields.append(f"health {change.health_before} -> {change.health_after} HP")
        return ", ".join(fields)


class DiscardResult(MinecraftToolResult):
    discarded_count: int | None = None

    def facts(self) -> str:
        """Retain the server's removal count and any measured inventory changes."""
        details = super().facts()
        if self.discarded_count is not None:
            details += f", discarded {self.discarded_count}"
        return details


class StaircaseResult(MinecraftToolResult):
    depth_achieved: int | None = None
    blocks_dug: int | None = None
    end_position: WorldPosition | None = None

    def facts(self) -> str:
        """Keep measured progress even when the staircase stopped early."""
        fields = [super().facts()]
        if self.depth_achieved is not None:
            fields.append(f"depth achieved {self.depth_achieved}")
        if self.blocks_dug is not None:
            fields.append(f"blocks dug {self.blocks_dug}")
        if self.end_position is not None:
            fields.append(f"ended at {coordinates(self.end_position)}")
        return ", ".join(fields)


class WalkDiagnostics(BaseModel):
    target_block: str | None = None


class MovementResult(MinecraftToolResult):
    """The target can differ from the final feet position even on a successful approach."""

    requested: WorldPosition | None = None
    status: str | None = None
    diagnostics: WalkDiagnostics | None = None
    pose_after: WorldPosition | None = None

    def facts(self) -> str:
        fields = [super().facts()]
        if self.pose_after is not None and self.final_position is None:
            fields.append("ended at " + coordinates(self.pose_after))
        if self.status:
            fields.append("status " + self.status)
        if self.requested is not None:
            block = self.diagnostics.target_block if self.diagnostics else None
            fields.append(f"target {block or 'position'} at {coordinates(self.requested)}")
        return ", ".join(fields)


class SavedWaypoint(BaseModel):
    position: WorldPosition
    dimension: str
    description: str = ""


class WaypointResult(MinecraftToolResult):
    waypoint: SavedWaypoint | None = None

    def facts(self) -> str:
        """A saved map label records the worker's words. It cannot verify the terrain."""
        details = super().facts()
        if self.ok and self.waypoint is not None:
            point = self.waypoint
            details += f", saved waypoint in {point.dimension} at {coordinates(point.position)}"
            label = " ".join(point.description.split())
            if label:
                short = label if len(label) <= 56 else label[:55] + "…"
                details += f", worker label only {short!r}"
        return details


def recent_body_effects(root: Path) -> tuple[str, ...]:
    """Keep actions, fill spare result slots with exact block checks and interleave dated sightings."""
    result_limit = 8
    effects: deque[BodyJournalLine] = deque(maxlen=result_limit)
    inspections: deque[BodyJournalLine] = deque(maxlen=result_limit)
    last_sighting: BodyJournalLine | None = None
    last_populated: BodyJournalLine | None = None
    missed_reading: BodyJournalLine | None = None
    action_count = 0
    inspection_count = 0
    order = 0
    journals = sorted(root.glob("attempts/actor-*/scratch/actor-journal.jsonl"))
    goal_journal = root / "scratch" / "actor-journal.jsonl"
    if goal_journal.is_file():
        journals.append(goal_journal)
    for journal in journals:
        if not journal.resolve().is_relative_to(root):
            raise ValueError(f"Actor journal escapes its task folder: {journal}")
        journal_id = journal.parent.parent.name
        for row in read_actor_journal(journal):
            if BodyJournalEntry.model_validate(row).event != "result":
                continue
            order += 1
            entry = BodyJournalReturn.model_validate(row)
            try:
                match entry.tool:
                    case "minecraft_observe":
                        observation = JournalObservation.model_validate(entry.result)
                        missed_reading = None
                        last_sighting = BodyJournalLine(order, entry.sighting(observation, journal_id))
                        if observation.nearby_entities:
                            last_populated = last_sighting
                        continue
                    case "minecraft_attack_entity":
                        facts = AttackResult.model_validate(entry.result).facts()
                    case "minecraft_eat_best" | "minecraft_use_item":
                        facts = ItemUseResult.model_validate(entry.result).facts()
                    case "minecraft_discard_items":
                        facts = DiscardResult.model_validate(entry.result).facts()
                    case "minecraft_staircase_down":
                        facts = StaircaseResult.model_validate(entry.result).facts()
                    case "minecraft_add_waypoint":
                        facts = WaypointResult.model_validate(entry.result).facts()
                    case tool if tool in WALK_TOOLS or tool == "minecraft_fine_control":
                        facts = MovementResult.model_validate(entry.result).facts()
                    case ("minecraft_mine_block" | "minecraft_mine_vein" | "minecraft_drop_item"
                          | "minecraft_build" | "minecraft_craft_item" | "minecraft_inspect_block"):
                        facts = MinecraftToolResult.model_validate(entry.result).facts()
                    case _:
                        continue
            except ValidationError:
                if entry.tool == "minecraft_observe":
                    missed_reading = BodyJournalLine(order, (
                        f"Observation #{entry.seq} logged at {entry.timestamp} (journal {journal_id}) "
                        "returned no usable reading."
                    ))
                    continue
                facts = "Unsupported server response shape. Effect unverified."
            # History parses the call identity and the leading ok= field of each persisted return.
            instruction = f", instruction revision {entry.revision}" if entry.revision is not None else ""
            text = f"Server return {journal_id} #{entry.seq} {entry.tool}: {facts}{instruction} (logged at {entry.timestamp})"
            line = BodyJournalLine(order, text)
            if entry.tool == "minecraft_inspect_block":
                inspection_count += 1
                inspections.append(line)
            else:
                action_count += 1
                effects.append(line)

    while len(effects) + len(inspections) > result_limit:
        inspections.popleft()
    retained = [*effects, *inspections]
    if last_populated is not None and last_populated != last_sighting:
        retained.append(last_populated)
    if last_sighting is not None:
        retained.append(last_sighting)
    if missed_reading is not None:
        retained.append(missed_reading)
    lines: list[str] = []
    if action_count > len(effects) or inspection_count > len(inspections):
        lines.append(f"Showing the latest {len(effects)} of {action_count} action results and "
                     f"{len(inspections)} of {inspection_count} block inspections. Other results remain in the actor journals.")
    lines.extend(line.text for line in sorted(retained))
    return tuple(lines)


class TaskReceipt(BaseModel):
    stop_source_id: int | None = None
    status_source_id: int | None = None
    stop_observation: StopObservation | None = None
    awaiting_stop_observation: bool = False
    model_config = ConfigDict(extra="ignore")
    artifact_path: str = ""
    workflow_name: str
    state: str
    run_id: str = ""
    latest_event: str = ""
    blocked_by_run_id: str = ""
    instructions: str = ""
    summary: str = ""
    answer: str = ""
    task_verified: bool = False
    admission_only: bool = Field(default=False, description="Acknowledge that the worker accepted the request.")
    admission_observation: AdmissionObservation | None = None
    evidence: tuple[str, ...] = ()
    observation_ids: tuple[int, ...] = Field(default=(), description="Committed sensory records for this task result.")
    observation_revision: int = Field(default=0, ge=0, description="Instruction that produced these observations.")
    execution_epoch: int = Field(default=1, ge=1, description="Execution of this task, incremented on explicit resume.")
    report: TaskReportEvidence | ToolCallReport | None = None
    file_checks: tuple[FileCheck, ...] = ()
    actual_hex: str | None = None
    verification_error: str = ""
    minecraft_verification: TaskVerificationEvidence | None = None

    def validate_stop_report(self, speech: str) -> None:
        """The producer owns the meaning of its last confirmed position."""
        from workflows.public_speech.speech_text import SpeechOutputError
        if self.awaiting_stop_observation:
            raise SpeechOutputError("The stop is still pending. Wait for its confirmed observation.")
        if self.stop_observation is not None:
            correction = self.stop_observation.position_correction(speech)
            if correction:
                raise SpeechOutputError(correction)

    @property
    def report_source_id(self) -> int | None:
        """Identify the exchange requesting this stop or read-only report."""
        return self.stop_source_id if self.stop_source_id is not None else self.status_source_id

    def prompt_excerpt(self, characters: int) -> TaskReceipt:
        """Keep the worker and verifier verdicts when detailed evidence has to shrink."""
        if self.report_source_id is not None or self.stop_observation is not None:
            # The settled reading and status summary are retained separately.
            evidence = [evidence_excerpt("\n".join(self.evidence), characters)] if self.evidence else []
        else:
            evidence = [evidence_excerpt(render_task_receipt(self), characters)]
        verification = self.minecraft_verification
        if verification is not None:
            evidence.insert(0, f"Independent world verification: {verification.verified}. "
                            + evidence_excerpt(verification.reason, characters))
        observed = self.admission_observation
        return TaskReceipt(workflow_name=self.workflow_name, state=self.state, run_id=self.run_id,
            latest_event=evidence_excerpt(self.latest_event, characters), blocked_by_run_id=self.blocked_by_run_id,
            instructions=evidence_excerpt(self.instructions, characters), task_verified=self.task_verified,
            observation_ids=self.observation_ids, observation_revision=self.observation_revision,
            execution_epoch=self.execution_epoch,
            admission_only=self.admission_only, evidence=tuple(evidence), stop_observation=self.stop_observation,
            stop_source_id=self.stop_source_id, status_source_id=self.status_source_id,
            awaiting_stop_observation=self.awaiting_stop_observation,
            summary=evidence_excerpt(self.summary, characters),
            admission_observation=observed.model_copy(update={"text": evidence_excerpt(observed.text, characters)})
                if observed else None)


    @field_validator("report", mode="before")
    @classmethod
    def read_report(cls, value: object) -> TaskReportEvidence | ToolCallReport | None:
        if value is None or isinstance(value, (TaskReportEvidence, ToolCallReport)):
            return value
        header = TaskReportHeader.model_validate(value)
        if header.schema_name == "pm.tool-call-report.v1":
            return ToolCallReport.model_validate(value)
        return TaskReportEvidence.model_validate(value)



def read_optional_task_receipt(value: object) -> TaskReceipt | None:
    if value is None or (isinstance(value, dict) and not value):
        return None
    if isinstance(value, TaskReceipt):
        return value
    return TaskReceipt.model_validate(value)


def render_task_receipt(receipt: TaskReceipt, *, include_admission_observation: bool = True,
                        include_instructions: bool = True) -> str:
    identity = f" (run {receipt.run_id})" if receipt.run_id else ""
    if receipt.awaiting_stop_observation:
        return "Stop requested. The worker has not confirmed the stop or its position yet."
    body_report = ""
    if receipt.stop_observation is not None:
        body_report = receipt.stop_observation.description()
    elif receipt.workflow_name in {"minecraft", "minecraft_project"}:
        if receipt.stop_source_id is not None:
            body_report = f"Stop unconfirmed. {receipt.summary} Earlier positions cannot confirm where the body stopped."
        elif receipt.status_source_id is not None and not receipt.blocked_by_run_id:
            if receipt.state == "idle":
                body_report = receipt.summary or "Read-only body report. A current observation is still required."
            else:
                body_report = f"Minecraft worker state {receipt.state}. {receipt.summary}"
    if body_report:
        if receipt.evidence:
            body_report += (f"\nEarlier Minecraft results{identity}, oldest to newest. Keep jobs separate. "
                            "Compare log times with the body snapshot. Later movement changes position without "
                            "erasing earlier visits. Include recent failed attempts. A refusal alone proves "
                            "neither contact nor a broken block.\n" + "\n".join(receipt.evidence))
        return body_report
    if receipt.blocked_by_run_id:
        return (f"Task {receipt.workflow_name}{identity} did not start. Resource owner: {receipt.blocked_by_run_id}. "
                f"Admission detail: {receipt.latest_event}. Requested work: {receipt.instructions}")
    if receipt.admission_only:
        text = (f"Task {receipt.workflow_name}{identity}: worker state {receipt.state}. "
                "This receipt confirms admission only.")
        if include_instructions and receipt.instructions:
            text += " Original instructions: " + receipt.instructions
        observation = receipt.admission_observation
        if include_admission_observation and observation:
            text += (f"\nEarlier body observation [{observation.source_id}, {observation.observed_at}]. "
                     "Coordinates, distance and compass bearings are relative to your own Minecraft body. "
                     "Describe this as a past sighting. Current inventory and surroundings are unverified.\n"
                     + observation.text)
        return text
    verified = "verified" if receipt.task_verified else "not verified"
    lines = [f"Task {receipt.workflow_name}{identity}: worker state {receipt.state}; requested effect {verified}."]
    if include_instructions and receipt.instructions:
        lines.append("Original instructions: " + receipt.instructions)
    if receipt.summary:
        lines.append("Receipt summary: " + receipt.summary)
    if receipt.answer:
        lines.append("Worker answer: " + receipt.answer)
    for evidence in receipt.evidence:
        lines.append("Retained evidence: " + evidence)
    report = receipt.report
    if isinstance(report, ToolCallReport):
        lines.append(f"Worker-assessed tool goal outcome: {report.outcome}; {report.summary}")
        lines.extend(f"Server return [{call.call_id}] {call.tool}: {call.returned_facts}"
                     for call in report.tool_calls if call.returned_facts)
        lines.append("Use returned facts for quantities and locations. Attribute worker interpretations and "
                     "describe unsupported measurements as unknown.")
        for artifact in report.artifacts:
            lines.append(f"Reported artifact: {artifact.claim.path or artifact.claim.uri}; bytes verified={artifact.file_verified}; {artifact.reason}")
        if report.agent_outcome is not None:
            if report.agent_outcome.quality_assessment:
                lines.append("Worker quality assessment: " + report.agent_outcome.quality_assessment)
            lines.extend("Worker uncertainty: " + uncertainty for uncertainty in report.agent_outcome.uncertainty)
        for check in receipt.file_checks:
            lines.append(f"Current artifact {check.path}: exists={check.exists}; unchanged={check.unchanged}")
    elif report is not None:
        if report.original_request and report.original_request != receipt.instructions:
            lines.append("Original request: " + report.original_request)
        if report.goal:
            lines.append("Goal: " + report.goal)
        if report.schema_name == "pm.minecraft-goal-report.v1":
            lines.append("The worker interprets the job below. The independent checks establish only their listed world conditions.")
            if report.body_attempt is not None:
                lines.append(report.body_attempt.description())
        else:
            lines.append(f"Worker report verified={report.verified}; plan only={report.plan_only}.")
        if report.summary:
            lines.append("Worker report: " + report.summary)
        if report.note_spec is not None:
            lines.append("Requested note path: " + report.note_spec.path)
            label = "Verified note content" if receipt.task_verified else "Requested note content; not verified"
            lines.append(label + ":\n" + report.note_spec.text)
    verification = receipt.minecraft_verification
    if verification is not None:
        lines.append(f"Independent world verification: {verification.verified}.")
        if verification.reason:
            lines.append("Verification reason: " + verification.reason)
        if verification.scope:
            lines.append("Verification scope: " + verification.scope)
        for check_id, passed in verification.checks.items():
            lines.append(f"Acceptance {check_id}: {passed}.")
        if verification.accepted_nodes:
            lines.append("Accepted task nodes: " + ", ".join(verification.accepted_nodes))
        if verification.trees is not None:
            lines.append(f"Distinct harvested trees: {verification.trees}.")
        if verification.initial_logs is not None and verification.final_logs is not None:
            lines.append(f"Retained logs: {verification.initial_logs} before; {verification.final_logs} after.")
        if verification.maximum_travel is not None:
            lines.append(f"Maximum observed travel: {verification.maximum_travel:.3f} blocks.")
        if verification.return_distance is not None:
            lines.append(f"Return distance: {verification.return_distance:.3f} blocks.")
    return "\n".join(lines)
