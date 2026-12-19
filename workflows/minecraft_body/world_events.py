"""Report Minecraft body risks promptly while coalescing ordinary world changes.

The same image-free, serialized read serves both clocks. Vitals are compared
on every sample, even during dialogue or while an earlier event is pending.
Only danger transitions wake an inference wait. Nothing here dispatches a
body action or asks the companion to speak.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path
from typing import TYPE_CHECKING

from fastmcp.exceptions import ToolError
from pm_workflows.runtime import WorkflowTerminated
from pydantic import BaseModel, ConfigDict, JsonValue

from pm import vclock
from pm.bus.envelopes import Envelope, new_envelope, new_id
from pm.host.application import Application, BusModule
from pm.memory.snapshot import GhostCancelled
from pm.records.enums import FeatureType, SourceKind
from pm.records.memory_records import new_feature
from pm.runs.errors import TaskServiceError
from workflows.minecraft_body.mcp_client import BODY_TOOL, MinecraftTransport
from workflows.minecraft_body.spatial import Point
from workflows.minecraft_body.world_text import (
    NearbyBlock,
    WorldItem,
    WorldObservation,
    render_world_observation,
)

if TYPE_CHECKING:
    from pm.memory.store import MemoryStore


# A full air bar normally lasts 15 seconds submerged. Sample often enough
# to see it fall, independently of the slower scenery and inventory timer.
VITALS_POLL_SECONDS = 5.0
# Minecraft itself keeps wall time in an accelerated PM simulation. Allow a
# little slack for the next virtual timer tick and command-lock contention.
MIN_SIMULATION_PROBE_SECONDS = 4.0


class Risk(IntEnum):
    """Highest warning already raised in an unresolved episode."""

    NORMAL = 0
    LOW = 1
    CRITICAL = 2

    def update(self, value: float, *, warning: float, critical: float, clear: float) -> Risk:
        """Only re-arm after recovery, so a fluctuating reading cannot keep waking cognition."""
        if value >= clear:
            return Risk.NORMAL
        if value <= critical:
            return Risk.CRITICAL
        if value <= warning and self == Risk.NORMAL:
            return Risk.LOW
        return self


@dataclass(frozen=True, slots=True)
class Vitals:
    """Remember the body lifetime and warnings between successful samples."""

    body_session: str = ""
    death_count: int | None = None
    dead: bool = False
    health: Risk = Risk.NORMAL
    oxygen: Risk = Risk.NORMAL
    food: Risk = Risk.NORMAL

    def observe(self, world: WorldObservation) -> VitalsChange:
        """Separate a new death from an old counter, even after automatic respawn.

        MCP derives oxygen from the local player's air supply on a 0–20 scale.
        Its in_water flag samples the feet, so it cannot make an air reading safe.
        Death counters are comparable only inside one body session.
        """
        player = world.player
        deaths = world.death_count if "death_count" in world.model_fields_set else None
        same_body = self.body_session == world.body_session
        previous = self if same_body else Vitals()
        if previous.death_count is not None and (deaths is None or deaths < previous.death_count):
            # A missing or delayed count cannot rewind the same body's history.
            deaths = previous.death_count
        new_death = (bool(world.body_session) and deaths is not None
                     and previous.death_count is not None and deaths > previous.death_count)
        dead = player.alive is False or player.health <= 0
        if dead:
            return VitalsChange(Vitals(world.body_session, deaths, dead=True),
                                alerts=("death",) if not previous.dead else ())
        # A respawn has its own vitals. Do not describe a death as healing.
        start = Vitals() if new_death else previous
        current = Vitals(
            world.body_session, deaths,
            health=start.health.update(player.health, warning=player.max_health / 2,
                                       critical=player.max_health / 4, clear=player.max_health * 0.6),
            oxygen=start.oxygen.update(player.oxygen, warning=10, critical=5, clear=18),
            # Below 18, ordinary food-based regeneration cannot start.
            food=start.food.update(player.food, warning=17, critical=6, clear=18),
        )
        alerts = ["death"] if new_death and not previous.dead else []
        recoveries = ["respawn"] if previous.dead or new_death else []
        for name, old, new in (("health", start.health, current.health),
                               ("oxygen", start.oxygen, current.oxygen),
                               ("food", start.food, current.food)):
            if new > old:
                alerts.append(f"{new.name.lower()}_{name}")
            elif new < old:
                recoveries.append(name)
        return VitalsChange(current, tuple(alerts), tuple(recoveries))


@dataclass(frozen=True, slots=True)
class VitalsChange:
    """Coalesce simultaneous changes into one measured observation."""

    current: Vitals
    alerts: tuple[str, ...] = ()
    recoveries: tuple[str, ...] = ()

    @property
    def changed(self) -> bool:
        return bool(self.alerts or self.recoveries)


@dataclass(frozen=True, slots=True)
class PendingVitals:
    """Only the newest body transition needs a fresh read on rejection."""

    knoxel_id: int
    correlation_id: str
    before: Vitals


class GwtUpdate(BaseModel):
    """The payload of a ``gwt.updated`` message: the tick of the new turn record."""

    gwt_tick: int = 0
    slot: str = "main"


class WorldConditionPlayer(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")
    health: float | None = None
    max_health: float | None = None
    food: int | None = None
    food_level: int | None = None
    on_ground: bool | None = None
    in_water: bool | None = None
    in_lava: bool | None = None
    alive: bool | None = None
    life_id: str | int | None = None
    nutrition: JsonValue = None
    sleep: JsonValue = None
    dimension: str | None = None
    oxygen: float | None = None
    biome: str | None = None


class WorldConditionEnvironment(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")
    dimension: str | None = None
    weather: str | None = None
    is_raining: bool | None = None


class WorldConditionLife(BaseModel):
    model_config = ConfigDict(frozen=True)
    body_session: str | None
    death_count: int | None


class WorldConditions(BaseModel):
    model_config = ConfigDict(frozen=True)
    comparison_fingerprint: str
    position: Point | None
    player: WorldConditionPlayer
    inventory: tuple[WorldItem, ...]
    world: WorldConditionEnvironment
    day_phase: int | None
    life: WorldConditionLife
    nearby_blocks: tuple[NearbyBlock, ...]


@dataclass(frozen=True, order=True, slots=True)
class InventoryConditionOrder:
    canonical: str
    item: WorldItem = field(compare=False)


@dataclass(frozen=True, slots=True)
class WorldEventRenderInput:
    observation: WorldObservation
    conditions: WorldConditions
    user_silent: bool
    vitals: VitalsChange


def render_world_event(input: WorldEventRenderInput) -> str:
    if input.vitals.changed:
        lines = ["Minecraft body update for your own awareness. No message requested."]
        if input.vitals.alerts:
            lines.append("New warning: " + ", ".join(item.replace("_", " ") for item in input.vitals.alerts))
        if input.vitals.recoveries:
            lines.append("Recovery observed: " + ", ".join(input.vitals.recoveries))
        return "\n".join([*lines, render_world_observation(input.observation)])
    circumstance = "during user silence" if input.user_silent else "during active game work"
    environment = input.conditions.world
    world = f"World phase {input.conditions.day_phase}; dimension {environment.dimension}; weather {environment.weather}; raining={environment.is_raining}"
    return "Current Minecraft observation " + circumstance + ":\n" + world + "\n" + render_world_observation(input.observation)



def normalized_comparison_numbers(value: JsonValue) -> JsonValue:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, dict):
        return {key: normalized_comparison_numbers(item) for key, item in value.items()}
    if isinstance(value, list):
        return [normalized_comparison_numbers(item) for item in value]
    return value


@dataclass(frozen=True, order=True, slots=True)
class RawInventoryOrder:
    canonical: str
    item: JsonValue = field(compare=False)



def world_day_phase(world: dict[str, JsonValue]) -> int | None:
    from pydantic import TypeAdapter
    if "time_of_day" not in world:
        return None
    clock = TypeAdapter[str | int | float](str | int | float).validate_python(world["time_of_day"])
    return int(clock) // 6000

def condition_fingerprint(observation: dict[str, JsonValue]) -> str:
    from pydantic import TypeAdapter
    player = TypeAdapter[dict[str, JsonValue]](dict[str, JsonValue]).validate_python(observation.get("player", {}))
    world = TypeAdapter[dict[str, JsonValue]](dict[str, JsonValue]).validate_python(observation.get("world", player))
    camera = TypeAdapter[dict[str, JsonValue]](dict[str, JsonValue]).validate_python(observation.get("camera", {}))
    inventory = TypeAdapter[list[JsonValue]](list[JsonValue]).validate_python(observation.get("inventory", []))
    ranked = sorted(RawInventoryOrder(json.dumps(item, sort_keys=True), item) for item in inventory)
    selected: dict[str, JsonValue] = {
        "position": camera.get("block_position"),
        "player": {key: player[key] for key in ("health", "max_health", "food", "food_level", "on_ground", "in_water", "in_lava",
            "alive", "life_id", "nutrition", "sleep", "dimension", "oxygen", "biome") if key in player},
        "inventory": [item.item for item in ranked],
        "world": {key: world[key] for key in ("dimension", "weather", "is_raining") if key in world},
        "day_phase": world_day_phase(world),
        "life": [observation.get("body_session"), observation.get("death_count")],
        "nearby_blocks": observation.get("nearby_blocks", []),
    }
    # Python's original deep equality treats integral floats and booleans as their integer values.
    canonical = json.dumps(normalized_comparison_numbers(selected), sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

def world_conditions(observation: dict[str, JsonValue]) -> WorldConditions:
    parsed = WorldObservation.model_validate(observation)
    player = observation.get("player", {})
    world = observation.get("world", player)
    environment = WorldConditionEnvironment.model_validate(world)
    from pydantic import TypeAdapter
    world_values = TypeAdapter[dict[str, JsonValue]](dict[str, JsonValue]).validate_python(world)
    ranked = sorted(InventoryConditionOrder(json.dumps(item.model_dump(mode="json"), sort_keys=True), item)
        for item in parsed.inventory)
    return WorldConditions(comparison_fingerprint=condition_fingerprint(observation), position=parsed.camera.block_position,
        player=WorldConditionPlayer.model_validate(player), inventory=tuple(rank.item for rank in ranked),
        world=environment, day_phase=world_day_phase(world_values),
        life=WorldConditionLife(body_session=parsed.body_session, death_count=parsed.death_count),
        nearby_blocks=parsed.nearby_blocks)


class WorldEvents(BusModule):
    """Commit a world fact before asking cognition to choose.

    The application owns this module and its poll timer. The memory store owns
    accepted observations. Only one ordinary observation can await acceptance.
    An independent vitals transition can overtake it without replacing its ID.
    Transport failures stay in the journal and do not establish a world fact.
    Shutdown cancels queued reads and discards a late response before commit.
    """

    DATA_TOPICS = frozenset({"gwt.updated", "action.receipt", "user.input"})

    def __init__(self, module_id: str, application: Application, tick_seconds: float,
                 *, ghost: MemoryStore, transport: MinecraftTransport,
                 journal: Path, quiet_seconds: float = 120.0) -> None:
        """Use the initial connection probe as a counter baseline, never as a new event."""
        super().__init__(module_id, application, min(VITALS_POLL_SECONDS, tick_seconds))
        self.ghost = ghost
        self.transport = transport
        self.journal = Path(journal)
        self.quiet_seconds = quiet_seconds
        self.regular_seconds = tick_seconds
        self.last_probe_wall_time: float | None = None
        self.pending_id: int | None = None
        self.pending_correlation = ""
        self.pending_vitals: PendingVitals | None = None
        self.vitals = Vitals()
        with transport.read_lock:
            if transport.latest is not None:
                body = transport.latest.observation
                self.vitals = Vitals(body.body_session,
                                     body.death_count if "death_count" in body.model_fields_set else None)
        self.last_conditions: WorldConditions | None = None
        self.retry_observation = False
        self.last_user_at = self.application.clock.monotonic()
        self.next_regular_at = self.last_user_at + tick_seconds

    def _record(self, row: dict[str, JsonValue]) -> None:
        self.journal.parent.mkdir(parents=True, exist_ok=True)
        with self.journal.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")

    def deliver(self, envelope: Envelope) -> None:
        """Record user arrival before a queued observation can finish."""
        if envelope.topic == "user.input" and envelope.kind == "data":
            self.last_user_at = self.application.clock.monotonic()
        super().deliver(envelope)

    def _active_work(self) -> bool:
        with self.ghost.lock:
            return any(run["workflow_name"] in {"minecraft", "minecraft_project"}
                       and run["state"] in {"accepted", "running"}
                       for run in self.ghost.managed_runs.values())

    def _acknowledge(self, batch: list[Envelope]) -> None:
        """Match both pending deliveries independently, including mixed cycles."""
        for envelope in batch:
            if envelope.topic == "gwt.updated" and (self.pending_id is not None or self.pending_vitals is not None):
                with self.ghost.lock:
                    tick = GwtUpdate.model_validate(envelope.payload).gwt_tick
                    turn = self.ghost.gwt_turns.get(tick)
                    if turn is None:
                        continue
                    if self.pending_id in turn.stimulus_ids:
                        self.pending_id = None
                    if self.pending_vitals is not None and self.pending_vitals.knoxel_id in turn.stimulus_ids:
                        self.pending_vitals = None
            elif (envelope.topic == "action.receipt"
                    and envelope.payload.get("recovery_outcome") == "cycle_rejected"):
                if self.pending_id is not None and envelope.correlation_id == self.pending_correlation:
                    self.pending_id = None
                    self.retry_observation = True
                if self.pending_vitals is not None and envelope.correlation_id == self.pending_vitals.correlation_id:
                    # Re-evaluate the *current* body against the unaccepted edge.
                    # Do not replay a now-stale danger or overwrite a later change.
                    self.vitals = self.pending_vitals.before
                    self.pending_vitals = None

    def handle_batch(self, batch: list[Envelope]) -> None:
        """Read without claiming an action lease, including while a cycle is pending."""
        self._acknowledge(batch)
        now = self.application.clock.monotonic()
        if self.draining or self.stop_event.is_set():
            return
        # A busy inbox must not starve the timer or cause an extra read.
        if batch and (self.next_tick_seconds is None or now < self.next_tick_seconds):
            return
        regular_due = now >= self.next_regular_at
        if regular_due:
            self.next_regular_at = now + self.regular_seconds
        self.next_tick_seconds = min(now + VITALS_POLL_SECONDS, self.next_regular_at)
        if (not regular_due and isinstance(self.application.clock, vclock.VirtualClock)
                and self.last_probe_wall_time is not None
                and time.monotonic() - self.last_probe_wall_time < MIN_SIMULATION_PROBE_SECONDS):
            return
        requested_at = vclock.now_aware().isoformat()
        try:
            with self.transport.leases.command(self.transport.settings.endpoint, cancel=self.stop_event):
                self.last_probe_wall_time = time.monotonic()
                response = self.transport.call(BODY_TOOL, {"include_image": False})
        except WorkflowTerminated:
            if not self.stop_event.is_set():
                raise
            return
        except (TaskServiceError, ToolError) as error:
            # The MCP body may temporarily be unavailable while respawning.
            self._record({"status": "unavailable", "requested_at": requested_at, "error": str(error)})
            return
        if self.stop_event.is_set():
            return
        if not response["ok"]:
            self._record({"status": "unavailable", "observed_at": vclock.now_aware().isoformat(),
                          "requested_at": requested_at, "response": response["result"]})
            return
        if not isinstance(response["result"], dict):
            raise TypeError("A successful minecraft_observe must return structured world evidence.")
        self.accept_observation(response["result"], requested_at=requested_at, regular_due=regular_due)

    def accept_observation(self, evidence: dict[str, JsonValue], *, requested_at: str, regular_due: bool) -> None:
        """Compare every successful sample, then check ordinary eligibility at delivery."""
        if self.stop_event.is_set():
            return
        silent = self.application.clock.monotonic() - self.last_user_at >= self.quiet_seconds
        observed_at = vclock.now_aware().isoformat()
        observation = WorldObservation.model_validate(evidence)
        vitals = self.vitals.observe(observation)
        if not vitals.changed:
            self.vitals = vitals.current
            if not regular_due or self.pending_id is not None or self.pending_vitals is not None:
                return
            if not silent and not (self.last_conditions is not None and self._active_work()):
                return
        conditions = world_conditions(evidence)
        if not vitals.changed and conditions == self.last_conditions and not self.retry_observation:
            return
        previous = self.last_conditions
        correlation = "world-event:" + new_id()
        text = render_world_event(WorldEventRenderInput(observation, conditions, silent, vitals))
        previous_wire = previous.model_dump(mode="json") if previous is not None else None
        alerts: list[JsonValue] = list(vitals.alerts)
        recoveries: list[JsonValue] = list(vitals.recoveries)
        try:
            changes = self.ghost.begin_batch("world-observation:" + correlation, cancel=self.stop_event)
            feature = new_feature(
                self.ghost, text, FeatureType.WorldEvent, source=self.module_id,
                source_kind=SourceKind.Workflow,
                changes=changes,
                metadata={"origin": "minecraft.world", "executed_at": observed_at,
                          "requested_at": requested_at, "user_silent": silent,
                          "evidence": evidence, "previous_conditions": previous_wire,
                          "vitals_alerts": alerts, "vitals_recoveries": recoveries,
                          "correlation_id": correlation, "self_origin": True},
            )
            self.ghost.commit(changes)
        except GhostCancelled:
            if not self.stop_event.is_set():
                raise
            return
        self.last_conditions = conditions
        if vitals.changed:
            self.pending_vitals = PendingVitals(feature.id, correlation, self.vitals)
            self.vitals = vitals.current
        else:
            self.retry_observation = False
            self.pending_id, self.pending_correlation = feature.id, correlation
        self._record({"status": "committed", "observed_at": observed_at, "knoxel_id": feature.id,
                      "vitals_alerts": alerts, "vitals_recoveries": recoveries,
                      "correlation_id": correlation, "conditions": conditions.model_dump(mode="json"), "previous_conditions": previous_wire})
        self.bus.put(new_envelope(self.module_id, "data", "minecraft.world", correlation,
                                  {"knoxel_id": feature.id, "vitals_alert": bool(alerts)}))


__all__ = ["WorldEvents", "world_conditions"]
