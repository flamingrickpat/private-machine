from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime

from pydantic import BaseModel, ConfigDict, JsonValue

from pm import vclock
from workflows.minecraft_body.spatial import Point, WorldPosition


class WorldItem(BaseModel):
    model_config = ConfigDict(extra="ignore")
    name: str
    count: int
    slot: int | None = None
    durability: int | None = None
    max_durability: int | None = None


class WorldCamera(BaseModel):
    model_config = ConfigDict(extra="ignore")
    feet_position: WorldPosition
    block_position: Point
    cardinal: str
    yaw: float
    pitch: float


class CapturedImage(BaseModel):
    frame_id: str
    captured_at: datetime


class ImageObservation(BaseModel):
    """The camera clock belongs to the server. Keep it alongside the image bytes."""

    body_session: str = ""
    image: CapturedImage | None = None
    camera: WorldCamera | None = None

    @property
    def direction(self) -> str:
        return f"{self.camera.cardinal}, pitch {self.camera.pitch:g}°" if self.camera else ""


class WorldPlayer(BaseModel):
    model_config = ConfigDict(extra="ignore")
    health: float
    max_health: float
    food: int
    oxygen: int
    dimension: str
    on_ground: bool
    in_water: bool = False
    in_lava: bool | None = None
    alive: bool | None = None
    life_id: str | int | None = None
    nutrition: JsonValue = None
    sleep: JsonValue = None
    food_level: int | None = None
    biome: str = ""
    time_of_day: int = 0
    is_day: bool = False
    is_raining: bool = False

    def health_reading(self) -> str:
        """Express the server's health points and their equivalent in hearts."""
        return f"{self.health}/{self.max_health} HP ({self.health / 2}/{self.max_health / 2} hearts)"


class NearbyBlock(BaseModel):
    model_config = ConfigDict(extra="ignore")
    block_name: str
    count: int
    nearest: Point
    distance: float


class NearbyEntity(BaseModel):
    model_config = ConfigDict(extra="ignore")
    entity_id: int
    entity_type: str
    username: str | None = None
    dropped_item: WorldItem | None = None
    position: WorldPosition
    distance: float
    health: float | None = None


class InspectedBlock(BaseModel):
    """The exact cell returned by minecraft_inspect_block."""
    position: Point
    block_name: str


class WorldObservation(BaseModel):
    model_config = ConfigDict(extra="ignore")
    camera: WorldCamera
    player: WorldPlayer
    body_session: str = ""
    death_count: int = 0
    held_item: WorldItem | None
    inventory: tuple[WorldItem, ...] = ()
    nearby_blocks: tuple[NearbyBlock, ...] = ()
    nearby_entities: tuple[NearbyEntity, ...] = ()
    warnings: tuple[str, ...] = ()

    def cell_below(self) -> Point:
        feet = self.camera.block_position
        return Point(x=feet.x, y=feet.y - 1, z=feet.z)

    def ground_description(self, inspected: InspectedBlock | None = None) -> str:
        """A nearby sample is ground evidence only when its cell matches exactly."""
        below = self.cell_below()
        name = next((block.block_name for block in self.nearby_blocks if block.nearest == below), None)
        if inspected is not None and inspected.position == below:
            name = inspected.block_name
        if name:
            return f"Block directly below the body cell: {name} at {coordinates(below)}."
        return "The sampled block list does not identify the exact block underfoot."


@dataclass(frozen=True, order=True, slots=True)
class NearbyOrder:
    distance: float
    index: int


def coordinates(point: Point | WorldPosition) -> str:
    return f"({point.x}, {point.y}, {point.z})"


def block_bearing(origin: Point, target: Point) -> str:
    """Compass bearing between block columns. Positive Minecraft Z is south."""
    east = target.x - origin.x
    north = origin.z - target.z
    if east == 0 and north == 0:
        if target.y < origin.y:
            return "directly below the body cell"
        if target.y > origin.y:
            return "directly above the body cell"
        return "at the body cell"
    directions = ("north", "northeast", "east", "southeast", "south", "southwest", "west", "northwest")
    sector = math.floor(math.atan2(east, north) / (math.pi / 4) + 0.5)
    return directions[sector % 8] + " of the body"


def item_text(item: WorldItem) -> str:
    text = f"{item.count} {item.name}"
    if item.slot is not None:
        text += f"; slot {item.slot}"
    if item.durability is not None:
        text += f"; durability {item.durability}/{item.max_durability}"
    return text


class InventoryChange(BaseModel):
    item: str
    before: int
    after: int


class InventoryDelta(BaseModel):
    changes: tuple[InventoryChange, ...] = ()


class BodyAttemptDelta(BaseModel):
    """Compare two measured body states within the same instruction and game session."""

    inventory: InventoryDelta | None
    deaths: int | None

    @classmethod
    def between(cls, initial: WorldObservation | None, final: WorldObservation) -> BodyAttemptDelta:
        if initial is None or not initial.body_session or initial.body_session != final.body_session:
            return cls(inventory=None, deaths=None)
        inventory: InventoryDelta | None = None
        if "inventory" in initial.model_fields_set and "inventory" in final.model_fields_set:
            before: dict[str, int] = {}
            after: dict[str, int] = {}
            for item in initial.inventory:
                before[item.name] = before.get(item.name, 0) + item.count
            for item in final.inventory:
                after[item.name] = after.get(item.name, 0) + item.count
            changes = tuple(InventoryChange(item=name, before=before.get(name, 0), after=after.get(name, 0))
                            for name in sorted(before.keys() | after.keys()) if before.get(name, 0) != after.get(name, 0))
            inventory = InventoryDelta(changes=changes)
        deaths: int | None = None
        if "death_count" in initial.model_fields_set and "death_count" in final.model_fields_set:
            if final.death_count >= initial.death_count:
                deaths = final.death_count - initial.death_count
        return cls(inventory=inventory, deaths=deaths)

    def description(self) -> str:
        if self.inventory is None:
            inventory = "inventory comparison unavailable"
        elif self.inventory.changes:
            inventory = ", ".join(f"{change.item} {change.before} to {change.after}" for change in self.inventory.changes)
        else:
            inventory = "inventory counts unchanged"
        deaths = "death count unavailable" if self.deaths is None else f"death counter increased by {self.deaths}"
        return f"Body observations for this attempt: {inventory}; {deaths}."


class MinedBlock(InspectedBlock):
    """The target cell in a mining return, whether or not the action succeeded."""


class MinecraftToolResult(BaseModel):
    ok: bool
    reason: str | None = None
    block: MinedBlock | None = None
    block_name: str | None = None
    position: WorldPosition | None = None
    final_position: WorldPosition | None = None
    tool_used: str | None = None
    inventory_delta: InventoryDelta | None = None
    placed_count: int | None = None
    dropped: int | None = None

    def facts(self) -> str:
        fields = ["ok=" + str(self.ok)]
        if self.reason:
            fields.append(self.reason)
        if self.block:
            fields.append(self.block.block_name + " at " + coordinates(self.block.position))
        if self.tool_used:
            fields.append("used " + self.tool_used)
        elif self.block and "tool_used" in self.model_fields_set:
            fields.append("no tool equipped")
        if self.block_name and self.position:
            fields.append(self.block_name + " at " + coordinates(self.position))
        if self.final_position:
            fields.append("ended at " + coordinates(self.final_position))
        if self.placed_count is not None:
            fields.append(f"placed {self.placed_count}")
        if self.dropped is not None:
            fields.append(f"dropped {self.dropped}")
        if self.inventory_delta:
            fields.extend(f"inventory {item.item} {item.before} -> {item.after}" for item in self.inventory_delta.changes)
            if not self.inventory_delta.changes and "changes" in self.inventory_delta.model_fields_set:
                fields.append("no inventory change")
        return ", ".join(fields)


def inventory_text(items: tuple[JsonValue, ...]) -> str:
    return "; ".join(item_text(WorldItem.model_validate(item)) for item in items)


def observation_text(value: JsonValue) -> str:
    return render_world_observation(WorldObservation.model_validate(value))


def render_world_observation(observation: WorldObservation, *, include_area_counts: bool = True) -> str:
    """Keep resource totals for planning. Speech needs the nearest measured positions."""
    camera, player = observation.camera, observation.player
    death_count = str(observation.death_count) if "death_count" in observation.model_fields_set else "unavailable"
    inventory = "; ".join(item_text(item) for item in observation.inventory) or "empty"
    if "inventory" not in observation.model_fields_set:
        inventory = "unavailable"
    lines = [f"Body {observation.body_session or 'unavailable'}; deaths {death_count}",
        f"Feet {coordinates(camera.feet_position)}; body cell {coordinates(camera.block_position)}; facing {camera.cardinal}; yaw {camera.yaw}; pitch {camera.pitch}",
        f"Health {player.health_reading()}; food {player.food}/20; oxygen {player.oxygen}/20; foot contact with support={player.on_ground}; in water={player.in_water}",
        f"Dimension {player.dimension}; biome {player.biome}; world time {player.time_of_day}; day={player.is_day}; raining={player.is_raining}",
        "Held: " + (item_text(observation.held_item) if observation.held_item is not None else "empty"),
        "Owned inventory: " + inventory,
        "Foot contact, biome and time of day also apply underground. Nearby blocks and entities can be behind walls."]
    if player.in_lava is not None or player.alive is not None:
        lines.append(f"Alive={player.alive}; in lava={player.in_lava}; life ID={player.life_id}")
    if player.nutrition is not None:
        lines.append("Nutrition: " + foreign_operands_text(player.nutrition))
    if player.sleep is not None:
        lines.append("Sleep: " + foreign_operands_text(player.sleep))
    ranked_blocks = sorted(NearbyOrder(block.distance, index) for index, block in enumerate(observation.nearby_blocks))
    for order in ranked_blocks[:12]:
        block = observation.nearby_blocks[order.index]
        total = f"{block.count} blocks across the sampled area. " if include_area_counts else ""
        lines.append(f"{block.block_name}: {total}Nearest single block at {coordinates(block.nearest)}, "
                     f"{block.distance:.2f} blocks away, "
                     f"{block_bearing(camera.block_position, block.nearest)}.")
    ranked_entities = sorted(NearbyOrder(entity.distance, index) for index, entity in enumerate(observation.nearby_entities))
    for order in ranked_entities[:8]:
        entity = observation.nearby_entities[order.index]
        identity = entity.entity_type
        if identity == "player":
            identity = f"player {entity.username}" if entity.username else "player (username unknown)"
        elif entity.dropped_item is not None:
            identity = f"dropped {item_text(entity.dropped_item)}"
        lines.append(f"Entity {entity.entity_id} {identity}: {coordinates(entity.position)}; distance {entity.distance:.2f}; health {entity.health}")
    if len(ranked_blocks) > 12 or len(ranked_entities) > 8:
        lines.append(f"Other distant observations omitted: {max(0, len(ranked_blocks)-12)} block groups, {max(0, len(ranked_entities)-8)} entities. Original observation remains in its receipt.")
    lines.extend(observation.warnings)
    return "\n".join(lines)


def foreign_operands_text(value: JsonValue, indent: int = 0) -> str:
    if isinstance(value, dict):
        lines: list[str] = []
        for name, operand in value.items():
            rendered = foreign_operands_text(operand, indent + 1)
            lines.append("  " * indent + name + ": " + rendered)
        return "\n".join(lines)
    if isinstance(value, list):
        return "\n".join("  " * indent + f"{index + 1}. " + foreign_operands_text(item, indent + 1)
            for index, item in enumerate(value))
    if value is None:
        return "unspecified"
    return str(value)


def world_result_text(tool: str, result: JsonValue) -> str:
    if tool == "minecraft_observe":
        return observation_text(result)
    return foreign_operands_text(result)


class BodyReading(BaseModel):
    model_config = ConfigDict(frozen=True)
    observed_at: datetime
    observation: WorldObservation
    world_time: datetime | None = None

    @classmethod
    def capture(cls, *, observed_at: datetime, observation: WorldObservation) -> BodyReading:
        """Keep receipt time for diagnostics and freeze the companion's clock at observation."""
        clock = vclock.active()
        return cls(observed_at=observed_at, observation=observation,
                   world_time=clock.utc() if clock is not None else observed_at)

    @property
    def measurement_time(self) -> datetime:
        """Old stop receipts have only the original observation timestamp."""
        return self.world_time if self.world_time is not None else self.observed_at

    def summary(self) -> str:
        world = self.observation
        player = world.player
        if player.alive is False or player.health <= 0:
            return f"Body observed dead at {self.measurement_time.isoformat()}."
        inventory = ", ".join(f"{item.count} {item.name}" for item in world.inventory) or "empty"
        if "inventory" not in world.model_fields_set:
            inventory = "unavailable"
        lines = [f"At {self.measurement_time.isoformat()} the body was alive at {coordinates(world.camera.feet_position)}, "
                 f"health {player.health_reading()}, hunger {player.food}/20, inventory {inventory}."]
        if player.biome:
            lines.append(f"Biome: {player.biome}.")
        if "is_day" in player.model_fields_set:
            lines.append("Daytime in Minecraft." if player.is_day else "Nighttime in Minecraft.")
        if "death_count" in world.model_fields_set:
            lines.append(f"Deaths this body session: {world.death_count}.")
        if "nearby_entities" in world.model_fields_set:
            from collections import Counter
            counts = Counter(entity.entity_type for entity in world.nearby_entities)
            kinds = [f"{count} {kind}" for kind, count in sorted(counts.items())]
            lines.append(f"Nearby entities in this observation: {', '.join(kinds) or 'none'}.")
            if kinds:
                lines.append("Proximity includes entities outside the camera view or behind walls.")
        return " ".join(lines)


class StopObservation(BaseModel):
    run_id: str
    epoch: int
    acknowledged_at: datetime
    uncertain_effects: tuple[str, ...] = ()
    reading: BodyReading
    ground: InspectedBlock | None = None

    def position_correction(self, speech: str) -> str:
        """Check reported coordinates against the settled view of this body."""
        from workflows.minecraft_body.spatial import (
            coordinates_in_answer,
            mentions_coordinates,
        )
        camera = self.reading.observation.camera
        point = camera.feet_position
        if mentions_coordinates(speech) and not coordinates_in_answer(speech, point, camera.block_position):
            return f"Use the confirmed stop position ({point.x}, {point.y}, {point.z}) in X, Y, Z order."
        return ""

    def description(self) -> str:
        """Ground speech in the settled reading, keeping sampled blocks distinct from the view."""
        world = self.reading.observation
        details = [
            f"Stop confirmed. Measured after stopping at {self.reading.measurement_time.isoformat()}.",
            render_world_observation(world, include_area_counts=False),
        ]
        details.append(world.ground_description(self.ground))
        details.append("A nearby block can be beside or below you. Facing and proximity alone do not prove "
                       "what is directly ahead. A cancelled walk may have covered part of the route.")
        details.extend(f"Effect still uncertain: {effect}" for effect in self.uncertain_effects)
        return "\n".join(details)
