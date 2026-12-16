"""Optional rectangle calculator for a Minecraft worker considering a house.

The operator supplies all measurements and materials. The calculator neither
reads the world nor performs, records or verifies any action.
"""
from __future__ import annotations

from collections import Counter
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from workflows.minecraft_body.spatial import Point
from workflows.minecraft_body.world_text import coordinates

Entrance = Literal["north", "east", "south", "west"]
Roof = Literal["flat", "gable"]
Door = Literal["oak_door", "spruce_door", "birch_door", "jungle_door", "acacia_door",
               "dark_oak_door", "mangrove_door", "crimson_door", "warped_door"]


class HouseFill(BaseModel):
    """One solid cuboid for minecraft_build(shape="fill") in absolute coordinates."""

    part: Literal["wall", "roof", "gable"]
    material: str
    start: Point
    end: Point

    def volume(self) -> int:
        width = abs(self.end.x - self.start.x) + 1
        depth = abs(self.end.z - self.start.z) + 1
        return width * depth * (self.end.y - self.start.y + 1)


class HouseDesign(BaseModel):
    """Dimensions and palette for a rectangular room on existing ground."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    width: int = Field(ge=3, le=17, description="Outer size along X, including walls. Allow space for furnishings.")
    depth: int = Field(ge=3, le=17, description="Outer size along Z, including walls.")
    wall_height: int = Field(ge=2, le=5, description="Clear height inside, excluding floor and roof.")
    entrance: Entrance = Field(description="Wall with a centered door.")
    roof: Roof = Field(description="A gable has a stepped ridge running back from the entrance.")
    wall_material: str = Field(pattern=r"^[a-z][a-z0-9_]*$", description="Exact solid block name, e.g. oak_planks.")
    roof_material: str = Field(pattern=r"^[a-z][a-z0-9_]*$", description="Exact self-supporting full block, e.g. cobblestone.")
    door_material: Door

    @field_validator("wall_material", "roof_material")
    @classmethod
    def structural_material(cls, name: str) -> str:
        """Reject obvious gaps and falling blocks. The live catalogue settles availability."""
        unsuitable = {"air", "cave_air", "void_air", "water", "lava", "sand", "red_sand", "gravel", "torch"}
        partial_or_falling = ("_door", "_bed", "_concrete_powder", "_stairs", "_slab", "_fence", "_pane")
        if name in unsuitable or name.endswith(partial_or_falling):
            raise ValueError(f"{name} cannot serve as a self-supporting full block.")
        return name

    def _point(self, origin: Point, across: int, rise: int, inward: int) -> Point:
        """Map a cell in a vertical cross-section to the chosen wall and world axes."""
        if self.entrance in ("north", "south"):
            x = across
            z = inward if self.entrance == "north" else self.depth - 1 - inward
        else:
            x = inward if self.entrance == "west" else self.width - 1 - inward
            z = across
        return Point(x=origin.x + x, y=origin.y + rise, z=origin.z + z)

    def _fill(self, part: Literal["wall", "roof", "gable"], origin: Point,
              left: int, bottom: int, front: int, right: int, top: int, back: int) -> HouseFill:
        """The MCP accepts corners in either horizontal order. Gable end infill uses wall stock."""
        return HouseFill(part=part, material=self.roof_material if part == "roof" else self.wall_material,
                         start=self._point(origin, left, bottom, front), end=self._point(origin, right, top, back))

    def layout(self, origin: Point) -> HouseLayout:
        """Anchor the northwest corner at feet level. Every structural cell belongs to one fill."""
        along_z = self.entrance in ("north", "south")
        right = (self.width if along_z else self.depth) - 1
        back = (self.depth if along_z else self.width) - 1
        middle = right // 2
        top = self.wall_height - 1
        fills = [
            self._fill("wall", origin, 0, 0, 0, middle - 1, top, 0),
            self._fill("wall", origin, middle + 1, 0, 0, right, top, 0),
            self._fill("wall", origin, 0, 0, back, right, top, back),
            self._fill("wall", origin, 0, 0, 1, 0, top, back - 1),
            self._fill("wall", origin, right, 0, 1, right, top, back - 1),
        ]
        if top >= 2:
            fills.append(self._fill("wall", origin, middle, 2, 0, middle, top, 0))
        if self.roof == "flat":
            fills.append(self._fill("roof", origin, 0, top + 1, 0, right, top + 1, back))
        else:
            # Each step moves both eaves one column inward. Even spans end in a double ridge.
            for left in range(middle + 1):
                level = self.wall_height + left
                edge = right - left
                if edge - left <= 1:
                    fills.append(self._fill("roof", origin, left, level, 0, edge, level, back))
                    break
                for side in (left, edge):
                    fills.append(self._fill("roof", origin, side, level, 0, side, level, back))
                for end in (0, back):
                    fills.append(self._fill("gable", origin, left + 1, level, end, edge - 1, level, end))
        return HouseLayout(design=self, origin=origin, fills=tuple(fills), door=self._point(origin, middle, 0, 0),
                           inside=self._point(origin, middle, 0, 1), outside=self._point(origin, middle, 0, -1))


class HouseLayout(BaseModel):
    """A site-specific construction schedule, grounded at the northwest feet-level cell."""

    design: HouseDesign
    origin: Point
    inside: Point
    outside: Point
    door: Point
    fills: tuple[HouseFill, ...]

    def materials(self) -> Counter[str]:
        """Count a native two-block door once. Merge wall and roof stock when they match."""
        needs: Counter[str] = Counter()
        for fill in self.fills:
            needs[fill.material] += fill.volume()
        needs[self.design.door_material] += 1
        return needs

    def instructions(self) -> str:
        """Give pm-coder exact inclusive corners. The session owns all placement decisions."""
        design = self.design
        end = Point(x=self.origin.x + design.width - 1, y=self.origin.y, z=self.origin.z + design.depth - 1)
        rows = [
            f"Estimate only. {design.width}x{design.depth} outer footprint, "
            f"{design.width - 2}x{design.depth - 2} interior, {design.wall_height} clear height, "
            f"{design.roof} roof within footprint, {design.entrance} door.",
            "North up, east right. # wall, D door, + clear landing, . free interior.",
        ]
        for z in range(self.origin.z, end.z + 1):
            floor = list("#" * design.width)
            if self.origin.z < z < end.z:
                floor[1:-1] = "." * (design.width - 2)
            if z == self.door.z:
                floor[self.door.x - self.origin.x] = "D"
            if z == self.inside.z:
                floor[self.inside.x - self.origin.x] = "+"
            rows.append("".join(floor))
        rows.append("Estimated finished items on existing dry ground, excluding furnishings and crafting ingredients.")
        rows.append(", ".join(f"{count} {material}" for material, count in self.materials().items()))
        rows.extend((
            f"Check footing at Y={self.origin.y - 1} and obstructions with actor_survey("
            f"start={coordinates(self.origin)}, end={coordinates(end)}, "
            f"height={max(fill.end.y for fill in self.fills) - self.origin.y + 1}), inclusive NW and SE feet cells.",
            "Inspect approach and overhead clearance. Stand clear. Preserve homes, farms and paths.",
            "Suggested minecraft_build shapes with inclusive absolute start and end, no ref. Check each result.",
        ))
        totals: Counter[str] = Counter()
        for index, fill in enumerate(self.fills, start=1):
            totals[fill.part] += fill.volume()
            rows.append(f"{index}. fill {fill.material} {coordinates(fill.start)} to {coordinates(fill.end)} "
                        f"({fill.part}, {fill.volume()} blocks)")
        rows.append(f"Count all {len(self.fills)} fills before fitting the door. Expected {totals['wall']} wall, "
                    f"{totals['roof']} roof and {totals['gable']} gable blocks, {totals.total()} total.")
        if totals["gable"]:
            rows.append("Check both triangular ends, including the long first row just above the walls. "
                        "A ridge alone leaves gaps. Compare placed counts with the estimate. Repair missed strips.")
        rows.extend((
            f"Face the doorway from {coordinates(self.outside)}. Build one column of {design.door_material} "
            f"at {coordinates(self.door)} with start only. Inspect both halves.",
            "Keep both landings clear. Open with minecraft_use_block. Walk inside and back out, then use "
            f"actor_check_route(first={coordinates(self.outside)}, second={coordinates(self.inside)}, round_trip=true) "
            "to check all three visits. Close the door.",
        ))
        return "\n".join(rows)


def house_layout(origin: Point, width: int, depth: int, wall_height: int, entrance: Entrance,
                 roof: Roof, wall_material: str = "oak_planks", roof_material: str = "oak_planks",
                 door_material: Door = "oak_door") -> str:
    """Optional sketch, material estimate and absolute build calls from your inputs. No world reads or changes.

    Use the northwest feet cell (minimum X and Z, ground at Y-1), outer width X and depth Z
    of 3..17 blocks, clear wall height 2..5 and exact material names.
    """
    design = HouseDesign(width=width, depth=depth, wall_height=wall_height, entrance=entrance, roof=roof,
                         wall_material=wall_material, roof_material=roof_material, door_material=door_material)
    return design.layout(origin).instructions()
