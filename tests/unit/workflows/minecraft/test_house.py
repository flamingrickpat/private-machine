"""Dry geometry checks for PM's house design compiler, independent of world execution."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal
import unittest

from pydantic import ValidationError

from workflows.minecraft.house import HouseDesign, HouseLayout, house_layout
from workflows.minecraft_body.spatial import Point


@dataclass(frozen=True)
class Block:
    x: int
    y: int
    z: int
    material: str


def inclusive(start: int, end: int) -> range:
    return range(min(start, end), max(start, end) + 1)


def design(width: int = 5, depth: int = 5, height: int = 2,
           entrance: Literal["north", "east", "south", "west"] = "south",
           roof: Literal["flat", "gable"] = "flat", roof_material: str = "oak_planks") -> HouseDesign:
    return HouseDesign(width=width, depth=depth, wall_height=height, entrance=entrance, roof=roof,
                       wall_material="oak_planks", roof_material=roof_material, door_material="oak_door")


class HouseTests(unittest.TestCase):
    def test_optional_layout_estimates_stock_and_renders_absolute_landings(self) -> None:
        overview = house_layout(Point(x=-4, y=70, z=38), 5, 5, 2, "south", "flat")
        self.assertIn("55 oak_planks, 1 oak_door", overview)
        self.assertIn("#####\n#...#\n#...#\n#.+.#\n##D##", overview)
        self.assertIn("3x3 interior", overview)
        self.assertIn("actor_survey(start=(-4, 70, 38), end=(0, 70, 42), height=3)", overview)
        cottage = house_layout(Point(x=-11, y=68, z=7), 7, 7, 3, "north", "gable")
        self.assertIn("70 wall, 49 roof and 18 gable blocks, 137 total", cottage)
        self.assertIn("(-10, 71, 7) to (-6, 71, 7) (gable, 5 blocks)", cottage)
        self.assertIn("height=7", cottage)
        self.assertIn("actor_check_route(first=(-2, 70, 43), second=(-2, 70, 41), round_trip=true)", overview)
        self.assertNotIn("have ", overview)

    def test_south_gable_absolute_schedule(self) -> None:
        cottage = design(5, 7, 3, roof="gable", roof_material="cobblestone")
        plan = cottage.layout(Point(x=-1, y=65, z=-7))
        self.assertEqual(plan.materials()["oak_planks"], 66)  # 58 wall blocks and 8 end caps
        self.assertEqual(plan.materials()["cobblestone"], 35)
        self.assertEqual(plan.inside, Point(x=1, y=65, z=-2))
        self.assertEqual(plan.outside, Point(x=1, y=65, z=0))
        self.assertEqual(plan.door, Point(x=1, y=65, z=-1))
        self.assertIn("fill cobblestone (1, 70, -1) to (1, 70, -7)", plan.instructions())
        self.assertIn("oak_door at (1, 65, -1)", plan.instructions())

    def test_each_facing_and_roof_covers_every_column_and_leaves_clear_space(self) -> None:
        entrances: tuple[Literal["north", "east", "south", "west"], ...] = ("north", "east", "south", "west")
        roofs: tuple[Literal["flat", "gable"], ...] = ("flat", "gable")
        origin = Point(x=11, y=68, z=-41)
        for width, depth, height in ((3, 3, 2), (4, 7, 2), (7, 6, 3), (17, 17, 5)):
            for entrance in entrances:
                for roof in roofs:
                    with self.subTest(width=width, depth=depth, height=height, entrance=entrance, roof=roof):
                        proposal = design(width, depth, height, entrance, roof, "stone")
                        self.check_structure(proposal.layout(origin))

    def check_structure(self, plan: HouseLayout) -> None:
        """Expand the MCP rectangles and compare with independent vertical slices."""
        origin, house = plan.origin, plan.design
        placed: set[Block] = set()
        for fill in plan.fills:
            self.assertLessEqual(fill.volume(), 512)
            for x in inclusive(fill.start.x, fill.end.x):
                for y in inclusive(fill.start.y, fill.end.y):
                    for z in inclusive(fill.start.z, fill.end.z):
                        placed.add(Block(x, y, z, fill.material))
        self.assertEqual(len(placed) + 1, plan.materials().total())
        self.assertEqual(plan.materials()[house.roof_material], house.width * house.depth)

        dx = int(house.entrance == "east") - int(house.entrance == "west")
        dz = int(house.entrance == "south") - int(house.entrance == "north")
        self.assertEqual(plan.inside, Point(x=plan.door.x - dx, y=origin.y, z=plan.door.z - dz))
        self.assertEqual(plan.outside, Point(x=plan.door.x + dx, y=origin.y, z=plan.door.z + dz))
        self.assertFalse(0 <= plan.outside.x - origin.x < house.width and 0 <= plan.outside.z - origin.z < house.depth)
        expected: set[Block] = set()
        for x in range(origin.x, origin.x + house.width):
            for z in range(origin.z, origin.z + house.depth):
                from_side = min(x - origin.x, origin.x + house.width - 1 - x)
                from_end = min(z - origin.z, origin.z + house.depth - 1 - z)
                roof_y = origin.y + house.wall_height
                if house.roof == "gable":
                    roof_y += from_side if dz else from_end
                expected.add(Block(x, roof_y, z, house.roof_material))
                if from_side and from_end:
                    continue
                bottom = origin.y
                if x == plan.door.x and z == plan.door.z:
                    bottom += 2
                for y in range(bottom, roof_y):
                    expected.add(Block(x, y, z, house.wall_material))
        self.assertEqual(placed, expected)

    def test_malformed_dimensions_and_materials_are_rejected(self) -> None:
        with self.assertRaises(ValidationError):
            design(width=2)
        with self.assertRaises(ValidationError):
            design(height=1)
        for name in ("*planks", "air", "water", "sand", "oak_door", "oak_slab", "red_concrete_powder"):
            with self.subTest(name=name), self.assertRaises(ValidationError):
                design(roof_material=name)
