"""Pure evidence rules. The live workflow separately tests movement on Fabric."""
from __future__ import annotations

import math
import unittest

from pydantic import JsonValue, TypeAdapter

from workflows.minecraft.goal_handoff import BodyJournalResult
from workflows.minecraft.traversal import Traversal
from workflows.minecraft_body.spatial import Point, WorldPosition
from workflows.minecraft_body.world_text import WorldCamera, WorldObservation, WorldPlayer


def receipt(seq: int, tool: str, result: str, *, ok: bool = True) -> BodyJournalResult:
    wire: TypeAdapter[JsonValue] = TypeAdapter(JsonValue)
    return BodyJournalResult(seq=seq, session="worker", revision=0, time=seq, tool=tool,
                             ok=ok, arguments=None, result=wire.validate_json(result))


def observe(seq: int, x: float, *, dimension: str = "overworld", body: str = "a",
            deaths: int = 0, health: int = 20) -> BodyJournalResult:
    camera = WorldCamera(feet_position=WorldPosition(x=x, y=68, z=5.5),
                         block_position=Point(x=math.floor(x), y=68, z=5), cardinal="west", yaw=90, pitch=0)
    player = WorldPlayer(health=health, max_health=20, food=20, oxygen=20, dimension=dimension, on_ground=True)
    world = WorldObservation(camera=camera, player=player, body_session=body, death_count=deaths, held_item=None)
    return receipt(seq, "minecraft_observe", world.model_dump_json())  # pm-lint: allow PM007 -- journal wire format


def check(journal: tuple[BodyJournalResult, ...]) -> Traversal:
    return Traversal.from_journal(journal, Point(x=-3, y=68, z=5), Point(x=-1, y=68, z=5))


class TraversalTest(unittest.TestCase):
    def test_return_must_reach_the_original_landing_after_the_last_build(self) -> None:
        visits = (observe(1, -2.5), observe(2, -0.5), observe(3, -1.5))
        proof = check(visits)
        self.assertTrue(proof.verified())
        self.assertFalse(proof.verified(round_trip=True))
        self.assertIn("One way only", proof.feedback())
        self.assertIn("unconfirmed", proof.feedback(round_trip=True))
        complete = visits + (observe(4, -2.5),)
        self.assertTrue(check(complete).verified(round_trip=True))
        self.assertIn("in #4", check(complete).feedback(round_trip=True))
        self.assertFalse(check(complete + (receipt(5, "minecraft_build", "{}"),)).verified(round_trip=True))

    def test_exact_feet_cells_in_order_with_open_door_and_negative_coordinates(self) -> None:
        journal = (
            observe(1, -0.5),
            receipt(2, "minecraft_build", '{"placed_count":18}'),
            receipt(3, "minecraft_use_block", '{"action":"door_opened"}'),
            receipt(4, "minecraft_walk_to_exact", '{"final_position":{"x":-2.5,"y":68,"z":5.5}}'),
            receipt(5, "minecraft_fine_control", '{"pose_after":{"x":-0.8,"y":68,"z":5.2}}'),
            receipt(6, "minecraft_use_block", '{"action":"door_closed"}'),
        )
        self.assertFalse(check(journal[:4]).verified())
        proof = check(journal)
        self.assertTrue(proof.verified())
        self.assertEqual(proof.first_seq, 4)
        self.assertEqual(proof.second_seq, 5)
        encoded = proof.model_dump_json()  # pm-lint: allow PM007 -- test persisted evidence round trip
        self.assertEqual(proof, Traversal.model_validate_json(encoded))

    def test_nearby_or_requested_cells_are_not_visits(self) -> None:
        journal = (
            observe(1, -0.5),
            receipt(2, "minecraft_walk_to_visible", '{"status":"reached","requested":{"x":-3,"y":68,"z":5},'
                    '"final_position":{"x":-1.6,"y":68,"z":5.2}}'),
            receipt(3, "minecraft_walk_to_exact", '{"status":"no_path","requested":{"x":-3,"y":68,"z":5}}', ok=False),
            receipt(4, "minecraft_fine_control", '{"pose_after":{"x":-2.4,"y":69,"z":5.2}}'),
            observe(5, -0.7),
        )
        proof = check(journal)
        self.assertFalse(proof.verified())
        self.assertIsNone(proof.first_seq)
        self.assertIn("(-3, 68, 5), then (-1, 68, 5)", proof.feedback())

    def test_new_work_invalidates_visits_even_after_a_partial_build(self) -> None:
        visits = (observe(1, -2.5), observe(2, -0.5))
        self.assertTrue(check(visits).verified())
        for action in (receipt(3, "minecraft_build", '{"placed_count":1}', ok=False),
                       receipt(3, "minecraft_mine_block", '{"block":{"block_name":"oak_planks"}}')):
            proof = check(visits + (action, observe(4, -0.5)))
            self.assertFalse(proof.verified())
            self.assertEqual(proof.reset_at, 3)
            self.assertTrue(check(visits + (action, observe(4, -2.5), observe(5, -0.5))).verified())

    def test_visits_cannot_span_a_death_body_or_dimension_change(self) -> None:
        for changed in (observe(2, -0.5, deaths=1), observe(2, -0.5, health=0),
                        observe(2, -0.5, body="b"), observe(2, -0.5, dimension="the_nether")):
            proof = check((observe(1, -2.5), changed))
            self.assertFalse(proof.verified())
            self.assertIsNone(proof.first_seq)

    def test_unscoped_walks_do_not_establish_a_dimension(self) -> None:
        move = receipt(2, "minecraft_walk_to_exact", '{"final_position":{"x":-2.5,"y":68,"z":5.5}}')
        self.assertFalse(check((move, observe(3, -0.5))).verified())
        self.assertFalse(check((observe(1, -0.5, dimension="the_end"), move, observe(3, -0.5))).verified())

    def test_respawn_or_replaced_instruction_cannot_supply_an_exit(self) -> None:
        first = observe(1, -2.5)
        exit_walk = receipt(3, "minecraft_walk_to_exact", '{"final_position":{"x":-0.5,"y":68,"z":5.5}}')
        death = receipt(2, "minecraft_info", '{"death_count":1}')
        self.assertFalse(check((first, death, exit_walk)).verified())
        second = observe(2, -0.5)
        second.revision = 1
        self.assertFalse(check((first, second)).verified())
        second.revision = 0
        second.session = "replacement"
        self.assertFalse(check((first, second)).verified())

    def test_latest_dimension_supplies_the_route_and_context(self) -> None:
        proof = check((observe(1, -2.5), observe(2, -0.5, dimension="the_end"),
                       observe(3, -2.5, dimension="the_end"), observe(4, -0.5, dimension="the_end")))
        self.assertTrue(proof.verified())
        self.assertEqual(proof.first_seq, 3)
        self.assertIn("the_end", proof.feedback())
        self.assertIn("minecraft_observe", check(()).feedback())
