"""Check ordered visits using the actual feet cells recorded by one body worker.

Movement can stop short of a target. Measured feet establish which endpoints
were visited, but cannot reveal every intervening cell or prove a unique path.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Self

from pydantic import BaseModel

from workflows.minecraft.goal_handoff import BodyJournalResult
from workflows.minecraft_body.call_outcomes import WALK_TOOLS
from workflows.minecraft_body.gateway import BodyGateway
from workflows.minecraft_body.journal import read_actor_journal
from workflows.minecraft_body.spatial import Point, WorldPosition
from workflows.minecraft_body.world_text import WorldObservation, coordinates

# Even an incomplete build or dig can change a route.
STRUCTURAL_ACTIONS = frozenset({
    "minecraft_build", "minecraft_fill_from_inventory", "minecraft_pillar_up",
    "minecraft_mine_block", "minecraft_mine_vein", "minecraft_staircase_down",
    "minecraft_harvest_tree",
})


class Movement(BaseModel):
    """Only the walk endpoint or the final pose of a control pulse."""

    final_position: WorldPosition | None = None
    pose_after: WorldPosition | None = None


class BodyInfo(BaseModel):
    """minecraft_info can expose a respawn between two position reads."""

    death_count: int


class Traversal(BaseModel):
    """Journal sequence numbers for the ordered visits to two route endpoints."""

    first: Point
    second: Point
    dimension: str | None = None
    reset_at: int | None = None
    first_seq: int | None = None
    second_seq: int | None = None
    return_seq: int | None = None
    last_cell: Point | None = None

    @classmethod
    def from_journal(cls, journal: tuple[BodyJournalResult, ...], first: Point,
                     second: Point) -> Self:
        """Track the current instruction and life. Walk results inherit the observed dimension."""
        proof = cls(first=first, second=second)
        live: WorldObservation | None = None
        for call in journal:
            if call.revision != journal[-1].revision or call.session != journal[-1].session:
                continue
            if call.tool == "minecraft_info" and call.ok and live is not None:
                if BodyInfo.model_validate(call.result).death_count != live.death_count:
                    proof.reset(call.seq)
                    proof.dimension = None
                    live = None
                continue
            if call.tool in STRUCTURAL_ACTIONS:
                proof.reset(call.seq)
                if call.tool == "minecraft_staircase_down":
                    # The staircase can report a death during the descent.
                    proof.dimension = None
                    live = None
                continue
            feet: WorldPosition | None
            if call.tool == "minecraft_observe" and call.ok:
                world = WorldObservation.model_validate(call.result)
                player = world.player
                dimension = player.dimension.removeprefix("minecraft:")
                if player.health <= 0 or player.alive is False:
                    proof.reset(call.seq)
                    proof.dimension = None
                    live = None
                    continue
                if live is not None and (
                    dimension != proof.dimension or live.body_session != world.body_session
                    or live.death_count != world.death_count or live.player.life_id != player.life_id
                ):
                    proof.reset(call.seq)
                proof.dimension = dimension
                live = world
                feet = world.camera.feet_position
            elif live is not None and call.tool in WALK_TOOLS:
                feet = Movement.model_validate(call.result).final_position
            elif live is not None and call.tool == "minecraft_fine_control":
                feet = Movement.model_validate(call.result).pose_after
            else:
                continue
            if feet is None:
                continue
            proof.last_cell = Point(x=math.floor(feet.x), y=math.floor(feet.y), z=math.floor(feet.z))
            if proof.last_cell == first and proof.first_seq is None:
                proof.first_seq = call.seq
            elif proof.last_cell == second and proof.first_seq is not None and proof.second_seq is None:
                proof.second_seq = call.seq
            elif proof.last_cell == first and proof.second_seq is not None and proof.return_seq is None:
                proof.return_seq = call.seq
        return proof

    def reset(self, sequence: int) -> None:
        """Discard proof from before a possible edit, respawn or world change."""
        self.reset_at = sequence
        self.first_seq = self.second_seq = self.return_seq = None
        self.last_cell = None

    def verified(self, round_trip: bool = False) -> bool:
        return (self.dimension is not None and self.first != self.second and self.first_seq is not None
                and self.second_seq is not None and self.first_seq < self.second_seq
                and (not round_trip or self.return_seq is not None and self.return_seq > self.second_seq))

    def feedback(self, round_trip: bool = False) -> str:
        if self.first == self.second:
            return "Choose two distinct feet cells in travel order."
        if self.dimension is None:
            return "Use minecraft_observe to establish the current position and dimension before checking a route."
        if self.verified():
            visits = (f"Feet in {self.dimension} at {coordinates(self.first)} in #{self.first_seq}, "
                      f"then {coordinates(self.second)} in #{self.second_seq}. ")
            if self.return_seq is not None:
                return visits + f"Back at {coordinates(self.first)} in #{self.return_seq}. Round trip recorded. Intermediate path unknown."
            missing = "Round trip unconfirmed. " if round_trip else ""
            return (visits + missing + f"One way only. No return to {coordinates(self.first)} recorded. "
                    "A threshold does not count as a landing. Intermediate path unknown.")
        target = coordinates(self.second)
        if self.first_seq is None:
            target = f"{coordinates(self.first)}, then {target}"
        last = f"Last measured feet cell {coordinates(self.last_cell)}. " if self.last_cell else ""
        return (f"Route unconfirmed in {self.dimension}. {last}Missing feet at {target}. "
                "If the task calls for travel, check support and clearance, then use minecraft_walk_to_exact "
                "and confirm the actual feet cell with minecraft_observe.")


@dataclass(frozen=True, slots=True)
class RouteCheck:
    """Optional read-only MCP tool for the active body operator."""

    gateway: BodyGateway

    def check(self, first: Point, second: Point, round_trip: bool = False) -> str:
        """Check recorded visits to two feet cells in order after the last build or dig.

        Set round_trip=true to require first, second, then first again. Use
        landing cells beyond a doorway or on opposite banks of a bridge.
        This reads recent journal evidence without moving or testing a path.
        """
        gateway = self.gateway
        runtime = gateway.runtime
        runtime.check_cancelled()
        leases = gateway.transport.leases
        with leases.command(gateway.endpoint, runtime.stop_event):
            token = gateway.token
            if token is None or token.owner != gateway.owner or gateway.closed:
                return "No active body session for route evidence."
            leases.validate(gateway.endpoint, token)
            revision = runtime.instructions()["revision"]
            if revision != gateway.revision:
                return "The instruction changed. Read actor_instructions before checking a route."
            history = read_actor_journal(Path(gateway.journal_source))
            journal = tuple(BodyJournalResult.model_validate(row) for row in history
                            if row["event"] == "result" and row["session"] == token.session and row["epoch"] == token.epoch
                            and row["revision"] == revision)
        return Traversal.from_journal(journal, first, second).feedback(round_trip)
