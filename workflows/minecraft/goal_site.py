"""Carry a bounded, dated record of the worker's actual site checks alongside its prose.

The handoff already limits the journal to this execution and instruction revision.
Keep the last result at each cell, including an inspection finding air after a
placement. Requested bounds, rejected commands and the worker's narrative never
establish that a particular cell changed.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING

from pydantic import BaseModel

from workflows.minecraft_body.world_text import InspectedBlock

if TYPE_CHECKING:
    from workflows.minecraft.goal_handoff import BodyJournalResult


class PlacementResult(BaseModel):
    placed: tuple[InspectedBlock, ...] = ()


class MiningResult(BaseModel):
    block: InspectedBlock | None = None


@dataclass(frozen=True, slots=True)
class Layer:
    operation: str
    block: str
    y: int


@dataclass(frozen=True, slots=True)
class CellReading:
    block: InspectedBlock
    operation: str
    sequence: int
    timestamp: float


def site_summary(journal: tuple[BodyJournalResult, ...]) -> str:
    """Report only returned cells. Bound prose even when a build placed thousands."""
    cells: dict[str, CellReading] = {}  # pm-lint: allow PM004 -- last successful reading by exact cell coordinates
    for call in journal:
        if not call.ok:
            continue
        blocks: tuple[InspectedBlock, ...]
        if call.tool == "minecraft_inspect_block":
            operation = "saw"
            blocks = (InspectedBlock.model_validate(call.result),)
        elif call.tool == "minecraft_build":
            operation = "placed"
            blocks = PlacementResult.model_validate(call.result).placed
        elif call.tool == "minecraft_mine_block":
            operation = "mined"
            mined = MiningResult.model_validate(call.result).block
            blocks = (mined,) if mined is not None else ()
        else:
            continue
        for block in blocks:
            p = block.position
            key = f"{p.x},{p.y},{p.z}"
            cells.pop(key, None)
            cells[key] = CellReading(block, operation, call.seq, call.time)
    if not cells:
        return ""
    layers: dict[Layer, list[CellReading]] = {}  # pm-lint: allow PM004 -- group readings by layer identity
    for reading in reversed(cells.values()):
        block = reading.block
        layer = Layer(reading.operation, block.block_name, block.position.y)
        layers.setdefault(layer, []).append(reading)
    last = next(reversed(cells.values()))
    at = datetime.fromtimestamp(last.timestamp, UTC).isoformat(timespec="seconds")
    text = (f"Server journal through #{last.sequence} at {at} (host time). "
            "Selected cell results, newest first. Counts within bounds, other cells unverified.")
    for layer, readings in layers.items():
        xs = [item.block.position.x for item in readings]
        zs = [item.block.position.z for item in readings]
        bounds = f"x{min(xs)}..{max(xs)} y{layer.y} z{min(zs)}..{max(zs)}"
        first_seq, last_seq = readings[-1].sequence, readings[0].sequence
        span = str(first_seq) if first_seq == last_seq else f"{first_seq}–{last_seq}"
        line = f" #{span} {layer.operation} {len(readings)} {layer.block} in {bounds}."
        if len(text) + len(line) > 620:
            break
        text += line
    return text
