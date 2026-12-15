"""OWNER CONTRACT: STORY WRITER WIRE ROLES

Every entity's actual spoken words, including the partner's current input, belong in
assistant turns. The writer learns its prose from this lane. All private state,
memories, timestamps and director's notes belong in user turns. Use the first
user turn for stable character material. From there, alternate roles whenever
the chronological stream changes between speech and features. Generation
starts after the final private direction. This contract also applies to every
retry and replay, independent of the selected prompt recipe.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime, date
from typing import Literal, Sequence, TypedDict

from pm.context_render.turns import Role, Turn
from pm.memory.retrieval import utc_time
from workflows.public_speech.public_context import DialogueTurn

_UNDATED = datetime.min.replace(tzinfo=UTC)


@dataclass(frozen=True)
class DialogueLine:
    """One rendered dialogue line with its world time and record id."""

    timestamp: datetime | None
    record_id: int
    speaker: str
    text: str
    current: bool = False
    listener: str = ""


@dataclass(frozen=True)
class ArtifactLine:
    """One derived memory line with its world time, lane, and record id."""

    timestamp: datetime | None
    record_id: int
    lane: str
    text: str


@dataclass(frozen=True, slots=True)
class StoryItem:
    """One prompt item before, at, or after the accepted main snapshot."""

    role: Role
    timestamp: datetime | None
    record_id: int
    text: str
    section: Literal[0, 1, 2]


@dataclass(order=True, frozen=True, slots=True)
class StorySequencePosition:
    section: int
    timestamp_missing: bool
    timestamp: datetime
    record_id: int
    position: int
    item: StoryItem = field(compare=False)


@dataclass(slots=True)
class StoryBlock:
    """Adjacent story lines sharing one chat role."""

    role: Role
    lines: list[str]


class DialogueTemplates(TypedDict, total=False):
    """Optional speech, thought, and day templates from a workflow prompt file."""

    speaker_line: str
    thought_line: str
    day_marker: str
    dialogue_layout: Literal["shared_transcript", "speaker_turns"]


def dialogue_lines(turns: Sequence[DialogueTurn], *, current: bool = False) -> list[DialogueLine]:
    """Keep the attributed, verbatim content of each spoken entity turn."""
    lines: list[DialogueLine] = []
    for turn in turns:
        if turn.kind != "speech":
            raise ValueError(f"Only actual speech belongs in the Story transcript: {turn.kind}")
        timestamp = utc_time(turn.timestamp) if turn.timestamp else None
        lines.append(DialogueLine(timestamp, turn.knoxel_id or 0, turn.speaker, turn.text,
                                  current=current))
    return lines


def after_guidance(record_id: int, frontier: int | None, later_ids: frozenset[int] | None) -> bool:
    """Use the frozen commit boundary. Only legacy packets lack membership information."""
    if later_ids is not None:
        return record_id in later_ids
    return frontier is not None and record_id > frontier


def render_interleaved_story(
    *,
    system_text: str,
    opening_text: str,
    dialogue: Sequence[DialogueLine],
    artifacts: Sequence[ArtifactLine],
    directive_text: str,
    guidance_frontier: int | None = None,
    later_ids: frozenset[int] | None = None,
) -> list[Turn]:
    """Render the opening, time-ordered stream, and current private direction."""
    if not directive_text.strip():
        raise ValueError("The final Story direction must not be empty.")

    # Source identity anchors the main frame even when an imported record has
    # an old world timestamp. Time alone cannot decide which view saw a line.
    items: list[StoryItem] = []
    for line in dialogue:
        section: Literal[0, 1, 2] = 0
        if after_guidance(line.record_id, guidance_frontier, later_ids):
            section = 2
        # Undated speech from older captures precedes dated events. A current
        # stimulus without a recorded clock follows the rest of that section.
        stamp = line.timestamp if line.timestamp is not None or line.current else _UNDATED
        spoken = f'{line.speaker} says: "{line.text}"'
        if line.listener:
            spoken = f'{line.speaker} to {line.listener}: "{line.text}"'
        items.append(StoryItem(Role.Assistant, stamp, line.record_id, spoken, section))
    for line in artifacts:
        section = 0
        if guidance_frontier is not None:
            if line.lane == "main_guidance":
                section = 1
            elif after_guidance(line.record_id, guidance_frontier, later_ids):
                section = 2
        items.append(StoryItem(Role.User, line.timestamp, line.record_id, line.text, section))
    ordered = [StorySequencePosition(item.section, item.timestamp is None, utc_time(item.timestamp) if item.timestamp else _UNDATED,
                 item.record_id, index, item) for index, item in enumerate(items)]
    ordered.sort()
    items = [position.item for position in ordered]

    blocks: list[StoryBlock] = []
    day: date | None = None
    for item in items:
        if item.timestamp is not None and item.timestamp != _UNDATED and item.timestamp.date() != day:
            day = item.timestamp.date()
            marker = f"*({day.day} {day.strftime('%B %Y')})*"
            if blocks and blocks[-1].role is Role.User:
                blocks[-1].lines.append(marker)
            else:
                blocks.append(StoryBlock(Role.User, [marker]))
        if blocks and blocks[-1].role is item.role:
            blocks[-1].lines.append(item.text)
        else:
            blocks.append(StoryBlock(item.role, [item.text]))
    if blocks and blocks[-1].role is Role.User:
        blocks[-1].lines.append(directive_text)
    else:
        blocks.append(StoryBlock(Role.User, [directive_text]))
    turns = [Turn(Role.System, system_text), Turn(Role.User, opening_text)]
    for block in blocks:
        turns.append(Turn(block.role, "\n".join(block.lines)))

    return turns


__all__ = [
    "ArtifactLine",
    "DialogueLine",
    "dialogue_lines",
    "render_interleaved_story",
]
