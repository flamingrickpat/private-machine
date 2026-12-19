"""Page the accepted public dialogue and inspect the workspace recorded at a message's tick.

Pages use record IDs as cursors within story-time order. Identical world timestamps and
interleaved ticks therefore keep the order of the stored transcript. A refreshed page
can include the whole open window so a branch change also removes superseded messages.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import sqlite3
from typing import Literal

from pydantic import BaseModel, TypeAdapter

from pm.memory.store import DialogueTurn
from pm.records.cycle_records import ActionDispatchRef
from pm.records.global_workspace import CodeletRunRef, GwtTurnRecord


@dataclass(frozen=True, slots=True)
class ChatQuery:
    entity: str
    search: str
    before: int
    from_record: int
    revision: str


class ChatPage(BaseModel):
    companion: str
    speakers: list[str]
    revision: str
    rows: list[DialogueTurn]
    total: int
    has_older: bool
    reset: bool


class ChatUnchanged(BaseModel):
    unchanged: bool = True


@dataclass(slots=True)
class ChatHistory:
    turns: list[DialogueTurn]
    speakers: list[str]
    revision: str

    @classmethod
    def from_turns(cls, turns: list[DialogueTurn]) -> ChatHistory:
        speakers = sorted({turn["speaker"] for turn in turns}, key=str.casefold)
        digest = sha256(TypeAdapter(list[DialogueTurn]).dump_json(turns)).hexdigest()
        return cls(turns, speakers, digest)

    def page(self, query: ChatQuery, companion: str) -> ChatPage | ChatUnchanged:
        if self.revision == query.revision:
            return ChatUnchanged()
        needle = query.search.strip().casefold()
        matches: list[DialogueTurn] = []
        cursor = query.before or query.from_record
        cursor_index: int | None = None
        for turn in self.turns:
            if query.entity and turn["speaker"] not in (query.entity, companion):
                continue
            if needle and needle not in (turn["speaker"] + " " + turn["text"]).casefold():
                continue
            if turn["id"] == cursor:
                cursor_index = len(matches)
            matches.append(turn)

        end = cursor_index if query.before and cursor_index is not None else len(matches)
        start = cursor_index if query.from_record and cursor_index is not None else max(0, end - 40)
        return ChatPage(companion=companion, speakers=self.speakers, revision=self.revision,
                        rows=matches[start:end], total=len(matches), has_older=start > 0,
                        reset=bool(cursor) and cursor_index is None)


class ChatEvidenceRecord(BaseModel):
    id: int
    group: Literal["appraisal", "percept", "decision"]
    label: str
    text: str


class ChatCycleEvidence(BaseModel):
    tick: int
    slot: str
    summary: str
    records: list[ChatEvidenceRecord]
    codelets: list[CodeletRunRef]


class ChatEvidence(BaseModel):
    record_id: int
    recorded_tick: int | None
    cycle: ChatCycleEvidence | None


def read_chat_evidence(db: sqlite3.Connection, record_id: int, accepted: set[int],
                       accepted_ticks: set[int]) -> ChatEvidence:
    """Only show evidence from this message's recorded tick, never a nearby inferred cycle."""
    row = db.execute("""SELECT payload ->> '$.data.tick_id' FROM knoxels WHERE id=? AND
        subtype='Dialogue' AND payload ->> '$.data.interlocus'=1 AND payload ->> '$.__type__'='Feature'""",
        (record_id,)).fetchone()
    if row is None or record_id not in accepted:
        raise KeyError(f"Public dialogue record {record_id} is absent from the accepted conversation")
    tick, = row
    result = ChatEvidence(record_id=record_id, recorded_tick=tick, cycle=None)
    if tick not in accepted_ticks:
        return result
    stored = db.execute("""SELECT w.payload,c.payload -> '$.dispatches' FROM workspace w
        LEFT JOIN cycles c ON c.tick=w.tick WHERE w.tick=?""", (tick,)).fetchone()
    if stored is None:
        return result
    turn = GwtTurnRecord.model_validate_json(stored[0])
    dispatches = TypeAdapter(list[ActionDispatchRef]).validate_json(stored[1]) if stored[1] else []
    routes: dict[int, str] = {}  # pm-lint: allow PM004 -- workflow that received each dispatched action ID
    for dispatch in dispatches:
        if dispatch.action_id is not None:
            routes[dispatch.action_id] = dispatch.workflow
    causal = set(turn.trace.causal_percept_ids)
    # Keep historical members of this broadcast even if they were superseded later.
    # Only describe records created at this tick as its appraisal, percepts, or decisions.
    members = TypeAdapter(list[int]).dump_json(sorted(set(turn.knoxel_ids).union(routes.keys()))).decode()
    rows = db.execute("""SELECT id,payload ->> '$.__type__',feature_subtype,
        payload ->> '$.data.codelet_name',payload ->> '$.data.content',payload ->> '$.data.status'
        FROM knoxels WHERE id IN (SELECT value FROM json_each(?))
        AND payload ->> '$.data.tick_id'=? ORDER BY id""", (members, tick))
    records: list[ChatEvidenceRecord] = []
    for key, kind, subtype, codelet, content, status in rows:
        group: Literal["appraisal", "percept", "decision"]
        if subtype == "appraisal":
            group = "appraisal"
            label = "Private appraisal"
        elif kind == "CodeletPercept":
            group = "percept"
            prefix = "Percept in workspace" if key in causal else "Codelet percept"
            label = f"{prefix} · {codelet}" if codelet else prefix
        elif key == turn.decision_id:
            group = "decision"
            label = "Decision"
        elif key in routes:
            group = "decision"
            label = f"Routed action · {routes[key]}"
        elif kind == "ActionSchemaKnoxel":
            group = "decision"
            label = f"Action schema · {status}" if status else "Action schema"
        else:
            continue
        records.append(ChatEvidenceRecord(id=key, group=group, label=label, text=content))
    result.cycle = ChatCycleEvidence(tick=tick, slot=turn.slot_id, summary=turn.summary,
                                     records=records, codelets=turn.trace.codelet_runs)
    return result
