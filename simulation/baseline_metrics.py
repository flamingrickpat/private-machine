"""Measure visible waiting time and provider-reported usage from saved run receipts."""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime
import math
from pathlib import Path
import sqlite3

from pydantic import BaseModel
from pm.records.cognition_profile import ProfileEvent, SpanKind


class PublicEvent(BaseModel):
    kind: str
    target: str = ""
    source: str = ""
    wall_at: datetime | None = None


class ConversationReceipt(BaseModel):
    timeline: list[PublicEvent]
    created_at: datetime | None = None


class EndpointReceipt(BaseModel):
    pid: int


class ProviderUsage(BaseModel):
    cost: float | None = None


class UsageReceipt(BaseModel):
    call_id: str
    event: str
    usage: ProviderUsage | None = None


class BaselineMetrics(BaseModel):
    """A wait starts with the first actor input since that participant last spoke."""

    visible_exchanges: int
    pending_participants: int
    untimed_public_events: int
    p95_wait_seconds: float | None
    worst_wait_seconds: float | None
    participant_model_calls: int
    participant_calls_without_cost: int
    reported_participant_cost_usd: float
    minecraft_tool_results: int
    minecraft_tool_failures: int
    minecraft_open_spans: int
    p95_minecraft_tool_seconds: float | None
    worst_minecraft_tool_seconds: float | None


def minecraft_spans(home: Path, pid: int, since: str) -> Iterator[ProfileEvent]:
    """Read the process that served this participant. Archived attempts have per-PID streams."""
    database = home / "ghost.db"
    if database.is_file():
        with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            has_spans = db.execute("SELECT 1 FROM sqlite_master WHERE name='cognition_spans'").fetchone()
            if has_spans:
                rows = db.execute("""SELECT started,ended FROM cognition_spans WHERE process_id=?
                    AND started ->> '$.wall_at' >= ? AND started ->> '$.evidence.kind'='minecraft'""", (pid,since))
                for start,end in rows:
                    yield ProfileEvent.model_validate_json(start)
                    if end is not None:
                        yield ProfileEvent.model_validate_json(end)
    trace = home / "runtime/profile" / f"spans-{pid}.jsonl"
    if trace.is_file():
        with trace.open("rb") as stream:
            for line in stream:
                if not line.endswith(b"\n"):
                    break
                span = ProfileEvent.model_validate_json(line)
                if span.evidence.kind == SpanKind.Minecraft:
                    yield span


@dataclass(frozen=True, slots=True)
class CallCost:
    call_id: str
    reported_usd: float | None


def ghost_call_costs(home: Path, pid: int, since: str) -> Iterator[CallCost]:
    """Attribute ghost receipts to this run's process, including older calls with a recorded workflow owner."""
    database = home / "ghost.db"
    if not database.is_file():
        return
    with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        tables = {name for name, in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if "model_call_instances" not in tables:
            return
        columns = {name for name, in db.execute("SELECT name FROM pragma_table_info('model_call_instances')")}
        process = "i.process_id" if "process_id" in columns else "NULL"
        ownership = f"{process}=?1"
        if "cognition_spans" in tables:
            ownership += f""" OR ({process} IS NULL AND i.invocation != '' AND i.invocation IN (
                SELECT started ->> '$.invocation_id' FROM cognition_spans WHERE process_id=?1))"""
        rows = db.execute(f"""SELECT i.id,CASE WHEN i.status='cached' THEN 0
            WHEN json_valid(i.response) THEN i.response ->> '$.usage.cost' END
            FROM model_call_instances i WHERE i.started_at>=?2 AND ({ownership})""", (pid,since))
        for key,cost in rows:
            yield CallCost(call_id=key, reported_usd=cost)


def measure_run(root: Path) -> BaselineMetrics:
    receipt = ConversationReceipt.model_validate_json((root / "state.json").read_bytes())
    waiting: dict[str, datetime] = {}  # pm-lint: allow PM004 -- pending wait by participant ID
    waits: list[float] = []
    untimed = 0
    for event in receipt.timeline:
        if event.kind not in {"actor", "speech"}:
            continue
        if event.wall_at is None:
            untimed += 1
            waiting.pop(event.target if event.kind == "actor" else event.source, None)
        elif event.kind == "actor":
            waiting.setdefault(event.target, event.wall_at)
        elif event.source in waiting:
            waits.append((event.wall_at - waiting.pop(event.source)).total_seconds())
    waits.sort()
    costs: dict[str, float | None] = {}  # pm-lint: allow PM004 -- provider cost by call ID
    tool_starts: dict[str, int] = {}  # pm-lint: allow PM004 -- start times by Minecraft span ID
    tool_times: list[float] = []
    tool_failures = 0
    processed: set[Path] = set()
    since = receipt.created_at.isoformat() if receipt.created_at is not None else ""
    for endpoint in sorted(root.glob("attempts/*/*-endpoint.json")):
        pid = EndpointReceipt.model_validate_json(endpoint.read_bytes()).pid
        participant = endpoint.name.removesuffix("-endpoint.json")
        filename = f"usage-{pid}.jsonl"
        home = root / "participants" / participant
        ledger = home / "logs/prompts" / filename
        if ledger in processed:
            continue
        processed.add(ledger)
        for span in minecraft_spans(home, pid, since):
            if span.outcome == "started":
                tool_starts[span.span_id] = span.monotonic_ns
            else:
                elapsed_ns = span.monotonic_ns - tool_starts.pop(span.span_id)
                tool_times.append(elapsed_ns / 1_000_000_000)
                if span.outcome != "finished" or span.evidence.tool_succeeded is False:
                    tool_failures += 1
        if not ledger.is_file():
            for measured in ghost_call_costs(home, pid, since):
                costs[measured.call_id] = measured.reported_usd
            continue
        with ledger.open("rb") as stream:
            for line in stream:
                if not line.endswith(b"\n"):
                    break
                usage = UsageReceipt.model_validate_json(line)
                costs.setdefault(usage.call_id, None)
                if usage.usage is not None and usage.usage.cost is not None:
                    costs[usage.call_id] = usage.usage.cost
    tool_times.sort()
    return BaselineMetrics(
        visible_exchanges=len(waits), pending_participants=len(waiting.keys()), untimed_public_events=untimed,
        p95_wait_seconds=waits[math.ceil(len(waits) * 0.95) - 1] if waits else None,
        worst_wait_seconds=waits[-1] if waits else None, participant_model_calls=len(costs.keys()),
        participant_calls_without_cost=sum(value is None for value in costs.values()),
        reported_participant_cost_usd=math.fsum(value for value in costs.values() if value is not None),
        minecraft_tool_results=len(tool_times), minecraft_tool_failures=tool_failures,
        minecraft_open_spans=len(tool_starts.keys()),
        p95_minecraft_tool_seconds=tool_times[math.ceil(len(tool_times) * 0.95) - 1] if tool_times else None,
        worst_minecraft_tool_seconds=tool_times[-1] if tool_times else None,
    )
