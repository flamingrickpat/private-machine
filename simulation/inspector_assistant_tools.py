"""Read-only evidence and navigation for the GhostInspector assistant.

Each question owns a fresh in-process MCP server and a list of concrete links.
Only links derived from this recording may be opened. No paths, URLs, SQL or
commands are accepted from the model. Reads use the debugger's existing
profiler index, study reader and SQLite checkpoint. No ghost state is changed.
"""
from __future__ import annotations

import asyncio
from collections import defaultdict, deque
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, time
from operator import attrgetter
from pathlib import Path
from threading import Event
from typing import Literal

from mcp.server import MCPServer
from pydantic import BaseModel, ConfigDict, Field, JsonValue, TypeAdapter

from pm.context_render.budget import evidence_excerpt
from pm.tools.inspector.activity import GhostActivity, has_table
from pm.tools.inspector.flow import cycle_flow
from pm.tools.inspector.flow_graph import FlowNode
from pm.tools.inspector.flow_records import RecordBody
from pm.tools.inspector.profile_spans import EvidencePage, MeasuredSpan, wall_time
from simulation.reality_evidence import (
    RealityEvidence,
    RealityTarget,
    readable_json,
    request_text,
    review_text,
)


class InspectorTarget(BaseModel):
    """Browser destination. The browser builds its own relative debugger route."""

    model_config = ConfigDict(frozen=True)
    view: Literal["flow", "profiler", "relations", "record", "agents", "chat"]
    label: str
    cycles: tuple[int, ...] = ()
    record: int | None = None
    records: tuple[int, ...] = ()
    span: str = ""
    node: str = ""
    call: str = ""
    agent: str = ""


class StoredFields(RecordBody):
    """Include the speaker and simulated clock alongside the cycle-flow projection."""

    timestamp_world_begin: datetime | None = None
    override_source: str | None = None


class StoredRecord(BaseModel):
    kind: str = Field(alias="__type__")
    data: StoredFields


@dataclass(frozen=True, slots=True)
class PhraseHit:
    call: str
    agent: str
    started: str
    excerpt: str


@dataclass(frozen=True, slots=True)
class TriageMatch:
    source: StoredFields
    decision: StoredFields
    attempt: str
    minutes: int
    category: str
    reasoning: str
    urgency: float | None
    relevance: float | None


def around(text: str, phrase: str, length: int = 300) -> str:
    """Keep enough text on both sides to identify the speaker or instruction."""
    at = text.casefold().find(phrase.casefold()) if phrase else -1
    if at < 0:
        return evidence_excerpt(text, length)
    left = max(0, at - length // 2)
    right = at + len(phrase) + length // 2
    return ("…" if left else "") + text[left:right] + ("…" if right < len(text) else "")


def result_page(total: int, offset: int, size: int) -> str:
    if not 0 <= offset <= total:
        raise ValueError(f"Choose an offset between 0 and {total}.")
    next_offset = offset + size
    more = f" Next offset {next_offset}." if next_offset < total else ""
    return f"{total} matches, {min(size, total - offset)} shown.{more}"


def text_page(body: str, offset: int) -> str:
    if not 0 <= offset <= len(body):
        raise ValueError(f"Choose an offset between 0 and {len(body)}.")
    end = offset + 8000
    next_page = f"\nNext offset {end}." if end < len(body) else ""
    return body[offset:end] + next_page


class InspectorTools:
    """A fixed MCP surface scoped to one ghost and one operator question."""

    def __init__(self, database: Path, stop: Event) -> None:
        self.activity = GhostActivity(database)
        self.stop = stop
        self.trace: list[str] = []
        self.links: list[InspectorTarget] = []
        self.pinned: list[InspectorTarget] = []
        self.destination: InspectorTarget | None = None
        self.saved_workspaces: set[int] | None = None
        self.unmatched_intention_filter = False

    def mcp_server(self) -> MCPServer[None]:
        """MCP requires bound functions to infer its public tool schemas."""
        server: MCPServer[None] = MCPServer("Memory debugger")
        server.add_tool(self.search_records, structured_output=False)  # pm-lint: allow PM003 -- MCP SDK tool registration
        server.add_tool(self.read_record, structured_output=False)  # pm-lint: allow PM003 -- MCP SDK tool registration
        server.add_tool(self.intention_graph, structured_output=False)  # pm-lint: allow PM003 -- MCP SDK tool registration
        server.add_tool(self.triage_near, structured_output=False)  # pm-lint: allow PM003 -- MCP SDK tool registration
        server.add_tool(self.phrase_history, structured_output=False)  # pm-lint: allow PM003 -- MCP SDK tool registration
        server.add_tool(self.cycle_decisions, structured_output=False)  # pm-lint: allow PM003 -- MCP SDK tool registration
        server.add_tool(self.trace_flow, structured_output=False)  # pm-lint: allow PM003 -- MCP SDK tool registration
        server.add_tool(self.find_operations, structured_output=False)  # pm-lint: allow PM003 -- MCP SDK tool registration
        server.add_tool(self.read_operation, structured_output=False)  # pm-lint: allow PM003 -- MCP SDK tool registration
        server.add_tool(self.read_experiment, structured_output=False)  # pm-lint: allow PM003 -- MCP SDK tool registration
        server.add_tool(self.show, structured_output=False)  # pm-lint: allow PM003 -- MCP SDK tool registration
        return server

    def link(self, target: InspectorTarget) -> str:
        if target not in self.links:
            self.links.append(target)
        return f"[link {self.links.index(target) + 1} {target.label}]"

    def show(self, link: int, navigate: bool = False) -> str:
        """Attach an evidence link to your reply. Set navigate=true to open it. Use the small link number from a tool result."""
        if not 1 <= link <= len(self.links):
            raise ValueError("Choose a link number returned by an evidence tool in this turn.")
        target = self.links[link - 1]
        if target not in self.pinned or (navigate and self.destination != target):
            self.trace.append("Show " + target.label)
        if target not in self.pinned:
            self.pinned.append(target)
        if navigate:
            self.destination = target
        confirmation = "Will open " + target.label if navigate else "Linked " + target.label
        return confirmation + ". The operator cannot see the tool output. Include the actual finding in your final answer."

    def targets(self) -> list[InspectorTarget]:
        """Retain the operator's destination and evidence even if the answer omits citations."""
        selected = self.pinned.copy() or self.links[:4]
        if self.destination is not None:
            selected.remove(self.destination)
            selected.insert(0, self.destination)
            # Keep the same operation one click away in each applicable tab.
            if self.destination.span:
                for target in self.links:
                    if target.span == self.destination.span and target not in selected:
                        selected.append(target)
        return selected

    def record_links(self, record: int, tick: int) -> str:
        detail = self.link(InspectorTarget(view="record", record=record, label=f"Record #{record}"))
        graph = self.link(InspectorTarget(view="relations", record=record, label=f"Relations #{record}"))
        if self.saved_workspaces is None:
            with closing(self.activity.connect()) as db:
                self.saved_workspaces = {row[0] for row in db.execute("SELECT tick FROM workspace")}
        if tick not in self.saved_workspaces:
            return f"Tick {tick} (no workspace) {detail} {graph}"
        flow = self.link(InspectorTarget(view="flow", record=record, cycles=(tick,), label=f"Cycle {tick} · #{record}"))
        return f"{detail} {graph} {flow}"

    def search_records(self, text: str = "", kind: str = "", cycle: int = 0, oldest: bool = False, offset: int = 0) -> str:
        """Search retained knoxel content and original text by substring, kind/subtype and optional cycle. Try Dialogue, Intention, ActionSchema, Thought or StateUpdate."""
        self.trace.append("Search records")
        sql = """SELECT id, payload ->> '$.__type__', subtype, payload ->> '$.data.tick_id',
            payload ->> '$.data.content', payload ->> '$.data.metadata.original_text',
            payload ->> '$.data.override_source', payload ->> '$.data.timestamp_creation'
            FROM knoxels WHERE (?=0 OR payload ->> '$.data.tick_id'=?)
            AND (?='' OR instr(lower(payload ->> '$.__type__' || ' ' || coalesce(subtype,'') || ' ' ||
            coalesce(feature_subtype,'')),lower(?))>0) ORDER BY id"""
        if not oldest:
            sql += " DESC"
        count = 0
        rows: list[str] = []
        phrase = text.casefold()
        with closing(self.activity.connect()) as db:
            for record, record_type, subtype, tick, content, original, source, stamp in db.execute(sql, (cycle, cycle, kind, kind)):
                if self.stop.is_set():
                    raise asyncio.CancelledError
                body = content or ""
                if phrase not in body.casefold():
                    if not original or phrase not in original.casefold():
                        continue
                    body = "Original text • " + around(original, phrase)
                count += 1
                if offset < count <= offset + 12:
                    rows.append(f"{record_type} {subtype or ''} {source or ''} · created {stamp} UTC · "
                                f"{self.record_links(record, tick)}\n{around(body, text)}")
        return review_text("\n".join([result_page(count, offset, 12), *rows]))

    def read_record(self, record: int, offset: int = 0) -> str:
        """Read a knoxel's exact saved text, lineage and relevant metadata. Pages use character offsets."""
        self.trace.append(f"Read knoxel #{record}")
        with closing(self.activity.connect()) as db:
            row = db.execute("SELECT payload,subtype,feature_subtype FROM knoxels WHERE id=?", (record,)).fetchone()
        if row is None:
            return f"No stored knoxel #{record}."
        stored = StoredRecord.model_validate_json(row[0])
        metadata = stored.data.model_dump_json(exclude_unset=True, exclude={"content"})  # pm-lint: allow PM007 -- typed evidence for the MCP reader
        body = f"{stored.kind} {row[1] or ''} {row[2] or ''}\n{stored.data.content}\nFlow fields {metadata}"
        return self.record_links(record, stored.data.tick_id) + "\n" + text_page(review_text(body), offset)

    def intention_graph(self, terms: str = "", record: int = 0, offset: int = 0, open_graph: bool = False) -> str:
        """Find intentions containing ALL space-separated terms or one ID. Include superseded revisions, owners, precursors and successors. Empty means all. Set open_graph=true to show the graph."""
        self.trace.append("Trace intention lineage")
        keywords = terms.casefold().split()
        selected: list[int] = []
        records: dict[int, StoredFields] = {}  # pm-lint: allow PM004 -- intentions by ID
        reasons: dict[int, str] = {}  # pm-lint: allow PM004 -- reason by intention ID
        neighbors: defaultdict[int, set[int]] = defaultdict(set)
        successors: defaultdict[int, list[int]] = defaultdict(list)
        with closing(self.activity.connect()) as db:
            rows = db.execute("""SELECT payload, payload ->> '$.data.metadata.reason'
                FROM knoxels WHERE payload ->> '$.__type__'='Intention' ORDER BY id""")
            for payload, reason in rows:
                goal = StoredRecord.model_validate_json(payload).data
                records[goal.id] = goal
                reasons[goal.id] = reason or ""
                match_text = (goal.content + " " + reasons[goal.id]).casefold()
                if (not record or record == goal.id) and all(word in match_text for word in keywords):
                    selected.append(goal.id)
                if goal.supersedes_id:
                    successors[goal.supersedes_id].append(goal.id)
                for parent in (goal.supersedes_id, *goal.precursor_ids, *goal.owner_ids):
                    if parent:
                        neighbors[goal.id].add(parent)
                        neighbors[parent].add(goal.id)
        if not selected:
            if terms or record:
                self.unmatched_intention_filter = True
            return (f"No matching intentions among {len(records)} stored revisions. "  # pm-lint: allow PM005 -- count of indexed intentions
                    "Try a narrower keyword. An unfiltered inventory is background only.")
        visited = set(selected)
        work = deque(selected)
        while work:
            for neighbor in neighbors[work.popleft()]:
                if neighbor in records and neighbor not in visited:
                    work.append(neighbor)
                    visited.add(neighbor)
        family = sorted(visited)
        lines = [f"{len(selected)} direct matches. Including lineage, " + result_page(len(family), offset, 16)]
        if len(family) <= 200:
            graph = tuple(family)
        else:
            graph = tuple(family[offset:offset + 16])
            lines.append("Over 200 records. Graph limited to this page.")
        if self.unmatched_intention_filter and not terms and not record:
            lines.append("Unfiltered inventory for checking vocabulary only. No graph link for the failed filter.")
        elif graph:
            target = InspectorTarget(view="relations", record=graph[0], records=graph,
                                     label=f"Intention graph · {len(graph)} records")
            lines.append(self.link(target))
            lines.append("The graph includes all matches. Only explicit supersedes, precursor and owner IDs "
                         "connect them. Report disconnected hits separately.")
            if open_graph:
                lines.append(self.show(self.links.index(target) + 1, navigate=True))
        for key in family[offset:offset + 16]:
            goal = records[key]
            if successors[key]:
                state = f"SUPERSEDED by {successors[key]} (was {goal.status})"
            elif goal.tombstone:
                state = "removed"
            else:
                state = f"latest stored revision · {goal.status}"
            lines.append(f"#{key} · cycle {goal.tick_id} · {state} · supersedes {goal.supersedes_id} · "
                         f"precursors {goal.precursor_ids} · owners {goal.owner_ids} · {evidence_excerpt(goal.content, 320)} "
                         f"Reason {evidence_excerpt(reasons[key], 220)}")
        return review_text("\n".join(lines))

    def triage_near(self, at: str = "", clock: Literal["local", "utc", "world"] = "local",
                    source: int = 0, cycle: int = 0, offset: int = 0, within_minutes: int = 10) -> str:
        """Find triage outcomes linked to messages within 10 minutes of HH:MM by default, using local, UTC or world time. Leave time empty for all. Optional source ID or cycle."""
        self.trace.append("Match inputs to triage assessments")
        wanted = time.fromisoformat(at) if at else None
        if not 0 <= within_minutes <= 720:
            raise ValueError("Choose a time window between 0 and 720 minutes.")
        found: list[TriageMatch] = []
        closest: int | None = None
        with closing(self.activity.connect()) as db:
            # Keep triage first. A normal join can scan every input against
            # every assessment so SQLite can avoid sorting a handful of matches.
            rows = db.execute("""SELECT s.payload, k.payload, k.payload ->> '$.data.metadata.assessment.compilation.attempt_id',
                item.value ->> '$.category',item.value ->> '$.reasoning',
                item.value ->> '$.urgency',item.value ->> '$.relevance'
                FROM knoxels k JOIN json_each(k.payload,'$.data.metadata.assessment.source_ids') a
                CROSS JOIN knoxels s ON s.id=a.value
                LEFT JOIN json_each(k.payload,'$.data.metadata.assessment.result.items') item
                ON item.value ->> '$.knoxel_id'=s.id WHERE k.subtype='StateUpdate'
                AND k.payload ->> '$.data.metadata.control_kind'='input_triage' ORDER BY s.id DESC""")
            for user, outcome, attempt, category, reason, urgency, relevance in rows:
                message = StoredRecord.model_validate_json(user).data
                decision = StoredRecord.model_validate_json(outcome).data
                if (source and message.id != source) or (cycle and decision.tick_id != cycle):
                    continue
                stamp = wall_time(message.timestamp_creation)
                if clock == "local":
                    stamp = stamp.astimezone()
                elif clock == "world":
                    if message.timestamp_world_begin is None:
                        continue
                    stamp = message.timestamp_world_begin
                minutes = 0
                if wanted is not None:
                    minutes = abs((stamp.hour - wanted.hour) * 60 + stamp.minute - wanted.minute)
                    minutes = min(minutes, 1440 - minutes)
                    if minutes > within_minutes:
                        if closest is None or minutes < closest:
                            closest = minutes
                        continue
                found.append(TriageMatch(message, decision, attempt or "", minutes, category or "", reason or "", urgency, relevance))
        if not found and closest is not None:
            return (f"No triaged input within {within_minutes} minutes of {at} {clock}. "
                    f"The nearest input is {closest} minutes away. Do not attribute it to this time.")
        found.sort(key=attrgetter("minutes"))
        lines = [result_page(len(found), offset, 6)]
        for match in found[offset:offset + 6]:
            item = match.source
            result = match.decision
            stamp = wall_time(item.timestamp_creation)
            distance = f"{match.minutes} min from {at} {clock}" if wanted else ""
            verdict = result.content
            if match.category:
                verdict = f"{match.category} · urgency {match.urgency} · relevance {match.relevance} · {match.reasoning}"
            lines.append(f"Input #{item.id} {item.override_source or ''} · local {stamp.astimezone()} · "
                         f"UTC {stamp} · world {item.timestamp_world_begin} · {distance}\n"
                         f"{evidence_excerpt(item.content, 420)}\n→ {self.record_links(result.id, result.tick_id)} "
                         f"{evidence_excerpt(verdict, 420)}")
            if match.attempt:
                lines.append(self.link(InspectorTarget(view="profiler", cycles=(result.tick_id,),
                             span="attempt:" + match.attempt, label=f"Triage of #{item.id}")))
        return review_text("\n".join(lines))

    def phrase_history(self, phrase: str, offset: int = 0) -> str:
        """Find first appearances of an exact phrase across records, recorded model inputs and generated replies. Each section pages independently in chronological order."""
        if not phrase.strip():
            raise ValueError("Supply the phrase to trace.")
        self.trace.append("Trace phrase through model inputs and replies")
        needle = phrase.casefold()
        sections: list[str] = []
        matches: list[str] = []
        inputs: list[PhraseHit] = []
        outputs: list[PhraseHit] = []
        with closing(self.activity.connect()) as db:
            rows = db.execute("""SELECT id,payload ->> '$.data.tick_id',payload ->> '$.__type__',subtype,
                payload ->> '$.data.override_source', payload ->> '$.data.content',
                payload ->> '$.data.metadata.original_text',payload ->> '$.data.timestamp_creation'
                FROM knoxels ORDER BY 8,1""")
            for record, tick, kind, subtype, speaker, content, original, stamp in rows:
                if self.stop.is_set():
                    raise asyncio.CancelledError
                body = content or ""
                field = "content"
                if needle not in body.casefold():
                    if not original or needle not in original.casefold():
                        continue
                    body = original
                    field = "original text"
                if offset <= len(matches) < offset + 5:
                    stored = InspectorTarget(view="record", record=record, label=f"Record #{record}")
                    link = self.link(stored)
                    if len(matches) == offset and stored not in self.pinned:
                        self.pinned.append(stored)
                else:
                    link = ""
                matches.append(f"{link} #{record} · cycle {tick} · {stamp} UTC · {kind} {subtype or ''} {speaker or ''} "
                               f"{field} · {around(body, needle)}")
            sections.append("Stored knoxels by creation, including retained revisions · " +
                            result_page(len(matches), min(offset, len(matches)), 5))
            sections.extend(matches[offset:offset + 5])
            if not has_table(db, "model_call_instances"):
                sections.append("No timestamped model call table in this ghost.")
                return review_text("\n".join(sections))
            # Search only transmitted messages. Decode escaped characters in
            # SQLite and redact quoted evidence before extracting any excerpt.
            rows = db.execute("""SELECT i.id,i.agent,i.started_at,part.fullkey,part.value
                FROM model_call_instances i JOIN prompts p ON i.request_hash=p.hash
                JOIN json_tree(p.request,'$.messages') part WHERE part.type='text'
                AND part.key IN ('content','text','arguments') ORDER BY i.started_at,part.id""")
            seen: set[str] = set()
            for key, agent, started, path, text in rows:
                if self.stop.is_set():
                    raise asyncio.CancelledError
                if key not in seen and needle in text.casefold():
                    seen.add(key)
                    inputs.append(PhraseHit(key, agent, started, path + " " + around(review_text(text), needle)))
            rows = db.execute("""SELECT id,agent,started_at,
                response ->> '$.choices[0].message.content', response ->> '$.choices[0].message.tool_calls'
                FROM model_call_instances WHERE json_valid(response) ORDER BY started_at""")
            for key, agent, started, answer, tools in rows:
                reply = (answer or "") + (tools or "")
                if needle in reply.casefold():
                    outputs.append(PhraseHit(key, agent, started, around(review_text(reply), needle)))
        for label, hits in (("Request messages", inputs), ("Reply text or tool calls", outputs)):
            sections.append(label + " by call start · " + result_page(len(hits), min(offset, len(hits)), 5))
            side = "Prompt" if hits is inputs else "Reply"
            for index, hit in enumerate(hits[offset:offset + 5]):
                target = InspectorTarget(view="agents", call=hit.call, agent=hit.agent or "unattributed",
                                         label=f"{side} · {hit.agent} · {hit.call[:8]}")
                if index == 0 and target not in self.pinned:
                    self.pinned.append(target)
                sections.append(f"{self.link(target)} {hit.started} · {hit.call} · {hit.excerpt}")
        sections.append("Scope: stored content and original text plus timestamped database calls. "
                        "A call starts before its response. Imported material can predate capture. "
                        "Order is evidence of recurrence, not proof of cause.")
        return review_text("\n".join(sections))

    def cycle_decisions(self, cycle: int, offset: int = 0) -> str:
        """Read a cycle's stimulus groups, decisions, options, dispatches and structures. For exact transformer links also use find_operations."""
        self.trace.append(f"Read decisions in cycle {cycle}")
        with closing(self.activity.connect()) as db:
            row = db.execute("""SELECT c.payload -> '$.stimulus_groups', c.payload -> '$.decisions',
                c.payload -> '$.dispatches', c.payload -> '$.structure_ids', w.payload ->> '$.summary'
                FROM cycles c LEFT JOIN workspace w ON w.tick=c.tick WHERE c.tick=?""", (cycle,)).fetchone()
        if row is None:
            return f"No cycle state stored for {cycle}. Use find_operations to check for timing only."
        flow = self.link(InspectorTarget(view="flow", cycles=(cycle,), label=f"Cycle {cycle} flow"))
        timing = self.link(InspectorTarget(view="profiler", cycles=(cycle,), label=f"Cycle {cycle} profiler"))
        groups, choices, dispatches, structures, summary = row
        body = f"{summary or ''}\nStimuli {groups}\nDecisions {choices}\nDispatches {dispatches}\nStructures {structures}"
        return f"{flow} {timing}\n" + text_page(review_text(body), offset)

    def flow_link(self, cycle: int, node: FlowNode) -> str:
        return self.link(InspectorTarget(view="flow", cycles=(cycle,), node=node.id, record=node.record_id,
                                           span=node.span_id, label=f"Cycle flow · {cycle} · {node.label}"))

    def trace_flow(self, cycle: int, node: str = "", offset: int = 0) -> str:
        """Read the actual cycle flow graph. Empty node lists workspace cards. A search term finds cards. Exact node ID (k:123 for a knoxel) returns details and directed edges with provenance."""
        self.trace.append(f"Trace cycle {cycle} flow")
        requested = "k:" + node if node.isdecimal() else node
        span_id = requested if requested.startswith(("span:", "call:", "attempt:")) else ""
        graph = cycle_flow(self.activity, (cycle,), span_id)
        cards = {card.id: card for card in graph.nodes}
        selected = cards.get(requested)
        if selected is None:
            matches: list[FlowNode] = []
            for card in graph.nodes:
                description = f"{card.id} {card.label} {card.subtype} {card.group} {card.content}"
                if (not node and card.role == "workspace") or (node and node.casefold() in description.casefold()):
                    matches.append(card)
            lines = [*graph.notes, result_page(len(matches), offset, 14)]
            for match in matches[offset:offset + 14]:
                lines.append(f"{match.id} {self.flow_link(cycle, match)} · {match.status} · "
                             f"{evidence_excerpt(match.content, 240)}")
            return review_text("\n".join(lines))
        lines = [*graph.notes, self.flow_link(cycle, selected), selected.content, *selected.details, "Connections"]
        for edge in graph.edges:
            if selected.id not in (edge.source, edge.target):
                continue
            basis = "inferred" if edge.inferred else "recorded"
            lines.append(f"{edge.source} {cards[edge.source].label} → {edge.target} {cards[edge.target].label} "
                         f"· {edge.label} · {basis} · {edge.basis}")
        return text_page(review_text("\n".join(lines)), offset)

    def operation_links(self, span: MeasuredSpan) -> str:
        cycles = (span.tick,) if span.tick is not None else ()
        prefix = f"{span.tick} · " if cycles else ""
        label = prefix + span.label
        links = [self.link(InspectorTarget(view="flow", cycles=cycles, span=span.id, label="Cycle flow · " + label))]
        links.append(self.link(InspectorTarget(view="profiler", cycles=cycles, span=span.id, label="Profiler · " + label)))
        if span.call:
            links.append(self.link(InspectorTarget(view="agents", call=span.call, agent=span.agent,
                                                   span=span.id, label="Agents · " + label)))
        return " ".join(links)

    def find_operations(self, operation: str = "", cycle: int = 0, offset: int = 0) -> str:
        """Find operations by name or agent and owning cycle. Blank lists all. Pick the requested tab by name. Cycle flow shows the graph, Profiler shows timing, Agents shows raw messages."""
        self.trace.append("Search profiler operations")
        needle = operation.casefold().replace("_", " ")
        with self.activity.profile_snapshot() as snapshot:
            matches: list[MeasuredSpan] = []
            for entry in snapshot.index.entries.values():
                span = entry.span
                haystack = f"{span.operation_key} {span.operation} {span.agent} {span.label} {span.kind}".casefold().replace("_", " ")
                if (not cycle or span.tick == cycle) and needle in haystack:
                    matches.append(span)
        matches.sort(key=attrgetter("started"), reverse=not cycle)
        lines = [result_page(len(matches), offset, 14)]
        for span in matches[offset:offset + 14]:
            lines.append(f"Start {span.started.astimezone()} · {span.agent} · {span.id} · {span.outcome} · "
                         f"{self.operation_links(span)} · {span.operation_basis} · {span.output_preview}")
        return review_text("\n".join(lines))

    def read_operation(self, span: str, section: Literal["summary", "input", "output"] = "summary", offset: int = 0) -> str:
        """Read a profiler span ID or model call ID. Use input or output for recorded call text. Offset counts records in summary, characters in input/output."""
        self.trace.append("Inspect operation " + section)
        key = span if ":" in span else "call:" + span
        detail = self.activity.span_detail(key, EvidencePage(offset=offset if section == "summary" else 0))
        target = detail.span
        links = self.operation_links(target)
        if section == "summary":
            result = [links, (f"Tick basis {target.tick_basis}. Parent basis {target.parent_basis}. "
                      f"Operation basis {target.operation_basis}."),
                      f"Input preview {target.input_preview}\nOutput preview {target.output_preview}",
                      (f"Input {detail.input_ids} of {detail.input_total} · output {detail.output_ids} of {detail.output_total} "
                      f"· retrieved {detail.retrieved_ids} of {detail.retrieved_total}."),
                      f"Build {target.build} · call {target.call} · diagnostic {detail.diagnostic}"]
            result.extend(f"#{item.id} {item.kind} · {item.label}" for item in detail.records)
            return review_text("\n".join(result))
        if target.call:
            with closing(self.activity.connect()) as db:
                if not has_table(db, "model_call_instances"):
                    return "No timestamped calls in this database."
                row = db.execute("""SELECT p.request,i.response FROM model_call_instances i
                    LEFT JOIN prompts p ON p.hash=i.request_hash WHERE i.id=?""", (target.call,)).fetchone()
            if row:
                payload = row[0] if section == "input" else row[1]
                if not payload:
                    return f"No {section} captured."
                value = TypeAdapter(JsonValue).validate_json(payload)
                text = request_text(value) if section == "input" else readable_json(value)
                return links + "\n" + text_page(text, offset)
        if target.attempt:
            evidence = RealityEvidence.open(self.activity.path, RealityTarget(kind="call", key=target.attempt))
            return links + "\n" + evidence.read("prompt" if section == "input" else "output", offset)
        return links + "\nNo linked model payload in this database. Use summary for span evidence."

    def read_experiment(self, kind: Literal["study", "build"], key: str, section: str = "", offset: int = 0) -> str:
        """Inspect the selected optimization study or compiled prompt build by ID. Leave section empty for the list of available evidence sections."""
        self.trace.append("Read " + kind + " evidence")
        evidence = RealityEvidence.open(self.activity.path, RealityTarget(kind=kind, key=key))
        return evidence.read(section, offset) if section else evidence.overview()
