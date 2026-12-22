"""Reconstruct wall-clock intervals from a ghost's runtime, compiler and transport receipts.

An invocation or a retained triage decision can identify the owning cycle. Wall
clock overlap is a display filter only. An unrelated worker can appear during
a cycle without acquiring that cycle's tick or becoming a child of its agent.
"""

from __future__ import annotations

import sqlite3
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from operator import attrgetter
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, TypeAdapter

from pm.records.cognition_profile import ProfileEvent, SpanEvidence
from pm.tools.inspector.archived_calls import ArchivedCalls
from pm.tools.inspector.profile_calls import describe_call
from pm.tools.timeline.profile import read_workflow_spans


class MeasuredSpan(BaseModel):
    id: str
    kind: str
    label: str
    operation: str
    operation_key: str = ""
    operation_basis: str = ""
    prompt_id: str = ""
    validation: str = ""
    input_preview: str = ""
    input_basis: str = ""
    output_preview: str = ""
    constraint: str = ""
    agent: str = ""
    invocation: str
    started: datetime
    ended: datetime | None = None
    seconds: float | None = None
    outcome: str
    lane: str
    thread_name: str = ""
    process_id: int | None = None
    thread_id: int | None = None
    parent_id: str | None = None
    parent_basis: str = ""
    tick: int | None = None
    tick_basis: str = ""
    source: str
    time_basis: str = "Recorded wall start and elapsed duration"
    build: str = ""
    call: str = ""
    attempt: str = ""
    study: str = ""


class ProfileRecord(BaseModel):
    id: int
    kind: str
    subtype: str | None
    feature_subtype: str | None
    label: str


class ProfileDetail(BaseModel):
    span: MeasuredSpan
    evidence: SpanEvidence | None = None
    input_ids: list[int] = Field(default_factory=list[int])
    output_ids: list[int] = Field(default_factory=list[int])
    retrieved_ids: list[int] = Field(default_factory=list[int])
    input_total: int = 0
    output_total: int = 0
    retrieved_total: int = 0
    record_offset: int
    record_limit: int
    input_topics: list[str] = Field(default_factory=list[str])
    envelopes: list[str] = Field(default_factory=list[str])
    correlations: list[str] = Field(default_factory=list[str])
    records: list[ProfileRecord] = Field(default_factory=list[ProfileRecord])
    model: str = ""
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    diagnostic: str = ""


class ProfileQuery(BaseModel):
    cycles: tuple[int, ...] = Field(default=(), max_length=32)
    unassigned: bool = False
    offset: int = Field(default=0, ge=0)
    limit: int = Field(default=500, ge=1, le=2000)
    cycle_offset: int = Field(default=0, ge=0)
    cycle_limit: int = Field(default=1000, ge=1, le=1000)


class EvidencePage(BaseModel):
    offset: int = Field(default=0, ge=0)
    limit: int = Field(default=64, ge=1, le=256)


@dataclass(frozen=True, slots=True)
class RecordReferences:
    ids: list[int]
    total: int


@dataclass(slots=True)
class CycleBounds:
    started: datetime
    ended: datetime | None
    observed_until: datetime
    basis: str


@dataclass(slots=True)
class SpanEntry:
    span: MeasuredSpan
    evidence: SpanEvidence | None = None
    envelopes: tuple[str, ...] = ()
    topics: tuple[str, ...] = ()
    correlations: tuple[str, ...] = ()
    inputs: tuple[int, ...] = ()
    outputs: tuple[int, ...] = ()
    model: str = ""
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


@dataclass(frozen=True, slots=True)
class TriageCommit:
    invocation: str
    record_id: int
    tick: int
    final_attempt: str
    inputs: tuple[int, ...]


def wall_time(value: datetime | str) -> datetime:
    instant = datetime.fromisoformat(value) if isinstance(value, str) else value
    return instant.astimezone(UTC) if instant.tzinfo else instant.replace(tzinfo=UTC)


def end_time(start: datetime, seconds: float | None) -> datetime | None:
    return start + timedelta(seconds=seconds) if seconds is not None else None


def thread_lane(process: int | None, thread: int | None, name: str) -> str:
    if thread is not None:
        return f"{name or 'Thread'} · {process}/{thread}" if process is not None else f"{name or 'Thread'} · {thread}"
    return f"{name or 'Unrecorded thread'} · process {process}" if process is not None else name or "Unrecorded thread"


def contains(outer: MeasuredSpan, inner: MeasuredSpan) -> bool:
    return (
        outer.started <= inner.started
        and outer.ended is not None
        and inner.ended is not None
        and inner.ended <= outer.ended
    )


def operation_label(operation: str) -> str:
    return operation.replace("_", " ").strip()


@dataclass(slots=True)
class ProfileSpanIndex:
    entries: dict[str, SpanEntry] = field(  # pm-lint: allow PM004 -- captured spans by source and receipt ID
        default_factory=dict[str, SpanEntry]
    )
    bounds: dict[int, CycleBounds] = field(  # pm-lint: allow PM004 -- measured time window per recorded tick
        default_factory=dict[int, CycleBounds]
    )
    counts: dict[int, int] = field(default_factory=dict[int, int])  # pm-lint: allow PM004 -- owned span count per tick
    timeline: list[MeasuredSpan] = field(default_factory=list[MeasuredSpan])
    unassigned_count: int = 0
    untimed_receipts: int = 0

    @classmethod
    def load(cls, db: sqlite3.Connection, archive: ArchivedCalls, span_files: tuple[Path, ...]) -> ProfileSpanIndex:
        index = cls()
        tables = {name for (name,) in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if "cognition_spans" in tables:
            for process, begin, end in db.execute("SELECT process_id,started,ended FROM cognition_spans"):
                event = ProfileEvent.model_validate_json(begin)
                finish = ProfileEvent.model_validate_json(end) if end else None
                evidence = finish.evidence if finish else event.evidence
                key = "span:" + event.span_id
                span = MeasuredSpan(
                    id=key,
                    kind=evidence.kind,
                    label=operation_label(event.operation),
                    operation=event.operation,
                    invocation=event.invocation_id,
                    started=wall_time(event.wall_at),
                    ended=wall_time(finish.wall_at) if finish else None,
                    seconds=(finish.monotonic_ns - event.monotonic_ns) / 1e9 if finish else None,
                    outcome=finish.outcome if finish else "open",
                    lane=thread_lane(process, event.thread_id, event.thread_name),
                    thread_name=event.thread_name,
                    process_id=process,
                    thread_id=event.thread_id,
                    parent_id="span:" + evidence.parent if evidence.parent else None,
                    parent_basis="Recorded parent span" if evidence.parent else "",
                    tick=evidence.tick,
                    tick_basis="Recorded span evidence" if evidence.tick is not None else "",
                    source="cognition_spans",
                    time_basis="Wall clock events and monotonic duration",
                )
                index.entries[key] = SpanEntry(
                    span,
                    evidence,
                    tuple(event.input_envelope_ids),
                    tuple(event.input_topics),
                    tuple(event.correlation_ids),
                )
        for path in span_files:
            for archived in read_workflow_spans("", path):
                key = "span:" + archived.span_id
                previous = index.entries.get(key)
                if previous and (previous.span.source == "cognition_spans" or previous.span.ended or archived.end is None):
                    continue
                evidence = archived.evidence
                tick = evidence.tick if evidence else None
                span = MeasuredSpan(
                    id=key,
                    kind=evidence.kind if evidence else "workflow",
                    label=operation_label(archived.operation),
                    operation=archived.operation,
                    invocation=archived.recorded_invocation,
                    started=wall_time(archived.start),
                    ended=wall_time(archived.end) if archived.end else None,
                    seconds=archived.elapsed_seconds,
                    outcome=archived.outcome,
                    lane=thread_lane(archived.process_id, archived.thread_id, archived.thread_name),
                    process_id=archived.process_id,
                    thread_id=archived.thread_id,
                    thread_name=archived.thread_name,
                    parent_id="span:" + archived.parent_span_id if archived.parent_span_id else None,
                    parent_basis="Recorded parent span" if archived.parent_span_id else "",
                    tick=tick,
                    tick_basis="Archived span evidence" if tick is not None else "",
                    source="archived workflow span",
                    time_basis="Wall clock events and monotonic duration",
                )
                index.entries[key] = SpanEntry(
                    span, evidence, tuple(archived.inputs), tuple(archived.input_topics), tuple(archived.correlations)
                )
        index.read_calls(db, tables, archive)
        if {"compiler_attempts", "compiler_builds", "knoxels", "commits"} <= tables:
            index.read_triage(db, tables)
        index.join_invocations(db)
        return index

    def read_calls(self, db: sqlite3.Connection, tables: set[str], archive: ArchivedCalls) -> None:
        if "model_call_instances" in tables:
            columns = {row[1] for row in db.execute("PRAGMA table_info(model_call_instances)")}
            # NULL denotes fields absent from an older persisted transport schema.
            timing = ",".join(
                name if name in columns else "NULL"
                for name in ("process_id", "thread_id", "thread_name", "compiler_attempt")
            )
            compiler = "compiler_attempt" in columns and "compiler_attempts" in tables
            joins = ""
            build = "NULL"
            validation = "''"
            prompt_id = "''"
            preview = "''"
            if compiler:
                joins += " LEFT JOIN compiler_attempts a ON a.attempt_id=m.compiler_attempt"
                build = "a.build_id"
                validation = "a.receipt ->> '$.status'"
                if "compiler_builds" in tables:
                    joins += " LEFT JOIN compiler_builds b ON b.build_id=a.build_id"
                    prompt_id = "b.prompt_id"
                if "compiler_build_overviews" in tables:
                    joins += " LEFT JOIN compiler_build_overviews o ON o.build_id=a.build_id"
                    preview = "o.input_excerpt"
            request = "NULL"
            if "prompts" in tables and "request_hash" in columns:
                joins += " LEFT JOIN prompts p ON p.hash=m.request_hash"
                request = "p.request"
            studies: set[str] = set()
            if "ghost_optimizations" in tables:
                studies.update(key for (key,) in db.execute("SELECT run_id FROM ghost_optimizations"))
            rows = db.execute(f"""
                SELECT m.id,m.agent,m.invocation,m.started_at,m.seconds,m.status,m.model,{timing},{build},
                    {prompt_id},{validation},{preview},{request},
                    CASE WHEN json_valid(m.response) THEN m.response ->> '$.choices[0].message.content' END
                FROM model_call_instances m {joins}""")
            for row in rows:
                call, agent, inv, stamp, seconds, status, model, pid, tid, name, attempt, compiled = row[:12]
                prompt, verdict, input_excerpt, wire, answer = row[12:]
                start = wall_time(stamp)
                details = describe_call(agent, prompt or "", wire, answer, input_excerpt or "")
                operation = details.operation
                label = operation.label if operation.key else f"Model call · {operation_label(agent) or model}"
                span = MeasuredSpan(
                    id="call:" + call,
                    kind="model",
                    label=label,
                    operation=operation.label,
                    operation_key=operation.key,
                    operation_basis=operation.basis,
                    prompt_id=prompt or "",
                    validation=verdict or "",
                    input_preview=details.input_text,
                    input_basis=details.input_basis,
                    output_preview=details.output_text,
                    constraint=details.constraint,
                    agent=agent or "unattributed",
                    invocation=inv,
                    started=start,
                    ended=end_time(start, seconds),
                    seconds=seconds,
                    outcome=status,
                    lane=thread_lane(pid, tid, name or ""),
                    thread_name=name or "",
                    process_id=pid,
                    thread_id=tid,
                    call=call,
                    attempt=attempt or "",
                    build=compiled or "",
                    study=inv if inv in studies else "",
                    source="model_call_instances",
                )
                self.entries[span.id] = SpanEntry(span, model=model)
        for key, archived in archive.read().items():
            if "call:" + key in self.entries:
                continue
            begin = archived.start
            if not (begin.started_at or begin.time):
                self.untimed_receipts += 1
                continue
            start = wall_time(begin.started_at or begin.time)
            end = archived.finish
            seconds = end.elapsed_seconds if end else None
            observed_end = wall_time(end.time) if end and end.time else end_time(start, seconds)
            span = MeasuredSpan(
                id="call:" + key,
                kind="model",
                label=f"{begin.model or 'Model'} · {operation_label(archived.agent)}",
                operation="Model call",
                agent=archived.agent,
                invocation=begin.invocation_id,
                started=start,
                ended=observed_end,
                seconds=seconds,
                outcome=(end.error or "completed") if end else "open",
                lane=thread_lane(archived.process_id, begin.thread_id, begin.owner_thread),
                thread_name=begin.owner_thread,
                process_id=archived.process_id,
                thread_id=begin.thread_id,
                call=key,
                source="archived model call",
                time_basis="Archived wall clock events" if end and end.time else "Archived start and elapsed duration",
            )
            self.entries[span.id] = SpanEntry(
                span,
                model=begin.model,
                prompt_tokens=end.prompt_tokens if end else None,
                completion_tokens=end.completion_tokens if end else None,
            )

    def read_triage(self, db: sqlite3.Connection, tables: set[str]) -> None:
        """Only actual control-owner commits can attach a triage classification to a ghost tick."""
        inputs = TypeAdapter(tuple[int, ...])
        overview = "compiler_build_overviews" in tables
        columns = "o.invocation,o.input_excerpt" if overview else "'',''"
        join = "LEFT JOIN compiler_build_overviews o ON o.build_id=root.build_id" if overview else ""
        rows = db.execute(f"""SELECT root.build_id,k.id,k.payload ->> '$.data.tick_id',
                k.payload ->> '$.data.metadata.assessment.compilation.attempt_id',k.payload -> '$.data.metadata.assessment.source_ids',{columns}
            FROM knoxels k JOIN commits c ON c.id=k.payload ->> '$.data.lineage.episode_id'
            JOIN compiler_builds root ON root.build_id=k.payload ->> '$.data.metadata.assessment.compilation.build_id' {join}
            WHERE k.subtype='StateUpdate' AND k.payload ->> '$.data.metadata.control_kind'='input_triage'
            AND EXISTS(SELECT 1 FROM json_each(c.receipt,'$.added_ids') a WHERE a.value=k.id)""")
        for root, record, tick, final, sources, invocation, excerpt in rows:
            commit = TriageCommit(
                invocation or "", record, tick, final, inputs.validate_json(sources) if sources else ()
            )
            if overview:
                predicate = "a.build_id IN (SELECT build_id FROM compiler_build_overviews WHERE build_id=? OR parent_build_id=?)"
                keys = (root, root)
            else:
                predicate = "(a.build_id=? OR a.attempt_id=?)"
                keys = (root, final)
            attempts = db.execute(
                f"""SELECT a.attempt_id,a.build_id,a.receipt ->> '$.started_utc',a.receipt ->> '$.elapsed_seconds',
                a.receipt ->> '$.status',a.receipt ->> '$.usage.prompt_tokens',a.receipt ->> '$.usage.completion_tokens'
                FROM compiler_attempts a WHERE {predicate} ORDER BY a.rowid""",
                keys,
            )
            for ordinal, (attempt, build, stamp, seconds, status, prompt, completion) in enumerate(attempts, 1):
                if not stamp:
                    self.untimed_receipts += 1
                    continue
                start = wall_time(stamp)
                operation = "Classify input" if ordinal == 1 else f"Repair triage answer · attempt {ordinal}"
                label = f"{operation} · {' '.join(excerpt.split())[:72]}" if excerpt and ordinal == 1 else operation
                span = MeasuredSpan(
                    id="attempt:" + attempt,
                    kind="triage",
                    operation=operation,
                    label=label,
                    agent="input_triage",
                    invocation=commit.invocation,
                    started=start,
                    ended=end_time(start, seconds),
                    seconds=seconds,
                    outcome=status,
                    lane="Triage validator",
                    tick=commit.tick,
                    tick_basis="Committed input triage assessment",
                    build=build,
                    attempt=attempt,
                    source="compiler_attempts",
                )
                self.entries[span.id] = SpanEntry(
                    span,
                    inputs=commit.inputs,
                    outputs=(record,) if attempt == final else (),
                    prompt_tokens=prompt,
                    completion_tokens=completion,
                )

    def join_invocations(self, db: sqlite3.Connection) -> None:
        groups: dict[str, list[SpanEntry]] = defaultdict(  # pm-lint: allow PM004 -- receipts by recorded invocation ID
            list
        )
        interaction: dict[str, list[SpanEntry]] = defaultdict(  # pm-lint: allow PM004 -- roots by recorded incoming exchange
            list
        )
        for entry in self.entries.values():
            if entry.span.invocation:
                groups[entry.span.invocation].append(entry)
            if entry.span.kind == "workflow" and entry.span.operation == "interaction":
                for exchange in entry.correlations:
                    interaction[exchange].append(entry)
        if interaction:
            ids = TypeAdapter(tuple[int, ...])
            rows = db.execute("""SELECT k.payload ->> '$.data.metadata.exchange_correlation',k.payload ->> '$.data.tick_id',
                k.payload -> '$.data.metadata.interaction_receipt.source_ids',c.receipt -> '$.added_ids'
                FROM commits c CROSS JOIN json_each(c.receipt,'$.added_ids') a JOIN knoxels k ON k.id=a.value
                WHERE c.id GLOB 'interaction-*' AND c.id=k.payload ->> '$.data.metadata.interaction_receipt.selection_id'""")
            for exchange, tick, sources, outputs in rows:
                roots = interaction.get(exchange, [])
                if len(roots) == 1:
                    root = roots[0]
                    root.span.tick, root.span.tick_basis = (
                        tick,
                        "Interaction receipt and workflow share the recorded exchange",
                    )
                    root.inputs, root.outputs = ids.validate_json(sources), ids.validate_json(outputs)
        for invocation, group in groups.items():
            parents = [entry for entry in group if entry.span.kind != "model"]
            roots = [entry for entry in parents if entry.span.kind == "workflow"]
            root = roots[0] if len(roots) == 1 else None
            committed = db.execute("SELECT receipt ->> '$.tick_id' FROM commits WHERE id=?", (invocation,)).fetchone()
            ticks = {entry.span.tick for entry in group if entry.span.tick is not None}
            if committed and committed[0] is not None:
                ticks.add(committed[0])
            for entry in group:
                span = entry.span
                if span.tick is None and len(ticks) == 1:
                    span.tick = next(iter(ticks))
                    span.tick_basis = "Invocation commit" if committed else "Shared invocation with recorded tick"
                if root:
                    if not span.agent:
                        span.agent = root.span.operation
                    if span.kind == "triage" and entry.outputs:
                        root.inputs, root.outputs = entry.inputs, entry.outputs
                    if span.kind == "commit" and entry.evidence:
                        root.inputs, root.outputs = tuple(entry.evidence.knoxel_ids), tuple(entry.evidence.outputs)
                self.link_parent(span, parents, root)
        owned: dict[int, list[MeasuredSpan]] = defaultdict(  # pm-lint: allow PM004 -- intervals grouped by their evidence-backed tick
            list
        )
        for entry in self.entries.values():
            span = entry.span
            if span.tick is None:
                self.unassigned_count += 1
            else:
                owned[span.tick].append(span)
        for tick, spans in owned.items():
            self.counts[tick] = len(spans)
            primary = [
                span for span in spans if span.kind == "workflow" and span.agent in ("main_cog", "inner_thought")
            ]
            workflows = [span for span in spans if span.kind == "workflow"]
            measured = primary or workflows or spans
            basis = "Cognition workflow" if primary else "Owning workflows" if workflows else "Recorded activity"
            end = max(span.ended or span.started for span in measured) if all(span.ended for span in measured) else None
            observed = end or max(span.ended or span.started for span in spans)
            self.bounds[tick] = CycleBounds(min(span.started for span in measured), end, observed, basis)
        self.timeline = sorted((entry.span for entry in self.entries.values()), key=attrgetter("started", "id"))

    def link_parent(self, span: MeasuredSpan, group: list[SpanEntry], root: SpanEntry | None) -> None:
        if span.parent_id:
            if span.parent_id not in self.entries:
                span.parent_basis = "Recorded parent ID; parent receipt unavailable"
            return
        if span.kind == "workflow":
            return
        if span.kind == "model" and span.attempt and "attempt:" + span.attempt in self.entries:
            parent = self.entries["attempt:" + span.attempt].span
            span.parent_id, span.parent_basis, span.build = parent.id, "Recorded compiler attempt", parent.build
            return
        # Older SQL model calls have no native thread ID. A single enclosing
        # phase can explain its scope; overlapping codelet workers cannot.
        candidates: list[MeasuredSpan] = []
        for item in group:
            possible = item.span
            if possible.id == span.id or possible.kind in ("model", "workflow") or not contains(possible, span):
                continue
            if (
                span.process_id is not None
                and possible.process_id is not None
                and span.process_id != possible.process_id
            ):
                continue
            if span.thread_id is not None and possible.thread_id is not None and span.thread_id != possible.thread_id:
                continue
            if (span.thread_id is None or possible.thread_id is None) and possible.kind not in ("phase", "triage"):
                continue
            candidates.append(possible)
        # When siblings overlap, choosing the shortest would invent an owner.
        deepest = [
            candidate
            for candidate in candidates
            if all(other.id == candidate.id or contains(other, candidate) for other in candidates)
        ]
        if len(deepest) == 1:
            chosen = deepest[0]
            span.parent_id = chosen.id
            span.parent_basis = (
                "Same thread and enclosing interval"
                if chosen.thread_id is not None and span.thread_id is not None
                else "Unique enclosing operation in the same invocation"
            )
            if span.kind == "model":
                if chosen.kind == "codelet" and chosen.label != span.label:
                    span.label += " · " + chosen.label
                elif not span.operation_key and chosen.kind != "codelet":
                    span.label = f"{chosen.label} · model call"
                if chosen.kind == "triage":
                    span.build, span.attempt = chosen.build, chosen.attempt
        elif root:
            span.parent_id, span.parent_basis = root.span.id, "Recorded workflow invocation"

    def selected(self, request: ProfileQuery) -> list[MeasuredSpan]:
        windows = [self.bounds[tick] for tick in request.cycles if tick in self.bounds]
        matches: list[MeasuredSpan] = []
        for span in self.timeline:
            if span.tick in request.cycles or (request.unassigned and span.tick is None):
                matches.append(span)
                continue
            # An unfinished interval has a known start only. A crashed process
            # cannot establish that its last open operation continued forever.
            end = span.ended or span.started
            if any(span.started <= window.observed_until and end >= window.started for window in windows):
                matches.append(span)
        return matches

    def detail(self, db: sqlite3.Connection, key: str, page: EvidencePage) -> ProfileDetail:
        if key not in self.entries:
            raise KeyError(f"No recorded profiler span {key}.")
        entry = self.entries[key]
        span = entry.span
        evidence = entry.evidence
        inputs = list(dict.fromkeys((*entry.inputs, *(evidence.knoxel_ids if evidence else ()))))
        outputs = list(dict.fromkeys((*entry.outputs, *(evidence.outputs if evidence else ()))))
        retrieved = evidence.retrieved_record_ids if evidence else []
        section = slice(page.offset, page.offset + page.limit)
        if evidence:
            evidence = evidence.model_copy(
                update={  # pm-lint: allow PM005 -- project the selected evidence page
                    "knoxel_ids": evidence.knoxel_ids[section],
                    "outputs": evidence.outputs[section],
                    "retrieved_record_ids": retrieved[section],
                }
            )
        document = ProfileDetail(
            span=span,
            evidence=evidence,
            input_ids=inputs[section],
            input_total=len(inputs),
            output_ids=outputs[section],
            output_total=len(outputs),
            retrieved_ids=retrieved[section],
            retrieved_total=len(retrieved),
            record_offset=page.offset,
            record_limit=page.limit,
            envelopes=list(entry.envelopes),
            input_topics=list(entry.topics),
            correlations=list(entry.correlations),
            model=entry.model,
            prompt_tokens=entry.prompt_tokens,
            completion_tokens=entry.completion_tokens,
        )
        if span.kind in ("workflow", "commit") and span.invocation:
            # The root can have a large memory read-set. Fetch only the first
            # page if no operation-specific inputs were recorded.
            if not inputs:
                refs = commit_records(db, span.invocation, "inputs", page)
                document.input_ids, document.input_total = refs.ids, refs.total
            if not outputs:
                refs = commit_records(db, span.invocation, "outputs", page)
                document.output_ids, document.output_total = refs.ids, refs.total
        if span.kind == "model" and span.source == "model_call_instances":
            usage = db.execute(
                """SELECT response ->> '$.usage.prompt_tokens',response ->> '$.usage.completion_tokens'
                FROM model_call_instances WHERE id=? AND json_valid(response)""",
                (span.call,),
            ).fetchone()
            if usage:
                document.prompt_tokens, document.completion_tokens = usage
            if (
                span.build
                and db.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='compiler_record_uses'"
                ).fetchone()
            ):
                included = db.execute(
                    """SELECT DISTINCT record_id FROM compiler_record_uses WHERE build_id=? AND included=1
                    ORDER BY record_id""",
                    (span.build,),
                )
                used = [record_id for (record_id,) in included]
                document.input_ids, document.input_total = used[section], len(used)
        if span.kind == "triage" or (span.kind == "model" and span.validation):
            (document.diagnostic,) = db.execute(
                """SELECT coalesce(receipt ->> '$.diagnostic','') FROM compiler_attempts
                                               WHERE attempt_id=?""",
                (span.attempt,),
            ).fetchone()
        all_ids = list(dict.fromkeys((*document.input_ids, *document.output_ids, *document.retrieved_ids)))
        if all_ids:
            placeholders = ",".join("?" for _ in all_ids)
            rows = db.execute(
                f"""SELECT id,payload ->> '$.__type__',subtype,feature_subtype,substr(payload ->> '$.data.content',1,220)
                    FROM knoxels WHERE id IN ({placeholders})""",
                all_ids,
            )
            document.records = [
                ProfileRecord(id=record, kind=kind, subtype=subtype, feature_subtype=feature, label=label or kind)
                for record, kind, subtype, feature, label in rows
            ]
        return document


def commit_records(
    db: sqlite3.Connection, invocation: str, side: Literal["inputs", "outputs"], page: EvidencePage
) -> RecordReferences:
    path = "causal,'$.input_ids'" if side == "inputs" else "receipt,'$.added_ids'"
    row = db.execute(f"SELECT json_array_length({path}) FROM commits WHERE id=?", (invocation,)).fetchone()
    if row is None or not row[0]:
        return RecordReferences([], 0)
    records = db.execute(
        f"SELECT value FROM commits,json_each({path}) WHERE commits.id=? LIMIT ? OFFSET ?",
        (invocation, page.limit, page.offset),
    )
    return RecordReferences([value for (value,) in records], row[0])
