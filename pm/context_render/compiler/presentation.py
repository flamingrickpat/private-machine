"""Print selected views and their field-specific reference guide.

Ordering and framing are presentation concerns. References come from the
displayed view's grant. Printable text never supplies an implicit grant.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from xml.sax.saxutils import escape, quoteattr

from pm.context_render.compiler.contracts import (
    AliasMap, BuildSnapshot, Candidate, CitationMap, Detail, DisplayAlias, FieldCitations, Interleave, MessageNode,
    PresentationDocument, PresentationStyle, RenderSpan, ResolvedSpec, TaskContract,
)
from pm.records.base import RecordScope
from pm.context_render.turns import Content, Role, Text, Turn
from pm.context_render.budget import TokenEstimator
from pm.context_render.compiler.display_fields import DisplayGroupReceipt, DisplayRow, FieldLayout, PrintedSource, print_source_rows
from pm.context_render.provenance import CodeSite
from pm.context_render.compiler.render_map import RenderMap, display_text


@dataclass(frozen=True, slots=True)
class SelectedView:
    candidate: Candidate
    detail: Detail
    turn: Turn
    cite_fields: tuple[str, ...]

    @classmethod
    def full(cls, candidate: Candidate) -> SelectedView:
        return cls(candidate, Detail.Full, candidate.turn, candidate.cite_fields)


@dataclass(frozen=True, slots=True)
class ChronologicalTurn:
    candidate: Candidate
    turn: Turn
    source_index: int
    event_end: datetime | None
    scope: RecordScope | None
    tick: int
    sub_tick: int

    def order(self) -> tuple[bool, datetime, int, int, int, str]:
        instant = self.event_end or datetime.min.replace(tzinfo=timezone.utc)
        return self.event_end is not None, instant, self.tick, self.sub_tick, self.candidate.record_id or 0, self.candidate.key


@dataclass(frozen=True, slots=True)
class PrintedLayout:
    presentation: PresentationDocument
    aliases: AliasMap
    citations: CitationMap
    spans: tuple[RenderSpan, ...]


class GapLimitExceeded(ValueError):
    """Adding a selected view would violate the declared timeline placement."""


@dataclass(frozen=True, order=True, slots=True)
class TimelinePosition:
    event_time: datetime
    key: str
    revision: str
    view: SelectedView = field(compare=False)


def interleave_views(spine_source: str, policy: Interleave, views: tuple[SelectedView, ...],
                     estimator: TokenEstimator) -> tuple[SelectedView, ...]:
    spine: list[TimelinePosition] = []
    fill: list[TimelinePosition] = []
    for view in views:
        candidate = view.candidate
        if candidate.source not in (spine_source, policy.fill_source):
            continue
        allowed_role = policy.spine_role if candidate.source == spine_source else policy.fill_role
        if allowed_role is not None and allowed_role != view.turn.role:
            raise ValueError(f"{candidate.key}: timeline policy would reassign {view.turn.role} to {allowed_role}.")
        when = candidate.event_time
        if when is None or when.utcoffset() is None:
            raise ValueError(f"{candidate.key}: interleaving requires a timezone-aware event time.")
        position = TimelinePosition(when, candidate.key, candidate.revision, view)
        if candidate.source == spine_source:
            spine.append(position)
        else:
            fill.append(position)
    groups: list[list[TimelinePosition]] = []
    for position in sorted(spine):
        if groups:
            previous = groups[-1][-1]
            gap = (position.event_time - previous.event_time).total_seconds()
            split = (len(groups[-1]) >= policy.max_spine_items or
                     policy.split_on_day and previous.event_time.date() != position.event_time.date() or
                     policy.split_gap_seconds is not None and gap > policy.split_gap_seconds)
            if not split:
                groups[-1].append(position)
                continue
        groups.append([position])
    gaps: list[list[TimelinePosition]] = [[] for _ in range(len(groups) + 1)]
    for position in sorted(fill):
        index = len(groups)
        inside = False
        for group_index, group in enumerate(groups):
            if position < group[0]:
                index = group_index
                break
            if position <= group[-1]:
                index = group_index if policy.inside == "before" else group_index + 1
                inside = True
                break
        if not inside and (index == 0 and not policy.leading or index == len(groups) and not policy.trailing):
            raise GapLimitExceeded(f"{position.key}: leading or trailing placement disabled.")
        gaps[index].append(position)
    ordered: list[SelectedView] = []
    for index, items in enumerate(gaps):
        if policy.max_fill_items is not None and len(items) > policy.max_fill_items:
            raise GapLimitExceeded(f"{spine_source} gap {index} exceeds its item limit.")
        if items and policy.max_fill_tokens is not None:
            cost = estimator.estimate(tuple(item.view.turn for item in items)) - estimator.estimate(())
            if cost > policy.max_fill_tokens:
                raise GapLimitExceeded(f"{spine_source} gap {index} exceeds its token limit.")
        ordered.extend(item.view for item in items)
        if index < len(groups):
            ordered.extend(item.view for item in groups[index])
    return tuple(ordered)


def print_view(view: SelectedView, style: PresentationStyle) -> Turn:
    turn = view.turn
    label = view.candidate.label
    if not label:
        return turn
    if turn.tool_call_id or turn.tool_calls or turn.provider_state or turn.role is Role.Tool:
        raise ValueError(f"{view.candidate.key}: a presentation label cannot decorate protocol state.")
    if style is PresentationStyle.Xml:
        parts = list(turn.content.parts)
        for index, part in enumerate(parts):
            if isinstance(part, Text):
                parts[index] = Text(escape(part.text))
        content = Content(tuple(parts), notes=turn.content.notes)
        content = Content(f"<item label={quoteattr(label)}>") + content + "</item>"
    else:
        heading = f"### {label}\n" if style is PresentationStyle.Markdown else f"{label}\n"
        content = Content(heading) + turn.content
    return Turn(turn.role, content, name=turn.name)


def print_layout(contract: TaskContract, spec: ResolvedSpec, layout: tuple[MessageNode, ...],
                 selected: tuple[SelectedView, ...], estimator: TokenEstimator, snapshot: BuildSnapshot,
                 *, include_guide: bool = True, compose_frames: bool = True, frozen: bool = False,
                 trace: bool = False) -> PrintedLayout:
    turns: list[Turn] = []
    aliases: list[DisplayAlias] = []
    visible: list[SelectedView] = []
    field_groups: list[DisplayGroupReceipt] = []
    origins = RenderMap(CodeSite.definition(print_view) if trace else None)  # pm-lint: allow PM003 -- read source coordinates of the concrete formatter
    native_references: dict[int | str, str] = {}  # pm-lint: allow PM004 -- local alias indexed by native int record ID or str claim ID
    spines = {p.source: p.interleave for p in spec.sources if p.interleave is not None}
    fills = {i.fill_source for i in spines.values()}
    source_turns: dict[str,list[Turn]] = {}  # pm-lint: allow PM004 -- projected turns keyed by source slot
    policies = {p.source:p for p in spec.sources}
    timeline_sources = {segment.value for frame in spec.frames if frame.kind == "chronological" for segment in frame.segments}
    timeline_rows: list[ChronologicalTurn] = []
    records = {record.identity.key.record_id: record for record in snapshot.records}
    for node in layout:
        if node.source in fills:
            continue
        for block in spec.instructions:
            if not spec.frames and block.source == node.source:
                if trace:
                    origins.literal(len(turns), 0, len(block.text), node.source, "instruction", CodeSite.here())
                turns.append(Turn(block.role, block.text))
        interleave = spines.get(node.source)
        group = (interleave_views(node.source, interleave, selected, estimator) if interleave is not None else
                 tuple(view for view in selected if view.candidate.source == node.source))
        source_turns[node.source] = []
        policy = policies.get(node.source)
        has_heading = bool(group and policy and policy.label and node.source not in timeline_sources)
        if has_heading and policy is not None:
            label = Turn(group[0].turn.role,policy.label)
            source_turns[node.source].append(label)
        rows: list[DisplayRow | Turn] = []
        for view in group:
            visible.append(view)
            candidate = view.candidate
            turn = view.turn
            reference = ""
            if candidate.record_id is not None or candidate.claim_id is not None:
                target = candidate.record_id if candidate.record_id is not None else candidate.claim_id
                assert target is not None
                if contract.use_local_aliases:
                    number = len(native_references.keys()) + 1
                    is_record = candidate.record_id is not None
                    reference_number = str(number) if is_record else f"c{number}"
                    displayed = native_references.setdefault(target, reference_number)
                    if turn.tool_call_id or turn.tool_calls or turn.provider_state or turn.role is Role.Tool:
                        raise ValueError(f"{candidate.key}: a reference label cannot modify tool or provider protocol.")
                    reference_label = "Record reference" if is_record else "Claim reference"
                    reference = f"[{displayed}]" if node.source in timeline_sources else f"{reference_label} {displayed}"
                else:
                    displayed = str(target)
                aliases.append(DisplayAlias(key=candidate.key, display=displayed,
                                            record_id=candidate.record_id, claim_id=candidate.claim_id))
            display_fields = candidate.display_fields
            if display_fields is not None:
                if turn.tool_call_id or turn.tool_calls or turn.provider_state or turn.role is Role.Tool:
                    raise ValueError(f"{candidate.key}: typed display fields cannot decorate tool or provider protocol.")
                source_policy = policies.get(candidate.source)
                field_layout = source_policy.field_layout if source_policy and source_policy.field_layout else FieldLayout()
                rows.append(DisplayRow(candidate.key, candidate.source, display_fields, turn, candidate.label, reference,
                                       view.detail.value, field_layout))
            else:
                turn = print_view(view, spec.params.presentation)
                if reference:
                    turn = Turn(turn.role, Content(reference + (" " if node.source in timeline_sources else "\n")) + turn.content, name=turn.name)
                rows.append(turn)
        if node.source in timeline_sources:
            # Grouping before the cross-source sort could join records from different days.
            printed = PrintedSource(turns=[], groups=[], row_counts=[])
            for index, (row, view) in enumerate(zip(rows, group, strict=True)):
                single = print_source_rows([row], spec.params.presentation, snapshot.event_anchor, frozen=frozen)
                turn = single.turns[0]
                candidate = view.candidate
                record = records.get(candidate.record_id) if candidate.record_id is not None else None
                instant = record.event_end if record else candidate.event_time
                if instant is not None:
                    instant = instant.replace(tzinfo=timezone.utc) if instant.tzinfo is None else instant.astimezone(timezone.utc)
                scope = record.identity.scope if record else None
                tick = 0
                if record is not None:
                    tick = record.tick_id if record.basis_tick_id is None else record.basis_tick_id
                timeline_rows.append(ChronologicalTurn(candidate, turn, index, instant, scope,
                                                       tick, record.sub_tick_id if record else 0))
                printed.turns.append(turn)
                printed.row_counts.append(1)
                printed.groups.extend(single.groups)
        else:
            printed = print_source_rows(rows, spec.params.presentation, snapshot.event_anchor, frozen=frozen)
        if trace:
            heading = policy.label if has_heading and policy else ""
            origins.source(node.source, tuple(view.candidate for view in group), printed, heading,
                           len(turns), contract.use_local_aliases, CodeSite.here())
        source_turns[node.source].extend(printed.turns)
        field_groups.extend(printed.groups)
        turns.extend(source_turns[node.source])
        if policy is not None and policy.max_tokens is not None:
            used = estimator.estimate(source_turns[node.source]) - estimator.estimate(())
            if used > policy.max_tokens:
                raise GapLimitExceeded(f"Source {node.source} exceeds its {policy.max_tokens} token allowance.")
    alias_map = AliasMap(entries=tuple(aliases))
    by_key = {alias.key: alias for alias in aliases}
    fields: list[FieldCitations] = []
    guide: list[str] = []
    for field in contract.citation_fields:
        authorized = tuple(by_key[view.candidate.key] for view in visible if field in view.cite_fields)
        fields.append(FieldCitations(field=field, targets=authorized))
        values = ", ".join(dict.fromkeys(f'"{target.display}"' if target.claim_id is not None else target.display
                                         for target in authorized))
        guide.append(f"{field}: [{values}]")
    guide_text = ("Allowed references by output field. Use only the listed values for that field.\n" +
                  "\n".join(guide)) if guide and include_guide else ""
    if spec.frames and compose_frames:
        origins.spans.clear()
        turns = frame_messages(spec, snapshot, source_turns, origins, timeline_rows, guide_text)  # pm-lint: allow PM005 -- rendered turns keyed by source slot
    if guide_text and not any(frame.kind == "citations" for frame in spec.frames):
        turns.append(Turn(Role.User, guide_text))
        if trace:
            origins.literal(len(turns)-1, 0, len(guide_text), "citations", "field citation guide", CodeSite.here())
    keys = tuple(view.candidate.key for view in visible)
    presentation = PresentationDocument(messages=tuple(turns), layout=layout, style=spec.params.presentation,
                                         displayed_keys=keys, field_groups=tuple(field_groups))
    return PrintedLayout(presentation, alias_map, CitationMap(fields=tuple(fields)), tuple(origins.spans))


def chronological_message(ordered: list[ChronologicalTurn], role: Role, spec: ResolvedSpec,
                          origins: RenderMap, message_index: int) -> Turn:
    """Combine the fitted evidence into dated paragraphs and retain source coordinates."""
    content = Content("Earlier events")
    previous_day = ""
    previous_scope: RecordScope | None = None
    previous_source = ""
    headings = {policy.source: policy.label for policy in spec.sources}
    for row in ordered:
        turn = row.turn
        if turn.role != role or turn.tool_call_id or turn.tool_calls or turn.provider_state or turn.name:
            raise ValueError(f"{row.candidate.key}: chronology requires ordinary evidence in the frame role.")
        day = row.event_end.date().isoformat() + " UTC" if row.event_end else "Undated"
        if day != previous_day:
            content += "\n\n" + day
            previous_day = day
        if row.scope != previous_scope:
            scope_label = f"reality {row.scope.reality_id}/{row.scope.frame.value}" if row.scope else "scope unrecorded"
            content += " (" + scope_label + ")"
            previous_scope = row.scope
        source = row.candidate.source
        if source != previous_source and headings.get(source):
            content += "\n" + headings[source]
        previous_source = source
        content += "\n" + (row.event_end.strftime("%H:%M ") if row.event_end else "")
        origins.embed_turn(source, row.source_index, message_index, content)
        content += turn.content
    return Turn(role, content)


def frame_messages(spec: ResolvedSpec, snapshot: BuildSnapshot, source_turns: dict[str,list[Turn]],  # pm-lint: allow PM004 -- projected turns indexed by declared source slot
                   origins: RenderMap, timeline_rows: list[ChronologicalTurn], guide_text: str) -> list[Turn]:
    """Render typed segments once, preserving literal input and native media parts."""
    trace = origins.plain_rule is not None
    inputs = {item.name:item.text for item in snapshot.inputs}
    resources = {item.name:item.text for item in snapshot.resources}
    blocks = {block.source:block.text for block in spec.instructions}
    flags = {flag.name:flag.value for flag in snapshot.conditions}
    result: list[Turn] = []
    for frame in spec.frames:
        if frame.when is not None and not flags[frame.when]:
            continue
        if frame.kind == "citations":
            if guide_text:
                if trace:
                    origins.literal(len(result), 0, len(guide_text), "citations", "field citation guide", CodeSite.here())
                result.append(Turn(Role.User, guide_text))
            continue
        if frame.kind == "chronological":
            sources = {segment.value for segment in frame.segments}
            ordered = sorted((row for row in timeline_rows if row.candidate.source in sources), key=ChronologicalTurn.order)
            if not ordered:
                continue
            result.append(chronological_message(ordered, frame.role, spec, origins, len(result)))
            continue
        if frame.kind in ("protocol","interleave","shared"):
            for segment in frame.segments:
                if segment.value in source_turns:
                    origins.place_source(segment.value, len(result))
                    result.extend(source_turns[segment.value])
            continue
        content = Content(())
        for segment in frame.segments:
            beginning = len(display_text(content)) if trace else 0
            if segment.kind == "source":
                for index, turn in enumerate(source_turns[segment.value]):
                    if turn.role != frame.role or turn.tool_calls or turn.tool_call_id or turn.provider_state or turn.name:
                        raise ValueError(f"{segment.value}: a source slot cannot flatten or reassign a protocol turn.")
                    if content.parts:
                        content += "\n\n"
                    origins.embed_turn(segment.value, index, len(result), content)
                    content += turn.content
            elif segment.kind == "literal":
                content += segment.value
            elif segment.kind == "block":
                content += blocks[segment.value]
            elif segment.kind == "input":
                content += inputs[segment.value]
            elif segment.kind == "resource":
                content += resources[segment.value]
            elif segment.kind == "now":
                if snapshot.event_anchor is None:
                    raise ValueError("A now slot needs a captured event anchor.")
                content += snapshot.event_anchor.isoformat()
            else:
                raise ValueError(f"Unresolved segment {segment.kind}.")
            if trace and segment.kind != "source":
                source = segment.value if segment.kind != "literal" else "literal"
                origins.literal(len(result), beginning, len(display_text(content)), source, "frame " + segment.kind, CodeSite.here())
        if content.parts:
            result.append(Turn(frame.role, content))
    return result
