"""Format declared source metadata without interpreting a quote or a protocol turn.

The adapter supplies the meanings and preservation limits. A source may authorize
one message containing several complete records from the same scope. The group is
rebuilt from surviving items on every fit. Unannotated turns take the original path.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from enum import StrEnum
import re
from typing import Literal
from xml.sax.saxutils import escape

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator

from pm.context_render.turns import Content, Text, Turn
from pm.records.base import RecordScope


class DisplayValue(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class PresentationStyle(StrEnum):
    Compact = "compact"
    Markdown = "markdown"
    Xml = "xml"


class TimeMode(StrEnum):
    Absolute = "absolute"
    Grouped = "grouped"
    Relative = "relative"
    YearRelative = "year_relative"
    Coarse = "coarse"
    Omitted = "omitted"


class DisplayTime(DisplayValue):
    """A missing event instant means unknown, even when creation time is known."""

    kind: Literal["event", "observation", "creation", "anchor"]
    instant: AwareDatetime | None = None
    precision: Literal["day", "minutes", "seconds", "microseconds"] = "microseconds"
    allow_date_only: bool = False
    allow_omission: bool = False

    @model_validator(mode="after")
    def anchor_comes_from_snapshot(self) -> DisplayTime:
        if self.kind == "anchor" and self.instant is not None:
            raise ValueError("An anchor field reads the snapshot anchor.")
        return self


class NumberBand(DisplayValue):
    minimum: Decimal
    label: str = Field(min_length=1)


class TypedNumber(DisplayValue):
    """An exact operational value or a measured intensity with declared verbal bands."""

    label: str = Field(min_length=1)
    scale: Literal["count", "coordinate", "threshold", "probability", "intensity", "quantity"]
    value: Decimal = Field(max_digits=64, decimal_places=32)
    units: str = ""
    places: int | None = Field(default=None, ge=0, le=32)
    verbal_bands: tuple[NumberBand, ...] = ()

    @model_validator(mode="after")
    def validate_scale(self) -> TypedNumber:
        if self.scale == "count" and (self.value < 0 or self.value != self.value.to_integral_value()):
            raise ValueError(f"{self.label}: counts require a nonnegative integer.")
        if self.scale in ("intensity", "probability") and not 0 <= self.value <= 1:
            raise ValueError(f"{self.label}: normalized values require the interval [0, 1].")
        if self.places is not None and Decimal(format(self.value, f".{self.places}f")) != self.value:
            raise ValueError(f"{self.label}: {self.places} places would round the declared value {self.value}.")
        if self.verbal_bands:
            thresholds = [band.minimum for band in self.verbal_bands]
            if self.scale != "intensity" or thresholds[0] != 0 or thresholds != sorted(set(thresholds)) or thresholds[-1] > 1:
                raise ValueError("Verbal bands require an intensity and strictly increasing lower bounds from zero to one.")
        return self

    def display(self, verbalize: bool) -> str:
        spec = "f" if self.places is None else f".{self.places}f"
        result = f"{self.label}: {format(self.value, spec)}"
        if self.units:
            result += " " + self.units
        if verbalize and self.verbal_bands:
            label = next(band.label for band in reversed(self.verbal_bands) if self.value >= band.minimum)
            result += f" ({label})"
        return result


class Attribution(DisplayValue):
    entity_id: int
    name: str = Field(min_length=1)

    def display(self) -> str:
        return f"{self.name} (entity {self.entity_id})"


class DisplayFields(DisplayValue):
    """A source-owned projection. A speaker identifies the author of an utterance."""

    scope: RecordScope
    speaker: Attribution | None = None
    observer: Attribution | None = None
    epistemic: str | None = Field(default=None, min_length=1)
    qualifiers: tuple[str, ...] = ()
    times: tuple[DisplayTime, ...] = ()
    numbers: tuple[TypedNumber, ...] = ()

    @model_validator(mode="after")
    def distinct_fields(self) -> DisplayFields:
        if len({item.kind for item in self.times}) != len(self.times):
            raise ValueError("Each time meaning needs exactly one field within a display.")
        return self


class LiftField(StrEnum):
    Scope = "scope"
    Observer = "observer"
    Epistemic = "epistemic"
    Qualifiers = "qualifiers"


class FieldLayout(DisplayValue):
    """An explicit permission to combine ordinary record messages within a source."""

    group_items: bool = False
    speaker_runs: bool = False
    lift: tuple[LiftField, ...] = ()
    time: TimeMode = TimeMode.Absolute
    utc_offset_minutes: int = Field(default=0, ge=-1439, le=1439)
    verbalize_numbers: bool = False

    @model_validator(mode="after")
    def require_group(self) -> FieldLayout:
        if not self.group_items and (self.speaker_runs or self.lift or self.time is TimeMode.Grouped):
            raise ValueError("Speaker runs, field lifting and day headers require explicit group_items permission.")
        return self


@dataclass(frozen=True, slots=True)
class DisplayRow:
    key: str
    source: str
    fields: DisplayFields
    turn: Turn
    label: str
    reference: str
    detail: str
    layout: FieldLayout


class DisplayGroupReceipt(DisplayValue):
    source: str
    item_keys: tuple[str, ...]
    lifted: tuple[LiftField, ...]
    day_headers: tuple[str, ...]
    speaker_headers_at: tuple[str, ...]
    anchor: AwareDatetime | None


@dataclass(frozen=True, slots=True)
class PrintedFieldGroup:
    turn: Turn
    receipt: DisplayGroupReceipt


def field_heading(fields: DisplayFields, field: LiftField) -> str:
    if field is LiftField.Scope:
        return f"Scope: reality {fields.scope.reality_id}/{fields.scope.frame.value}"
    if field is LiftField.Observer:
        return f"Observer: {fields.observer.display()}" if fields.observer else ""
    if field is LiftField.Epistemic:
        return f"Epistemic status: {fields.epistemic}" if fields.epistemic else ""
    return "Qualifiers: " + ", ".join(fields.qualifiers) if fields.qualifiers else ""


def same_field(first: DisplayFields, other: DisplayFields, field: LiftField) -> bool:
    if field is LiftField.Scope:
        return first.scope == other.scope
    if field is LiftField.Observer:
        return first.observer == other.observer
    if field is LiftField.Epistemic:
        return first.epistemic == other.epistemic
    return first.qualifiers == other.qualifiers


def anchor_time(anchor: datetime | None, zone: timezone) -> datetime:
    if anchor is None or anchor.utcoffset() is None:
        raise ValueError("This time display requires a timezone-aware snapshot anchor.")
    return anchor.astimezone(zone)


def time_heading(item: DisplayTime, layout: FieldLayout, anchor: datetime | None, *, frozen: bool) -> str:
    mode = layout.time
    if mode is TimeMode.Omitted:
        if not item.allow_omission:
            raise ValueError(f"{item.kind} time is required by its preservation contract.")
        return ""
    if frozen and (mode in (TimeMode.Relative, TimeMode.YearRelative) or item.kind == "anchor"):
        raise ValueError("An anchor-dependent time display cannot be frozen across invocations.")
    zone = timezone(timedelta(minutes=layout.utc_offset_minutes))
    instant = anchor_time(anchor, zone) if item.kind == "anchor" else item.instant
    label = item.kind.capitalize() + " time: "
    if instant is None:
        return label + "unknown"
    instant = instant.astimezone(zone)
    if mode is TimeMode.Coarse and item.precision != "day" and not item.allow_date_only:
        raise ValueError(f"{item.kind} time requires {item.precision} precision.")
    if mode is TimeMode.Relative:
        reference = anchor_time(anchor, zone)
        # Truncate both endpoints to the declared source precision before subtraction.
        if item.precision == "day":
            delta = instant.date() - reference.date()
        else:
            reference = datetime.fromisoformat(reference.isoformat(timespec=item.precision))
            delta = datetime.fromisoformat(instant.isoformat(timespec=item.precision)) - reference
        direction = "before" if delta < timedelta(0) else "after"
        return f"{label}{abs(delta)} {direction} anchor {reference.isoformat()}"
    if item.precision == "day" or mode is TimeMode.Coarse:
        stamp = f"{instant.date().isoformat()} {zone.tzname(None)}"
    else:
        stamp = instant.isoformat(sep=" ", timespec=item.precision)
    if mode is TimeMode.YearRelative:
        reference = anchor_time(anchor, zone)
        if instant.year == reference.year:
            stamp = "in anchor year " + str(reference.year) + ", " + stamp[5:]
    if mode is TimeMode.Grouped and item.kind == "event":
        stamp = stamp.split(" ", 1)[1]
    return label + stamp


def print_field_group(rows: list[DisplayRow], style: PresentationStyle,
                      anchor: datetime | None, *, frozen: bool) -> PrintedFieldGroup:
    """Print one group of compatible rows. Full agreement compares typed values."""
    first = rows[0]
    layout = first.layout
    common = tuple(field for field in layout.lift if len(rows) > 1 and field_heading(first.fields, field)
                   and all(same_field(first.fields, row.fields, field) for row in rows))
    content = Content("<group>\n" if style is PresentationStyle.Xml else "")
    headings = [field_heading(first.fields, field) for field in common]
    for heading in headings:
        if heading:
            content += display_heading(heading, style)
    previous_day: str | None = None
    previous_speaker: Attribution | None = None
    previous_fields: DisplayFields | None = None
    days: list[str] = []
    speaker_starts: list[str] = []
    uses_anchor = False
    for position, row in enumerate(rows, 1):
        fields = row.fields
        if layout.time is TimeMode.Grouped:
            event = next((item for item in fields.times if item.kind == "event"), None)
            zone = timezone(timedelta(minutes=layout.utc_offset_minutes))
            day = event.instant.astimezone(zone).date().isoformat() if event and event.instant else "unknown"
            if day != previous_day:
                days.append(day)
                content += display_heading("Event date: " + day, style)
                previous_day = day
                previous_speaker = None
        same_attribution = (previous_fields is not None and previous_fields.observer == fields.observer
                            and previous_fields.epistemic == fields.epistemic and previous_fields.qualifiers == fields.qualifiers)
        if fields.speaker and (not layout.speaker_runs or fields.speaker != previous_speaker or not same_attribution or row.detail != "full"):
            content += display_heading("Source speaker: " + fields.speaker.display(), style)
            speaker_starts.append(row.key)
        previous_speaker = fields.speaker if row.detail == "full" else None
        previous_fields = fields
        if style is PresentationStyle.Xml:
            content += f'<item position="{position}">\n'
        else:
            content += display_heading(f"Item {position}", style)
        labels = [row.reference, row.label]
        if row.detail != "full":
            labels.append("View: " + row.detail)
        labels.extend(field_heading(fields, field) for field in LiftField if field not in common)
        labels.extend(time_heading(item, layout, anchor, frozen=frozen) for item in fields.times)
        if fields.times and (layout.time in (TimeMode.Relative, TimeMode.YearRelative) or
                layout.time is not TimeMode.Omitted and any(item.kind == "anchor" for item in fields.times)):
            uses_anchor = True
        labels.extend(number.display(layout.verbalize_numbers) for number in fields.numbers)
        for label in labels:
            if label:
                content += display_heading(label, style)
        for note in row.turn.content.notes:
            content += display_heading("Source note: " + note, style)
        if style is PresentationStyle.Xml:
            parts = tuple(Text(escape(part.text)) if isinstance(part, Text) else part for part in row.turn.content.parts)
            content += "<body>"
            content += Content(parts)
            content += "</body></item>\n"
        elif style is PresentationStyle.Markdown:
            for part in row.turn.content.parts:
                if isinstance(part, Text):
                    longest = max((len(run) for run in re.findall(r"`+", part.text)), default=0)
                    fence = "`" * max(3, longest + 1)
                    content += fence + "\n" + part.text + "\n" + fence + "\n"
                else:
                    content += Content(part)
        else:
            content += "Body:\n"
            content += Content(row.turn.content.parts)
            content += "\n"
    if style is PresentationStyle.Xml:
        content += "</group>"
    receipt = DisplayGroupReceipt(source=first.source, item_keys=tuple(row.key for row in rows), lifted=common,
        day_headers=tuple(days), speaker_headers_at=tuple(speaker_starts), anchor=anchor if uses_anchor else None)
    return PrintedFieldGroup(Turn(first.turn.role, content, name=first.turn.name), receipt)


def display_heading(value: str, style: PresentationStyle) -> str:
    if style is PresentationStyle.Xml:
        return "<heading>" + escape(value) + "</heading>\n"
    if style is PresentationStyle.Markdown:
        return "### " + value + "\n"
    return value + "\n"


@dataclass(frozen=True, slots=True)
class PrintedSource:
    turns: list[Turn]
    groups: list[DisplayGroupReceipt]
    row_counts: list[int]


def print_source_rows(rows: list[DisplayRow | Turn], style: PresentationStyle, anchor: datetime | None,
                      *, frozen: bool) -> PrintedSource:
    """Only explicit grouping can combine consecutive synthetic display turns."""
    turns: list[Turn] = []
    groups: list[DisplayGroupReceipt] = []
    counts: list[int] = []
    index = 0
    while index < len(rows):
        first = rows[index]
        index += 1
        if isinstance(first, Turn):
            turns.append(first)
            counts.append(1)
            continue
        group = [first]
        while first.layout.group_items and index < len(rows):
            row = rows[index]
            if (isinstance(row, Turn) or first.source != row.source or first.fields.scope != row.fields.scope
                    or first.turn.role != row.turn.role or first.turn.name != row.turn.name):
                break
            group.append(row)
            index += 1
        printed = print_field_group(group, style, anchor, frozen=frozen)
        counts.append(len(group))
        turns.append(printed.turn)
        groups.append(printed.receipt)
    return PrintedSource(turns, groups, counts)
