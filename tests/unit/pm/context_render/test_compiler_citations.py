"""Structural conformance for per-field schema enums, empty forms and reference scope."""
from __future__ import annotations

import unittest
from typing import Literal

from pydantic import BaseModel, Field

from pm.llm.compiler_citations import (
    CitationPath, CitationSegment, PathKind, UnsatisfiableCitation, WireSchema, validate_wire_output,
)
from pm.llm.structured import JsonOutputError


class CitedItem(BaseModel):
    reference: int
    year: int


class NamedCitations(BaseModel):
    first: CitedItem
    second: CitedItem
    references: list[int]
    confidence_by_reference: dict[str, int]  # pm-lint: allow PM004 -- schema fixture indexed by reference alias
    reference_by_name: dict[str, int]  # pm-lint: allow PM004 -- schema fixture indexed by evidence name
    nullable: int | None
    optional: int = 0
    alternatives: int | str


def field(name: str) -> CitationSegment:
    return CitationSegment(kind=PathKind.Field, name=name)


class MandatoryList(BaseModel):
    ids: list[int] = Field(min_length=1)
    positive_id: int = Field(gt=0)


class CitedReading(BaseModel):
    kind: Literal["cited"]
    reference: int


class PlainReading(BaseModel):
    kind: Literal["plain"]
    reference: int


class ReadingChoice(BaseModel):
    selected: CitedReading | PlainReading
    ambiguous: CitedItem | PlainReading


class FieldSchemaTests(unittest.TestCase):
    def test_union_members_require_unambiguous_identity(self) -> None:
        schema = WireSchema(ReadingChoice)
        branch = CitationSegment(kind=PathKind.Branch, branch=0)
        schema.restrict(CitationPath(grant="reading", segments=(field("selected"), branch, field("reference"))), ("1",))
        with self.assertRaisesRegex(ValueError, "overlaps"):
            schema.restrict(CitationPath(grant="reading", segments=(field("ambiguous"), branch, field("reference"))), ("1",))

    def test_scoped_shared_definitions_collection_maps_nullable_and_union(self) -> None:
        schema = WireSchema(NamedCitations)
        schema.restrict(CitationPath(grant="first", segments=(field("first"), field("reference"))), ("1",))
        schema.restrict(CitationPath(grant="second", segments=(field("second"), field("reference"))), ("2",))
        schema.restrict(CitationPath(grant="list", segments=(field("references"), CitationSegment(kind=PathKind.Items))), ())
        schema.restrict(CitationPath(grant="keys", segments=(field("confidence_by_reference"), CitationSegment(kind=PathKind.Keys))), ("c3",))
        schema.restrict(CitationPath(grant="values", segments=(field("reference_by_name"), CitationSegment(kind=PathKind.Values))), ("2",))
        schema.restrict(CitationPath(grant="nullable", segments=(field("nullable"),)), ())
        schema.restrict(CitationPath(grant="optional", segments=(field("optional"),)), ())
        union = CitationPath(grant="alternatives", segments=(field("alternatives"), CitationSegment(kind=PathKind.Branch, branch=0)))
        schema.restrict(union, ("1",))
        wire = schema.response_format("Example")
        input_text = ('{"first":{"reference":1,"year":2024},"second":{"reference":2,"year":1},"references":[],'
                      '"confidence_by_reference":{"c3":542},"reference_by_name":{"low":2},"nullable":null,"alternatives":"open"}')
        validate_wire_output(input_text, wire)
        for original, changed in (
            ('"reference":1,', '"reference":2,'), ('"reference":2,', '"reference":1,'),
            ('"references":[]', '"references":[1]'), ('"c3":542', '"c4":542'),
            ('"low":2', '"low":1'), ('"nullable":null', '"nullable":1'),
            ('"nullable":null', '"nullable":null,"optional":1'), ('"alternatives":"open"', '"alternatives":2'),
        ):
            with self.subTest(changed=changed), self.assertRaises(JsonOutputError):
                validate_wire_output(input_text.replace(original, changed), wire)

    def test_impossible_ranges_and_collections_fail_before_inference(self) -> None:
        schema = WireSchema(MandatoryList)
        required_ids = CitationPath(grant="ids", segments=(field("ids"), CitationSegment(kind=PathKind.Items)))
        with self.assertRaises(UnsatisfiableCitation):
            schema.restrict(required_ids, ())
        with self.assertRaises(UnsatisfiableCitation):
            schema.restrict(CitationPath(grant="id", segments=(field("positive_id"),)), ("0", "c1"))
        with self.assertRaisesRegex(ValueError, "explicit branch"):
            WireSchema(NamedCitations).restrict(CitationPath(grant="unselected", segments=(field("alternatives"),)), ("1",))
