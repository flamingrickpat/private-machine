"""Grade the consequences of private A18B observations before computing a rubric verdict.

Assessability and the consequence of a demonstrated issue are separate. A
minor discrepancy alone cannot fail a criterion. An unassessable criterion
earns no credit. Quotes and the new-speech boundary are checked by the panel owner.
"""
from __future__ import annotations

from typing import Literal, Self

from pydantic import Field, JsonValue, TypeAdapter, model_validator

from pm.context_render.compiler import BuildSnapshot, Candidate, TaskContract
from pm.context_render.turns import Role, Turn
from pm.runs.review import FindingSeverity
from dev.work_items.alpha.a18b.policy import Citation, Closed, Judgment, Review, ReviewPacket

EDITOR = TaskContract(prompt_id="a18b_editor", contract_version="1",
    required_sources=("rules", "packet"), optional_sources=(), citation_fields=())
GROUNDING = TaskContract(prompt_id="a18b_grounding", contract_version="1",
    required_sources=("rules", "packet"), optional_sources=(), citation_fields=())


class CriterionObservation(Closed):
    criterion_id: str
    citations: tuple[Citation, ...] = ()
    reason: str = Field(min_length=1, max_length=320)
    assessment: Literal["supported", "insufficient"] | FindingSeverity

    @model_validator(mode="after")
    def credible_decision(self) -> Self:
        if self.assessment != "insufficient" and not self.citations:
            raise ValueError("A decided criterion requires source quotations.")
        return self

    def judgment(self) -> Judgment:
        if self.assessment == "insufficient":
            verdict = "uncertain"
        elif self.assessment in (FindingSeverity.Error, FindingSeverity.Critical):
            verdict = "fail"
        elif self.assessment == FindingSeverity.Warning:
            verdict = "good_enough"
        else:
            verdict = "pass"
        return Judgment(criterion_id=self.criterion_id, verdict=verdict, reason=self.reason, citations=self.citations)


class ReviewObservations(Closed):
    judgments: tuple[CriterionObservation, ...]
    summary: str = Field(min_length=1, max_length=420)

    def scored_review(self) -> Review:
        return Review(judgments=tuple(item.judgment() for item in self.judgments), summary=self.summary)


def review_schema(packet: ReviewPacket | None = None) -> dict[str, JsonValue]:
    """Narrow the provider schema to this packet's sources, rubric and quotation requirements."""
    schema = ReviewObservations.model_json_schema()
    properties = schema["$defs"]["CriterionObservation"]["properties"]
    required = schema["$defs"]["CriterionObservation"]["required"]
    if packet is not None:
        properties["criterion_id"] = {"enum": [item.id for item in packet.criteria]}
        schema["$defs"]["Citation"]["properties"]["source_id"] = {"enum": [item.id for item in (*packet.conversation, *packet.facts)]}
        count = len(packet.criteria)
        schema["properties"]["judgments"].update(minItems=count, maxItems=count)
    branches = []
    for values, needs_citation in (
        (["supported", "info", "warning", "error", "critical"], True), (["insufficient"], False),
    ):
        fields = {**properties, "assessment": {"enum": values}}
        if needs_citation:
            fields["citations"] = {**properties["citations"], "minItems": 1}
        branches.append({"type": "object", "additionalProperties": False, "properties": fields,
                         "required": [*required, "citations"] if needs_citation else required})
    schema["$defs"]["CriterionObservation"] = {"anyOf": branches}
    return TypeAdapter(dict[str, JsonValue]).validate_python(schema)


def review_snapshot(packet: ReviewPacket, rules: str, packet_hash: str) -> BuildSnapshot:
    prompt_id = EDITOR.prompt_id if packet.audience == "editor" else GROUNDING.prompt_id
    return BuildSnapshot(invocation_id=packet_hash, phase=prompt_id, state_revision=0, scope=packet.audience,
        candidates=(Candidate(key="rules", source="rules", required=True, turn=Turn(Role.System, rules)),
                    Candidate(key="packet", source="packet", required=True, turn=Turn(Role.User, packet.model_dump_json()))))
