"""Evaluate source predicates over named fields in the authorized snapshot."""
from __future__ import annotations

from datetime import datetime

from pm.context_render.compiler.contracts import BuildSnapshot, Candidate, Comparison, FieldTest, Predicate, PredicateField, SourcePolicy
from pm.context_render.compiler.records import (
    ActionSchemaFields, ConceptNodeFields, DeclarativeFactFields, ExpectationFields, FeatureFields, GraphEdgeFields,
    IntentionFields, NarrativeFields, OntologyTermFields, RecordEnvelope, SemanticFields,
)


def event_age(candidate: Candidate, anchor: datetime | None) -> float | None:
    if candidate.event_time is None:
        return None
    if anchor is None or anchor.utcoffset() is None or candidate.event_time.utcoffset() is None:
        raise ValueError(f"{candidate.key}: age requires a timezone-aware event time and event anchor.")
    return (anchor - candidate.event_time).total_seconds()


def validate_predicate(predicate: Predicate) -> None:
    if predicate.kind == "test":
        test = predicate.test
        if test is None or predicate.children:
            raise ValueError("A field test must declare one test and no children.")
        if test.op in (Comparison.Exists, Comparison.Absent):
            if test.value is not None:
                raise ValueError("Presence tests have no comparison value.")
            return
        if test.value is None or (test.op is Comparison.In) != isinstance(test.value, tuple):
            raise ValueError(f"Invalid value for {test.field} {test.op}.")
        integer_fields = (PredicateField.RecordId,PredicateField.RealityId,PredicateField.Tick,
                          PredicateField.SubjectId,PredicateField.EntityId)
        numeric = test.field in integer_fields or test.field in (
            PredicateField.AgeSeconds,PredicateField.Salience,PredicateField.Confidence,PredicateField.Importance,PredicateField.Urgency)
        values = test.value if isinstance(test.value, tuple) else (test.value,)
        for value in values:
            if numeric != isinstance(value, (int, float)):
                raise ValueError(f"Value {value!r} cannot be compared to {test.field}.")
            if test.field in integer_fields and not isinstance(value, int):
                raise ValueError(f"{test.field} requires integer comparison values.")
        if not numeric and test.op in (Comparison.Lt, Comparison.Le, Comparison.Gt, Comparison.Ge):
            raise ValueError(f"Ordering is undefined for {test.field}.")
        return
    if predicate.test is not None or not predicate.children or predicate.kind == "not" and len(predicate.children) != 1:
        raise ValueError(f"Invalid children for predicate {predicate.kind}.")
    for child in predicate.children:
        validate_predicate(child)


def record_field(field: PredicateField, envelope: RecordEnvelope | None) -> str | int | float | None:
    """Only explicit fields on the captured payload variant can satisfy a record test."""
    if envelope is None:
        return None
    fields = envelope.fields
    match field:
        case PredicateField.Kind:
            return envelope.record_kind.value
        case PredicateField.Subtype:
            return envelope.subtype
        case PredicateField.RealityId:
            return envelope.identity.scope.reality_id
        case PredicateField.Frame:
            return envelope.identity.scope.frame.value
        case PredicateField.Tick:
            return envelope.tick_id
        case PredicateField.Origin:
            return envelope.provenance.source_kind.value if envelope.provenance is not None else None
        case PredicateField.SubjectId:
            return fields.subject_entity_id if isinstance(fields,(DeclarativeFactFields,SemanticFields)) else None
        case PredicateField.EntityId:
            return fields.entity_id if isinstance(fields,(ConceptNodeFields,FeatureFields,NarrativeFields,IntentionFields)) else None
        case PredicateField.FeatureType:
            return fields.feature_type.value if isinstance(fields,FeatureFields) else None
        case PredicateField.Confidence:
            return fields.confidence if isinstance(fields,(DeclarativeFactFields,SemanticFields,GraphEdgeFields)) else None
        case PredicateField.Importance:
            return fields.importance if isinstance(fields,(DeclarativeFactFields,SemanticFields)) else None
        case PredicateField.EpistemicStatus:
            return fields.epistemic_status.value if isinstance(fields,(DeclarativeFactFields,SemanticFields)) else None
        case PredicateField.Status:
            return fields.status if isinstance(fields,(ActionSchemaFields,IntentionFields,ExpectationFields)) else None
        case PredicateField.Urgency:
            return fields.urgency if isinstance(fields,(IntentionFields,ExpectationFields)) else None
        case PredicateField.TermKind:
            return fields.term_kind if isinstance(fields,OntologyTermFields) else None
        case _:
            raise ValueError(f"No record-field projection for {field}.")


def matches_field(test: FieldTest, candidate: Candidate, event_anchor: datetime | None, envelope: RecordEnvelope | None) -> bool:
    value: str | float | int | None
    match test.field:
        case PredicateField.Source:
            value = candidate.source
        case PredicateField.Revision:
            value = candidate.revision
        case PredicateField.Salience:
            value = candidate.salience
        case PredicateField.RecordId:
            value = candidate.record_id
        case PredicateField.ClaimId:
            value = candidate.claim_id
        case PredicateField.Cluster:
            value = candidate.cluster_id
        case PredicateField.RecordType:
            value = candidate.record_type
        case PredicateField.AgeSeconds:
            value = event_age(candidate, event_anchor)
        case _:
            value = record_field(test.field,envelope)
    if test.op is Comparison.Absent:
        return value is None
    if test.op is Comparison.Exists:
        return value is not None
    if value is None:
        return False
    reference = test.value
    if test.op is Comparison.In:
        assert isinstance(reference, tuple)
        return value in reference
    if test.op is Comparison.Eq:
        return value == reference
    if test.op is Comparison.Ne:
        return value != reference
    assert isinstance(value, (int, float)) and isinstance(reference, (int, float))
    match test.op:
        case Comparison.Lt:
            return value < reference
        case Comparison.Le:
            return value <= reference
        case Comparison.Gt:
            return value > reference
        case Comparison.Ge:
            return value >= reference
        case _:
            raise ValueError(f"Unknown comparison {test.op}.")


def matches(predicate: Predicate, candidate: Candidate, event_anchor: datetime | None, envelope: RecordEnvelope | None) -> bool:
    match predicate.kind:
        case "all":
            return all(matches(child, candidate, event_anchor,envelope) for child in predicate.children)
        case "any":
            return any(matches(child, candidate, event_anchor,envelope) for child in predicate.children)
        case "not":
            return not matches(predicate.children[0], candidate, event_anchor,envelope)
        case "test":
            assert predicate.test is not None
            return matches_field(predicate.test, candidate, event_anchor,envelope)


def eligible_source(candidate: Candidate, policies: tuple[SourcePolicy, ...], snapshot: BuildSnapshot) -> bool:
    if candidate.required:
        return True
    for policy in policies:
        if candidate.source == policy.source and policy.predicate is not None:
            envelope = next((r for r in snapshot.records if r.identity.key.record_id==candidate.record_id),None)
            return matches(policy.predicate, candidate, snapshot.event_anchor,envelope)
    return True
