"""Read self-descriptions from granted dialogue and the accepted entity ledger.

This projection belongs to :mod:`pm.memory` beside :mod:`pm.memory.entity_history`.
An imported entity can point at an exact quotation in its conversation. Live
reports on the same key take over, including the ledger's normal retraction and
challenge rules. The returned words always come from the speaker. Psychological
narratives, generated paraphrases and the simulator cannot supply them.
"""
from __future__ import annotations

import re
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field

from pm.memory.dependencies import source_fingerprint
from pm.memory.entity_history import (
    ENTITY_CONTEXT_FAMILY,
    EntityClaimView,
    EntityContextClaim,
    EntityContextKey,
    EntityModelState,
    EntityReceiptRecord,
    claim_applicability,
    family_key,
    fold_receipts,
    order_receipts,
    read_entity_receipt,
)
from pm.memory.snapshot import Snapshot
from pm.records.base import RecordScope
from pm.records.enums import FeatureType, InterlocusType, SourceKind
from pm.records.memory_records import Entity, Feature

IDENTITY_KEY = re.compile(r"identity\.[a-z][a-z0-9_]*")


class IdentityEvidence(BaseModel):
    """One explicit self-description, bound to its listener and original words."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    claim_key: str = Field(pattern=f"^{IDENTITY_KEY.pattern}$")
    observer_id: int = Field(gt=0)
    record_id: int = Field(gt=0, description="Dialogue knoxel carrying this exact quote.")
    quote: str = Field(min_length=1)


class IdentityMetadata(BaseModel):
    """Typed portion of an imported entity's heterogeneous metadata."""

    identity_evidence: tuple[IdentityEvidence, ...] = ()


class IdentityFact(IdentityEvidence):
    """A first-person report visible to one observer in the supplied read grant."""

    subject_id: int = Field(gt=0)
    receipt_id: int | None = Field(default=None, gt=0, description="Accepting ledger receipt for a live report.")

    def source_ids(self) -> tuple[int, ...]:
        """Retain the speaker, observer, verbatim evidence and accepting receipt."""
        ids = (self.subject_id, self.observer_id, self.record_id)
        return ids if self.receipt_id is None else (*ids, self.receipt_id)


def _identity_report(claim: EntityContextClaim, subject_id: int, as_of_utc: datetime) -> bool:
    """Keep the identity namespace restricted to direct background reports."""
    return (claim.layer == "background" and claim.epistemic_kind == "report"
            and IDENTITY_KEY.fullmatch(claim.claim_key) is not None
            and claim.perspective_entity_id in {None, subject_id}
            and claim.observed_at_utc <= as_of_utc and claim.applicable_from_utc <= as_of_utc)


def identity_correction_target(item: EntityClaimView, key: EntityContextKey, as_of_utc: datetime) -> bool:
    """Even a contested self-report needs an address when the speaker corrects it."""
    if item.applicability != "current" or not _identity_report(item.claim, key.subject_entity_id, as_of_utc):
        return False
    quoted = {evidence.source.record_id for evidence in item.claim.evidence
              if evidence.exact_quote and evidence.exact_quote.strip()}
    return any(origin.record_id in quoted and origin.speaker_entity_id == key.subject_entity_id
               and origin.source_kind in {SourceKind.User, SourceKind.Agent}
               and origin.addressee_entity_id in {None, key.observer_entity_id} for origin in item.attributions)


def _self_report(view: Snapshot, key: EntityContextKey, record_id: int, as_of_utc: datetime) -> Feature | None:
    """Only public speech directed to the observer can establish the speaker's own identity."""
    source = view.all_knoxels.get(record_id)
    if (not isinstance(source, Feature) or source.tombstone or not source.causal
            or source.feature_type != FeatureType.Dialogue or source.interlocus != InterlocusType.Public
            or source.scope != key.scope or source.timestamp_world_begin > as_of_utc
            or source.entity_id != key.subject_entity_id or source.addressee_entity_id not in {0, key.observer_entity_id}
            or source.metadata.get("publication_status") not in (None, "published")):
        return None
    return source


def _visible_ledger(view: Snapshot, key: EntityContextKey, as_of_utc: datetime) -> EntityModelState | None:
    """A partial historical grant can contain a correction without its parent.

    Only a complete chain permits resolving earlier claims. An empty chain is
    valid and leaves any imported self-descriptions in force.
    """
    family = family_key(key)
    receipts: dict[int, EntityReceiptRecord] = {}  # pm-lint: allow PM004 -- visible receipts by record ID
    for record in view.features():
        if (record.metadata.get(ENTITY_CONTEXT_FAMILY) == family
                and record.timestamp_world_begin <= as_of_utc):
            receipts[record.id] = read_entity_receipt(record)
    for row in receipts.values():
        parent = row.receipt.proposal.parent_receipt_id
        if parent is not None and parent not in receipts:
            return None
    return fold_receipts(order_receipts(receipts))  # pm-lint: allow PM005 -- visible receipts by record ID


def established_identity(view: Snapshot, *, subject_id: int, observer_id: int, scope: RecordScope,
                         as_of_utc: datetime) -> tuple[IdentityFact, ...]:
    """Resolve the latest supported self-reports known to this observer.

    A live statement replaces an imported annotation on its key. A contested,
    expired or retracted statement must never resurrect that annotation. Missing
    source records in a narrower read grant cannot establish a quotation.
    """
    subject = view.all_knoxels.get(subject_id)
    observer = view.all_knoxels.get(observer_id)
    if not isinstance(subject, Entity) or not isinstance(observer, Entity) or subject.tombstone or observer.tombstone:
        return ()
    key = EntityContextKey(subject_entity_id=subject_id, observer_entity_id=observer_id, scope=scope)
    facts: dict[str, IdentityFact] = {}  # pm-lint: allow PM004 -- current self-reports by identity proposition key
    metadata = IdentityMetadata.model_validate(subject.metadata)
    for pin in metadata.identity_evidence:
        if pin.observer_id != observer_id:
            continue
        source = _self_report(view, key, pin.record_id, as_of_utc)
        if source is None or source.provenance is None or source.provenance.source_kind != SourceKind.Migration:
            continue
        if not pin.quote.strip() or pin.quote not in source.content:
            raise ValueError(f"Identity evidence on entity {subject_id} misquotes dialogue {pin.record_id}.")
        facts[pin.claim_key] = IdentityFact(subject_id=subject_id, observer_id=observer_id,
            claim_key=pin.claim_key, record_id=source.id, quote=pin.quote)

    state = _visible_ledger(view, key, as_of_utc)
    if state is None:
        return ()
    uncertain: set[str] = set()
    for row in state.receipts:
        for claim in row.receipt.proposal.claims:
            name = claim.claim_key
            if not _identity_report(claim, subject_id, as_of_utc):
                continue
            for evidence in claim.evidence:
                if evidence.exact_quote is None or not evidence.exact_quote.strip():
                    continue
                if evidence.source.record_id not in view.all_knoxels:
                    uncertain.add(name)
                    continue
                source = _self_report(view, key, evidence.source.record_id, as_of_utc)
                if (source is None or source.provenance is None
                        or source.provenance.source_kind not in {SourceKind.User, SourceKind.Agent}
                        or evidence.exact_quote not in source.content
                        or source_fingerprint(source) != evidence.source.fingerprint):
                    continue
                if name in facts and facts[name].receipt_id is None:
                    del facts[name]
                if claim.claim_id not in state.claims or claim_applicability(claim, as_of_utc) != "current":
                    break
                # Compare the speaker's words. Equal model paraphrases can hide
                # different originals, and a challenge can outlive its cause.
                if (claim.claim_id in state.challenged_claim_ids
                        or name in facts and facts[name].quote != evidence.exact_quote):
                    uncertain.add(name)
                    break
                facts[name] = IdentityFact(subject_id=subject_id, observer_id=observer_id, record_id=source.id,
                    quote=evidence.exact_quote, claim_key=name, receipt_id=row.record.id)
                break
    return tuple(facts[name] for name in sorted(facts.keys() - uncertain))
