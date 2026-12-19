"""Carry a narrow, private question from the spoken line to the next normal appraisal."""
from __future__ import annotations

import re
from collections.abc import Iterator
from hashlib import sha256
from typing import TYPE_CHECKING, Self

from pydantic import BaseModel, ConfigDict, Field

from pm.records.base import Provenance, RecordScope
from pm.records.enums import FeatureType, InterlocusType, SourceKind
from pm.records.lineage import RecordLineage
from pm.records.memory_records import ActionSchemaRecord, Feature

if TYPE_CHECKING:
    from pm.memory.snapshot import Snapshot
    from pm.memory.write_batch import WriteBatch
    from workflows.public_speech.public_context import PublicContext


STIMULUS_KIND = "speech.possible_slip"


def _contains(text: str, words: str) -> bool:
    """Keep whole words, excluding numbers, commentary, markup and long quotations."""
    return bool(re.fullmatch(r"[^\W\d_]+(?:[ -][^\W\d_]+){0,3}", words)
                and len(words) <= 48 and words.casefold() != "none"
                and re.search(rf"(?<!\w){re.escape(words)}(?!\w)", text, re.IGNORECASE))


class PossibleSlip(BaseModel):
    """Two verified short quotations or a spoken phrase and a displayed frame.

    The build and row identify the frozen reading even for a live sensor
    whose value was recorded in the request without its own knoxel.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")
    build_id: str
    source_row: int = Field(ge=1)
    source_id: int | None
    draft_hash: str
    spoken: str
    reading: str = Field(description="Empty only for a picture. Never infer a replacement word from pixels.")

    @classmethod
    def from_quotes(cls, *, build_id: str, source_row: int, source_id: int | None, draft: str, line: str,
                    spoken: str, reading: str, evidence: str, frame: bool) -> Self | None:
        if not build_id or not _contains(line, spoken) or spoken not in line:
            return None
        if frame:
            if source_id is None or reading != "image":
                return None
            reading = ""
        else:
            # A reviewer may write "red sail" and "blue sail" when the sensor said
            # "sail is blue". Retain only the exact word that differs in these phrases.
            left, right = spoken.split(), reading.split()
            if len(left) == len(right) and len(left) > 1:
                different = [(a, b) for a, b in zip(left, right, strict=True) if a != b]
                if len(different) == 1 and all(_contains(evidence, token) for token in right):
                    spoken, reading = different[0]
            if (not _contains(evidence, reading) or reading not in evidence or _contains(evidence, spoken)
                    or _contains(draft, reading)):
                return None
        return cls(build_id=build_id, source_row=source_row, source_id=source_id, spoken=spoken,
                   reading=reading, draft_hash=sha256(draft.encode()).hexdigest())

    def matches(self, text: str) -> bool:
        return sha256(text.encode()).hexdigest() == self.draft_hash and _contains(text, self.spoken)

    def can_attach(self, view: Snapshot, action: ActionSchemaRecord, context: PublicContext, text: str) -> bool:
        """Bind only the actual final draft. Never turn a correction or an intended lie into another cue."""
        if context.action_schema_id != action.id or context.presentation.mode == "deceive" or not self.matches(text):
            return False
        for key in action.metadata.get("evidence_ids", ()):
            cause = view.get_knoxel_by_id(key)
            if cause is not None and "speech_slip" in cause.metadata:
                return False
        if self.source_id is None:
            body = context.capabilities.minecraft
            return body.observed_at is not None and _contains(body.play_observation or body.observation_summary, self.reading)
        if self.source_id not in view.revisions:
            return False
        if self.reading:
            return any(row.knoxel_id == self.source_id and _contains(row.text, self.reading)
                       for row in context.recent_outcomes)
        return any(row.knoxel_id == self.source_id and row.lane == "current_observation" for row in context.observations)


class SlipCue(BaseModel):
    """A delivered utterance and the partner who actually heard it."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    reply_id: int
    action_id: int
    partner_entity_id: int
    check: PossibleSlip

    def stage(self, batch: WriteBatch, scope: RecordScope, speaker: str, partner: str) -> None:
        """The delivery transaction alone may create this private interpretation."""
        check = self.check
        for _, earlier in pending_slips(batch.view(), {scope}):
            if (earlier.partner_entity_id == self.partner_entity_id and earlier.check.source_id == check.source_id
                    and earlier.check.spoken == check.spoken and earlier.check.reading == check.reading):
                return
        question = (f'The reading mentioned "{check.reading}". Did I mix them up?' if check.reading else
                    "Did I see that right in my last look?")
        parents = [self.reply_id, self.action_id]
        if check.source_id is not None:
            parents.append(check.source_id)
        batch.create(Feature(
            content=f'I said "{check.spoken}" to {partner}. {question}',
            feature_type=FeatureType.StateUpdate, interlocus=InterlocusType.PrivateInternal,
            override_source=speaker, scope=scope, causal=True,
            provenance=Provenance(source_kind=SourceKind.Self, source_ref=STIMULUS_KIND),
            lineage=RecordLineage(episode_id=f"speech:{self.reply_id}", operation=STIMULUS_KIND,
                                  parent_record_ids=parents),
            metadata={"memory_kind": "interpretation", "factual_promotion": False,  # pm-lint: allow PM005 -- persisted private feature
                      "speech_slip": self.model_dump(mode="json"), "speech_slip_status": "pending"},  # pm-lint: allow PM007 -- SQLite record
        ))


def pending_slips(view: Snapshot, scopes: set[RecordScope]) -> Iterator[tuple[Feature, SlipCue]]:
    """Read only the frozen grant. A later correction to that partner supersedes the question."""
    for record in view.features():
        if (record.scope not in scopes or record.metadata.get("speech_slip_status") != "pending"
                or record.interlocus != InterlocusType.PrivateInternal or record.provenance is None
                or record.provenance.source_kind != SourceKind.Self or record.provenance.source_ref != STIMULUS_KIND):
            continue
        cue = SlipCue.model_validate(record.metadata["speech_slip"])
        reply = view.get_knoxel_by_id(cue.reply_id)
        if (not isinstance(reply, Feature) or reply.scope != record.scope or cue.partner_entity_id not in view.revisions
                or reply.addressee_entity_id not in (0, cue.partner_entity_id) or cue.reply_id not in view.revisions
                or reply.metadata.get("action_schema_id") != cue.action_id or "deception_intent_id" in reply.metadata
                or reply.metadata.get("publication_status") != "published" or not cue.check.matches(reply.content)):
            continue
        if cue.check.reading and any(
            line.scope == record.scope and line.feature_type == FeatureType.Dialogue
            and line.interlocus == InterlocusType.Public and line.metadata.get("publication_status") == "published"
            and line.provenance is not None and line.provenance.source_kind == SourceKind.Self
            and line.addressee_entity_id in (reply.addressee_entity_id, cue.partner_entity_id)
            and view.commit_order(line.id) > view.commit_order(reply.id)
            and _contains(line.content, cue.check.reading) for line in view.features()
        ):
            continue
        yield record, cue
