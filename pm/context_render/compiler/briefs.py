"""Prepare and verify extractive views of the original, granted record body.

The writer can nominate sentence indices. Only this module copies text. It
retains the source projection before and after the body, exact protected spans,
and visible omission marks. An excerpt has no citation grants by default.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import re

from pm.context_render.compiler.contracts import (
    BriefAvailability, BriefRecipe, BuildSnapshot, Candidate, CompilerRecord, Detail, PreparedInputs,
    PreparedView, ReplayCoverageError, ResolvedSpec,
)
from pm.context_render.compiler.records import CommittedRecordKey, GrantedRecord, ReadGrant, RecordEnvelope
from pm.context_render.turns import Role, Text, Turn


class BriefRejected(ValueError):
    """The source cannot supply a smaller view under this preservation contract."""


class BriefIdentity(CompilerRecord):
    record: GrantedRecord
    pending_ghost_id: str | None = None
    raw_text_hash: str
    projection_hash: str
    protected_fields: tuple[str, ...]
    recipe: BriefRecipe

    def fingerprint(self) -> str:
        # Recipe defaults include the algorithm version. Always include them
        # so changing a writer's default cannot attach old output to a new run.
        # A committed key already carries its ghost. Pending keys additionally
        # bind both the invocation and the ghost holding that invocation.
        if self.pending_ghost_id is None:
            encoded = self.model_dump_json(exclude={"pending_ghost_id"})  # pm-lint: allow PM007 -- committed artifact identity
        else:
            encoded = self.model_dump_json()  # pm-lint: allow PM007 -- invocation-scoped artifact identity
        return sha256(encoded.encode()).hexdigest()


class SentenceSpan(CompilerRecord):
    index: int
    start: int
    end: int
    text: str
    protected: bool


@dataclass(frozen=True, slots=True)
class BriefSource:
    candidate: Candidate
    record: RecordEnvelope
    identity: BriefIdentity

    @classmethod
    def authorize(cls, candidate: Candidate, record: RecordEnvelope | None, recipe: BriefRecipe,
                  grant: ReadGrant | None) -> BriefSource:
        if grant is None or record is None or candidate.required or candidate.record_id is None:
            raise BriefRejected("An extractive BRIEF requires a granted optional record.")
        if candidate.record_id != record.identity.key.record_id or candidate.revision != record.identity.fingerprint:
            raise ValueError(f"{candidate.key}: source grant and revision differ from its record.")
        if record.identity not in grant.records:
            raise ValueError(f"{candidate.key}: record revision is outside the captured read grant.")
        key = record.identity.key
        if isinstance(key,CommittedRecordKey):
            if key.ghost_id != grant.ghost_id:
                raise ValueError(f"{candidate.key}: committed record is outside the granted ghost.")
            pending_ghost = None
        else:
            if key.invocation_id != grant.invocation_id:
                raise ValueError(f"{candidate.key}: pending record is outside the granted invocation.")
            pending_ghost = grant.ghost_id
        turn = candidate.turn
        if (turn.role is Role.Tool or turn.tool_call_id or turn.tool_calls or turn.provider_state or turn.name or
                turn.content.notes or any(not isinstance(part, Text) for part in turn.content.parts)):
            raise BriefRejected("A text excerpt cannot replace native tool, provider, note or media state.")
        projection = turn.content.text
        identity = BriefIdentity(record=record.identity,pending_ghost_id=pending_ghost,raw_text_hash=sha256(record.content.encode()).hexdigest(),
            projection_hash=sha256((turn.role.value+"\0"+projection).encode()).hexdigest(),
            protected_fields=candidate.protected_fields,recipe=recipe)
        return cls(candidate,record,identity)

    def sentences(self) -> tuple[SentenceSpan, ...]:
        """Bound work before segmentation. Avoid cuts across numbers and protected quotations."""
        body = self.record.content
        recipe = self.identity.recipe
        projection = self.candidate.turn.content.text
        if not body or projection.count(body) != 1:
            raise BriefRejected("The full projection must contain the complete record body exactly once.")
        if len(projection) > recipe.max_source_chars:
            raise BriefRejected(f"The full projection exceeds {recipe.max_source_chars} characters.")
        claimed = {literal.field for literal in recipe.protect}
        if set(self.candidate.protected_fields) - claimed:
            raise BriefRejected(f"No literal validation is declared for protected fields {self.candidate.protected_fields}.")
        # An unmatched quote may be the beginning of a longer, nested quotation.
        # Keep the whole body in that case, which makes the excerpt ineligible.
        quotes = list(QUOTED.finditer(body))
        protected = [(match.start(),match.end()) for match in quotes]
        unpaired = QUOTED.sub("",body)
        if re.search(r'["“”‘]|(?<!\w)\x27|\x27(?!\w)',unpaired):
            raise BriefRejected("A quotation boundary is ambiguous in this projection.")
        for literal in recipe.protect:
            if literal.text not in projection:
                raise BriefRejected(f"Required literal for {literal.field} is absent from the source projection.")
            for match in re.finditer(re.escape(literal.text),body):
                protected.append((match.start(),match.end()))
        # Spans retain the original whitespace offsets. A duplicated literal is
        # protected at each occurrence, including a literal covering a boundary.
        ends = [match.end() for match in SENTENCE_BREAK.finditer(body)]
        if not ends or ends[-1] != len(body):
            ends.append(len(body))
        if len(ends) > recipe.max_sentences:
            raise BriefRejected(f"Source has {len(ends)} spans, limit {recipe.max_sentences}.")
        spans: list[SentenceSpan] = []
        start = 0
        for index,end in enumerate(ends,1):
            text = body[start:end]
            keep = bool(SEMANTIC_MARKER.search(text)) or any(left < end and start < right for left,right in protected)
            spans.append(SentenceSpan(index=index,start=start,end=end,text=text,protected=keep))
            start = end
        if sum(item.protected for item in spans) > recipe.max_selected:
            raise BriefRejected("The quotation, numeric, negation and required literals exceed the selected span limit.")
        if len(spans) < 2:
            raise BriefRejected("The record has no separable sentence spans.")
        return tuple(spans)

    def extract(self, spans: tuple[SentenceSpan, ...], nominated: tuple[int, ...]) -> PreparedView:
        if len(set(nominated)) != len(nominated) or any(index < 1 or index > len(spans) for index in nominated):
            raise BriefRejected("The selector returned repeated or out-of-range sentence indices.")
        kept = {item.index for item in spans if item.protected}
        kept.update(nominated)
        if not kept or len(kept) > self.identity.recipe.max_selected or len(kept) == len(spans):
            raise BriefRejected("The nominated and mandatory spans do not make a permitted shorter excerpt.")
        chunks: list[str] = []
        previous = 0
        for span in spans:
            if span.index not in kept:
                continue
            if span.index != previous + 1:
                chunks.append(" […] ")
            chunks.append(span.text)
            previous = span.index
        if previous != len(spans):
            chunks.append(" […]")
        original = self.candidate.turn.content.text
        prefix,_,suffix = original.partition(self.record.content)
        text = prefix + "Extract (in source order):\n" + "".join(chunks) + suffix
        for literal in self.identity.recipe.protect:
            if text.count(literal.text) < original.count(literal.text):
                raise BriefRejected(f"Extraction would remove a required occurrence of {literal.field}.")
        if len(text) >= len(original):
            raise BriefRejected("The marked excerpt does not shorten this projection.")
        return PreparedView(detail=Detail.Brief,turn=Turn(self.candidate.turn.role,text),
            preserved_fields=self.candidate.protected_fields,cite_fields=(),artifact_id=self.identity.fingerprint())


# The automatically protected markers cover English text and decimal quantities.
# The source owner supplies exact required literals for other vocabulary or state.
QUOTED = re.compile(r'"[^"]*"|“[^”]*”|(?<!\w)‘[^’]*’(?!\w)|(?<!\w)\x27[^\x27]*\x27(?!\w)')
SENTENCE_BREAK = re.compile(r'(?:(?<=[.!?])|(?<=[.!?]["\x27”’]))\s+(?=[A-Z\d“"])|\n\s*\n')
SEMANTIC_MARKER = re.compile(r"\d|\b(?:no|not|never|none|cannot|neither|nor|nothing|nobody|without|"
    r"zero|one|two|three|four|five|six|seven|eight|nine|ten|hundred|thousand|million|half|quarter|"
    r"always|only|except|unless|must|required|forbidden|instead|refused|denied|failed)\b|n['’]t\b",re.IGNORECASE)


def available_briefs(snapshot: BuildSnapshot, prepared: PreparedInputs, spec: ResolvedSpec) -> BuildSnapshot:
    """Apply the exact preserved capture on replay. Never query the artifact database."""
    recipes = {policy.source:policy.brief for policy in spec.sources if policy.brief is not None}
    if not recipes:
        return snapshot
    records = {record.identity.key.record_id:record for record in snapshot.records}
    receipts = {item.candidate_key:item for item in prepared.briefs}
    candidates: list[Candidate] = []
    for candidate in snapshot.candidates:
        recipe = recipes.get(candidate.source)
        if recipe is not None and not candidate.required:
            receipt = receipts.get(candidate.key)
            if receipt is None or receipt.source != candidate.source or receipt.recipe_id != recipe.fingerprint():
                raise ReplayCoverageError(f"{candidate.key}: missing capture for requested BRIEF recipe.")
            view = verify_brief(candidate,records.get(candidate.record_id) if candidate.record_id is not None else None,
                                recipe,receipt,snapshot.grant)
            if view is not None:
                if any(existing.detail == Detail.Brief for existing in candidate.views):
                    raise ValueError(f"{candidate.key}: source and backfill both supply BRIEF.")
                candidate = candidate.model_copy(update={"views":(*candidate.views,view)})  # pm-lint: allow PM005 -- captured, verified representation
        candidates.append(candidate)
    return snapshot.model_copy(update={"candidates":tuple(candidates)})  # pm-lint: allow PM005 -- pure projection of captured artifact availability


def verify_brief(candidate: Candidate, record: RecordEnvelope | None, recipe: BriefRecipe,
                 receipt: BriefAvailability, grant: ReadGrant | None) -> PreparedView | None:
    if receipt.status != "ready":
        if receipt.view is not None:
            raise ValueError(f"{candidate.key}: an unpublished BRIEF cannot be rendered.")
        return None
    source = BriefSource.authorize(candidate,record,recipe,grant)
    digest = source.identity.fingerprint()
    view = receipt.view
    if view is None or receipt.artifact_id != digest or view.artifact_id != digest:
        raise ReplayCoverageError(f"{candidate.key}: BRIEF identity does not match the authorized source.")
    expected = source.extract(source.sentences(),receipt.selected_indices)
    if view != expected:
        raise ReplayCoverageError(f"{candidate.key}: BRIEF content does not match its extractive provenance.")
    return view
