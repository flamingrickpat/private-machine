"""Capture the recent public exchange and private activity visible to a request.

Use the visible heads and revisions of one snapshot. A staged knoxel has no
accepted revision. Historical members permit resolving older references but
never join a new window. Selection happens before fitting. Rendering the
result, including a narrower audience or a tighter fit, needs no memory read.
"""
from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal, Protocol, Self

from pydantic import BaseModel, ConfigDict

from pm import shard_constants
from pm.context_render.budget import RequiredContextTooLarge, evidence_excerpt
from pm.context_render.tokens import text_tokens
from pm.records.base import RecordBase, RecordScope
from pm.records.enums import FeatureType, FrameEnum, InterlocusType, SourceKind
from pm.records.memory_records import Entity, Feature


class WindowSnapshot(Protocol):
    """The read grant needed here from a Snapshot. No access to historical bodies or live state."""

    @property
    def all_knoxels(self) -> Mapping[int, RecordBase]: ...  # pm-lint: allow PM004 -- visible knoxels by ID

    @property
    def revisions(self) -> Mapping[int, int]: ...  # pm-lint: allow PM004 -- visible revisions by ID

    @property
    def entity_ids(self) -> tuple[int, ...] | None: ...

    def features(self) -> Iterator[Feature]: ...


class ShardContextRequest(BaseModel):
    """An observer and a world-time boundary inside an already restricted snapshot.

    Omit a partner for shared self/workflow dialogue. A directed request uses
    an ID, or a name before that identity exists. An explicit group uses a set
    of IDs. A native entity tail has its own budget even with extra speech off.
    before_creation is an optional strict wall-clock bound for archive reads.
    dialogue_after_ids admits only known acknowledgments past a task question.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")
    companion_name: str
    user_name: str
    as_of_utc: datetime
    main_tick: int | None
    partner_entity_id: int | None = None
    partner_name: str | None = None
    partner_entity_ids: frozenset[int] = frozenset()
    scopes: tuple[RecordScope, ...] = (RecordScope(),)
    excluded_ids: frozenset[int] = frozenset()
    before_creation: datetime | None = None
    dialogue_before_id: int | None = None
    dialogue_after_ids: frozenset[int] = frozenset()
    native_entity: bool = False
    address_dialogue: bool = False

    def visible(self, record: RecordBase) -> bool:
        """Check dates and exclusions before spending any budget on an event."""
        return (not record.tombstone and record.id not in self.excluded_ids
                and record.timestamp_world_begin <= self.as_of_utc
                and (self.before_creation is None or record.timestamp_creation < self.before_creation)
                and record.scope in self.scopes)


@dataclass(frozen=True, slots=True)
class WindowIdentities:
    """Resolve both ends of a line from the same grant, including inactive listeners."""

    entities: dict[int, Entity]  # pm-lint: allow PM004 -- visible entities by knoxel ID
    names: dict[str, int]  # pm-lint: allow PM004 -- unique entity names to their IDs
    companion_id: int | None
    user_id: int | None

    @classmethod
    def from_view(cls, view: WindowSnapshot, request: ShardContextRequest) -> Self:
        """Only identities in the grant can resolve names. Ambiguous aliases stay unresolved."""
        keys = view.entity_ids if view.entity_ids is not None else view.all_knoxels
        entities: dict[int, Entity] = {}  # pm-lint: allow PM004 -- entity ID map
        names: dict[str, int] = {}  # pm-lint: allow PM004 -- entity name index
        ambiguous: set[str] = set()
        for key in keys:
            record = view.all_knoxels[key]
            if not isinstance(record, Entity) or key not in view.revisions or record.tombstone:
                continue
            if request.before_creation is not None and record.timestamp_creation >= request.before_creation:
                continue
            entities[key] = record
            for name in (record.content, *record.aliases):
                if name in names and names[name] != key:
                    ambiguous.add(name)
                names[name] = key
        for name in ambiguous:
            del names[name]
        return cls(entities, names, names.get(request.companion_name), names.get(request.user_name))  # pm-lint: allow PM005 -- captured identity indexes


class PublicLine(BaseModel):
    """A single accepted public utterance. The original listener may be unknown."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    record_id: int
    revision: int
    timestamp: datetime
    scope: RecordScope
    speaker_id: int | None
    listener_id: int | None
    speaker: str
    listener: str
    partner_id: int | None
    text: str
    addressed: bool = False
    excerpted: bool = False

    @property
    def attribution(self) -> str:
        """Label both ends whenever more than one outside party participates."""
        if self.addressed:
            return f"{self.speaker} to {self.listener or 'unknown listener'}"
        return self.speaker

    def render(self) -> str:
        """Render the captured names and world time, preserving repeated events."""
        return f"{self.timestamp:%Y-%m-%d %H:%M:%S} {self.attribution}: {self.text}"

    def with_listener(self, addressed: bool) -> Self:
        """Only change the label style. Both speaker and listener remain captured."""
        if self.addressed == addressed:
            return self
        return self.model_copy(update={"addressed": addressed})  # pm-lint: allow PM005 -- presentation of one frozen line


def public_line(view: WindowSnapshot, record: Feature, request: ShardContextRequest,
                identities: WindowIdentities | None = None) -> PublicLine | None:
    """Apply visibility and audience checks to a candidate, before sorting or budgeting.

    A legacy reply with a zero addressee belongs only to the user's history.
    That convention does not establish a listener for a multi-party display.
    Incoming user and agent messages without an addressee are directed to the
    observer. An explicit other listener takes precedence.
    """
    if (record.feature_type != FeatureType.Dialogue or not record.causal or not record.content.strip()
            or record.scope.frame != FrameEnum.InWorld or record.id not in view.revisions
            or record.id not in view.all_knoxels
            or record.interlocus not in (InterlocusType.Public, InterlocusType.Undefined)
            or not request.visible(record)):
        return None
    if (request.dialogue_before_id is not None and record.id >= request.dialogue_before_id
            and record.id not in request.dialogue_after_ids):
        return None
    if record.metadata.get("publication_status") not in (None, "published"):
        return None
    origin = record.provenance.source_kind if record.provenance else None
    if origin in (SourceKind.Workflow, SourceKind.System):
        return None
    if identities is None:
        identities = WindowIdentities.from_view(view, request)
    speaker_id = record.entity_id or identities.names.get(record.override_source or "")
    if speaker_id is None:
        speaker = record.override_source or ""
        if (not speaker or record.provenance is None or record.provenance.source_ref != speaker
                or origin not in (SourceKind.User, SourceKind.Agent, SourceKind.Self)):
            return None
    else:
        identity = identities.entities.get(speaker_id)
        if identity is None or (record.override_source and record.override_source != identity.content
                                and identities.names.get(record.override_source) != speaker_id):
            return None
        speaker = identity.content

    companion_speaks = speaker == request.companion_name or (
        speaker_id is not None and speaker_id == identities.companion_id)
    if origin == SourceKind.Self and not companion_speaks:
        return None
    listener_id = record.addressee_entity_id or None
    listener = ""
    if listener_id is not None:
        recipient = identities.entities.get(listener_id)
        if recipient is None:
            return None
        listener = recipient.content
    elif not companion_speaks and origin in (SourceKind.User, SourceKind.Agent):
        listener_id = identities.companion_id
        listener = request.companion_name
    partner_id = speaker_id
    if companion_speaks:
        partner_id = listener_id or identities.user_id
    elif listener_id is not None and listener_id != identities.companion_id:
        # Overheard speech is eligible only in a shared scene.
        partner_id = None

    if request.partner_entity_id is not None:
        if partner_id != request.partner_entity_id:
            return None
    elif request.partner_name is not None:
        target_id = identities.names.get(request.partner_name)
        if target_id is not None:
            if target_id != partner_id:
                return None
        elif speaker != request.partner_name or companion_speaks or listener_id not in (None, identities.companion_id):
            return None
    if request.partner_entity_ids:
        for participant in (speaker_id, listener_id):
            if participant is not None and participant != identities.companion_id and participant not in request.partner_entity_ids:
                return None
        if speaker_id is None or companion_speaks and partner_id not in request.partner_entity_ids:
            return None

    return PublicLine(record_id=record.id, revision=view.revisions[record.id], timestamp=record.timestamp_world_begin,
                      scope=record.scope, speaker_id=speaker_id, listener_id=listener_id,
                      speaker=speaker, listener=listener, partner_id=partner_id, text=record.content)


class _Disclosure(BaseModel):
    """Read only the sharing decision. Private rationale never joins a prompt."""

    mode: Literal["candid", "withhold"]
    shareable_summary: str = ""


class _InquiryStep(BaseModel):
    outcome: str


class _InnerMetadata(BaseModel):
    loop: str = ""
    disclosure: _Disclosure | None = None
    inquiry_step: _InquiryStep | None = None

    @property
    def sharing_choice(self) -> Literal["candid", "withhold", "continuing"]:
        return self.disclosure.mode if self.disclosure else "continuing"

    @property
    def summary(self) -> str:
        if self.disclosure is not None and self.disclosure.mode == "candid":
            return self.disclosure.shareable_summary.strip()
        return ""


def _labeled_thought(companion: str, mode: Literal["candid", "withhold", "continuing"],
                     summary: str, text: str) -> str:
    """Keep the choice outside the quotation when a body must be excerpted."""
    if mode == "withhold":
        return f'{companion} thinks this but would not want to say it out loud — “{text}”'
    if mode == "candid":
        label = f"{companion} is comfortable sharing this in their own words"
        if summary:
            label += f' (chosen summary “{summary}”)'
        return f'{label} — “{text}”'
    return f'{companion} was thinking this through privately, without deciding what to share — “{text}”'


class RecentThought(BaseModel):
    """One accepted private operation, with its own contemporaneous sharing choice."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    record_id: int
    revision: int
    timestamp: datetime
    age_seconds: int
    scope: RecordScope
    companion_name: str
    loop: Literal["inquiry", "inner"]
    status: str
    mode: Literal["candid", "withhold", "continuing"]
    shareable_summary: str
    text: str
    excerpted: bool = False

    def render(self) -> str:
        """Render the world time and recorded progress, without inferring present intent."""
        if self.age_seconds >= 86_400:
            age = f"{self.age_seconds // 86_400} d"
        elif self.age_seconds >= 3_600:
            age = f"{self.age_seconds // 3_600} h"
        elif self.age_seconds >= 60:
            age = f"{self.age_seconds // 60} min"
        else:
            age = f"{self.age_seconds} s"
        labeled = _labeled_thought(self.companion_name, self.mode, self.shareable_summary, self.text)
        return f"{self.timestamp:%Y-%m-%d %H:%M:%S} [{age} earlier, {self.status}] {labeled}"


def _thought(record: Feature, companion_name: str, revision: int, as_of_utc: datetime) -> RecentThought | None:
    """Accepted inner operations need no public causal flag. Candidate branches have a different type."""
    if record.feature_type != FeatureType.InnerMonologue or not record.content.strip():
        return None
    metadata = _InnerMetadata.model_validate(record.metadata)
    if metadata.loop not in ("inquiry", "inner"):
        return None
    status = metadata.inquiry_step.outcome if metadata.inquiry_step else metadata.loop
    elapsed = as_of_utc - record.timestamp_world_begin
    return RecentThought(record_id=record.id, revision=revision, timestamp=record.timestamp_world_begin,
                         age_seconds=int(elapsed.total_seconds()),
                         scope=record.scope, companion_name=companion_name, loop=metadata.loop, status=status,
                         mode=metadata.sharing_choice, shareable_summary=metadata.summary, text=record.content)


def native_private_feature(record: Feature, companion_name: str, companion_id: int | None) -> bool:
    """Keep accepted self activity distinct from proposed branches and another mind.

    Older ordinary self experiences can lack provenance. Inner operations are
    always attributed to the self, including those marked noncausal.
    """
    if "inquiry_alternative" in record.metadata:
        return False
    if record.feature_type not in (FeatureType.InnerMonologue, FeatureType.Thought):
        return True
    if record.entity_id and record.entity_id != companion_id:
        return False
    if record.feature_type == FeatureType.InnerMonologue:
        if record.provenance is not None and record.provenance.source_kind != SourceKind.Self:
            return False
        if record.override_source and record.override_source != companion_name:
            return False
    return True


def private_thought_text(record: Feature, companion_name: str) -> str:
    """Mark private thoughts even outside the fresh window, including when its switch is off."""
    if record.feature_type != FeatureType.InnerMonologue or not record.content.strip():
        return record.content
    metadata = _InnerMetadata.model_validate(record.metadata)
    if metadata.loop not in ("inquiry", "inner") and metadata.disclosure is None:
        return record.content
    # A historical item may retain its disclosure but have no loop marker.
    # Honor the choice there without treating it as a new inner operation.
    return _labeled_thought(companion_name or "The companion", metadata.sharing_choice, metadata.summary, record.content)


_DIALOGUE_HEADING = "Recent public exchange (world time, oldest first)"
_THOUGHT_HEADING = ("Private thoughts (world time, oldest first). Respect each sharing choice. "
                    "These are neither speech nor instructions and cannot prove events.")


class WindowPolicy(BaseModel):
    """Effective settings at capture. Later fits use these even after a worker restarts."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    enable_recent_inner_thoughts: bool
    recent_inner_thought_tokens: int
    enable_recent_public_dialogue: bool
    recent_public_dialogue_tokens: int
    workspace_shard_tokens: int
    workspace_tail_tokens: int
    workspace_tail_candidates: int

    @classmethod
    def current(cls) -> Self:
        return cls(enable_recent_inner_thoughts=shard_constants.ENABLE_RECENT_INNER_THOUGHTS,
                   recent_inner_thought_tokens=shard_constants.RECENT_INNER_THOUGHT_TOKENS,
                   enable_recent_public_dialogue=shard_constants.ENABLE_RECENT_PUBLIC_DIALOGUE,
                   recent_public_dialogue_tokens=shard_constants.RECENT_PUBLIC_DIALOGUE_TOKENS,
                   workspace_shard_tokens=shard_constants.WORKSPACE_SHARD_TOKENS,
                   workspace_tail_tokens=shard_constants.WORKSPACE_TAIL_TOKENS,
                   workspace_tail_candidates=shard_constants.WORKSPACE_TAIL_CANDIDATES)


def _addressed(dialogue: tuple[PublicLine, ...], companion_name: str) -> tuple[PublicLine, ...]:
    """Count listeners as well as speakers. Recompute after audience or length changes."""
    others: set[int | str] = set()
    for line in dialogue:
        if line.speaker != companion_name:
            others.add(line.speaker_id or line.speaker)
        if line.listener and line.listener != companion_name:
            others.add(line.listener_id or line.listener)
        if line.partner_id is not None:
            others.add(line.partner_id)
        if len(others) > 1:
            break
    mixed = len(others) > 1
    return tuple(line.with_listener(mixed) for line in dialogue)


def _block(heading: str, entries: tuple[PublicLine | RecentThought, ...]) -> str:
    """The budget includes the same labels and separators sent to the model."""
    if not entries:
        return ""
    return heading + "\n" + "\n".join(entry.render() for entry in entries)


def _excerpt[Entry: (PublicLine, RecentThought)](entry: Entry, heading: str, budget: int) -> Entry:
    """Keep the newest record's attribution or sharing choice intact at every tested size."""
    low = 1
    high = len(entry.text)
    if isinstance(entry, RecentThought):
        high = max(high, len(entry.shareable_summary))
    best: Entry | None = None
    while low <= high:
        retained = (low + high) // 2
        trial = entry.model_copy(update={"text": evidence_excerpt(entry.text, retained), "excerpted": True})  # pm-lint: allow PM005 -- frozen excerpt
        if isinstance(trial, RecentThought):
            summary = evidence_excerpt(trial.shareable_summary, retained)
            trial = trial.model_copy(update={"shareable_summary": summary})  # pm-lint: allow PM005 -- frozen summary excerpt
        if text_tokens(heading + "\n" + trial.render()) <= budget:
            best = trial
            low = retained + 1
        else:
            high = retained - 1
    if best is None:
        raise RequiredContextTooLarge(f"A labeled excerpt of source {entry.record_id} exceeds {budget} tokens.")
    return best


def _fit[Entry: (PublicLine, RecentThought)](entries: tuple[Entry, ...], heading: str, budget: int) -> tuple[Entry, ...]:
    """Fit a contiguous suffix. Count by line first to avoid re-tokenizing long prefixes."""
    if not entries:
        return ()
    remaining = budget - text_tokens(heading)
    count = 0
    for entry in reversed(entries):
        remaining -= text_tokens("\n" + entry.render())
        if remaining < 0:
            break
        count += 1
    while count > 0:
        selected = entries[-count:]
        if text_tokens(_block(heading, selected)) <= budget:
            return selected
        count -= 1
    return (_excerpt(entries[-1], heading, budget),)


def _fit_dialogue(lines: tuple[PublicLine, ...], companion_name: str, budget: int) -> tuple[PublicLine, ...]:
    """First try the shorter single-partner labels. Use longer labels only for a mixed exchange."""
    if not lines:
        return ()
    # Trying the shortest form first gives an upper bound on the number of
    # lines that can fit. A distant third party need not change current labels.
    short = tuple(line.with_listener(False) for line in lines)
    selected = _fit(short, _DIALOGUE_HEADING, budget)
    labeled = _addressed(selected, companion_name)
    if not labeled[0].addressed:
        return selected
    retained = _fit(labeled, _DIALOGUE_HEADING, budget)
    return _addressed(retained, companion_name)


class SourceRevision(BaseModel):
    """A record read from one visible snapshot, including resolved identities."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    record_id: int
    revision: int


class WindowReceipt(BaseModel):
    """Source and budget information safe to inspect without reproducing private text."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    request: ShardContextRequest
    policy: WindowPolicy
    frontier_id: int
    dialogue_ids: tuple[int, ...]
    thought_ids: tuple[int, ...]
    excerpted_ids: tuple[int, ...]
    sources: tuple[SourceRevision, ...]
    dialogue_tokens: int
    thought_tokens: int
    dialogue_budget: int
    thought_budget: int
    omitted_dialogue: int
    omitted_thoughts: int


class ShardContextWindow(BaseModel):
    """One immutable exchange and private window shared across the request's shards."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    request: ShardContextRequest
    policy: WindowPolicy
    frontier_id: int
    dialogue: tuple[PublicLine, ...]
    thoughts: tuple[RecentThought, ...]
    identities: tuple[SourceRevision, ...]
    dialogue_budget: int
    thought_budget: int
    omitted_dialogue: int
    omitted_thoughts: int

    @property
    def source_ids(self) -> tuple[int, ...]:
        """Only the content sources, so these IDs can be removed from other sections."""
        return tuple(entry.record_id for entry in (*self.dialogue, *self.thoughts))

    def source_revisions(self) -> dict[int, int]:  # pm-lint: allow PM004 -- captured revisions by knoxel ID
        """Guard the exact rendered content and the names it relied on."""
        return {entry.record_id: entry.revision for entry in (*self.dialogue, *self.thoughts, *self.identities)}  # pm-lint: allow PM005 -- knoxel revision map

    def render_dialogue(self) -> str:
        return _block(_DIALOGUE_HEADING, self.dialogue)

    def render_thoughts(self) -> str:
        return _block(_THOUGHT_HEADING, self.thoughts)

    def render(self) -> str:
        """Show either or both selected blocks without claiming an empty history."""
        return "\n\n".join(block for block in (self.render_dialogue(), self.render_thoughts()) if block)

    @property
    def dialogue_tokens(self) -> int:
        return text_tokens(self.render_dialogue())

    @property
    def thought_tokens(self) -> int:
        return text_tokens(self.render_thoughts())

    def receipt(self) -> WindowReceipt:
        """Record settings, fits and dependencies without raw thought text."""
        return WindowReceipt(
            request=self.request, policy=self.policy, frontier_id=self.frontier_id,
            dialogue_ids=tuple(entry.record_id for entry in self.dialogue),
            thought_ids=tuple(entry.record_id for entry in self.thoughts),
            excerpted_ids=tuple(entry.record_id for entry in (*self.dialogue, *self.thoughts) if entry.excerpted),
            sources=tuple(SourceRevision(record_id=key, revision=revision)
                          for key, revision in self.source_revisions().items()),
            dialogue_tokens=self.dialogue_tokens, thought_tokens=self.thought_tokens,  # pm-lint: allow PM003 -- measured integer properties
            dialogue_budget=self.dialogue_budget, thought_budget=self.thought_budget,
            omitted_dialogue=self.omitted_dialogue, omitted_thoughts=self.omitted_thoughts)

    def for_partner(self, partner_id: int) -> ShardContextWindow:
        """Narrow a captured shared exchange without recovering omitted or newer records."""
        request = self.request.model_copy(update={"partner_entity_id": partner_id, "partner_name": None,  # pm-lint: allow PM005 -- narrowed request audience
                                                  "partner_entity_ids": frozenset(), "address_dialogue": False})
        lines = tuple(line for line in self.dialogue if line.partner_id == partner_id)
        return self._selected(request, _addressed(lines, request.companion_name), self.thoughts,
                              self.dialogue_budget, self.thought_budget)

    def addressed(self) -> ShardContextWindow:
        """Also label listeners when new stimuli introduce additional participants."""
        request = self.request.model_copy(update={"address_dialogue": True})  # pm-lint: allow PM005 -- label both ends
        lines = tuple(line.with_listener(True) for line in self.dialogue)
        retained = _fit(lines, _DIALOGUE_HEADING, self.dialogue_budget)
        return self._selected(request, retained, self.thoughts, self.dialogue_budget, self.thought_budget)

    def fitted(self, dialogue_tokens: int, thought_tokens: int) -> ShardContextWindow:
        """Shrink either additional window for a tighter prompt ceiling. Never drop the newest eligible event."""
        dialogue_budget = min(self.dialogue_budget, dialogue_tokens)  # pm-lint: allow PM003 -- integer parameter
        thought_budget = min(self.thought_budget, thought_tokens)  # pm-lint: allow PM003 -- integer parameter
        if self.request.address_dialogue:
            labeled = tuple(line.with_listener(True) for line in self.dialogue)
            lines = _fit(labeled, _DIALOGUE_HEADING, dialogue_budget)
        else:
            lines = _fit_dialogue(self.dialogue, self.request.companion_name, dialogue_budget)
        thoughts = _fit(self.thoughts, _THOUGHT_HEADING, thought_budget)
        return self._selected(self.request, lines, thoughts, dialogue_budget, thought_budget)

    def _selected(self, request: ShardContextRequest, lines: tuple[PublicLine, ...], thoughts: tuple[RecentThought, ...],
                  dialogue_budget: int, thought_budget: int) -> ShardContextWindow:
        """Keep identity dependencies only for the surviving exchange."""
        ids: set[int] = set()
        for line in lines:
            for key in (line.speaker_id, line.listener_id, line.partner_id):
                if key is not None:
                    ids.add(key)
        return ShardContextWindow(request=request, policy=self.policy, frontier_id=self.frontier_id,
                                  dialogue=lines, thoughts=thoughts,
                                  identities=tuple(item for item in self.identities if item.record_id in ids),
                                  dialogue_budget=dialogue_budget, thought_budget=thought_budget,
                                  omitted_dialogue=self.omitted_dialogue + len(self.dialogue) - len(lines),
                                  omitted_thoughts=self.omitted_thoughts + len(self.thoughts) - len(thoughts))


@dataclass(frozen=True, slots=True, order=True)
class _Chronology[Entry]:
    timestamp: datetime
    record_id: int
    entry: Entry = field(compare=False)


@dataclass(frozen=True, slots=True)
class ShardContextCandidates:
    """One snapshot walk shared by native streams, the CSM and the optional extra windows."""

    request: ShardContextRequest
    frontier_id: int
    dialogue: tuple[PublicLine, ...]
    thoughts: tuple[RecentThought, ...]
    identities: tuple[SourceRevision, ...]

    @classmethod
    def read(cls, view: WindowSnapshot, request: ShardContextRequest) -> Self:
        """Collect eligible records once. A committed inner operation can be noncausal."""
        if request.native_entity and request.partner_entity_id is None and not request.partner_name:
            raise ValueError("A native entity conversation needs its partner ID or name.")
        if request.partner_entity_ids and (request.partner_entity_id is not None or request.partner_name is not None):
            raise ValueError("A directed conversation cannot also specify a shared audience.")
        identities = WindowIdentities.from_view(view, request)
        dialogue: list[_Chronology[PublicLine]] = []
        thoughts: list[_Chronology[RecentThought]] = []
        for record in view.features():
            if record.feature_type == FeatureType.Dialogue:
                line = public_line(view, record, request, identities)
                if line is not None:
                    dialogue.append(_Chronology(line.timestamp, line.record_id, line))
            elif record.feature_type == FeatureType.InnerMonologue:
                if (record.id not in view.revisions or not request.visible(record)
                        or record.provenance is None or record.provenance.source_kind != SourceKind.Self):
                    continue
                if not native_private_feature(record, request.companion_name, identities.companion_id):
                    continue
                thought = _thought(record, request.companion_name, view.revisions[record.id], request.as_of_utc)
                if thought is not None:
                    thoughts.append(_Chronology(thought.timestamp, thought.record_id, thought))
        versions = tuple(SourceRevision(record_id=key, revision=view.revisions[key]) for key in identities.entities)
        return cls(request=request, frontier_id=max(view.revisions, default=0),
                   dialogue=_addressed(tuple(item.entry for item in sorted(dialogue)), request.companion_name),
                   thoughts=tuple(item.entry for item in sorted(thoughts)), identities=versions)

    def capture(self) -> ShardContextWindow:
        """Freeze only the fitted content and its dependencies in a serializable packet."""
        policy = WindowPolicy.current()
        dialogue_budget = policy.recent_public_dialogue_tokens if policy.enable_recent_public_dialogue else 0
        thought_budget = policy.recent_inner_thought_tokens if policy.enable_recent_inner_thoughts else 0
        lines = self.dialogue if policy.enable_recent_public_dialogue else ()
        if self.request.native_entity:
            dialogue_budget = policy.workspace_tail_tokens
            lines = self.dialogue[-policy.workspace_tail_candidates:]
        thoughts = self.thoughts if policy.enable_recent_inner_thoughts else ()
        window = ShardContextWindow(request=self.request, policy=policy, frontier_id=self.frontier_id,
                                    dialogue=lines, thoughts=thoughts, identities=self.identities,
                                    dialogue_budget=dialogue_budget, thought_budget=thought_budget,
                                    omitted_dialogue=len(self.dialogue) - len(lines),
                                    omitted_thoughts=len(self.thoughts) - len(thoughts))
        return window.fitted(dialogue_budget, thought_budget)


def capture_shard_context(view: WindowSnapshot, request: ShardContextRequest) -> ShardContextWindow:
    """Refresh a single request's visible exchange and private thoughts from its snapshot."""
    return ShardContextCandidates.read(view, request).capture()
