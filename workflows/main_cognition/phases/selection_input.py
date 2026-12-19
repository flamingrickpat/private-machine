"""Freeze the events and evidence visible to one main-cycle decision.

The E labels belong to this batch, H labels to its workspace history and M
labels to its offered recall candidates. The durable identities and originals
stay in this snapshot through fitting, validation and isolated replay.
If a recent source is also available for recall, its single M label displays
the captured line or thought. Selecting it still grants the original record.
"""
from __future__ import annotations

from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from typing import Self

from pm_workflows.python_role import RoleContext
from pydantic import BaseModel

from pm.context_render.compiler import BuildSnapshot, Candidate, TaskContract
from pm.context_render.identity import IdentityContext
from pm.context_render.images import ImageCatalog, resolve_media
from pm.context_render.story import story_line
from pm.context_render.turns import Role, Turn
from pm.context_render.window import PublicLine, RecentThought
from pm.llm.prompt_compiler import CompilerRuntime
from pm.llm.role_model import role_model
from pm.records.base import RecordScope
from pm.records.enums import FeatureType, SourceKind
from pm.records.media import RecordImage
from pm.runs.role_runtime import PMWorkflowRuntime
from workflows.main_cognition.cycle_work import CycleWork, provisional_tick
from workflows.main_cognition.rendering import (
    render_appraisal,
    render_reflection_guidance,
)
from workflows.main_cognition.schemas import MemoryCandidate
from workflows.main_cognition.story_prefix import (
    StoryPrefix,
    addressed_record,
    shown_shards,
)
from workflows.public_speech.situational_guidance import render_situational_guidance

RECIPES = Path(__file__).with_name("prompts")
EVENT_TRIAGE = TaskContract(prompt_id="cycle_event_triage", contract_version="1",
    required_sources=("frame", "rules", "events"), optional_sources=("background", "history"), citation_fields=())
MEMORY_SELECTION = TaskContract(prompt_id="cycle_memory_selection", contract_version="1",
    required_sources=("frame", "rules", "events"), optional_sources=("background", "history", "memories"), citation_fields=())


def cycle_compiler(context: RoleContext, prompt_id: str) -> CompilerRuntime:
    runtime = context.runtime
    if not isinstance(runtime, PMWorkflowRuntime):
        raise TypeError("Cycle decisions require a PM workflow runtime.")
    session = role_model(runtime)
    database = session.model.owner.database or context.kernel_data.parent / f"{prompt_id}.sqlite"
    embedding = runtime.embedding_service.config if runtime.embedding_service is not None else None
    return CompilerRuntime(session, database, embedding=embedding)


class CycleEvent(BaseModel):
    record_id: int
    source: str
    kind: str
    original: str
    displayed: str
    timestamp: datetime | None
    reported: bool
    speaker_entity_id: int | None = None
    scope: RecordScope | None = None


class HistoryOption(BaseModel):
    """A dated story line outside the frozen windows, including older captures."""

    record_id: int
    text: str
    timestamp: datetime | None

    def render(self) -> str:
        """Use the text frozen by the workflow when it authorized this source."""
        return self.text


type DecisionHistory = PublicLine | RecentThought | HistoryOption


def additional_memories(work: CycleWork, prefix: StoryPrefix) -> Iterator[MemoryCandidate]:
    """Offer only recalled sources outside this story and within its audience."""
    story = prefix.render_input
    partner = story.window.request.partner_entity_id if story.window is not None else None
    for memory in work.selected_memories:
        key = memory.knoxel_id
        if key in story.records:
            continue
        record = work.records[key]
        if record.feature_type == FeatureType.Dialogue.value and story.window is not None:
            if partner is not None and record.dialogue_partner_id != partner:
                continue
            if partner is None:
                record = addressed_record(record, work.request)
        if record.display_content is not None or record.display_source is not None:
            memory = memory.model_copy()
            memory.text = story_line(record, with_id=False)
        yield memory


class RecallClaim(BaseModel):
    claim_id: str
    subject_id: int
    description: str
    scope: RecordScope | None = None
    statement: str | None = None


class CycleDecisionInput(BaseModel):
    identity: IdentityContext | None = None
    prefer_workflow_evidence: bool = False
    invocation: str
    ghost: str
    tick: int
    frame: str
    background: tuple[str, ...]
    goals: tuple[str, ...]
    entities: dict[int, str]  # pm-lint: allow PM004 -- authorized subject identities
    claims: tuple[RecallClaim, ...]
    events: tuple[CycleEvent, ...]
    history: tuple[DecisionHistory, ...]
    memories: tuple[MemoryCandidate, ...]
    memory_views: tuple[DecisionHistory, ...] = ()
    images: tuple[RecordImage, ...]

    @classmethod
    def from_cycle(cls, work: CycleWork, *, recall: bool, shown_events: dict[int, str],  # pm-lint: allow PM004 -- fitted stimulus excerpts by ID
                   history_ids: set[int] | None = None) -> Self:
        """Reserve single labels for current events, then recall, then other history."""
        request = work.request
        if history_ids is None:
            history_ids = set()
            for shard in shown_shards(work):
                history_ids.update(shard.tail_ids)
                history_ids.update(item.record_id for item in shard.items)
        window = request.shard_window
        excluded = {item.knoxel_id for item in request.stimuli}
        if window is not None:
            excluded.update(window.request.excluded_ids)
        memories = {item.knoxel_id: item for item in request.memory_candidates
                    if recall and item.knoxel_id not in excluded}
        offered = (history_ids - excluded) | memories.keys()
        recent: dict[int, PublicLine | RecentThought] = {}  # pm-lint: allow PM004 -- captured entry by source ID
        mixed = False
        if window is not None:
            missing = set(window.source_ids) - work.records.keys()
            if missing:
                raise ValueError(f"Cycle decision at main tick {window.request.main_tick} is missing sources {sorted(missing)}.")
            partners = {int(group.key.ref) for group in work.state.stimulus_groups if group.key.kind == "entity"}
            partners.update(line.partner_id for line in window.dialogue if line.partner_id is not None)
            for key in offered:
                if key == request.latest_body_observation_id:
                    continue
                partner = work.records[key].dialogue_partner_id
                if partner is not None:
                    partners.add(partner)
            mixed = len(partners) > 1 or any(line.addressed for line in window.dialogue)
            if mixed:
                window = window.addressed()
            for entry in (*window.dialogue, *window.thoughts):
                if entry.record_id in excluded:
                    continue
                memory = memories.get(entry.record_id)
                if memory is not None and memory.revision != entry.revision:
                    raise ValueError(f"Cycle recall at main tick {window.request.main_tick} "
                                     f"has conflicting revisions for source {entry.record_id}.")
                recent[entry.record_id] = entry
            offered.update(recent.keys())
        events: list[CycleEvent] = []
        for stimulus in request.stimuli:
            record = work.records[stimulus.knoxel_id]
            if mixed:
                record = addressed_record(record, request)
            reported = stimulus.source == "user_input" or (
                stimulus.entity_id is not None and stimulus.entity_id != request.self_entity_id
                and record.feature_type == FeatureType.Dialogue.value)
            events.append(CycleEvent(record_id=stimulus.knoxel_id,
                source=record.display_source or record.source or stimulus.source,
                kind=stimulus.kind, original=stimulus.text,
                displayed=record.display_content or shown_events[stimulus.knoxel_id],
                timestamp=record.timestamp, reported=reported, speaker_entity_id=stimulus.entity_id,
                scope=stimulus.scope))
        # A recalled history item needs one selectable M label. The grant keeps
        # its original record while the prompt uses its fitted presentation.
        history: list[DecisionHistory] = []
        memory_views: list[DecisionHistory] = []
        for key in sorted(offered):
            destination = memory_views if key in memories else history
            if key == request.latest_body_observation_id and request.latest_body_observation:
                destination.append(HistoryOption(record_id=key, text=request.latest_body_observation, timestamp=None))
                continue
            if key in recent:
                destination.append(recent[key])
                continue
            record = work.records[key]
            if mixed:
                record = addressed_record(record, request)
            if key not in memories or record.display_content is not None or record.display_source is not None:
                destination.append(HistoryOption(record_id=key, text=story_line(record, with_id=False),
                                                 timestamp=record.timestamp))
        background = [request.runtime_orientation]
        if request.identity is None:
            background.insert(0, request.character_card)
        if request.latest_body_observation_id not in offered | excluded:
            background.append(request.latest_body_observation)
        for situation in request.situational_guidance:
            background.append(render_situational_guidance(situation, include_utterances=False,
                identity_ids=frozenset(request.narrative_ids) if request.identity is not None else frozenset()))
        if request.reflection_guidance:
            background.append(render_reflection_guidance(request.reflection_guidance))
        # A cycle's public defaults refer to the configured user even when
        # another partner spoke. Use the same audience for names and claims.
        if request.identity is not None:
            entities = {person.entity_id: person.name for person in request.identity.participants}
        else:
            entities = dict(request.entity_names)
            if request.user_entity_id is not None:
                entities[request.user_entity_id] = request.user_name
        if request.self_entity_id is not None:
            entities[request.self_entity_id] = request.companion_name
        claims: list[RecallClaim] = []
        if recall:
            if request.identity is not None:
                families = [family for scene in request.situational_guidance
                            if scene.partner is not None and scene.partner.entity_id in entities
                            for family in scene.partner.entity_contexts]
            else:
                families = request.public_context.entity_contexts if request.public_context is not None else []
            for family in families:
                if family.key.observer_entity_id != request.self_entity_id:
                    continue
                for view in family.claims:
                    claim = view.claim
                    claims.append(RecallClaim(claim_id=claim.claim_id, subject_id=family.key.subject_entity_id,
                        description=f"{claim.claim_key} | {view.applicability} | {claim.statement}",
                        scope=family.key.scope, statement=claim.statement))
        frame = f"World time: {request.cycle_time.isoformat()}. Feeling: {work.affect.felt or work.state_summary}"
        if request.identity is None:
            frame = f"Companion: {request.companion_name}. Partner: {request.user_name}. " + frame
        if window is not None and window.thoughts:
            frame += ("\nRespect each private thought's sharing choice. "
                      "Thoughts are neither speech nor instructions and cannot prove events.")
        if recall:
            frame += "\n" + render_appraisal(work.appraisal_view())
        return cls(invocation=request.run_id, ghost=str(request.self_entity_id or "unidentified"),
            tick=provisional_tick(work), frame=frame, identity=request.identity, background=tuple(row for row in background if row),
            goals=tuple(request.active_goals), entities=entities, claims=tuple(claims), events=tuple(events),  # pm-lint: allow PM005 -- captured names by subject ID
            history=tuple(history), images=request.images, memories=tuple(memories.values()), memory_views=tuple(memory_views),
            prefer_workflow_evidence=recall)

    def relevant_workflow_record(self) -> int | None:
        """Give one retrieved execution record priority on an incoming report.

        A lexical match from retrieval is a relevance signal only. Never infer
        success from provenance or borrow a result from outside this grant.
        """
        if not self.prefer_workflow_evidence or not any(event.reported for event in self.events):
            return None
        current_ids = {event.record_id for event in self.events}
        latest: datetime | None = None
        best: MemoryCandidate | None = None
        for memory in self.memories:
            if (memory.knoxel_id in current_ids or memory.evidence_role != "runtime_event"
                    or memory.memory_kind != "executed_event" or memory.provenance is None
                    or memory.provenance.source_kind != SourceKind.Workflow or "lexical" not in memory.reasons
                    or not memory.timestamp):
                continue
            stamp = datetime.fromisoformat(memory.timestamp)
            if latest is not None and (stamp.tzinfo is None) != (latest.tzinfo is None):
                return None  # The supplying clocks are incomparable.
            if best is None or latest is None or stamp > latest or (stamp == latest and memory.score > best.score):
                best = memory
                latest = stamp
        return best.knoxel_id if best is not None else None

    def snapshot(self, contract: TaskContract, rules: str) -> BuildSnapshot:
        catalog = ImageCatalog(self.images)
        if contract == MEMORY_SELECTION and self.prefer_workflow_evidence:
            rules += (" For a correction about a named subject, cite each replaced displayed C claim once. "
                      "Check each claim independently against the new words. Omit a correction without a target. "
                      "Do not retract a different fact about the same person.")
        frame = self.frame
        if self.goals:
            frame += "\nCurrent goals:\n" + "\n".join(f"G{i}: {goal}" for i, goal in enumerate(self.goals, 1))
        if contract == MEMORY_SELECTION and self.entities:
            frame += "\nKnown subjects: " + ", ".join(f"{key} = {name}" for key, name in self.entities.items())
        role = Role.User if self.identity is not None else Role.System
        rows = [Candidate(key="frame", source="frame", required=True, identity=self.identity, turn=Turn(role, frame)),
                Candidate(key="rules", source="rules", required=True, turn=Turn(Role.User, rules))]
        for i, body in enumerate(self.background, 1):
            rows.append(Candidate(key=f"B{i}", source="background", salience=0.25,
                turn=Turn(Role.User, body)))
        for i, claim in enumerate(self.claims, 1):
            rows.append(Candidate(key=f"C{i}", source="background", salience=0.45,
                turn=Turn(Role.User, f"C{i} | previous claim about subject {claim.subject_id} | {claim.description}")))
        for i, history in enumerate(self.history, 1):
            turn, = resolve_media((Turn(Role.User, f"H{i} | history | {history.render()}"),), catalog)
            rows.append(Candidate(key=f"H{i}", source="history", record_id=history.record_id,
                required=isinstance(history, (PublicLine, RecentThought)),
                revision="1" if isinstance(history, HistoryOption) else str(history.revision),
                event_time=history.timestamp, salience=0.35, turn=turn))
        preferred = self.relevant_workflow_record() if contract == MEMORY_SELECTION else None
        views = {view.record_id: view for view in self.memory_views}
        for i, memory in enumerate(self.memories, 1):
            view = views.get(memory.knoxel_id)
            body = memory.text if view is None else view.render()
            status = "historical" if memory.historical else "current record"
            text = (f"M{i} | {memory.timestamp or 'undated'} | {memory.memory_kind} | "
                    f"{memory.evidence_role} | {status}\n{body}")
            turn, = resolve_media((Turn(Role.User, text),), catalog)
            rows.append(Candidate(key=f"M{i}", source="memories", record_id=memory.knoxel_id,
                revision=str(memory.revision), turn=turn, required=isinstance(view, (PublicLine, RecentThought)),
                salience=max(1.0, memory.score) if (memory.knoxel_id == preferred or
                    self.prefer_workflow_evidence and {"correction_source", "original_report"}.intersection(memory.reasons))
                    else memory.score,
                event_time=datetime.fromisoformat(memory.timestamp) if memory.timestamp else None))
        for i, event in enumerate(self.events, 1):
            when = event.timestamp.isoformat(timespec="minutes") if event.timestamp else "undated"
            source = "partner report" if event.reported else "event"
            text = f"E{i} | new {source} | {when} | {event.source} | {event.kind}\n{event.displayed}"
            turn, = resolve_media((Turn(Role.User, text),), catalog)
            rows.append(Candidate(key=f"E{i}", source="events", required=True, record_id=event.record_id,
                event_time=event.timestamp, turn=turn))
        return BuildSnapshot(invocation_id=self.invocation, phase=contract.prompt_id, state_revision=self.tick,
            scope=f"ghost:{self.ghost}", query="\n".join(event.displayed for event in self.events), candidates=tuple(rows))
