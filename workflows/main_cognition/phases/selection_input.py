"""Freeze the events and evidence visible to one main-cycle decision.

The E labels belong to this batch, H labels to its workspace history and M
labels to its offered recall candidates. The durable identities and originals
stay in this snapshot through fitting, validation and isolated replay.
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Self

from pydantic import BaseModel

from pm.context_render.compiler import BuildSnapshot, Candidate, TaskContract
from pm.context_render.images import ImageCatalog, resolve_media
from pm.context_render.story import story_line
from pm.context_render.turns import Role, Turn
from pm.llm.prompt_compiler import CompilerRuntime
from pm.llm.role_model import role_model
from pm.records.media import RecordImage
from pm.records.enums import SourceKind
from pm.records.base import RecordScope
from pm_workflows.python_role import RoleContext
from workflows.main_cognition.cycle_work import CycleWork, provisional_tick
from workflows.main_cognition.rendering import render_appraisal, render_reflection_guidance
from pm.runs.role_runtime import PMWorkflowRuntime
from workflows.main_cognition.schemas import MemoryCandidate
from workflows.main_cognition.story_prefix import shown_shards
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
    record_id: int
    text: str
    timestamp: datetime | None


class RecallClaim(BaseModel):
    claim_id: str
    subject_id: int
    description: str
    scope: RecordScope | None = None
    statement: str | None = None


class CycleDecisionInput(BaseModel):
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
    history: tuple[HistoryOption, ...]
    memories: tuple[MemoryCandidate, ...]
    images: tuple[RecordImage, ...]

    @classmethod
    def from_cycle(cls, work: CycleWork, *, recall: bool, shown_events: dict[int, str],
                   history_ids: set[int] | None = None) -> Self:
        request = work.request
        events: list[CycleEvent] = []
        for stimulus in request.stimuli:
            record = work.records[stimulus.knoxel_id]
            reported = stimulus.source == "user_input" or (
                stimulus.entity_id is not None and stimulus.entity_id != request.self_entity_id
                and record.feature_type == "Dialogue")
            events.append(CycleEvent(record_id=stimulus.knoxel_id, source=record.source or stimulus.source,
                kind=stimulus.kind, original=stimulus.text, displayed=shown_events[stimulus.knoxel_id],
                timestamp=record.timestamp, reported=reported, speaker_entity_id=stimulus.entity_id,
                scope=stimulus.scope))
        if history_ids is None:
            history_ids = set()
            for shard in shown_shards(work):
                history_ids.update(shard.tail_ids)
                history_ids.update(item.record_id for item in shard.items)
        event_ids = {event.record_id for event in events}
        history: list[HistoryOption] = []
        for key in sorted(history_ids - event_ids):
            if key == request.latest_body_observation_id and request.latest_body_observation:
                history.append(HistoryOption(record_id=key, text=request.latest_body_observation, timestamp=None))
            else:
                record = work.records[key]
                history.append(HistoryOption(record_id=key, text=story_line(record, with_id=False),
                    timestamp=record.timestamp))
        background = [request.character_card, request.runtime_orientation]
        if request.latest_body_observation_id is None or request.latest_body_observation_id not in history_ids:
            background.append(request.latest_body_observation)
        for situation in request.situational_guidance:
            background.append(render_situational_guidance(situation, include_utterances=False))
        if request.reflection_guidance:
            background.append(render_reflection_guidance(request.reflection_guidance))
        entities = dict(request.entity_names)
        if request.user_entity_id is not None:
            entities[request.user_entity_id] = request.user_name
        if request.self_entity_id is not None:
            entities[request.self_entity_id] = request.companion_name
        claims: list[RecallClaim] = []
        if recall and request.public_context is not None:
            for family in request.public_context.entity_contexts:
                if family.key.observer_entity_id != request.self_entity_id:
                    continue
                for view in family.claims:
                    claim = view.claim
                    claims.append(RecallClaim(claim_id=claim.claim_id, subject_id=family.key.subject_entity_id,
                        description=f"{claim.claim_key} | {view.applicability} | {claim.statement}",
                        scope=family.key.scope, statement=claim.statement))
        frame = (f"Companion: {request.companion_name}. Partner: {request.user_name}. "
                 f"World time: {request.cycle_time.isoformat()}. Feeling: {work.affect.felt or work.state_summary}")
        if recall:
            frame += "\n" + render_appraisal(work.appraisal_view())
        return cls(invocation=request.run_id, ghost=str(request.self_entity_id or "unidentified"),
            tick=provisional_tick(work), frame=frame, background=tuple(row for row in background if row),
            goals=tuple(request.active_goals), entities=entities, claims=tuple(claims), events=tuple(events),
            history=tuple(history), images=request.images,
            memories=tuple(row for row in request.memory_candidates if row.knoxel_id not in event_ids) if recall else (),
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
        rows = [Candidate(key="frame", source="frame", required=True, turn=Turn(Role.System, frame)),
                Candidate(key="rules", source="rules", required=True, turn=Turn(Role.User, rules))]
        for i, body in enumerate(self.background, 1):
            rows.append(Candidate(key=f"B{i}", source="background", salience=0.25,
                turn=Turn(Role.User, body)))
        for i, claim in enumerate(self.claims, 1):
            rows.append(Candidate(key=f"C{i}", source="background", salience=0.45,
                turn=Turn(Role.User, f"C{i} | previous claim about subject {claim.subject_id} | {claim.description}")))
        for i, history in enumerate(self.history, 1):
            turn, = resolve_media((Turn(Role.User, f"H{i} | history | {history.text}"),), catalog)
            rows.append(Candidate(key=f"H{i}", source="history", record_id=history.record_id,
                event_time=history.timestamp, salience=0.35, turn=turn))
        preferred = self.relevant_workflow_record() if contract == MEMORY_SELECTION else None
        for i, memory in enumerate(self.memories, 1):
            status = "historical" if memory.historical else "current record"
            text = (f"M{i} | {memory.timestamp or 'undated'} | {memory.memory_kind} | "
                    f"{memory.evidence_role} | {status}\n{memory.text}")
            turn, = resolve_media((Turn(Role.User, text),), catalog)
            rows.append(Candidate(key=f"M{i}", source="memories", record_id=memory.knoxel_id,
                revision=str(memory.revision), turn=turn,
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
