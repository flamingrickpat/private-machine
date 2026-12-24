"""Review a proposed social or task move against the consulted partner's public evidence.

Quiet chosen by the character never enters this checker. Each run can report a
material issue only against the proposed move and evidence visible after fitting.
The host owns the unanswered-reminder citation rule and all director notes.
"""
from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Self
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, model_validator

from pm.context_render.compiler import (
    BuildSnapshot,
    Candidate,
    ResolvedSpec,
    TaskContract,
)
from pm.context_render.identity import IdentityContext
from pm.context_render.turns import Role, Turn
from pm.llm.completion import AnswerAttemptsExhausted
from pm.llm.generation import GenerationSettings, ResponseFormat, ResponseSchema
from pm.llm.prompt_compiler import CompilerRuntime
from pm.records.cycle_records import StimulusGroup
from pm.records.media import IMAGE_TAG
from pm.runs.review import FindingSeverity
from workflows.main_cognition.cycle_work import CycleWork
from workflows.main_cognition.rendering import render_managed_runs
from workflows.main_cognition.schemas import (
    DecisionAnswer,
    DecisionCheck,
    DecisionInhibition,
    InhibitionVerdict,
    ReminderEvidence,
)

MOVE_TASK = TaskContract(prompt_id="social_move_inhibition", contract_version="1",
    required_sources=("frame","proposal"), optional_sources=("history","event"), citation_fields=())
MOVE_SPEC = Path(__file__).with_name("prompts") / "move_review.yaml"


class SourceKind(StrEnum):
    Own = "delivered_companion_words"
    Partner = "partner_words"
    World = "external_event"
    Task = "managed_task"
    Stimulus = "other_stimulus"
    Context = "private_context"
    Purpose = "selected_purpose"


class MoveSource(BaseModel):
    key: str
    kind: SourceKind
    text: str
    record_id: int | None = None
    at: datetime | None = None
    current: bool = False


class MoveCase(BaseModel):
    identity: IdentityContext | None = None
    invocation: str
    ghost: str
    character: str
    partner: str
    orientation: str
    at: datetime
    proposal: DecisionAnswer
    proposal_check: DecisionCheck | None = None
    evidence: tuple[MoveSource, ...]

    @classmethod
    def from_group(cls, work: CycleWork, group: StimulusGroup, proposal: DecisionAnswer,
                   *, proposal_check: DecisionCheck | None = None) -> Self:
        req = work.request
        target_id = int(group.key.ref) if group.key.kind == "entity" else req.user_entity_id
        spoken: dict[int, MoveSource] = {}
        partner = req.entity_names.get(target_id, req.user_name) if target_id is not None else req.user_name
        orientation = [req.runtime_orientation]
        for scene in req.situational_guidance:
            if scene.partner is None or scene.partner.entity_id != target_id:
                continue
            partner = scene.partner.name
            orientation.extend(scene.supported_capabilities)
            for row in [*scene.intentions, *scene.partner.context]:
                if req.identity is not None and row.record_id in req.narrative_ids:
                    continue
                spoken[row.record_id] = MoveSource(key=f"R{row.record_id}", record_id=row.record_id,
                    kind=SourceKind.Context, text=f"{row.source} ({row.kind}): {row.text}", at=row.occurred_at_utc)
            for move in scene.recent_moves:
                action = move.action
                spoken[action.record_id] = MoveSource(key=f"R{action.record_id}", record_id=action.record_id,
                    kind=SourceKind.Purpose, text=f"{move.status}: {action.text}", at=action.occurred_at_utc)
                utterance = move.utterance
                if move.status == "delivered" and utterance is not None:
                    spoken[utterance.record_id] = MoveSource(key=f"R{utterance.record_id}", record_id=utterance.record_id,
                        kind=SourceKind.Own, text=utterance.text, at=utterance.occurred_at_utc)
            for row in scene.partner.recent_dialogue:
                if row.source not in (scene.companion_name, partner):
                    continue
                kind = SourceKind.Own if row.source == scene.companion_name else SourceKind.Partner
                spoken[row.record_id] = MoveSource(key=f"R{row.record_id}", record_id=row.record_id,
                    kind=kind, text=row.text, at=row.occurred_at_utc)
        for record_id in group.stimulus_ids:
            event = work.records[record_id]
            kind = SourceKind.Stimulus
            if event.feature_type == "WorldEvent":
                kind = SourceKind.World
            elif event.feature_type == "Dialogue" and event.source == partner:
                kind = SourceKind.Partner
            elif record_id in spoken:
                kind = spoken[record_id].kind
            spoken[record_id] = MoveSource(key=f"R{record_id}", record_id=record_id, kind=kind,
                text=event.content, at=event.timestamp, current=True)
        sources = list(spoken.values())
        for index, run in enumerate(req.runs_for(group)):
            # A prior report retains its own date. Unrelated requests grant no current progress.
            if (not run.outcome_id and group.correlation_id and run.parent_correlation and run.parent_correlation != group.correlation_id
                    and run.original_player_input_id not in group.stimulus_ids and run.run_id != group.key.ref):
                continue
            sources.append(MoveSource(key=f"T{index+1}", kind=SourceKind.Task,
                text=render_managed_runs([run]), at=req.cycle_time, current=True))
        return cls(invocation=uuid4().hex, ghost=str(req.self_entity_id or req.companion_name),
                   identity=req.identity.for_partner(target_id) if req.identity is not None else None,
                   character=req.character_card or req.companion_name, partner=partner,
                   orientation="\n".join(orientation), at=req.cycle_time, proposal=proposal,
                   proposal_check=proposal_check, evidence=tuple(sources))

    def snapshot(self) -> BuildSnapshot:
        frame = f"Participant: {self.partner}\nTime: {self.at.isoformat()}\n{self.orientation}"
        if self.identity is None:
            frame = f"Character\n{self.character}\n" + frame
        rows = [Candidate(key="frame", source="frame", required=True, identity=self.identity, turn=Turn(Role.User,frame))]
        for item in self.evidence:
            stamp = item.at.isoformat() if item.at else "time unknown"
            rows.append(Candidate(key=item.key, source="event" if item.current else "history",
                required=item.current, record_id=item.record_id, event_time=item.at,
                turn=Turn(Role.User,f"[{item.key}] {item.kind.value} at {stamp}: {item.text}")))
        plan = self.proposal.selected_plan
        if plan is not None:
            proposed = IMAGE_TAG.sub("[picture reference]", plan.private_description())
            proposed += ("\nQuote a clause only from the chosen action, speech purpose or independent activity. "
                         "The private situation and desired effect are context.")
        else:
            proposed = self.proposal.selected_action
        rows.append(Candidate(key="proposal", source="proposal", required=True,
                              turn=Turn(Role.User, "Proposed move for this group\n" + proposed + "\n\nDoes this move chase an unanswered question, repeat a delivered purpose, violate a stated quiet boundary, or act on a superseded task? Judge this proposed move only.")))
        return BuildSnapshot(invocation_id=self.invocation, phase="move_review", state_revision=0, scope=self.ghost,
                             query=proposed, candidates=tuple(rows))


class MoveIssue(StrEnum):
    Humor = "figurative"
    Imprecision = "imprecision"
    Tone = "style"
    Repeated = "repeated_delivered_purpose"
    Obsolete = "superseded_task"
    Quiet = "requested_quiet"
    Gibberish = "gibberish"
    OutOfCharacter = "out_of_character"


class MoveFinding(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    severity: FindingSeverity
    kind: MoveIssue
    clause: str = Field(min_length=1)
    source: str | None
    source_quote: str = Field(default="", max_length=220)

    @property
    def requires_source(self) -> bool:
        return self.severity.material and self.kind in (MoveIssue.Repeated, MoveIssue.Obsolete, MoveIssue.Quiet)

    def effective(self, case: MoveCase) -> bool:
        if not self.severity.material or self.kind in (MoveIssue.Humor,MoveIssue.Imprecision,MoveIssue.Tone):
            return False
        if self.kind in (MoveIssue.Gibberish,MoveIssue.OutOfCharacter):
            return self.severity is FindingSeverity.Critical
        for row in case.evidence:
            if self.source != row.key or not self.source_quote or self.source_quote not in row.text:
                continue
            if self.kind is MoveIssue.Repeated:
                return row.kind is SourceKind.Own
            if self.kind is MoveIssue.Obsolete:
                return row.kind in (SourceKind.Partner,SourceKind.World,SourceKind.Task)
            if self.kind is MoveIssue.Quiet:
                return row.kind is SourceKind.Partner
        return False


class MoveAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    findings: tuple[MoveFinding, ...]
    reminds_partner_about_unanswered_question: bool
    reminder_evidence: ReminderEvidence | None

    @model_validator(mode="after")
    def check_findings(self, info: ValidationInfo) -> Self:
        if isinstance(info.context, MoveCase):
            visible = {row.key for row in info.context.evidence}
            proposal = info.context.proposal
            clauses = [proposal.selected_action]
            plan = proposal.selected_plan
            if plan is not None:
                clauses.extend((plan.speech_purpose, plan.parallel_activity))
            for finding in self.findings:
                if not any(finding.clause in line for line in clauses):
                    raise ValueError("Copy the proposed clause exactly.")
                if finding.source is not None and finding.source not in visible:
                    raise ValueError("Use only a bare source ID from " + ", ".join(sorted(visible)) + " or null.")
                if finding.requires_source and not finding.effective(info.context):
                    raise ValueError("Copy an exact source_quote from the cited displayed row. A repetition needs "
                                     "delivered companion words, quiet needs the partner, and a superseded task "
                                     "needs a partner correction, external event or managed task.")
        return self

    def decision(self, case: MoveCase) -> DecisionInhibition:
        if self.reminds_partner_about_unanswered_question:
            evidence = self.reminder_evidence
            questions = {row.record_id: row for row in case.evidence if row.kind is SourceKind.Own}
            grounds = {row.record_id: row for row in case.evidence if row.kind in (SourceKind.Partner, SourceKind.World)}
            if (evidence is None or evidence.question_record_id not in questions
                    or not evidence.question_quote.strip() or evidence.question_quote not in questions[evidence.question_record_id].text
                    or evidence.partner_or_event_record_id not in grounds or not evidence.reason_to_interrupt_quote.strip()
                    or evidence.reason_to_interrupt_quote not in grounds[evidence.partner_or_event_record_id].text):
                return DecisionInhibition(verdict=InhibitionVerdict.REVISE,
                    reason="The proposed reminder lacks a delivered question or current public grounds.",
                    director_note="The earlier question can rest. Choose a different current purpose or stay quiet.")
        actionable = [finding for finding in self.findings if finding.effective(case)]
        for finding in actionable:
            if finding.kind is MoveIssue.Quiet:
                return DecisionInhibition(verdict=InhibitionVerdict.SILENCE,
                    reason=f"The partner requested quiet in {finding.source}.")
        for finding in actionable:
            if finding.kind is MoveIssue.Repeated:
                note = "The earlier purpose has already been delivered. Choose a new purpose or let the exchange rest."
            elif finding.kind is MoveIssue.Obsolete:
                note = "The current task state supersedes the earlier assignment. Choose only work still needed."
            else:
                note = "The next choice is an intelligible intention in the character's own situation."
            return DecisionInhibition(verdict=InhibitionVerdict.REVISE,
                                     reason=f"{finding.kind.value} ({finding.source or 'proposal'}).", director_note=note)
        return DecisionInhibition(verdict=InhibitionVerdict.ALLOW, reason="No material grounded reason to withhold the move.")


class ReviewedMove(BaseModel):
    build_id: str
    judgment: DecisionInhibition
    answer: MoveAnswer | None
    diagnostic: str = ""


def assess_move(runtime: CompilerRuntime, case: MoveCase, recipe: ResolvedSpec | None = None, *,
                seed: int | None = None, use_study_limits: bool = False) -> ReviewedMove:
    wire = ResponseSchema(name="MoveAnswer", schema_body=MoveAnswer.model_json_schema())
    generation = GenerationSettings(enable_thinking=use_study_limits, max_tokens=None if use_study_limits else 1024,
        response_format=ResponseFormat(type="json_schema", json_schema=wire))
    binding = runtime.bind(MOVE_TASK.prompt_id, MoveAnswer, generation, seed=seed)
    if recipe is None:
        plan = runtime.pin(MOVE_TASK, ResolvedSpec.load(MOVE_SPEC), binding, case.ghost)
    else:
        plan = runtime.candidate_plan(MOVE_TASK, recipe, binding)
    built = runtime.build(plan, case.snapshot())
    runtime.record_input(built, case)
    visible = set(built.presentation.displayed_keys)
    fitted = case.model_copy(update={"evidence":tuple(row for row in case.evidence if row.key in visible)})  # pm-lint: allow PM005 -- actual build grant
    try:
        answer = runtime.complete(built, MoveAnswer, fitted, include_failed_output=True, max_attempts=2)
    except AnswerAttemptsExhausted as error:
        return ReviewedMove(build_id=built.build_id, answer=None, diagnostic=str(error), judgment=DecisionInhibition(
            verdict=InhibitionVerdict.ALLOW, reason="The reviewer supplied no usable material finding."))
    return ReviewedMove(build_id=built.build_id, judgment=answer.decision(fitted), answer=answer)
