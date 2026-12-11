"""Review a public draft's material world or task claims against the speaker's receipts.

The host selects the sources and keeps the original draft. Each citation names
a row actually displayed. A supported historical action can coexist with a
later failure. Only the publisher can commit the resulting words.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
import re
from typing import Self
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, model_validator

from pm.constants import Sampler
from pm.context_render.compiler import BuildSnapshot, Candidate, ResolvedSpec, TaskContract
from pm.context_render.turns import Role, Turn
from pm.llm.completion import AnswerAttemptsExhausted
from pm.llm.generation import GenerationSettings
from pm.llm.prompt_compiler import CompilerRuntime
from pm.llm.session import ModelSession
from pm.runs.review import FindingSeverity as FindingSeverity
from workflows.public_speech.public_context import DialogueTurn, PublicContext, ToolEvidence, task_lines

CLAIM_SPEC = Path(__file__).with_name("claim_review.yaml")
CLAIM_TASK = TaskContract(prompt_id="public_speech_claim_review", contract_version="2",
    required_sources=("contract", "request", "facts", "draft"), optional_sources=("dialogue",), citation_fields=())

_SOCIAL_ONLY = re.compile(
    r"(?:hey|hello|hi|thanks|thank you|good (?:morning|night)|okay|ok|haha+|lol|bye|"
    r"rude|very funny|you're welcome|you['’]re ridiculous|you wish|nice try)[\s!?.~:3,]*", re.I)
# Require a precision cue in the actual question before treating a local detail as a veto.
_PRECISION_CUE = re.compile(
    r"\b(exact(?:ly)?|precise(?:ly)?|specific|biome|coordinates?|which (?:block|cell)|"
    r"what (?:block|cell)|how many|how much|count|number|timestamp)\b", re.I)


class FindingKind(StrEnum):
    Figurative = "figurative"
    Imprecision = "imprecision"
    Omission = "omission"
    ExactValue = "exact_value"
    ContradictedEvent = "contradicted_event"
    InventedEvent = "invented_event"
    Gibberish = "gibberish"
    OutOfCharacter = "out_of_character"


class ClaimVerdict(StrEnum):
    NoClaim = "no_claim"
    Supported = "supported"
    Contradicted = "contradicted"
    Unsupported = "unsupported"


class ClaimFact(BaseModel):
    text: str = Field(min_length=1)
    record_id: int | None = None


class ClaimRequest(BaseModel):
    invocation_id: str = Field(min_length=1)
    character: str
    question: str
    draft: str = Field(min_length=1)
    conversation: tuple[DialogueTurn, ...] = ()
    facts: tuple[ClaimFact, ...]
    post_death: bool = False
    history_coverage: str = ""

    def snapshot(self) -> BuildSnapshot:
        rules = (
            'Return {"findings":[], "supported_by":[]} when the draft works. supported_by may list displayed E labels. '
            'For each distinct problem return severity, kind, and clause (verbatim draft substring). Severity is '
            'info, warning, error, or critical. Kind is figurative, imprecision, omission, exact_value, '
            'contradicted_event, invented_event, gibberish, or out_of_character. '
            'For a serious factual finding, copy a short complete scene fact verbatim from one displayed E row '
            'into observation and name the row in source. Select the most specific useful fact, 1–220 characters. '
            'For an invented event with no evidence, leave source and observation empty. For wrong exact values '
            'also quote the explicit request for precision in precision_request. For a voice breakdown omit evidence. '
            'Example: {"findings":[{"severity":"warning","kind":"imprecision","clause":"around five"}]}. '
            'An explicit death report establishes a death. A cause or kill needs separate evidence.'
        )
        if self.history_coverage:
            rules += "\n" + self.history_coverage
        rows = [Candidate(key="rules", source="contract", required=True, turn=Turn(Role.User, rules)),
                Candidate(key="question", source="request", required=True, turn=Turn(Role.User,
                    "Question or request from the partner\n" + (self.question or "(none in this turn)")))]
        if not self.facts:
            rows.append(Candidate(key="no-evidence", source="facts", required=True,
                turn=Turn(Role.User, "No action, tool or world observation is available for this claim.")))
        for number, fact in enumerate(self.facts, 1):
            label = f"E{number}"
            rows.append(Candidate(key=label, source="facts", required=True, record_id=fact.record_id,
                turn=Turn(Role.User, f"[{label}] {fact.text}")))
        for number, turn in enumerate(self.conversation, 1):
            rows.append(Candidate(key=f"prior-{number}", source="dialogue", turn=Turn(Role.User,
                f"Earlier chat, {turn.timestamp or 'time unknown'}: {turn.speaker} said {turn.text}")))
        rows.append(Candidate(key="draft", source="draft", required=True,
            turn=Turn(Role.User, f"{self.character}'s draft for review\n{self.draft}")))
        return BuildSnapshot(invocation_id=self.invocation_id, phase="speech_review", state_revision=0,
            scope=f"public reply by {self.character}", query=self.draft, candidates=tuple(rows))


class ClaimFinding(BaseModel):
    """The reviewer's classification and its source excerpt. The quote is audit-only."""
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    severity: FindingSeverity
    kind: FindingKind
    clause: str = Field(min_length=1)
    source: str = ""
    observation: str = Field(default="", max_length=220)
    precision_request: str = ""

    def effective_severity(self, request: ClaimRequest) -> FindingSeverity:
        if self.kind == FindingKind.Figurative:
            return FindingSeverity.Info
        if self.severity == FindingSeverity.Info:
            return FindingSeverity.Info
        if self.kind in (FindingKind.Imprecision, FindingKind.Omission):
            return FindingSeverity.Warning
        if self.kind == FindingKind.ExactValue:
            if not self.precision_request or self.precision_request not in request.question:
                return FindingSeverity.Warning
            if not _PRECISION_CUE.search(self.precision_request):
                return FindingSeverity.Warning
        if self.severity == FindingSeverity.Critical and self.kind not in (FindingKind.Gibberish, FindingKind.OutOfCharacter):
            return FindingSeverity.Error
        return self.severity

    def director_note(self, character: str) -> str:
        """Only receipt bytes or host-authored scene direction cross into a new generation."""
        if self.kind in (FindingKind.Gibberish, FindingKind.OutOfCharacter):
            return f"{character} answers the latest exchange in character, in their own spoken words."
        if self.observation:
            return self.observation
        return "The outcome of this action is unconfirmed."


class ClaimAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    findings: tuple[ClaimFinding, ...]
    supported_by: tuple[str, ...] = ()

    @model_validator(mode="after")
    def check_claim(self, info: ValidationInfo) -> Self:
        request = info.context
        if not isinstance(request, ClaimRequest):
            raise TypeError("ClaimAnswer requires the reviewed ClaimRequest.")
        evidence = {f"E{number}": fact for number, fact in enumerate(request.facts, 1)}
        if not set(self.supported_by) <= evidence.keys():
            raise ValueError("supported_by can only cite displayed E labels.")
        for finding in self.findings:
            if finding.clause not in request.draft:
                raise ValueError("Copy the finding clause exactly from the draft.")
            if finding.source and finding.source not in evidence:
                raise ValueError("A finding can only cite a displayed E label.")
            if finding.observation and (not finding.source or finding.observation not in evidence[finding.source].text):
                raise ValueError("Copy the short scene observation verbatim from its cited evidence.")
            if len(finding.observation.splitlines()) > 1:
                raise ValueError("A scene observation must be one short line.")
            severity = finding.effective_severity(request)
            if severity not in (FindingSeverity.Error, FindingSeverity.Critical):
                continue
            if finding.kind in (FindingKind.ExactValue, FindingKind.ContradictedEvent) and not finding.observation:
                raise ValueError("An exact or contradicted result needs its short verbatim scene observation.")
        return self


def capture_claim_request(candidate: str, context: PublicContext, conversation: Sequence[DialogueTurn],
                          receipts: Sequence[ToolEvidence], death_record: int | None) -> ClaimRequest | None:
    """Skip ordinary greetings. Other drafts can contain a factual or voice failure even outside a game."""
    greeting = candidate.strip().rstrip("!?.~")
    if context.partner_name and greeting.casefold().endswith(context.partner_name.casefold()):
        greeting = greeting[:-len(context.partner_name)].strip(" ,")
    if _SOCIAL_ONLY.fullmatch(greeting):
        return None
    history_turns = [turn for turn in conversation if turn.kind == "speech"]
    question = ""
    if history_turns and history_turns[-1].speaker in (context.partner_name, context.user_name):
        question = history_turns.pop().text
    body = context.capabilities.minecraft
    history = context.minecraft_history
    history_records = history.records if history is not None else ()
    facts: list[ClaimFact] = []
    for line in body.progress_lines():
        stamp = body.observed_at.isoformat() if body.observed_at is not None else "time unknown"
        facts.append(ClaimFact(text=f"Body snapshot at {stamp}. {line}"))
    for line in task_lines(context, receipts, include_history=False):
        facts.append(ClaimFact(text=line))
    for row in history_records:
        facts.append(ClaimFact(record_id=row.record_id, text=row.render()))
    if death_record is not None:
        facts.append(ClaimFact(record_id=death_record, text="A death was recorded after the earlier guidance."))
    history_coverage = ""
    if history is not None:
        history_coverage = (f"The history selector supplied {len(history_records)} of {history.available_records} "
                            "matching-period reports. A receipt describes conditions at its own time.")
    return ClaimRequest(invocation_id=uuid4().hex, character=context.companion_name, question=question,
        draft=candidate, conversation=tuple(history_turns), facts=tuple(facts), post_death=death_record is not None,
        history_coverage=history_coverage)


@dataclass(frozen=True, slots=True)
class ClaimDecision:
    answer: ClaimAnswer | None
    request: ClaimRequest
    build_id: str
    samples: int
    reviewed_evidence_ids: tuple[int, ...]
    diagnostic: str = ""


def check_public_claims(model: ModelSession, database: Path, request: ClaimRequest,
                       recipe: ResolvedSpec | None = None, *, seed: int | None = None,
                       max_attempts: int | None = None) -> ClaimDecision:
    runtime = CompilerRuntime(model, database)
    return review_claim_request(runtime, request, recipe, seed=seed, max_attempts=max_attempts)


def review_claim_request(runtime: CompilerRuntime, request: ClaimRequest, recipe: ResolvedSpec | None,
                         *, seed: int | None, max_attempts: int | None = None) -> ClaimDecision:
    """Run the same evidence, formatting and attempt policy in live and budgeted study sessions."""
    generation = GenerationSettings(temperature=Sampler.TempInstruct).with_default_effort(
        runtime.session.model.connection.io.reasoning_effort)
    binding = runtime.bind(CLAIM_TASK.prompt_id, ClaimAnswer, generation, seed=seed)
    if recipe is None:
        plan = runtime.pin(CLAIM_TASK, ResolvedSpec.load(CLAIM_SPEC), binding, request.character)
    else:
        plan = runtime.candidate_plan(CLAIM_TASK, recipe, binding)
    prompt = runtime.build(plan, request.snapshot())
    runtime.record_input(prompt, request)
    attempts = 1 if max_attempts is None else max_attempts
    try:
        answer = runtime.complete(prompt, ClaimAnswer, request, include_failed_output=True, max_attempts=attempts)
    except AnswerAttemptsExhausted as error:
        # A reviewer that produced no usable judgment has no publication authority.
        return ClaimDecision(answer=None, request=request, build_id=prompt.build_id, samples=attempts,
                             reviewed_evidence_ids=(), diagnostic=str(error))
    source_ids: list[int] = []
    citations = list(answer.supported_by)
    for finding in answer.findings:
        severity = finding.effective_severity(request)
        if finding.source and severity in (FindingSeverity.Error, FindingSeverity.Critical):
            citations.append(finding.source)
    for label in citations:
        source_id = request.facts[int(label[1:]) - 1].record_id
        if source_id is not None and source_id not in source_ids:
            source_ids.append(source_id)
    return ClaimDecision(answer=answer, request=request, build_id=prompt.build_id, samples=runtime.last_accepted_samples,
                         reviewed_evidence_ids=tuple(source_ids))
