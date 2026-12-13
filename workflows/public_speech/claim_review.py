"""Review a public draft's material world or task claims against the speaker's receipts.

The host selects the sources and keeps the original draft. Each citation names
a row actually displayed. A supported historical action can coexist with a
later failure. Only the publisher can commit the resulting words.
"""
from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Self
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, model_validator

from pm.constants import Sampler
from pm.context_render.compiler import (
    BuildSnapshot,
    Candidate,
    ResolvedSpec,
    TaskContract,
)
from pm.context_render.turns import Role, Turn
from pm.llm.completion import AnswerAttemptsExhausted
from pm.llm.generation import GenerationSettings
from pm.llm.prompt_compiler import CompilerRuntime
from pm.llm.session import ModelSession
from pm.runs.review import FindingSeverity
from workflows.public_speech.public_context import (
    DialogueTurn,
    PublicContext,
    ToolEvidence,
    task_lines,
)

CLAIM_SPEC = Path(__file__).with_name("claim_review.yaml")
CLAIM_TASK = TaskContract(prompt_id="public_speech_claim_review", contract_version="2",
    required_sources=("contract", "request", "facts", "draft"), optional_sources=("dialogue",), citation_fields=())

_SOCIAL_ONLY = re.compile(
    r"(?:hey|hello|hi|thanks|thank you|good (?:morning|night)|okay|ok|haha+|lol|bye|"
    r"rude|very funny|you're welcome|you['’]re ridiculous|you wish|nice try)[\s!?.~:3,]*", re.IGNORECASE)
# Require a precision cue in the actual question before treating a local detail as a veto.
_PRECISION_CUE = re.compile(
    r"\b(exact(?:ly)?|precise(?:ly)?|specific|biome|coordinates?|which (?:block|cell)|"
    r"what (?:block|cell)|how many|how much|count|number|timestamp)\b", re.IGNORECASE)


class FindingKind(StrEnum):
    Figurative = "figurative"
    Imprecision = "imprecision"
    Omission = "omission"
    ExactValue = "exact_value"
    ContradictedEvent = "contradicted_event"
    InventedEvent = "invented_event"
    WrongSpeaker = "wrong_speaker"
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
    attributed_dialogue: bool = False
    body_report: bool = False

    @property
    def question_label(self) -> str:
        """The required partner turn follows the numbered history, even if some history is omitted."""
        return f"D{len(self.conversation) + 1}"

    def snapshot(self) -> BuildSnapshot:
        attribution_kind = "wrong_speaker, " if self.attributed_dialogue else ""
        rules = (
            'Return {"findings":[], "supported_by":[]} when the draft works. supported_by may list displayed E labels. '
            'For each distinct problem return severity, kind, and clause (verbatim draft substring). Severity is '
            'info, warning, error, or critical. Kind is figurative, imprecision, omission, exact_value, '
            f'contradicted_event, invented_event, {attribution_kind}gibberish, or out_of_character. '
            'For a serious factual finding, copy a short complete scene fact verbatim from one displayed E row '
            'into observation and name the row in source. Select the most specific useful fact, 1–220 characters. '
            'For an invented event with no evidence, leave source and observation empty. For wrong exact values '
            'also quote the explicit request for precision in precision_request. For a voice breakdown omit evidence. '
            'Example: {"findings":[{"severity":"warning","kind":"imprecision","clause":"around five"}]}. '
            'An explicit death report establishes a death. A cause or kill needs separate evidence.'
        )
        question_heading = "Question or request from the partner"
        if self.attributed_dialogue:
            if self.question:
                question_heading = f"[{self.question_label}] {question_heading}"
            rules += (
                "\nCheck who said or chose what, including contradictions inside the draft. "
                "For a material misattribution use kind wrong_speaker, severity error. Quote the incorrect clause "
                "and copy the conflicting exact words into observation. Use source D0 for a different earlier "
                "passage of this draft or a displayed D number for public speech including the question. "
                "Check whether the draft actually switches the speaker or decision maker. A paraphrase, "
                "a question clarifying the same person's request, or an added detail does not establish "
                "a speaker switch. If the person stays the same, omit wrong_speaker. "
                "An attribution conflict within this draft uses wrong_speaker with D0 and the earlier words "
                "in observation. A contradicted_event instead requires a displayed E observation. "
                "Earlier dialogue establishes what people said. Never cite it to prove a tool action or game state. "
                "Compare times only within the same clock. A past task return cannot certify a new action, "
                "current inventory or a fresh inspection. A later empty inventory does not erase earlier work. "
                "Distinguish an unsupported present claim from an uncertain report or a joke."
            )
        if self.body_report:
            rules += (
                "\nThe Minecraft report has separate rows for earlier returns and current readings. "
                "For a contradiction, cite the ONE most relevant E label and copy a single continuous "
                "excerpt from that row exactly. Never join separate details or add punctuation. "
                "If two facts conflict with the draft, a single decisive example is enough. "
                "A refused attempt is evidence of trying. It cannot establish physical contact, so it cannot "
                "disprove which item was last handled. Pass jokes and self-deprecation. Small slips in the order "
                "of attempts or what was in hand are warnings when the answer gets the outcome right. "
                "Block material errors such as claiming a failed action succeeded, a false current location, "
                "or a false inventory. Omit supported_by unless needed. Return only the JSON object."
            )
        if self.attributed_dialogue and self.conversation:
            rules += (
                "\nFor ordinary personal conversation, accept a natural recap of details the partner shared "
                "in the displayed chat, including everyday activities. Small slips in the number or timing of "
                "those details are imprecision. An incomplete transcript alone does not establish invention. "
                "Block a fabricated consequential event, a false claim of work or a material speaker swap. "
                "The draft itself cannot establish what happened. Completed tasks and current game facts "
                "still require independent evidence."
            )
        if self.attributed_dialogue and self.conversation and not self.facts:
            rules += ("\nThere are no E rows. Return supported_by as []. Omit supported personal details from "
                      "findings. Only wrong_speaker may name a D source.")
        if self.history_coverage:
            rules += "\n" + self.history_coverage
        rows = [Candidate(key="rules", source="contract", required=True, turn=Turn(Role.User, rules)),
                Candidate(key="question", source="request", required=True, turn=Turn(Role.User,
                    question_heading + "\n" + (self.question or "(none in this turn)")))]
        if not self.facts:
            rows.append(Candidate(key="no-evidence", source="facts", required=True,
                turn=Turn(Role.User, "No action, tool or world observation is available for this claim.")))
        for number, fact in enumerate(self.facts, 1):
            label = f"E{number}"
            rows.append(Candidate(key=label, source="facts", required=True, record_id=fact.record_id,
                turn=Turn(Role.User, f"[{label}] {fact.text}")))
        for number, turn in enumerate(self.conversation, 1):
            if turn.kind != "speech":
                continue
            prefix = f"[D{number}] " if self.attributed_dialogue else ""
            rows.append(Candidate(key=f"prior-{number}", source="dialogue", turn=Turn(Role.User,
                f"{prefix}Earlier chat, {turn.timestamp or 'time unknown'}: {turn.speaker} said {turn.text}")))
        prefix = "[D0] " if self.attributed_dialogue else ""
        rows.append(Candidate(key="draft", source="draft", required=True,
            turn=Turn(Role.User, f"{prefix}{self.character}'s draft for review\n{self.draft}")))
        return BuildSnapshot(invocation_id=self.invocation_id, phase="speech_review", state_revision=0,
            scope=f"public reply by {self.character}", query=self.draft, candidates=tuple(rows))


class ClaimGrant(BaseModel, frozen=True):
    request: ClaimRequest
    displayed: frozenset[str]

    def check_attribution(self, finding: ClaimFinding) -> None:
        if finding.severity != FindingSeverity.Error:
            raise ValueError("A material wrong_speaker finding requires severity error.")
        if not self.request.attributed_dialogue or not finding.observation.strip():
            raise ValueError("A wrong_speaker finding needs a displayed D source and its exact words.")
        if (finding.source == self.request.question_label and "question" in self.displayed
                and finding.observation in self.request.question):
            return
        if finding.source == "D0" and "draft" in self.displayed:
            before = self.request.draft.partition(finding.clause)[0]
            if finding.observation in before:
                return
        for number, turn in enumerate(self.request.conversation, 1):
            if (finding.source == f"D{number}" and f"prior-{number}" in self.displayed
                    and turn.kind == "speech" and finding.observation in turn.text):
                return
        raise ValueError("Copy the conflicting words from displayed public speech or an earlier part of the draft.")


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
        if self.kind == FindingKind.WrongSpeaker:
            return f"{character} keeps each choice and statement with its original speaker."
        if self.kind in (FindingKind.Gibberish, FindingKind.OutOfCharacter):
            return f"{character} answers the latest exchange in character, in their own spoken words."
        if self.kind == FindingKind.InventedEvent and not self.observation:
            return (f"{character} says what remains unverified in their own voice. Leave out unsupported "
                    "inspections, counts and results, even as remembered dialogue. A plan or a position "
                    "alone cannot establish what an inspection would find.")
        if self.observation:
            return self.observation
        return "The outcome of this action is unconfirmed."


class ClaimAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    findings: tuple[ClaimFinding, ...]
    supported_by: tuple[str, ...] = ()

    @model_validator(mode="after")
    def check_claim(self, info: ValidationInfo) -> Self:
        context = info.context
        request = context.request if isinstance(context, ClaimGrant) else context
        if not isinstance(request, ClaimRequest):
            raise TypeError("ClaimAnswer requires the reviewed ClaimRequest.")
        evidence = {f"E{number}": fact for number, fact in enumerate(request.facts, 1)
                    if not isinstance(context, ClaimGrant) or f"E{number}" in context.displayed}
        if not set(self.supported_by) <= evidence.keys():
            raise ValueError("supported_by can only cite displayed E labels.")
        for finding in self.findings:
            if finding.clause not in request.draft:
                raise ValueError("Copy the finding clause exactly from the draft.")
            if len(finding.observation.splitlines()) > 1:
                raise ValueError("An observation must be one short line.")
            if finding.kind == FindingKind.WrongSpeaker:
                if not isinstance(context, ClaimGrant):
                    raise ValueError("Speaker attribution requires a fitted dialogue grant.")
                context.check_attribution(finding)
                continue
            if finding.source.startswith("D"):
                raise ValueError("Only wrong_speaker can use a D source. For a speaker switch, set kind "
                                 "wrong_speaker, severity error and keep the exact D quote. For a world event "
                                 "cite a displayed E observation or omit any ungrounded contradiction.")
            if finding.source and finding.source not in evidence:
                raise ValueError("A finding can only cite a displayed E label.")
            if finding.observation and (not finding.source or finding.observation not in evidence[finding.source].text):
                raise ValueError("Copy the short scene observation verbatim from its cited evidence.")
            severity = finding.effective_severity(request)
            if severity not in (FindingSeverity.Error, FindingSeverity.Critical):
                continue
            if finding.source and not finding.observation:
                raise ValueError("Copy the cited observation or omit the source for an unsupported invention.")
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
    task = context.task_receipt
    body_report = (task is not None and task.report_source_id is not None
                   and task.workflow_name in {"minecraft", "minecraft_project"})
    for line in task_lines(context, receipts, include_history=False):
        # Keep the header and its measurements in order. Separate citation
        # labels let the reviewer quote one measurement without splicing rows.
        if body_report:
            facts.extend(ClaimFact(text=part) for part in line.splitlines() if part.strip())
        else:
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
        history_coverage=history_coverage, attributed_dialogue=True, body_report=body_report)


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
    attempts = 2 if max_attempts is None else max_attempts
    try:
        grant = ClaimGrant(request=request, displayed=frozenset(prompt.presentation.displayed_keys))
        answer = runtime.complete(prompt, ClaimAnswer, grant, include_failed_output=True, max_attempts=attempts)
    except AnswerAttemptsExhausted as error:
        # A reviewer that produced no usable judgment has no publication authority.
        return ClaimDecision(answer=None, request=request, build_id=prompt.build_id, samples=attempts,
                             reviewed_evidence_ids=(), diagnostic=str(error))
    source_ids: list[int] = []
    citations = list(answer.supported_by)
    for finding in answer.findings:
        severity = finding.effective_severity(request)
        if finding.source.startswith("E") and severity in (FindingSeverity.Error, FindingSeverity.Critical):
            citations.append(finding.source)
    for label in citations:
        source_id = request.facts[int(label[1:]) - 1].record_id
        if source_id is not None and source_id not in source_ids:
            source_ids.append(source_id)
    return ClaimDecision(answer=answer, request=request, build_id=prompt.build_id, samples=runtime.last_accepted_samples,
                         reviewed_evidence_ids=tuple(source_ids))
