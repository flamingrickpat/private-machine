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
from pm.llm.generation import GenerationSettings
from pm.llm.prompt_compiler import CompilerRuntime
from pm.llm.session import ModelSession
from workflows.public_speech.public_context import DialogueTurn, PublicContext, ToolEvidence, task_lines

CLAIM_SPEC = Path(__file__).with_name("claim_review.yaml")
CLAIM_TASK = TaskContract(prompt_id="public_speech_claim_review", contract_version="1",
    required_sources=("contract", "request", "facts", "draft"), optional_sources=("dialogue",), citation_fields=())

_SOCIAL_ONLY = re.compile(
    r"(?:hey|hello|hi|thanks|thank you|good (?:morning|night)|okay|ok|haha+|lol|bye|"
    r"rude|very funny|you're welcome|you['’]re ridiculous|you wish|nice try)[\s!?.~:3,]*", re.I)
_WORLD_TOPIC = re.compile(r"\b(?:minecraft|inventory|respawn(?:ed)?|windbreak|creeper|husk|crafting table)\b", re.I)
_TASK_CLAIM = re.compile(
    r"\b(?:i|we)(?:['’](?:ve|d)| have)?\s+(?:(?:already|just|never|actually|finally|successfully)\s+)*"
    r"(?:built|placed|crafted|harvested|mined|killed|respawned|saved|deleted|uploaded|downloaded|"
    r"sent|installed|wrote|modified|fixed)\b", re.I)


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
        special = ("For this post-death update, if part of the draft is an accurate answer, you may output a "
                   "contiguous verbatim passage of complete sentences as spoken_text. Evaluate just that passage. "
                   "A death report establishes a death, not its cause. Recovered health does not prove a kill, "
                   "building damage or the fate of dropped items." if self.post_death else "")
        rules = (
            'Return {"verdict":"no_claim","reason":"..."} for banter, feelings, intentions or uncertainty. '
            'For a supported material claim return {"verdict":"supported","sources":["E1"],"reason":"..."}. '
            'For a material contradiction return {"verdict":"contradicted","clause":"exact words from the draft",'
            '"sources":["E1"],"reason":"why the discrepancy matters"}. If a concrete result is asserted without '
            'enough evidence, use verdict "unsupported", its exact clause and the missing observation in reason. '
            'Sources may cite only displayed E labels. A speaker may accurately describe the limits of their knowledge. '
            'Keep the reason at the time and specificity of the actual observation. '
            + special)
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


class ClaimAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    verdict: ClaimVerdict
    reason: str = Field(min_length=1)
    clause: str = ""
    sources: tuple[str, ...] = ()
    spoken_text: str | None = None

    @model_validator(mode="after")
    def check_claim(self, info: ValidationInfo) -> Self:
        request = info.context
        if not isinstance(request, ClaimRequest):
            raise TypeError("ClaimAnswer requires the reviewed ClaimRequest.")
        if self.spoken_text is not None:
            if (not request.post_death or not self.spoken_text or self.spoken_text not in request.draft
                    or self.verdict in (ClaimVerdict.Contradicted, ClaimVerdict.Unsupported)):
                raise ValueError("Only a passing post-death review can select contiguous speech from the draft.")
            start = request.draft.index(self.spoken_text)
            end = start + len(self.spoken_text)
            prefix = request.draft[:start].strip().rstrip("\"'”’").rstrip()
            suffix = request.draft[end:].strip().lstrip("\"'”’").lstrip()
            selected = self.spoken_text.rstrip("\"'”’").rstrip()
            if (prefix and prefix[-1] not in ".!?") or (suffix and not selected.endswith((".", "!", "?"))):
                raise ValueError("Select complete sentences. Cutting words from a sentence can change its meaning.")
        permitted = {f"E{number}" for number in range(1, len(request.facts) + 1)}
        if not set(self.sources) <= permitted:
            raise ValueError(f"Select evidence only from {', '.join(sorted(permitted)) or '(none)'}.")
        if self.verdict in (ClaimVerdict.Contradicted, ClaimVerdict.Supported) and not self.sources:
            raise ValueError("A supported or contradicted claim needs a displayed receipt in sources.")
        if self.verdict in (ClaimVerdict.Contradicted, ClaimVerdict.Unsupported):
            if not self.clause or self.clause not in request.draft:
                raise ValueError("Copy the exact offending clause from the draft, including its original punctuation.")
        return self


def capture_claim_request(candidate: str, context: PublicContext, conversation: Sequence[DialogueTurn],
                          receipts: Sequence[ToolEvidence], death_record: int | None) -> ClaimRequest | None:
    """Known greetings need no review. A current or historical receipt makes a material claim reviewable."""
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
    has_world_context = (body.status == "connected" or body.active_work or body.play_observation
                         or body.observation_summary or history is not None or death_record is not None)
    world_topic = _WORLD_TOPIC.search(candidate) or _WORLD_TOPIC.search(question)
    if not (has_world_context or world_topic or context.task_receipt or receipts or _TASK_CLAIM.search(candidate)):
        return None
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
    answer: ClaimAnswer
    build_id: str
    samples: int
    reviewed_evidence_ids: tuple[int, ...]


def check_public_claims(model: ModelSession, database: Path, request: ClaimRequest,
                       recipe: ResolvedSpec | None = None, *, seed: int | None = None,
                       max_attempts: int | None = None) -> ClaimDecision:
    runtime = CompilerRuntime(model, database)
    generation = GenerationSettings(temperature=Sampler.TempInstruct).with_default_effort(
        model.model.connection.io.reasoning_effort)
    binding = runtime.bind(CLAIM_TASK.prompt_id, ClaimAnswer, generation, seed=seed)
    if recipe is None:
        plan = runtime.pin(CLAIM_TASK, ResolvedSpec.load(CLAIM_SPEC), binding, request.character)
    else:
        plan = runtime.candidate_plan(CLAIM_TASK, recipe, binding)
    prompt = runtime.build(plan, request.snapshot())
    runtime.record_input(prompt, request)
    answer = runtime.complete(prompt, ClaimAnswer, request, include_failed_output=True, max_attempts=max_attempts,
        max_attempts_before_disable_thinking=model.model.connection.io.max_attempts_before_disable_thinking)
    source_ids: list[int] = []
    for label in answer.sources:
        source_id = request.facts[int(label[1:]) - 1].record_id
        if source_id is not None and source_id not in source_ids:
            source_ids.append(source_id)
    return ClaimDecision(answer=answer, build_id=prompt.build_id, samples=runtime.last_accepted_samples,
                         reviewed_evidence_ids=tuple(source_ids))
