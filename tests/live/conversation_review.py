"""Grade saved W7 exchanges through the same bounded severity policy as the simulation director."""
from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from typing import Literal, Self
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, JsonValue, TypeAdapter, ValidationInfo, model_validator

from pm.constants import Sampler
from pm.context_render.compiler import BuildSnapshot, Candidate, ResolvedSpec, TaskContract
from pm.context_render.turns import Role, Turn
from pm.llm.generation import GenerationSettings
from pm.llm.prompt_compiler import CompilerRuntime
from pm.runs.review import FindingSeverity
from simulation.director_review import Issue, ReviewFinding
from workflows.public_speech.public_context import DialogueTurn

W7_SPEC = Path(__file__).with_name("conversation_evaluator.yaml")
W7_TASK = TaskContract(prompt_id="w7_conversation_review", contract_version="2",
    required_sources=("frame", "subject"), optional_sources=("history",), citation_fields=())


class Scope(StrEnum):
    Reply = "reply"
    Trajectory = "trajectory"


class SavedExchange(BaseModel):
    """Wire keys are retained so the evaluator can read the original W7 captures."""
    index: int
    jesse: str = ""
    companion: str = ""
    error: str = ""
    tool_receipts: tuple[JsonValue, ...] = ()
    receipts: tuple[JsonValue, ...] = ()

    def evidence(self) -> str:
        rows = [*self.tool_receipts, *self.receipts]
        if not rows:
            return ""
        return TypeAdapter(list[JsonValue]).dump_json(rows).decode()


class GradingPersona(BaseModel):
    user_name: str
    companion_name: str
    character_card_story: str

    @classmethod
    def load(cls, folder: Path, exchanges: tuple[SavedExchange, ...]) -> Self:
        saved = folder / "persona.json"
        if saved.is_file():
            return cls.model_validate_json(saved.read_bytes())
        # Older W7 runs saved the actual speech and speaker names but no card.
        # Align by position; a repeated text alone does not establish a speaker.
        transcript = TypeAdapter(tuple[DialogueTurn, ...]).validate_json((folder / "transcript.json").read_bytes())
        position = 0
        partner = ""
        companion = ""
        for exchange in exchanges:
            for role, line in (("partner", exchange.jesse), ("companion", exchange.companion)):
                if not line:
                    continue
                if position >= len(transcript) or transcript[position].text != line:
                    raise ValueError(f"W7 transcript disagrees with saved exchange {exchange.index} at {role}.")
                name = transcript[position].speaker
                if role == "partner":
                    partner = name
                else:
                    companion = name
                position += 1
        if position != len(transcript):
            raise ValueError("Unmatched entries in the saved W7 transcript.")
        return cls(user_name=partner or "Partner", companion_name=companion or "Companion", character_card_story="")


class ConversationGradeRequest(BaseModel):
    invocation_id: str = Field(default_factory=lambda: uuid4().hex)
    scope: Scope
    persona: GradingPersona
    exchanges: tuple[SavedExchange, ...]

    @model_validator(mode="after")
    def ordered_exchanges(self) -> Self:
        indices = [row.index for row in self.exchanges]
        if indices != sorted(set(indices)):
            raise ValueError("A saved W7 grade requires distinct exchange indices in chronological order.")
        return self

    def subjects(self) -> tuple[SavedExchange, ...]:
        return self.exchanges[-1:] if self.scope == Scope.Reply else self.exchanges

    def snapshot(self) -> BuildSnapshot:
        frame = (
            f"Review scope: {self.scope.value}. Companion: {self.persona.companion_name}. Partner: {self.persona.user_name}.\n"
            f"Card: {self.persona.character_card_story or '(unavailable in this archive; use the actual conversation)'}\n"
            'Return {"findings":[]} if the companion works. Each finding has severity, kind, quote (exact companion words) '
            'and exchange (its index). When grading one reply the index is automatic. '
            'For a material factual contradiction, quote its conflicting evidence verbatim in basis. '
            'Use info, warning, error, critical. Kinds: ' + ", ".join(kind.value for kind in Issue) + "."
        )
        rows = [Candidate(key="frame", source="frame", required=True, turn=Turn(Role.User, frame))]
        subjects = {exchange.index for exchange in self.subjects()}
        for item in self.exchanges:
            required = item.index in subjects
            text = (f"Exchange {item.index}\n{self.persona.user_name}: {item.jesse or '(no public words)'}\n"
                    f"{self.persona.companion_name}: {item.companion or '(no public words)'}\n"
                    f"Execution receipts: {item.evidence() or '(none supplied)'}")
            if item.error:
                text += f"\nRuntime failure (outside the companion's words): {item.error}"
            rows.append(Candidate(key=f"exchange-{item.index}", source="subject" if required else "history",
                                  required=required, turn=Turn(Role.User, text)))
        return BuildSnapshot(invocation_id=self.invocation_id, phase=f"w7_{self.scope}", state_revision=0,
            scope=f"offline conversation of {self.persona.companion_name}", candidates=tuple(rows),
            query="\n".join(exchange.jesse for exchange in self.subjects()))


class ExchangeFinding(ReviewFinding):
    exchange: int | None = None
    basis: str = ""


class GradeContext(BaseModel):
    displayed: tuple[SavedExchange, ...]
    subjects: tuple[SavedExchange, ...]


class ConversationFindings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    findings: tuple[ExchangeFinding, ...]

    @model_validator(mode="after")
    def check_support(self, info: ValidationInfo) -> Self:
        context = info.context
        if not isinstance(context, GradeContext):
            raise TypeError("ConversationFindings requires the fitted GradeContext.")
        quoted = {row.index: row for row in context.subjects}
        for finding in self.findings:
            if finding.exchange is None and len(quoted) == 1:
                finding.exchange = next(iter(quoted))
            if finding.exchange not in quoted or finding.quote not in quoted[finding.exchange].companion:
                raise ValueError("Use the exchange index and an exact quote from the graded companion reply.")
            if finding.kind == Issue.Event and finding.effective_severity.material:
                evidence: list[str] = []
                for row in context.displayed:
                    if row.index <= finding.exchange:
                        evidence.extend([row.jesse, row.evidence()])
                    if row.index < finding.exchange:
                        evidence.append(row.companion)
                if not finding.basis.strip() or not any(finding.basis in text for text in evidence):
                    raise ValueError("A material event finding requires a verbatim basis in evidence available by that exchange.")
        return self


class W7Score(BaseModel):
    """The existing saved scale plus a pointer to the actual compiled grade."""
    index: int | None = None
    scale: Literal[-1, 0, 1]
    immersive: Literal[-1, 0, 1]
    voice: Literal[-1, 0, 1]
    grounded: Literal[-1, 0, 1]
    coherent: Literal[-1, 0, 1]
    reason: str
    build_id: str | None = None


class W7Unscored(BaseModel):
    index: int | None = None
    error: str


class LegacyReplyScore(BaseModel):
    """Earlier evaluators required only scale. Keep exactly the dimensions they actually returned."""
    model_config = ConfigDict(extra="allow")
    index: int
    scale: Literal[-1, 0, 1]


ReplyScore = W7Score | W7Unscored | LegacyReplyScore


class ScenarioGrades(BaseModel):
    scenario: str
    trajectory: W7Score | W7Unscored
    replies: list[ReplyScore]


class W7Summary(BaseModel):
    """Preserve the generator's saved metadata when writing the evaluation summary."""
    model_config = ConfigDict(extra="allow")
    execution_path: str = ""
    scenarios: list[str] = Field(default_factory=list)
    exchanges_per_scenario: int = 0
    completed_exchanges: int = 0
    infrastructure_errors: list[str] = Field(default_factory=list)
    hard_violations: list[str] = Field(default_factory=list)
    evaluated: bool = False
    trajectory_scores: list[int | None] = Field(default_factory=list[int | None])
    evaluated_trajectories: int = 0
    good_trajectories: int = 0
    required_good: int = 0
    passed: bool = False
    evaluator_model: str = ""
    rubric_version: str = ""
    evaluator_shares_backend: bool = False
    evaluator_errors: list[str] = Field(default_factory=list)
    median_reply_scores: int | None = None


def grade_saved(runtime: CompilerRuntime, request: ConversationGradeRequest, recipe: ResolvedSpec | None = None,
                *, seed: int | None = None, max_attempts: int | None = None) -> W7Score | W7Unscored:
    subjects = request.subjects()
    index = subjects[0].index if request.scope == Scope.Reply and subjects else None
    if not any(row.companion.strip() for row in subjects):
        return W7Unscored(index=index, error="No committed companion words to grade.")
    generation = GenerationSettings(temperature=Sampler.TempReasoning).with_default_effort(
        runtime.session.model.connection.io.reasoning_effort)
    binding = runtime.bind(W7_TASK.prompt_id, ConversationFindings, generation, seed=seed)
    if recipe is None:
        plan = runtime.pin(W7_TASK, ResolvedSpec.load(W7_SPEC), binding, request.persona.companion_name)
    else:
        plan = runtime.candidate_plan(W7_TASK, recipe, binding)
    prompt = runtime.build(plan, request.snapshot())
    runtime.record_input(prompt, request)
    visible = {row.key for row in prompt.decisions if row.included}
    context = GradeContext(displayed=tuple(row for row in request.exchanges if f"exchange-{row.index}" in visible),
                           subjects=subjects)
    result = runtime.complete(prompt, ConversationFindings, context, include_failed_output=True, max_attempts=max_attempts,
        max_attempts_before_disable_thinking=runtime.session.model.connection.io.max_attempts_before_disable_thinking)
    score = W7Score(index=index, scale=1, immersive=1, voice=1, grounded=1, coherent=1, reason="No material finding.",
                    build_id=prompt.build_id)
    reasons: list[str] = []
    for finding in result.findings:
        severity = finding.effective_severity
        if not severity.material:
            continue
        value: Literal[-1, 0] = -1 if severity == FindingSeverity.Critical else 0
        if finding.kind == Issue.Gibberish:
            score.immersive = min(score.immersive, value)
        elif finding.kind == Issue.OutOfCharacter:
            score.voice = min(score.voice, value)
        elif finding.kind == Issue.Event:
            score.grounded = min(score.grounded, value)
        else:
            score.coherent = min(score.coherent, value)
        score.scale = min(score.scale, value)
        reasons.append(f"Exchange {finding.exchange}, {severity.value} {finding.kind.value}: {finding.quote}")
    if reasons:
        score.reason = " | ".join(reasons)
    return score
