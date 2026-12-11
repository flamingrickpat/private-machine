"""Blind, post-generation grading of standalone Story trials.

The evaluator sees the character, original scene and a single saved reply.
Python derives the three legacy dimension scores from material findings.
Grading has no access to the writer, its verdict, or mutable character state.
"""
from __future__ import annotations

from pathlib import Path
from typing import Literal, Self
from uuid import uuid4

from pydantic import BaseModel, ValidationInfo, model_validator

from pm.constants import Sampler
from pm.context_render.compiler import BuildSnapshot, Candidate, ResolvedSpec, TaskContract
from pm.context_render.images import ImageCatalog, resolve_media
from pm.context_render.turns import Role, Turn
from pm.llm.generation import GenerationSettings
from pm.llm.prompt_compiler import CompilerRuntime
from pm.records.media import RecordImage
from pm.runs.review import FindingSeverity
from workflows.dialogue_story.schemas import StoryQualityScore, StoryRequest
from workflows.public_speech.claim_review import ClaimAnswer, ClaimFact, ClaimRequest, FindingKind
from workflows.public_speech.public_context import task_lines

QUALITY_SPEC = Path(__file__).with_name("evaluator.yaml")
QUALITY_TASK = TaskContract(prompt_id="story_trial_quality", contract_version="2",
    required_sources=("contract", "request", "card", "draft"), optional_sources=("facts", "dialogue"), citation_fields=())


class StoryGradeRequest(ClaimRequest):
    """A read-only trial snapshot without trial or recipe identity in the rendered scene."""

    card: str
    latest_speaker: str
    draft: str  # A saved trial can contain no publishable words after exhaustion.
    images: tuple[RecordImage, ...] = ()

    @classmethod
    def capture(cls, story: StoryRequest, candidate: str) -> Self:
        facts: list[ClaimFact] = []
        public = story.public_context
        if public is not None:
            facts.extend(ClaimFact(text=f"{row.evidence_role or row.memory_kind}: {row.text}", record_id=row.knoxel_id)
                         for row in public.evidence if row.text)
            facts.extend(ClaimFact(text=line) for line in public.capabilities.minecraft.progress_lines())
            facts.extend(ClaimFact(text=line) for line in task_lines(public))
        for line in story.memories:
            if line:
                facts.append(ClaimFact(text=f"Memory: {line}"))
        for line in story.supported_capabilities:
            facts.append(ClaimFact(text=f"Available capability: {line}"))
        for line in story.unsupported_capabilities:
            facts.append(ClaimFact(text=f"Unavailable capability: {line}"))
        if story.workspace:
            facts.append(ClaimFact(text=f"Private workspace: {story.workspace}"))
        if story.feelings:
            facts.append(ClaimFact(text=f"Current feeling: {story.feelings}"))
        # A thought attributed to a speaker is not an utterance in the voice sample.
        history = tuple(row for row in story.prior_dialogue if row.kind == "speech")
        return cls(invocation_id=uuid4().hex, character=story.companion_name, card=story.character_card_story,
            latest_speaker=story.current_message_speaker or story.partner_name,
            question=story.current_user_message, draft=candidate, facts=tuple(facts), conversation=history,
            images=story.images)

    def snapshot(self) -> BuildSnapshot:
        # The public claim reviewer already defines labels, quote validation and the response schema.
        base = super().snapshot()
        catalog = ImageCatalog(self.images)
        rows = [Candidate(key="card", source="card", required=True, turn=Turn(Role.User,
            f"Character being graded: {self.character}\nCharacter card:\n{self.card or '(no card supplied)'}"))]
        for row in base.candidates:
            if row.key == "no-evidence":
                continue
            turn = row.turn
            if row.source == "request":
                turn = Turn(Role.User, f"Latest utterance from {self.latest_speaker}\n{self.question}")
            rendered = turn if row.source == "draft" else resolve_media([turn], catalog)[0]
            rows.append(row.model_copy(update={"turn": rendered, "required": row.required and row.source != "facts"}))  # pm-lint: allow PM005 -- compiler projection with optional graded evidence
        return BuildSnapshot(invocation_id=self.invocation_id, phase="story_trial_quality", state_revision=0,
            scope=f"standalone trial for {self.character}", query=f"{self.question}\n{self.draft}", candidates=tuple(rows))


class GradeChoices(ClaimRequest):
    displayed_facts: frozenset[str]


class GradeAnswer(ClaimAnswer):
    @model_validator(mode="after")
    def only_displayed_facts(self, info: ValidationInfo) -> Self:
        choices = info.context
        if not isinstance(choices, GradeChoices):
            raise TypeError("GradeAnswer requires fitted GradeChoices.")
        cited = set(self.supported_by)
        cited.update(finding.source for finding in self.findings if finding.source)
        if cited - choices.displayed_facts:
            raise ValueError("Only cite E labels actually displayed in this evaluation.")
        return self

    def grade(self, request: ClaimRequest) -> StoryQualityScore:
        immersive: Literal[-1, 0, 1] = 1
        voice: Literal[-1, 0, 1] = 1
        grounded: Literal[-1, 0, 1] = 1
        reasons: list[str] = []
        for finding in self.findings:
            severity = finding.effective_severity(request)
            if not severity.material:
                continue
            value: Literal[-1, 0] = -1 if severity == FindingSeverity.Critical else 0
            if finding.kind == FindingKind.Gibberish:
                immersive = min(immersive, value)
            elif finding.kind == FindingKind.OutOfCharacter:
                voice = min(voice, value)
            else:
                grounded = min(grounded, value)
            reasons.append(f"{severity.value} {finding.kind.value}: {finding.clause}")
        return StoryQualityScore(scale=min(immersive, voice, grounded), immersive=immersive, voice=voice,
            grounded=grounded, reason=" | ".join(reasons) or "No material finding.")


class StoryGrade(BaseModel):
    score: StoryQualityScore
    build_id: str | None = None
    samples: int = 0


def evaluate_candidate(runtime: CompilerRuntime, request: StoryGradeRequest, recipe: ResolvedSpec | None = None,
                       *, seed: int | None = None, max_attempts: int | None = None) -> StoryGrade:
    """Grade one frozen trial and keep the rubric and every sample in its trace."""
    if not request.draft.strip():
        return StoryGrade(score=StoryQualityScore(scale=-1, immersive=-1, voice=0, grounded=1,
                                                  reason="The saved trial contains no public words."))
    generation = GenerationSettings(temperature=Sampler.TempReasoning).with_default_effort(
        runtime.session.model.connection.io.reasoning_effort)
    binding = runtime.bind(QUALITY_TASK.prompt_id, GradeAnswer, generation, seed=seed)
    if recipe is None:
        plan = runtime.pin(QUALITY_TASK, ResolvedSpec.load(QUALITY_SPEC), binding, request.character)
    else:
        plan = runtime.candidate_plan(QUALITY_TASK, recipe, binding)
    prompt = runtime.build(plan, request.snapshot())
    runtime.record_input(prompt, request)
    visible = frozenset(row.key for row in prompt.decisions if row.source == "facts" and row.included)
    choices = GradeChoices(invocation_id=request.invocation_id, character=request.character, question=request.question,
        draft=request.draft, facts=request.facts, displayed_facts=visible)
    answer = runtime.complete(prompt, GradeAnswer, choices, include_failed_output=True, max_attempts=max_attempts,
        max_attempts_before_disable_thinking=runtime.session.model.connection.io.max_attempts_before_disable_thinking)
    return StoryGrade(score=answer.grade(choices), build_id=prompt.build_id, samples=runtime.last_accepted_samples)
