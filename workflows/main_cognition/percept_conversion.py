"""Compile one codelet recommendation into attention-ready private percepts.

The snapshot is taken after the recommending codelet finishes and before its
consumer mutates the CSM. The compiler journal retains this input, its fitted
sources, each actual answer and the validation results for isolated replay.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationInfo, model_validator

from pm.constants import Sampler
from pm.context_render.compiler import BuildSnapshot, BuiltPrompt, Candidate, ResolvedSpec, TaskContract
from pm.context_render.identity import IdentityContext
from pm.context_render.story import RecordView, story_line
from pm.context_render.turns import Role, Turn
from pm.llm.generation import GenerationSettings
from pm.llm.prompt_compiler import CompilerRuntime
from pm.records.mental_state import AppraisalGeneral, AppraisalSocial
from pm.records.workspace import ShardKey
from workflows.main_cognition.codelet_percepts import CodeletPerceptType, MODEL_BY_TYPE
from workflows.main_cognition.schemas import CodeletVariant, VariantPercept

PERCEPT_SPEC = Path(__file__).with_name("percept_conversion.yaml")
PERCEPT_TASK = TaskContract(
    prompt_id="codelet_percept_conversion", contract_version="1",
    required_sources=("contract", "recommendation"), optional_sources=("mind",), citation_fields=(),
)
NonEmptyText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class PerceptEvidence(BaseModel):
    record_id: int
    story: str
    time: datetime | None

    @classmethod
    def from_record(cls, record: RecordView) -> Self:
        when = record.timestamp
        if when is not None and when.tzinfo is None:
            when = when.replace(tzinfo=timezone.utc)
        return cls(record_id=record.record_id, story=story_line(record, with_id=False), time=when)


class PerceptRequest(BaseModel):
    """The recommendation and precisely the view available to this conversion."""

    identity: IdentityContext | None = None
    invocation_id: NonEmptyText
    ghost_id: NonEmptyText
    tick: int = Field(ge=0)
    companion: str
    mechanism: str
    recommendation: NonEmptyText
    kinds: tuple[CodeletPerceptType, ...] = Field(min_length=1)
    targets: dict[str, ShardKey]  # pm-lint: allow PM004 -- current shard labels map to actual shard keys
    evidence: tuple[PerceptEvidence, ...]
    agent_evidence_ids: tuple[int, ...] = ()

    @model_validator(mode="after")
    def check_offers(self) -> Self:
        if "self" not in self.targets or len(set(self.kinds)) != len(self.kinds):
            raise ValueError("A conversion needs its self shard and distinct offered kinds.")
        evidence_ids = {row.record_id for row in self.evidence}
        if len(evidence_ids) != len(self.evidence) or not set(self.agent_evidence_ids) <= evidence_ids:
            raise ValueError("The evidence rows must be unique and include each memory read by the agent.")
        return self

    def snapshot(self) -> BuildSnapshot:
        kind_lines: list[str] = []
        for kind in self.kinds:
            description = (MODEL_BY_TYPE[kind].__doc__ or "").strip().splitlines()[0]
            kind_lines.append(f"- {kind.value}: {description.strip()}")
        single = len(self.kinds) == 1
        kind_rule = "Omit kind; the host supplies the sole offered kind." if single else "Give each percept one offered kind."
        sample_kind = "" if single else f'"kind":"{self.kinds[0].value}",'
        offered_kinds = "\n".join(kind_lines)
        contract = (
            f"Private mind of {self.companion}. Allowed targets: {', '.join(self.targets)}. Default target: self.\n"
            f"Offered kinds:\n{offered_kinds}\n{kind_rule}\n"
            'Give a JSON object. If a concern is quiet, return {"decision":"quiet"}. '
            'For a present cue use this exact nesting: {"decision":"active","target":"self","about":[],"percepts":[{'
            + sample_kind + '"content":"exact words from the recommendation","salience":0.6,"valence":0.0}]}. '
            "Include several percepts only for distinct supported kinds. Salience 0..1, valence -1..1. "
            "The outer target and about describe the whole recommendation, once. Set target to one shard. Set about to the relevant displayed M labels. "
            "A percept may include sparse appraisal_general or appraisal_social. "
            "General axes (0..1 except goal_congruence -1..1): " + ", ".join(AppraisalGeneral.model_fields)
            + ". Social axes (0..1): " + ", ".join(
                name for name in AppraisalSocial.model_fields if name != "romantic_interest") + "."
        )
        candidates = [Candidate(key="contract", source="contract", required=True, identity=self.identity, turn=Turn(Role.User, contract))]
        for index, row in enumerate(self.evidence, start=1):
            label = f"M{index}"
            candidates.append(Candidate(key=label, source="mind", event_time=row.time,
                turn=Turn(Role.User, f"[{label}] {row.story}")))
        candidates.append(Candidate(key="recommendation", source="recommendation", required=True,
            turn=Turn(Role.User, f"Recommendation from {self.mechanism} (a mechanism name)\n{self.recommendation}")))
        return BuildSnapshot(invocation_id=self.invocation_id, phase="codelets", state_revision=self.tick,
            scope=f"private mind of {self.companion}", candidates=tuple(candidates), query=self.recommendation)


class PerceptChoices(BaseModel):
    recommendation: str
    kinds: tuple[CodeletPerceptType, ...]
    targets: tuple[str, ...]
    evidence_ids: dict[str, int]  # pm-lint: allow PM004 -- fitted M labels map to authorized record IDs


class PerceptGeneralAxes(AppraisalGeneral):
    model_config = ConfigDict(extra="forbid")


class PerceptSocialAxes(AppraisalSocial):
    model_config = ConfigDict(extra="forbid")


class PerceptDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: CodeletPerceptType | None = None
    content: NonEmptyText
    salience: float = Field(ge=0, le=1)
    valence: float = Field(ge=-1, le=1)
    appraisal_general: PerceptGeneralAxes = Field(default=PerceptGeneralAxes.model_validate({}))  # pm-lint: allow PM005 -- declared neutral axis defaults
    appraisal_social: PerceptSocialAxes = Field(default=PerceptSocialAxes.model_validate({}))  # pm-lint: allow PM005 -- declared neutral axis defaults


class PerceptAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    decision: Literal["quiet", "active"]
    percepts: tuple[PerceptDraft, ...] = ()
    target: str = "self"
    about: tuple[str, ...] = ()

    @model_validator(mode="after")
    def check_choices(self, info: ValidationInfo) -> Self:
        choices = info.context
        if not isinstance(choices, PerceptChoices):
            raise TypeError("PerceptAnswer requires the displayed PerceptChoices.")
        if self.target not in choices.targets:
            raise ValueError(f"Choose target from {', '.join(choices.targets)}.")
        if set(self.about) - choices.evidence_ids.keys():
            raise ValueError(f"about may cite only displayed labels: {', '.join(choices.evidence_ids) or '(none)'}.")
        if self.decision == "quiet":
            if self.percepts or self.about or self.target != "self":
                raise ValueError("A quiet decision has no percepts, endorsements or target change.")
            return self
        if not self.percepts:
            raise ValueError("An active cue needs at least one percept with its content.")
        used: set[CodeletPerceptType] = set()
        for draft in self.percepts:
            if " ".join(draft.content.split()) not in " ".join(choices.recommendation.split()):
                raise ValueError("content must copy one consecutive passage from the recommendation, exactly as written.")
            if draft.kind is None and len(choices.kinds) == 1:
                draft.kind = choices.kinds[0]
            if draft.kind is None or draft.kind not in choices.kinds or draft.kind in used:
                raise ValueError(f"Choose distinct kinds from {', '.join(choices.kinds)}.")
            used.add(draft.kind)
        return self


@dataclass(frozen=True, slots=True)
class ConvertedPercepts:
    prompt: BuiltPrompt
    answer: PerceptAnswer
    variant: CodeletVariant | None
    samples: int


def convert_recommendation(runtime: CompilerRuntime, request: PerceptRequest,
                           recipe: ResolvedSpec | None = None, *, seed: int | None = None,
                           max_attempts: int | None = None) -> ConvertedPercepts:
    """Bind the character recipe, fit the authorized rows and resolve accepted references."""
    generation = GenerationSettings(temperature=Sampler.TempInstruct).with_default_effort(
        runtime.session.model.connection.io.reasoning_effort)
    binding = runtime.bind(PERCEPT_TASK.prompt_id, PerceptAnswer, generation, seed=seed)
    if recipe is None:
        plan = runtime.pin(PERCEPT_TASK, ResolvedSpec.load(PERCEPT_SPEC), binding, request.ghost_id)
    else:
        plan = runtime.candidate_plan(PERCEPT_TASK, recipe, binding)
    prompt = runtime.build(plan, request.snapshot())
    runtime.record_input(prompt, request)
    displayed = {item.key for item in prompt.decisions if item.source == "mind" and item.included}
    references: dict[str, int] = {}  # pm-lint: allow PM004 -- local M labels resolve to durable or pending IDs
    for index, row in enumerate(request.evidence, start=1):
        label = f"M{index}"
        if label in displayed:
            references[label] = row.record_id
    choices = PerceptChoices(recommendation=request.recommendation, kinds=request.kinds, targets=tuple(request.targets),
        evidence_ids=references)  # pm-lint: allow PM005 -- exact displayed-label to record-ID map
    answer = runtime.complete(prompt, PerceptAnswer, choices, include_failed_output=True, max_attempts=max_attempts,
        max_attempts_before_disable_thinking=runtime.session.model.connection.io.max_attempts_before_disable_thinking)
    variant = resolve_variant(request, choices, answer)
    return ConvertedPercepts(prompt, answer, variant, runtime.last_accepted_samples)


def resolve_variant(request: PerceptRequest, choices: PerceptChoices, answer: PerceptAnswer) -> CodeletVariant | None:
    """Resolve the fitted references and inherited endorsements of a validated conversion."""
    if answer.decision == "quiet":
        return None
    percepts: list[VariantPercept] = []
    for draft in answer.percepts:
        if draft.kind is None:
            raise RuntimeError("Validated active percept missing its resolved kind.")
        percept = VariantPercept(percept_type=draft.kind.value, text=draft.content,
            salience=draft.salience, valence=draft.valence, appraisal_general=draft.appraisal_general,
            appraisal_social=draft.appraisal_social)
        percept.details["content"] = draft.content
        percepts.append(percept)
    about_ids = [choices.evidence_ids[label] for label in answer.about]
    return CodeletVariant(recommendation=request.recommendation, target_shard=request.targets[answer.target],
        percepts=percepts, about_ids=list(dict.fromkeys([*about_ids, *request.agent_evidence_ids])))
