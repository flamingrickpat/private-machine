"""Fit the plan or verification evidence once and assess one scoped Minecraft node.

The model may select a practical obstacle or request an original source. Only
verbatim facts from displayed evidence accompany a material routing decision.
The verifier's mechanical checks and action provenance remain with verify_node.
"""
from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from textwrap import wrap
from typing import Literal, Self
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, JsonValue, TypeAdapter, ValidationInfo, model_validator

from pm.constants import Sampler
from pm.context_render.compiler import BuildSnapshot, BuiltPrompt, Candidate, ResolvedSpec, TaskContract
from pm.context_render.turns import Role, Turn
from pm.llm.generation import GenerationSettings, ResponseFormat, ResponseSchema
from pm.llm.prompt_compiler import CompilerRuntime
from pm.runs.review import FindingSeverity
from pm.runs.review import ReviewMode
from workflows.minecraft_project.planning.context_contracts import ReviewContext, VerificationContext
from workflows.minecraft_project.planning.context_text import review_sections, verification_sections
from workflows.minecraft_project.schemas import EvidenceRead, PlanReview, VerificationReview

RESOURCES = Path(__file__).resolve().parents[1] / "resources"


class ProjectReviewRole(StrEnum):
    Plan = "reviewer"
    Completion = "verifier"

    def task(self) -> TaskContract:
        return TaskContract(prompt_id=f"minecraft_project_{self.value}", contract_version="1",
            required_sources=("instructions", "evidence"), optional_sources=("history",), citation_fields=())

    def recipe_file(self) -> Path:
        return RESOURCES / f"{self.value}.yaml"


class ProjectFact(BaseModel):
    label: str
    text: str


class ReviewEvidence(BaseModel):
    label: str
    title: str
    text: str
    required: bool

    def facts(self) -> tuple[ProjectFact, ...]:
        excerpts: list[ProjectFact] = []
        for line in self.text.splitlines():
            for excerpt in wrap(line, width=220, break_on_hyphens=False):
                excerpts.append(ProjectFact(label=f"{self.label}.{len(excerpts) + 1}", text=excerpt))
        return tuple(excerpts)


class ProjectReviewRequest(BaseModel):
    invocation_id: str
    role: ProjectReviewRole
    node_id: str
    ghost_id: str
    instructions: str
    mode: ReviewMode = "flexible"
    evidence: tuple[ReviewEvidence, ...]
    available_sources: tuple[str, ...] = ()

    @classmethod
    def capture(cls, context: ReviewContext | VerificationContext, ghost_id: str, available_sources: tuple[str, ...] = ()) -> Self:
        if isinstance(context, ReviewContext):
            role = ProjectReviewRole.Plan
            node_id = context.review_scope.node_id
            sections = review_sections(context)
        else:
            role = ProjectReviewRole.Completion
            node_id = context.specification.id
            sections = verification_sections(context)
        evidence = tuple(ReviewEvidence(label=f"E{n}", title=item.name, text=item.text, required=item.required)
                         for n, item in enumerate(sections, 1))
        return cls(invocation_id=uuid4().hex, ghost_id=ghost_id, role=role, mode=context.review_policy.mode,
                   node_id=node_id, evidence=evidence, available_sources=available_sources,
                   instructions=(RESOURCES / f"{role.value}.md").read_text(encoding="utf-8"))

    def snapshot(self) -> BuildSnapshot:
        rows = [Candidate(key="rules", source="instructions", required=True, turn=Turn(Role.User, self.instructions))]
        for item in self.evidence:
            lines = "\n".join(f"[{fact.label}] {fact.text}" for fact in item.facts())
            rows.append(Candidate(key=item.label, source="evidence" if item.required else "history",
                required=item.required, turn=Turn(Role.User, f"{item.title}\n{lines}")))
        return BuildSnapshot(invocation_id=self.invocation_id, phase=self.role.value, state_revision=0,
            scope=self.node_id, query=self.node_id, candidates=tuple(rows))


class ReviewFinding(BaseModel):
    model_config = ConfigDict(extra="forbid")
    severity: FindingSeverity
    kind: Literal["illustrative", "imprecision", "unmet_requirement", "infeasible_dependency",
                  "separate_scheduling", "unavailable_evidence", "impossible"]
    source: str = Field(default="", description="Only the displayed line label, e.g. E4.1. The host supplies its wording.")

    @property
    def material(self) -> bool:
        return self.severity.material and self.kind not in ("illustrative", "imprecision")


class DisplayedProjectEvidence(BaseModel):
    role: ProjectReviewRole
    labels: frozenset[str]
    available_sources: tuple[str, ...]


class ProjectAssessment(BaseModel):
    model_config = ConfigDict(extra="forbid")
    sufficient: Literal["accepted", "good_enough", "equivalent_or_better"] = "accepted"
    findings: tuple[ReviewFinding, ...]
    evidence_requests: list[EvidenceRead] = Field(default_factory=list[EvidenceRead])

    @model_validator(mode="after")
    def check_references(self, info: ValidationInfo) -> Self:
        displayed = info.context
        if not isinstance(displayed, DisplayedProjectEvidence):
            raise TypeError("Project review requires its fitted evidence.")
        if self.evidence_requests and self.findings:
            raise ValueError("Request evidence or give the final findings in this call.")
        for query in self.evidence_requests:
            if query.source not in displayed.available_sources:
                raise ValueError("Read a named catalog source. Use evidence_index for the names when available.")
        for finding in self.findings:
            if not finding.material:
                continue
            if finding.source not in displayed.labels:
                raise ValueError("For a material finding, put just the displayed line label (such as E4.1) in source.")
            if finding.kind == "separate_scheduling" and displayed.role == ProjectReviewRole.Completion:
                raise ValueError("Scheduling belongs to plan review. Choose the problem in the observed result.")
        return self

    def route(self, request: ProjectReviewRequest) -> PlanReview | VerificationReview:
        material = [finding for finding in self.findings if finding.material]
        facts = {fact.label: fact.text for row in request.evidence for fact in row.facts()}
        summary = " ".join(dict.fromkeys(facts[finding.source] for finding in material))
        if not summary:
            summary = "Original evidence requested." if self.evidence_requests else "The scoped requirements are covered."
        decisive = next((finding for finding in material if finding.severity == FindingSeverity.Critical), None)
        if decisive is None and material:
            decisive = material[0]
        first = decisive.kind if decisive is not None else None
        sufficient = self.sufficient
        if request.mode == "strict" and sufficient == "good_enough" and self.findings and not material:
            sufficient = "accepted"
        if request.role == ProjectReviewRole.Plan:
            status = sufficient
            if first == "impossible":
                status = "blocked"
            elif first == "unavailable_evidence":
                status = "waiting"
            elif first == "separate_scheduling":
                status = "refine"
            elif material:
                status = "revise"
            return PlanReview(status=status, summary=summary, target_id=request.node_id if material else "",
                              evidence_requests=self.evidence_requests)
        if first == "impossible":
            verification = "blocked"
        elif first == "unavailable_evidence":
            verification = "waiting"
        elif material:
            verification = "replan"
        else:
            verification = sufficient
        return VerificationReview(status=verification, summary=summary, evidence_requests=self.evidence_requests)


class ProjectReviewer:
    def __init__(self, compiler: CompilerRuntime) -> None:
        self.compiler = compiler

    def prepare(self, request: ProjectReviewRequest, recipe: ResolvedSpec | None = None, seed: int | None = None) -> BuiltPrompt:
        task = request.role.task()
        schema = TypeAdapter(dict[str, JsonValue]).validate_python(ProjectAssessment.model_json_schema())
        generation = GenerationSettings(temperature=Sampler.TempInstruct, response_format=ResponseFormat(
            type="json_schema", json_schema=ResponseSchema(name="ProjectAssessment", strict=True, schema_body=schema)))
        binding = self.compiler.bind(task.prompt_id, ProjectAssessment, generation, seed=seed)
        if recipe is None:
            plan = self.compiler.pin(task, ResolvedSpec.load(request.role.recipe_file()), binding, request.ghost_id)
        else:
            plan = self.compiler.candidate_plan(task, recipe, binding)
        prompt = self.compiler.build(plan, request.snapshot())
        self.compiler.record_input(prompt, request)
        return prompt

    def assess(self, request: ProjectReviewRequest, prompt: BuiltPrompt, max_attempts: int) -> ProjectAssessment:
        included = {item.key for item in prompt.decisions if item.included}
        labels = frozenset(fact.label for row in request.evidence if row.label in included for fact in row.facts())
        displayed = DisplayedProjectEvidence(role=request.role, labels=labels, available_sources=request.available_sources)
        return self.compiler.complete(prompt, ProjectAssessment, displayed, include_failed_output=True, max_attempts=max_attempts)
