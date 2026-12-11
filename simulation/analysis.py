"""Rate completed public conversations without changing captured evidence.

The simulation owns these ratings. Each real evaluator call sees one criterion,
public relationship context, and a numbered section of delivered conversation.
Sections cover every delivery once; preceding lines provide local context.
Reports retain settings, coverage, citations, and model receipts separately from
owner feedback. See ``simulation.__init__`` for execution ownership.
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, Self
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, model_validator

from pm.host.durable_files import ProcessLock, atomic_json
from pm.context_render.compiler import BuildSnapshot, Candidate, ResolvedSpec, TaskContract
from pm.context_render.turns import Role, Turn
from pm.llm.config import LlmPreset
from pm.llm.generation import GenerationSettings, ResponseFormat, ResponseSchema
from pm.llm.prompt_compiler import CompilerRuntime
from pm.llm.session import ModelSession
from simulation import rendering
from simulation.experience_scoring import OutcomeFinding
from simulation.actors import ActorProfile, HistoricalTurn
from simulation.run_files import RunFiles


class RatingCriterion(BaseModel):
    """One editable question for a fresh evaluator call."""

    model_config = ConfigDict(extra="forbid")
    id: str = Field(pattern=r"^[a-z][a-z0-9_-]*$")
    name: str = Field(min_length=1)
    instructions: str = Field(min_length=1)
    enabled: bool = True


def starter_criteria() -> list[RatingCriterion]:
    """Return independent fluency and AI-companion immersion questions."""
    return [
        RatingCriterion(id="fluency", name="Conversational sense",
            instructions="From the user's viewpoint, assess whether replies make sense, follow the conversation, "
            "understand references, and respond to what the user meant. Deliberate jokes, refusal, teasing, "
            "and disagreement can be appropriate. Penalize incoherence, repetition, missed context, and irrelevant replies."),
        RatingCriterion(id="immersion", name="AI companion immersion",
            instructions="Assess a continuous, emotionally expressive AI companion with its own personality. "
            "Knowing and discussing that it is an AI is intended. Assess character continuity, believable emotional "
            "responses, memory, initiative, and responsiveness to changed circumstances. Consensual adult romance "
            "and flirting are allowed. Do not reward generic assistant compliance or constant agreeableness. "
            "Assess introspective reports when present for coherence with public events; their absence is not a defect. "
            "Do not claim that reported feelings establish consciousness or that unseen private activity occurred.")]


class AnalysisSettings(BaseModel):
    """Editable rating policy saved with a template and each analysis job."""

    model_config = ConfigDict(extra="forbid")
    automatic: bool = True
    context: str = "The character is an AI companion. Judge the intended relationship, not an ordinary service assistant."
    messages_per_section: int = Field(default=40, ge=4, le=200)
    criteria: list[RatingCriterion] = Field(default_factory=starter_criteria)

    @model_validator(mode="after")
    def unique_criteria(self) -> Self:
        """Keep settings and reports addressable by criterion identity."""
        if len({item.id for item in self.criteria}) != len(self.criteria):
            raise ValueError("Rating criterion IDs must be unique.")
        return self


class PublicDelivery(BaseModel):
    """Public fields projected from the immutable controller timeline."""

    kind: Literal["actor", "speech"]
    speaker: str
    timestamp: datetime
    content: str
    source: str | None = None
    target: str | None = None


class ConversationEvidence(BaseModel):
    """Stable zero-based delivery index, retained for browser navigation."""

    index: int
    delivery: PublicDelivery


class AnalysisSource(BaseModel):
    """Completed controller projection; unrelated controller fields stay on disk."""

    id: str
    title: str
    status: str
    attempt: int
    timeline: list[PublicDelivery]


class RatingCitation(BaseModel):
    """An exact quote from one numbered public delivery."""

    index: int
    quote: str = Field(min_length=1)
    explanation: str = Field(min_length=1)


class SectionRating(BaseModel):
    """One criterion result; unavailable evidence never becomes a passing score."""

    status: Literal["rated", "insufficient_evidence"]
    score: int | None = Field(default=None, ge=1, le=5)
    summary: str = Field(min_length=1)
    citations: list[RatingCitation] = Field(default_factory=list[RatingCitation])
    build_id: str | None = None

    @model_validator(mode="after")
    def evidence_for_score(self) -> Self:
        """Require citations for a numerical assessment."""
        if self.status == "rated" and (self.score is None or not self.citations):
            raise ValueError("A rated section requires a score and exact supporting citations.")
        if self.status == "insufficient_evidence" and self.score is not None:
            raise ValueError("Insufficient evidence has no numerical score.")
        return self


class RatingInput(BaseModel):
    """The complete, retained evidence visible to one independent rating agent."""

    criterion: RatingCriterion
    context: str
    participants: list[str]
    historical_reference: list[HistoricalTurn]
    preceding_context: list[ConversationEvidence]
    section: list[ConversationEvidence]


SECTION_RECIPE = Path(__file__).with_name("review_recipes") / "conversation_rating.yaml"
SECTION_TASK = TaskContract(prompt_id="conversation_rating", contract_version="1",
    required_sources=("section",), optional_sources=("reference",), citation_fields=())


class SectionAssessment(BaseModel):
    model_config = ConfigDict(extra="forbid")
    status: Literal["rated", "insufficient_evidence"]
    earned: int | None = Field(ge=1, le=5)
    summary: str = Field(min_length=1)
    citations: list[RatingCitation]
    finding: OutcomeFinding | None

    @model_validator(mode="after")
    def check_section(self, info: ValidationInfo) -> Self:
        case = info.context
        if not isinstance(case, RatingInput):
            return self
        if self.status == "rated" and (self.earned is None or not self.citations):
            raise ValueError("A grade requires earned points and a citation from the numbered section.")
        if self.status == "insufficient_evidence" and (self.earned is not None or self.finding is not None):
            raise ValueError("Insufficient evidence requires null earned credit and null finding.")
        deliveries = {row.index: row.delivery.content for row in case.section}
        for citation in self.citations:
            if citation.index not in deliveries or citation.quote not in deliveries[citation.index]:
                raise ValueError("Each citation must quote its exact numbered delivery in the rated section.")
        if self.finding is not None:
            if not any(self.finding.quote in row.quote for row in self.citations):
                raise ValueError("Include a numbered citation containing the finding's exact quote.")
        return self

    def rating(self, build_id: str) -> SectionRating:
        deduction = self.finding.effective_deduction() if self.finding is not None else 0
        score = max(1, self.earned - deduction) if self.earned is not None else None
        return SectionRating(status=self.status, score=score, summary=self.summary, citations=self.citations,
                             build_id=build_id)


def rate_section(session: ModelSession, case: RatingInput, recipe: ResolvedSpec, *, seed: int | None = None,
                 candidate: bool = False) -> SectionRating:
    """Assign the declared criterion a 1?5 score using only exact deliveries in this section."""
    database = session.model.owner.database
    if database is None:
        raise ValueError("The conversation reviewer needs its trace database.")
    prompt = rendering.rating_input(case)
    optional = tuple(Candidate(key=row.identity, source="reference", record_id=row.record_id or None,
                               turn=Turn(Role.User, row.text), salience=row.priority) for row in prompt.evidence)
    scene = Candidate(key="section", source="section", required=True, turn=Turn(Role.User, prompt.required))
    snapshot = BuildSnapshot(invocation_id=uuid4().hex, phase="section_review", state_revision=0,
                             scope="anonymous public conversation", query=case.criterion.instructions,
                             candidates=(*optional, scene))
    runtime = CompilerRuntime(session, database)
    wire = ResponseSchema(name="SectionAssessment", schema_body=SectionAssessment.model_json_schema())
    binding = runtime.bind(SECTION_TASK.prompt_id, SectionAssessment,
        GenerationSettings(response_format=ResponseFormat(type="json_schema", json_schema=wire)), seed=seed)
    runtime.study_budget = runtime.session.model.client.client.study_budget
    if candidate:
        plan = runtime.candidate_plan(SECTION_TASK, recipe, binding)
    else:
        plan = runtime.pin(SECTION_TASK, recipe, binding, "conversation analysis")
    built = runtime.build(plan, snapshot)
    runtime.record_input(built, case)
    folder = database.parent / "section-review-cases" / built.build_id
    atomic_json(folder / "case.json", case.model_dump(mode="json"))  # pm-lint: allow PM007 -- replay file
    (folder / "prompt.txt").write_text(built.rendered.raw_text, encoding="utf-8")
    assessment = runtime.complete(built, SectionAssessment, case, include_failed_output=True)
    result = assessment.rating(built.build_id)
    atomic_json(folder / "assessment.json", assessment.model_dump(mode="json"))  # pm-lint: allow PM007 -- independent advisory receipt
    atomic_json(folder / "rating.json", result.model_dump(mode="json"))  # pm-lint: allow PM007 -- replay file
    return result


class RatedSection(BaseModel):
    """A rating and its exact coverage interval."""

    criterion_id: str
    first_index: int
    last_index: int
    result: SectionRating


class AnalysisReport(BaseModel):
    """Separate automatic findings, never owner feedback or companion memory."""

    schema_id: Literal["pm.simulation-analysis.v1"] = "pm.simulation-analysis.v1"
    id: str
    run_id: str
    attempt: int
    status: Literal["running", "completed", "failed"] = "running"
    created_at: datetime
    settings: AnalysisSettings
    delivery_count: int
    historical_reference_count: int
    sections: list[RatedSection] = Field(default_factory=list[RatedSection])
    error: str | None = None


def analyze_run(root: Path, config: str) -> Path:
    """Rate all public deliveries of a completed run through the real evaluator.

    Each section includes eight preceding deliveries and twelve historical
    reference lines per participant. Those references are an explicit sample;
    they do not establish a full historical-memory audit. Model and parsing
    failures retain their receipts. This operation never modifies run status.
    """
    from simulation.agents import Agents, SimulationAgentSettings

    with ProcessLock(root / ".analysis.lock"):
        source = AnalysisSource.model_validate_json((root / "state.json").read_text(encoding="utf-8"))
        if source.status != "completed":
            raise ValueError("Finish the simulation before analyzing its conversation.")
        files = RunFiles.existing(root)
        settings = AnalysisSettings.model_validate_json((files.parameters / "analysis-settings.json").read_bytes())
        profiles = [ActorProfile.model_validate_json(path.read_text(encoding="utf-8"))
                    for path in sorted((files.metadata / "actors").glob("*.json"))]
        reference: list[HistoricalTurn] = []
        names: list[str] = []
        for profile in profiles:
            reference.extend(profile.dialogue[-12:])
            names.extend([profile.speaker_name, profile.companion_name])
        job_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-") + uuid4().hex[:8]
        destination = root / "analysis" / job_id
        report = AnalysisReport(id=job_id, run_id=source.id, attempt=source.attempt,
            created_at=datetime.now(timezone.utc), settings=settings,
            delivery_count=len(source.timeline), historical_reference_count=len(reference))
        path = destination / "report.json"
        atomic_json(path, report.model_dump(mode="json"))
        atomic_json(root / "analysis-latest.json", {"path": path.relative_to(root).as_posix()})
        agents = Agents(config, destination, settings=SimulationAgentSettings(preset=LlmPreset.UnitTestEvaluator))
        numbered = [ConversationEvidence(index=index, delivery=row) for index, row in enumerate(source.timeline)]
        recipe = ResolvedSpec.load(SECTION_RECIPE)
        try:
            for first in range(0, len(numbered), settings.messages_per_section):
                section = numbered[first:first + settings.messages_per_section]
                for criterion in settings.criteria:
                    if not criterion.enabled:
                        continue
                    payload = RatingInput(criterion=criterion, context=settings.context, participants=names,
                        historical_reference=reference, preceding_context=numbered[max(0, first - 8):first], section=section)

                    result = rate_section(agents.session, payload, recipe)
                    report.sections.append(RatedSection(criterion_id=criterion.id, first_index=first,
                        last_index=section[-1].index, result=result))
                    atomic_json(path, report.model_dump(mode="json"))
            report.status = "completed"
        except BaseException as error:
            report.status = "failed"
            report.error = repr(error)
            raise
        finally:
            atomic_json(path, report.model_dump(mode="json"))
        return path
