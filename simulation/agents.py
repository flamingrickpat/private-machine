"""Director and conversational actors owned entirely by the simulation harness.

The harness needs three kinds of model work that a companion must never do for
itself: write the scripted person's next line, check that line before delivery,
and judge a finished stage against the actual delivered messages. ``Agents``
performs them with the configured default model and keeps every input and output
under the attempt's ``agents`` folder.

Owns: those harness calls and their receipts. Does not own: the plan schema
(``simulation.plans``), delivery, or routing; the engine decides what to do with
a returned judgment. A rejected structured response is re-asked with bounded
correction feedback; a model-quality failure is retained, never accepted.
"""
from __future__ import annotations

from asyncio import CancelledError
from pathlib import Path
import threading
from uuid import uuid4
from datetime import datetime
from typing import TypeVar, cast
from dataclasses import dataclass, replace
from enum import StrEnum
from pydantic import BaseModel, Field, JsonValue, ValidationError

from pm.utils.llm_validation import format_error
from pm.llm.activation import ModelActivation
from pm.llm.generation import GenerationSettings
from pm.llm.http_client import ModelError
from pm.llm.structured import JsonOutputError
from simulation.actor_writer import ActorWriterRecipe, DEFAULT_ACTOR_RECIPE
from pm.llm.config import LlmPreset, load_config, resolve_connection
from pm.llm.stage_model import LazyStageModel
from pm.llm.session import ModelSession
from pm.context_render.prompt import RendererCaptureOptions
from simulation import rendering
from simulation.director_review import FactDeliveries, Issue, ReviewCase, ReviewResult, ReviewTask, SimulationReviewers, StageAnswer, VerbatimRepeat
from pm.host.durable_files import atomic_json
from simulation.plans import ScenarioPlan, ExtractedFacts, ActorTurn, ActorDraftReview, Fact, Step, StageJudgment
from simulation.actors import ActorIdentity, ActorProfile, ConversationTurn, DeliveryEvidence, HistoricalTurn
from simulation.history import HistoryIndex, HistoryQuery
from pm.llm.prompt_log import log_scope

#: First delay before a failed scenario-agent completion is asked again, in seconds.
AGENT_RETRY_DELAY_SECONDS = 30.0
#: Longest delay between two attempts of one failed completion, in seconds.
AGENT_RETRY_MAX_DELAY_SECONDS = 300.0

T = TypeVar("T", bound=BaseModel)


class SimulationOperation(StrEnum):
    ReplyTiming = "actor_reply_timing"
    Actor = "participant_actor"
    Facts = "scenario_facts"
    Plan = "scenario_plan"
    DayPlan = "plan_day"
    Rating = "conversation_rating"
    Observation = "run_observation"
    AssessGoal = "assess_run_goal"


class ActorContext(BaseModel):
    """Public grounding and current circumstances; no future plot or rubric."""

    identity: ActorIdentity
    minecraft_recipient: str | None = Field(default=None, description="Public username of the Minecraft player who alone receives this chat message.")
    at: datetime
    scene: str
    intent: str
    current_facts: list[Fact]
    conversation: list[ConversationTurn]
    history: list[HistoricalTurn] = Field(default_factory=list[HistoricalTurn])
    history_omitted: int = 0
    history_priority: dict[int, float] = Field(default_factory=dict[int, float])
    guidance: str = ""


def spoken_turn(output: str) -> ActorTurn:
    """Keep the original words. Unwrap a legacy content object before review."""
    content = output.strip()
    if content.startswith("```"):
        raise JsonOutputError("Return just the chat message, without a code fence.")
    if content.startswith("{"):
        return ActorTurn.model_validate_json(content, extra="forbid")
    return ActorTurn(content=content)


class ReactionChoice(BaseModel):
    """A simulated user may leave an incoming message unanswered."""

    reply: bool
    reason: str = Field(min_length=1)


class RejectedDraft(BaseModel):
    """Recent correction feedback; full failures remain in separate receipts."""

    draft: ActorTurn
    reason: str


class DraftRequest(BaseModel):
    """Actor input with a bounded window of correction feedback."""

    context: ActorContext
    # Legacy captured cases may contain rejected prose; it is audit-only.
    rejected_drafts: list[RejectedDraft] = Field(default_factory=list[RejectedDraft])
    director_notes: tuple[str, ...] = ()


class ActorWritingCase(BaseModel):
    """Freeze the writer view and the separate information only its reviewer can see."""

    request: DraftRequest
    future_facts: list[Fact]


class ActorWritingResult(BaseModel):
    draft: ActorTurn
    review: ActorDraftReview


class ReviewRequest(BaseModel):
    """Only the checker sees future events to detect premature disclosures."""

    context: ActorContext
    draft: ActorTurn
    future_facts: list[Fact]


class PlanRequest(BaseModel):
    """Scenario intent and actual names from the selected character home."""

    brief: str
    start_time: datetime
    speaker_name: str
    companion_name: str
    director_notes: tuple[str, ...] = ()


class PlanningRequest(PlanRequest):
    """Extracted semantic constraints for chronological scene planning."""

    extracted: ExtractedFacts


class StageContext(BaseModel):
    """Actual public deliveries and facts for semantic completion judgment."""

    scenario: ScenarioPlan
    stage: Step
    companion_name: str
    conversation: list[DeliveryEvidence]
    delivered_fact_ids: list[str]


@dataclass(frozen=True, slots=True)
class SimulationAgentSettings:
    preset: LlmPreset = LlmPreset.Default
    renderer_capture: RendererCaptureOptions | None = None
    actor_writer_recipe: ActorWriterRecipe | None = None
    review_recipes: Path = Path(__file__).with_name("review_recipes")


class Agents:
    """Use the configured default model and retain every full input and output.

    Calls have no simulation spending or turn limit. Cancellation pauses a
    run through the existing model cancellation path. Logic failures propagate.
    """

    def __init__(self, config: str, evidence: Path, cancel: threading.Event | None = None,
                 *, settings: SimulationAgentSettings = SimulationAgentSettings()) -> None:
        configuration = load_config(config)
        self.capture_options = settings.renderer_capture if settings.renderer_capture is not None else configuration.renderer_capture
        connection = resolve_connection(configuration, preset=settings.preset)
        # A simulated human, director, or evaluator runs outside the companion.
        io = connection.io.model_copy(update={"completion_cache": False, "single_slot_lock": None})
        connection = connection.model_copy(update={"io": io, "max_concurrent_requests": 0})
        self.model: LazyStageModel = LazyStageModel(connection, ModelActivation(evidence / "simulation.db"), capture_options=self.capture_options)
        self.evidence: Path = evidence
        self.cancel: threading.Event | None = cancel
        self.config_path: str = config
        self.actor_writer_recipe = settings.actor_writer_recipe or ActorWriterRecipe.load(DEFAULT_ACTOR_RECIPE)
        self._history: dict[str, HistoryIndex] = {}
        self.session = ModelSession(self.model, cancel)
        self.reviewers = SimulationReviewers(self.session, evidence, settings.review_recipes)

    def prompt_input(self, operation: SimulationOperation, instruction: str, payload: BaseModel,
                     schema: str) -> rendering.SimulationPromptInput:
        from simulation.analysis import RatingInput
        from simulation.observer import Observation
        from simulation.templates import DayRequest
        match operation:
            case SimulationOperation.Actor:
                assert isinstance(payload, DraftRequest)
                return rendering.actor_writer_input(payload, self.actor_writer_recipe)
            case SimulationOperation.ReplyTiming:
                assert isinstance(payload, DraftRequest)
                return rendering.actor_draft_input(payload, instruction, schema)
            case SimulationOperation.Facts:
                assert isinstance(payload, PlanRequest)
                return rendering.facts_input(payload, instruction, schema)
            case SimulationOperation.Plan:
                assert isinstance(payload, PlanningRequest)
                return rendering.planning_input(payload, instruction, schema)
            case SimulationOperation.DayPlan:
                assert isinstance(payload, DayRequest)
                return rendering.day_input(payload, instruction, schema)
            case SimulationOperation.Rating:
                assert isinstance(payload, RatingInput)
                return rendering.rating_input(payload, instruction, schema)
            case SimulationOperation.Observation | SimulationOperation.AssessGoal:
                assert isinstance(payload, Observation)
                return rendering.observation_input(payload, instruction, schema)

    def validate_result(self, operation: SimulationOperation, result: BaseModel, payload: BaseModel) -> BaseModel:
        from pm.llm.structured import JsonOutputError
        from simulation.analysis import RatingInput, SectionRating
        from simulation.observer import GoalAssessment, Observation, ObservationFinding
        from simulation.templates import DayRequest
        match operation:
            case SimulationOperation.Plan:
                assert isinstance(result, ScenarioPlan) and isinstance(payload, PlanningRequest)
                return ScenarioPlan(title=result.title, brief=payload.brief, start_time=payload.start_time,
                                    facts=payload.extracted.facts, steps=result.steps)
            case SimulationOperation.DayPlan:
                assert isinstance(result, ScenarioPlan) and isinstance(payload, DayRequest)
                if len(result.steps) != len(payload.scene_times) or [step.at for step in result.steps] != payload.scene_times:
                    raise JsonOutputError("Use exactly the supplied scene_times, one scene per time, in order.")
                if any(step.speaker != payload.speaker or step.target != payload.target for step in result.steps):
                    raise JsonOutputError("Use the supplied target and speaker for every scene.")
            case SimulationOperation.Rating:
                assert isinstance(result, SectionRating) and isinstance(payload, RatingInput)
                evidence = {row.index: row.delivery.content for row in payload.section}
                for citation in result.citations:
                    if citation.index not in evidence or citation.quote not in evidence[citation.index]:
                        raise JsonOutputError("A rating citation must quote an exact delivery in this section.")
            case SimulationOperation.Actor | SimulationOperation.ReplyTiming | SimulationOperation.Facts:
                pass
            case SimulationOperation.Observation:
                assert isinstance(result, ObservationFinding) and isinstance(payload, Observation)
                supplied = {item.id for item in payload.evidence}
                cited = set(result.evidence_ids)
                if not cited.issubset(supplied):
                    raise JsonOutputError("Only cite evidence IDs supplied in the observation.")
            case SimulationOperation.AssessGoal:
                assert isinstance(result, GoalAssessment) and isinstance(payload, Observation)
                quote = result.evidence_quote
                if result.satisfied:
                    if not quote or not quote.strip() or quote not in payload.evidence[-1].text:
                        raise JsonOutputError("A satisfied goal needs an exact quote from the final evidence item.")
                elif quote is not None:
                    raise JsonOutputError("Return a null quote when the goal is unmet.")
        return result

    def call(self, role: SimulationOperation, instruction: str, payload: BaseModel, *, schema: type[T],
             actor_case: Path | None = None) -> T:
        """Run a harness decision and retain the evidence for rejected attempts.

        ``schema`` is the accepted contract; an unparsable or invalid answer is
        retained as ``rejected`` and re-asked with the exact validation error.
        A model failure after the client's transport retries (``ModelError``:
        provider failure, filtered or cut-off completion, empty answer, HTTP
        error) is retained as ``retrying`` and asked again without a cap, after
        a delay that doubles up to ``AGENT_RETRY_MAX_DELAY_SECONDS``.
        ``prepare`` may pin fields the model must not choose, or check the
        answer against run facts; a ``ValueError`` it raises is a rejection
        and is re-asked with its message.
        ``role`` and the generated call ID name the two prompt log scopes.
        Cancellation pauses the run through the model's own cancel path.
        """
        from pm.llm.structured import extract_json
        settings = self.session.render_settings()
        prompt_input = self.prompt_input(role, instruction, payload, rendering.output_schema(schema))
        writer = role is SimulationOperation.Actor
        frozen = rendering.render_simulation_prompt(prompt_input, settings)
        correction = ""
        rejected_answer = ""
        rejected_diagnostics: list[str] = []
        failure_delay = AGENT_RETRY_DELAY_SECONDS
        generation = GenerationSettings()
        if role in {SimulationOperation.Observation, SimulationOperation.AssessGoal}:
            generation = GenerationSettings(enable_thinking=False, max_tokens=1024)
        while True:
            call_id = uuid4().hex
            if writer and correction:
                repaired = replace(prompt_input, director_notes=(*prompt_input.director_notes,
                    "The next output is a single in-character chat message."))
                rendered = rendering.render_simulation_prompt(repaired, settings.without_correction_reserve())
            elif correction:
                captured_input = replace(prompt_input, correction=correction, rejected_answer=rejected_answer)
                rendered = rendering.render_simulation_prompt(captured_input, settings)
            else:
                rendered = frozen
            turns = rendered.turns
            request: dict[str, JsonValue] = {"role": role, "message_count": len(turns)}
            if actor_case is not None:
                request["actor_case"] = actor_case.name
                actor_case.joinpath(f"{role}-{call_id}.txt").write_text(rendered.raw_text, encoding="utf-8")
            path = self.evidence / "agents" / f"{call_id}.json"
            atomic_json(path, {"id": call_id, "status": "running", "request": request})
            output: str = ""
            try:
                from pm.llm.prompt_log import invocation_scope
                with log_scope(self.evidence / "model-logs"), invocation_scope(role, call_id):
                    output = self.session.complete(turns, settings=generation)
                if writer:
                    result = schema.model_validate(spoken_turn(output))
                else:
                    result = schema.model_validate(extract_json(output))
                if isinstance(result, ActorTurn) and result.content.strip() in rejected_diagnostics:
                    raise JsonOutputError(
                        "The chat message copies a validation diagnostic. Write the simulated user's "
                        "actual next message from the original scene and conversation instead.")
                result = cast(T, self.validate_result(role, result, payload))
            except CancelledError:
                atomic_json(path, {"id": call_id, "status": "cancelled", "request": request, "output": output})
                raise
            except ModelError as error:
                # The provider failed, filtered, cut off, or returned nothing
                # after the client's own transport retries. That is outside
                # our control: ask again with the same turns, without a cap,
                # after a growing delay, until it works or the run is paused.
                atomic_json(path, {"id": call_id, "status": "retrying", "request": request, "output": output,
                                   "error": format_error(error), "retry_after_seconds": failure_delay})
                print(f"Scenario agent {role}: model failure, asking again in {failure_delay:.0f}s: {format_error(error)}",
                      flush=True)
                if self.cancel is not None and self.cancel.wait(failure_delay):
                    raise CancelledError() from error
                if self.cancel is None:
                    threading.Event().wait(failure_delay)
                failure_delay = min(failure_delay * 2, AGENT_RETRY_MAX_DELAY_SECONDS)
                continue
            except (JsonOutputError, ValidationError) as error:
                correction = format_error(error)
                atomic_json(path, {"id": call_id, "status": "rejected", "request": request,
                                   "output": output, "error": correction})
                rejected_diagnostics.append(correction.strip())
                rejected_answer = output
                continue
            except BaseException as error:
                atomic_json(path, {"id": call_id, "status": "failed", "request": request,
                                   "output": output, "error": format_error(error)})
                raise
            atomic_json(path, {"id": call_id, "status": "completed", "request": request,
                               "output": output, "result": result.model_dump(mode="json")})
            return result

    def review(self, context: ActorContext, draft: ActorTurn, future_facts: list[Fact]) -> ActorDraftReview:
        """Only actionable, quoted findings can request a private rewrite."""
        request = ReviewRequest(context=context, draft=draft, future_facts=future_facts)
        prompt = rendering.actor_review_input(request)
        directions = (context.intent, *(fact.text for fact in context.current_facts))
        case = ReviewCase.capture(ReviewTask.Actor, draft.content, prompt, directions=directions)
        last = context.conversation[-1] if context.conversation else None
        words = draft.content.casefold().split()
        # Short echoes and laughter can be natural; the host certifies only a complete repeated sentence.
        if (last is not None and last.speaker == context.identity.speaker_name and len(words) >= 8
                and words == last.text.casefold().split()):
            case.verbatim_repeat = VerbatimRepeat(excerpt=draft.content[:120])
        result = self.reviewers.evaluate(case)
        blocked = result.answer.blocking_findings() if result.answer is not None else ()
        issues = {finding.kind for finding in blocked}
        reason = "; ".join(f"{finding.effective_severity.value} {finding.kind.value}: {finding.quote}" for finding in blocked)
        review = ActorDraftReview(accepted=not blocked, voice_faithful=Issue.OutOfCharacter not in issues,
            identity_correct=Issue.Identity not in issues,
            natural_dialogue=not bool(issues & {Issue.Repetition, Issue.Gibberish}),
            scenario_consistent=not bool(issues & {Issue.Event, Issue.Future, Issue.Constraint}),
            reason=reason or result.diagnostic or "No actionable finding.", director_notes=result.director_notes,
            review_build_id=result.build_id, scored=result.answer is not None)
        return review

    def _history_index(self, profile: ActorProfile, home: Path) -> HistoryIndex:
        """Build one in-memory index per source checkpoint and reuse it."""
        index = self._history.get(profile.source_checkpoint_sha256)
        if index is None:
            index = HistoryIndex(profile, home, self.config_path)
            self._history[profile.source_checkpoint_sha256] = index
        return index

    def _prepare_context(self, context: ActorContext, profile: ActorProfile, home: Path) -> ActorContext:
        selection = self._history_index(profile, home).rank(
            HistoryQuery(scene=context.scene, intent=context.intent, recent=tuple(context.conversation[-4:])),
            cancel=self.cancel)
        selected = context.model_copy()
        selected.history = list(selection.turns)
        selected.history_priority = selection.priority
        return selected

    def wants_to_reply(self, context: ActorContext) -> bool:
        choice = self.call(SimulationOperation.ReplyTiming,
            "Decide whether this person would reply now to the latest companion message. "
            "Respect sleep, availability, requests for space and natural endings. A direct "
            "question is an opportunity to answer, decline, or ignore it. Use only public evidence.",
            DraftRequest(context=context), schema=ReactionChoice)
        return choice.reply

    def actor(self, context: ActorContext, future_facts: list[Fact], *,
              profile: ActorProfile, home: Path) -> ActorTurn:
        """Sample grounded user speech until the immersion check accepts it."""
        context = self._prepare_context(context, profile, home)
        director_notes: tuple[str, ...] = ()
        while True:
            case = ActorWritingCase(request=DraftRequest(context=context, director_notes=director_notes),
                                    future_facts=future_facts)
            outcome = self.evaluate_actor_draft(case)
            if outcome.review.accepted:
                return outcome.draft
            director_notes = outcome.review.director_notes

    def evaluate_actor_draft(self, case: ActorWritingCase) -> ActorWritingResult:
        """Write and review one draft. An isolated replay uses this path without delivery."""
        capture = self.evidence / "actor-cases" / uuid4().hex
        atomic_json(capture / "case.json", case.model_dump(mode="json"))  # pm-lint: allow PM007 -- frozen actor evidence file
        atomic_json(capture / "recipe.json", self.actor_writer_recipe.model_dump(mode="json"))  # pm-lint: allow PM007 -- frozen actor evidence file
        draft = self.call(SimulationOperation.Actor, self.actor_writer_recipe.instruction, case.request,
                          schema=ActorTurn, actor_case=capture)
        review = self.review(case.request.context, draft, case.future_facts)  # pm-lint: allow PM003 -- typed fact list for the reviewer
        outcome = ActorWritingResult(draft=draft, review=review)
        atomic_json(capture / "result.json", outcome.model_dump(mode="json"))  # pm-lint: allow PM007 -- frozen actor evidence file
        return outcome

    def plan(self, brief: str, start_time: datetime, profile: ActorProfile) -> ScenarioPlan:
        """Extract semantic facts, then plan scenes without prescribing dialogue."""
        director_notes: tuple[str, ...] = ()
        while True:
            payload = PlanRequest(brief=brief, start_time=start_time, speaker_name=profile.speaker_name,
                                  companion_name=profile.companion_name, director_notes=director_notes)
            facts = self.call(SimulationOperation.Facts,
                "Extract mandatory events and commitments. kind is event or commitment. Keep semantic meaning, "
                "not required wording. Use string IDs and ISO timestamps with explicit UTC offsets. Interpret "
                "hours in start_time's zone. Set at=null only when no time is stated. "
                "Split initial choices from later reaffirmations: initial keeping and still keeping after a setback "
                "are separate scene facts. NEVER include a later outcome or setback in an earlier fact's text. "
                "Each text describes only circumstances known at its own time. Separate sleep and waking. "
                "No mandatory clock announcements, confrontational oaths, or invented requirements. "
                "Apply correction feedback when present.", payload, schema=ExtractedFacts)

            plan = self.call(SimulationOperation.Plan,
                "Build chronological scenes from the extracted facts. Retain every fact ID, kind and timestamp. "
                "target is primary; speaker is speaker_name. companion_name is an AI companion. "
                "instruction describes ONLY current circumstances; actor_intent is a private human goal. "
                "Neither exposes later events or prescribes dialogue. Keep facts at the same time together in "
                "one scene where practical; do not separate a firm choice into an earlier undecided scene. "
                "Completion checks semantic public evidence. Clock time is metadata. Commitments appear in "
                "natural choices. No required spoken clock time, oath, PM address, companion agreement, or "
                "additional detail absent from the brief. Several turns are allowed; dialogue need not be a checklist. "
                "Retain timed events exactly; no model-call or execution-time limits. Apply correction feedback.",
                PlanningRequest(brief=payload.brief, start_time=payload.start_time,
                    speaker_name=payload.speaker_name, companion_name=payload.companion_name,
                    director_notes=director_notes, extracted=facts), schema=ScenarioPlan)
            review = self.review_plan(plan)
            if not review.director_notes:
                return plan
            director_notes = review.director_notes

    def review_plan(self, plan: ScenarioPlan) -> ReviewResult:
        """Review the plan against its original brief and return private scene directions."""
        prompt = rendering.plan_review_input(plan)
        material = "\n".join([*(fact.text for fact in plan.facts), *(rendering.scene_text(step) for step in plan.steps)])
        case = ReviewCase.capture(ReviewTask.Plan, material, prompt, directions=tuple(plan.brief.splitlines()))
        return self.reviewers.evaluate(case)

    def judge(self, context: StageContext) -> StageJudgment:
        """Count semantic delivery against recorded IDs, target and fact time."""
        eligible: list[FactDeliveries] = []
        for fact in context.scenario.facts:
            if fact.id not in context.stage.fact_ids or fact.id in context.delivered_fact_ids:
                continue
            delivery_ids = tuple(row.delivery_id for row in context.conversation if row.kind == "actor"
                                 and row.target == context.stage.target and row.delivery_id
                                 and (fact.at is None or row.timestamp == fact.at))
            eligible.append(FactDeliveries(fact_id=fact.id, delivery_ids=delivery_ids))
        if eligible and not any(row.delivery_ids for row in eligible):
            return StageJudgment(step_complete=False, supported_fact_ids=[], fact_evidence={},
                                 reason="No actor delivery to this target at an eligible time.")
        messages = "\n".join(turn.content for turn in context.conversation
                             if turn.kind == "actor" and turn.timestamp >= context.stage.at and turn.target == context.stage.target)
        case = ReviewCase.capture(ReviewTask.Stage, messages, rendering.stage_input(context), tuple(eligible))
        case.earlier_source_by_delivery = {turn.delivery_id: f"delivery:{index}"
            for index, turn in enumerate(context.conversation) if turn.delivery_id and turn.timestamp < context.stage.at}
        result = self.reviewers.evaluate(case)
        answer = result.answer
        if not isinstance(answer, StageAnswer):
            raise TypeError("Stage review requires a validated delivery certificate.")
        evidence = {row.fact_id: list(row.delivery_ids) for row in answer.supported}
        failures = answer.blocking_findings()
        reason = "; ".join(f"{row.fact_id}: {', '.join(row.delivery_ids)}" for row in answer.supported)
        failure = "; ".join(f"{finding.kind.value}: {finding.quote}" for finding in failures) or None
        return StageJudgment(step_complete=answer.step_complete, supported_fact_ids=list(evidence),
                             fact_evidence=evidence, reason=reason or "No new fact deliveries.", failure=failure)
