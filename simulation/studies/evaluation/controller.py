"""Observe simulation controller consequences without instantiating the engine.

Run one actor check or one writer retry with a fresh check. Apply a director
certificate only to its own prior public ledger. These paths stop before
delivery, simulation persistence and the next turn.
"""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path

from pm.context_render.compiler_trace import TraceStore
from simulation import rendering
from simulation.actor_writer import ActorWriterRecipe, DEFAULT_ACTOR_RECIPE
from simulation.agents import (
    ActorWritingCase,
    Agents,
    FittedActorEvidence,
    SimulationOperation,
    spoken_turn,
)
from simulation.director_review import (
    RepeatedDraftAnswer,
    ReviewAnswer,
    ReviewCase,
    ReviewResult,
    ReviewTask,
    SimulationReviewers,
    StageAnswer,
)
from simulation.engine import stage_transition
from simulation.plans import ActorDraftReview, ActorTurn
from simulation.studies.contracts import Product, Trial
from simulation.studies.director import RECIPES
from simulation.studies.targets import StudyAgent

from .contracts import Observation, save
from .controller_archive import Archive, NoControllerEvidence, pair, stage_context


def verdict(agent: StudyAgent, trial: Trial, product: Product, raw: str, journal: Path) -> ReviewResult:
    """Validate a checker answer with its own quote and fitted citation grants."""
    trace = TraceStore(journal, read_only=True)
    capture = trace.load(product.build_id)
    request = ReviewCase.model_validate_json(trace.read_input(product.build_id))
    controller = TraceStore(trial.source.database.with_name("simulation.db"), read_only=True)
    original = ReviewCase.model_validate_json(controller.read_input(trial.case.key))
    if (
        request != original
        or capture.plan.contract.prompt_id != agent.value
        or request.task.value != agent.value
        or request.snapshot(capture.snapshot.invocation_id) != capture.snapshot
    ):
        raise ValueError("The controller proposal does not match the authorized review case.")
    answer: ReviewAnswer
    if agent == StudyAgent.Stage:
        answer = StageAnswer.model_validate_json(raw, context=request.shown_to_judge(capture.built))
    elif request.verbatim_repeat:
        answer = RepeatedDraftAnswer.model_validate_json(raw, context=request)
    else:
        answer = ReviewAnswer.model_validate_json(raw, context=request)
    return ReviewResult(build_id=product.build_id, samples=1, answer=answer, director_notes=answer.notes(request))


def validate(agent: StudyAgent, trial: Trial, product: Product, raw: str, journal: Path) -> None:
    if agent == StudyAgent.Actor:
        spoken_turn(raw)
    elif agent in (StudyAgent.Stage, StudyAgent.Draft):
        verdict(agent, trial, product, raw, journal)
    else:
        raise ValueError(f"Unknown controller task {agent}.")


def judge_draft(trial: Trial, case: ReviewCase) -> ActorDraftReview:
    """The next consumer uses the unchanged production check under the trial's admission budget."""
    runtime = trial.runtime()
    reviewer = SimulationReviewers(runtime.session, trial.output, RECIPES)
    result = reviewer.evaluate(
        case, candidate=RECIPES / f"{ReviewTask.Actor.value}.yaml", seed=trial.seed, study_runtime=runtime
    )
    return Agents.draft_verdict(result)


def describe(review: ActorDraftReview) -> str:
    if not review.scored:
        return "Unscored check. The host allows the draft after exhaustion."
    if review.accepted:
        return "The checker accepted the draft."
    return "Rewrite requested. " + review.reason + "\nPrivate direction: " + " ".join(review.director_notes)


def actor(trial: Trial, raw: str) -> Observation:
    draft = spoken_turn(raw)
    if trial.case.packet is not None:
        data = trial.case.packet.read_bytes()
        if sha256(data).hexdigest() != trial.case.key:
            raise ValueError("The actor packet changed after capture.")
        packet = ActorWritingCase.model_validate_json(data)
        case = Agents.draft_case(packet.request.context, draft, packet.future_facts)
    else:
        writer = pair(Archive.load(trial), StudyAgent.Actor, trial.case.key)
        case = writer.review(draft.content)
    review = judge_draft(trial, case)
    save(trial.output / "actor-review.json", review)
    return Observation(
        endpoint="Actor draft check",
        evidence=describe(review),
        measured=True,
        limitation="No message delivered. An unscored allowance is not a successful review.",
    )


def draft_check(trial: Trial, result: ReviewResult) -> Observation:
    review = Agents.draft_verdict(result)
    if review.accepted:
        return Observation(
            endpoint="Actor writer decision",
            evidence=describe(review) + " No retry requested.",
            measured=True,
            limitation="Stopped before scheduling a delivery.",
        )
    writer = pair(Archive.load(trial), StudyAgent.Draft, trial.case.key)
    if not review.director_notes:
        raise ValueError("A blocking actor verdict needs private direction.")
    # Keep exactly the writer's earlier public evidence. Only the host's directions are appended.
    recipe = ActorWriterRecipe.load(DEFAULT_ACTOR_RECIPE)
    fitted = rendering.SimulationPromptInput(
        "simulation actor writer", recipe.instruction, None, writer.fitted, director_notes=review.director_notes
    )
    payload = FittedActorEvidence(text=fitted.evidence_text([]))
    agents = Agents(str(trial.config_path), trial.output, trial.stop, study_config=trial.config)
    client = agents.model.ensure_client(cancel=trial.stop).client
    client.database = trial.output / "replay.db"
    client.study_budget = trial.budget
    rewritten = agents.call(
        SimulationOperation.Actor,
        recipe.instruction,
        payload,
        schema=ActorTurn,
        actor_case=trial.output,
        study_seed=trial.seed,
    )
    checked = judge_draft(trial, writer.review(rewritten.content))
    save(trial.output / "rewrite.json", rewritten)
    save(trial.output / "rewrite-review.json", checked)
    return Observation(
        endpoint="Actor rewrite and recheck",
        measured=True,
        evidence=describe(review) + "\nNew draft: " + rewritten.content + "\n" + describe(checked),
        limitation="One writer retry with the original fitted evidence. No delivery.",
    )


def stage(trial: Trial, result: ReviewResult) -> Observation:
    archive = Archive.load(trial)
    context = stage_context(archive, trial.case.key, trial.case.scene)
    judgment = Agents.stage_verdict(result)
    if judgment.failure:
        return Observation(
            endpoint="Director transition",
            measured=True,
            evidence="The controller stops before crediting any facts. " + judgment.failure,
            limitation="No controller state changed.",
        )
    delivered = set(context.delivered_fact_ids)
    transition = stage_transition(archive.state.id, context.stage, context.conversation, delivered, judgment)
    lines = [f"Scheduled turns {transition.scene_turns}, minimum {context.stage.minimum_turns}."]
    for fact in transition.new_fact_ids:
        lines.append(f"Credit {fact} from {', '.join(judgment.fact_evidence[fact])}.")
    delivered.update(transition.new_fact_ids)
    lines.append(f"Pending facts: {sorted(set(context.stage.fact_ids) - delivered)}.")
    if transition.incomplete:
        lines.append("Continue to the next scene without crediting this scene. " + transition.incomplete.reason)
    else:
        lines.append("Advance to the next scene." if transition.advance else "Keep the scene open.")
    return Observation(
        endpoint="Director transition",
        evidence="\n".join(lines),
        measured=True,
        limitation="Prior ledger frozen at this decision. No subsequent delivery or world action.",
    )


def consume(agent: StudyAgent, trial: Trial, product: Product, raw: str, journal: Path) -> Observation:
    if not product.valid or not raw:
        return Observation.missing(agent.value, "No validated controller response.")
    trial.output.mkdir(parents=True, exist_ok=True)
    try:
        if agent == StudyAgent.Actor:
            return actor(trial, raw)
        if agent == StudyAgent.Draft:
            return draft_check(trial, verdict(agent, trial, product, raw, journal))
        if agent == StudyAgent.Stage:
            return stage(trial, verdict(agent, trial, product, raw, journal))
        raise ValueError(f"Unknown controller task {agent}.")
    except NoControllerEvidence as error:
        return Observation.missing(agent.value, str(error))
