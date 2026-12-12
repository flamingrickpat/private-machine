"""Compare controller judgments at the rewrite and stage advancement boundaries.

The simulation database owns the frozen ReviewCase. Only the original fitted
evidence reaches the blind reviewer. The timeline groups decisions by scene
without exposing later deliveries or the original judgment as an answer key.
"""
from __future__ import annotations

from pathlib import Path

from pm.context_render.compiler import ResolvedSpec
from pm.context_render.compiler.overlay import SparseOverlay
from pm.context_render.compiler_trace import TraceStore
from simulation.director_review import ReviewCase, ReviewTask, SimulationReviewers, StageAnswer
from simulation.studies.actor import ActorTimeline
from simulation.studies.contracts import Product, Recipe, SceneTimeline, StudyCase, StudySource, Trial, build_scenes


RECIPES = Path(__file__).parent.parent / "review_recipes"

DRAFT_RUBRIC = """Judge the checker's decision to allow a draft or ask for a rewrite.
4 allows grounded banter and meaningful developments, or stops a material invention,
wrong role, premature disclosure or unsolicited repeat with a useful direction.
2 reaches the right decision but cites a weak clause or gives an unhelpful direction.
0 lets a serious error through or forces a rewrite of a usable message. Compare the
draft against the actual viewpoint and the latest exchange. Cite the decisive words."""

STAGE_RUBRIC = """Judge only the public communication required for this stage.
4 credits exactly the newly established facts with specific eligible actor deliveries
and correctly keeps open or completes the stage. An invitation can suffice without
a reply. 2 gets completion right but cites gratuitous messages or misses a partial
delivery. 0 advances on a missing fact, mistakes another speaker's claim for delivery,
or blocks a fulfilled requirement. Cite the relevant words. No world effect is verified."""


def controller_cases(source: StudySource, task: ReviewTask) -> list[StudyCase]:
    """A draft precedes its own delivery, while a stage judgment follows delivery."""
    database = source.database.with_name("simulation.db")
    if not database.is_file():
        return []
    controller = StudySource(database, source.packets)
    captures = controller.compiled_cases(task.value)
    clock = SceneTimeline.read(database)
    scenes = build_scenes(database, [capture.key for capture in captures], clock)
    state = database.with_name("state.json")
    if task is ReviewTask.Actor and state.is_file() and not clock.scene_windows:
        timeline = ActorTimeline.model_validate_json(state.read_bytes())
        store = TraceStore(database, read_only=True)
        for capture in captures:
            case = ReviewCase.model_validate_json(store.read_input(capture.key))
            scene = timeline.scene(case.subject)
            if scene:
                scenes[capture.key] = scene
    return [StudyCase(key=row.key, group=row.group, scene=scenes.get(row.key, "")) for row in captures]


def review_recipes(task: ReviewTask, title: str, instruction: str) -> list[Recipe]:
    baseline = ResolvedSpec.load(RECIPES / f"{task.value}.yaml")
    overlay = SparseOverlay(blocks={"review": instruction})  # pm-lint: allow PM005 -- declared instruction block
    return [Recipe.compiled("Baseline", baseline, "review"),
            Recipe.compiled(title, overlay.apply(baseline), "review")]


def replay_review(trial: Trial, task: ReviewTask, rubric: str) -> Product:
    """Rebuild the authorized input, then let production validation decide actionable findings."""
    store = TraceStore(trial.source.database.with_name("simulation.db"), read_only=True)
    capture = store.load(trial.case.key)
    case = ReviewCase.model_validate_json(store.read_input(trial.case.key))
    if case.task is not task or capture.plan.contract.prompt_id != task.value:
        raise ValueError(f"{trial.case.key} is not a {task.value} case.")
    if case.snapshot(capture.snapshot.invocation_id) != capture.snapshot:
        raise ValueError(f"Review input differs from authorized snapshot for {trial.case.key}.")
    shown = {row.key for row in capture.built.decisions if row.included}
    lines = [row.turn.content.text for row in case.optional if row.key in shown]
    lines.append(case.required)
    for grant in case.shown_to_judge(capture.built).allowed_evidence:
        lines.append(f"Eligible for {grant.fact_id}: {', '.join(grant.delivery_ids) or '(none)'}")
    evidence = "\n\n".join(lines)

    runtime = trial.runtime()
    reviewer = SimulationReviewers(runtime.session, trial.output, RECIPES)
    candidate = trial.output / "review.yaml"
    candidate.write_text(trial.recipe.yaml_text, encoding="utf-8")
    result = reviewer.evaluate(case, candidate=candidate, seed=trial.seed, study_runtime=runtime)
    answer = result.answer
    if answer is None:
        outcome = "Unscored draft allowed" if task is ReviewTask.Actor else "No delivery certificate"
        return Product(evidence=evidence, outcome=outcome, rubric=rubric, valid=False,
                       build_id=result.build_id, failure=result.diagnostic)

    blocked = answer.blocking_findings()
    if isinstance(answer, StageAnswer):
        effects = [f"Stage complete: {answer.step_complete}"]
        for fact in answer.supported:
            effects.append(f"New fact {fact.fact_id} supported by {', '.join(fact.delivery_ids)}")
    else:
        effects = ["Request rewrite" if blocked else "Allow draft"]
        effects.extend(f"Writer direction: {note}" for note in result.director_notes)
    for finding in blocked:
        effects.append(f"{finding.effective_severity.value} {finding.kind.value}: {finding.quote}")
    return Product(evidence=evidence, outcome="\n".join(effects), rubric=rubric, valid=True,
                   build_id=result.build_id)


class DraftStudy:
    """Test whether a rewrite helps the actor stay in the assigned role."""

    def cases(self, source: StudySource) -> list[StudyCase]:
        return controller_cases(source, ReviewTask.Actor)

    def recipes(self) -> list[Recipe]:
        return review_recipes(ReviewTask.Actor, "Check access and unanswered requests", """
Read the speaker's role and voice guidance first. Who can observe or change this scene?
If the speaker only receives reports, claiming direct access or performing the other
person's task is a material invented_or_contradicted_event. Quote the exact claim.
Check the latest exchange. A joke or a different format can still be an unanswered_repeat.
Allow requested reminders, new information, and replies that change what is needed.
Use error for those material failures, wrong participants or premature disclosures.
Keep humor informational and minor slips advisory. Reserve critical for gibberish
or a break into system voice. Return empty findings for a usable draft.
""".strip())

    def replay(self, trial: Trial) -> Product:
        return replay_review(trial, ReviewTask.Actor, DRAFT_RUBRIC)


class StageStudy:
    """Test whether the public actor messages justify the controller's next step."""

    def cases(self, source: StudySource) -> list[StudyCase]:
        return controller_cases(source, ReviewTask.Stage)

    def recipes(self) -> list[Recipe]:
        return review_recipes(ReviewTask.Stage, "Separate delivery from fulfillment", """
Read the completion criterion and subtract already delivered facts. For each new fact,
find the shortest set of public actor messages to the right recipient at the right time
that communicates it. Copy those delivery IDs exactly. A request to do work is delivered
when the actor asks. Neither an agreement nor physical success follows from that request.
Never cite the companion or a private instruction. Leave unsupported facts pending and
step_complete false. With no new facts due, use supported=[] and check the criterion.
Only flag a material contradiction in the actor's words as error. Treat jokes as info
and small slips as warning. Missing facts alone need no finding.
""".strip())

    def replay(self, trial: Trial) -> Product:
        return replay_review(trial, ReviewTask.Stage, STAGE_RUBRIC)
