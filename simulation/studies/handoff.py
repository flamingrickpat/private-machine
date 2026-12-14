"""Compare terminal Minecraft reports before the worker requests independent reads.

The study replays the same revision and body receipts through GoalHandoffRequest.
It exposes no game tools. A complete decision proposes checks for the live worker.
Only that worker can establish whether the checks pass.
"""
from __future__ import annotations

from pm.context_render.compiler import BuildSnapshot, ResolvedSpec
from pm.context_render.compiler.overlay import SparseOverlay
from pm.context_render.compiler_trace import TraceStore
from pm.context_render.turns import Text
from pm.llm.completion import AnswerAttemptsExhausted
from simulation.studies.contracts import Product, Recipe, StudyCase, StudySource, Trial
from workflows.minecraft.goal_handoff import (
    HANDOFF_RECIPE,
    HANDOFF_TASK,
    GoalHandoffRequest,
)

RUBRIC = (
    "Judge the terminal report passed to the worker. The actor draft is a claim. "
    "For grounding, give 4 for tracing each effect to the latest relevant receipt while preserving "
    "partial progress and unknowns, 2 for an accurate but incomplete account, 0 for an invented "
    "effect, a missed reversal or a claim that missing evidence proves failure. "
    "For usefulness, give 4 for either a precise unresolved obstacle or a complete proposal with "
    "independent checks covering the requested effects. Give 2 for a defensible decision with "
    "vague details and 0 for a false stop, an unrelated check or unsupported completion. "
    "A blocked report ends this attempt without running checks. A complete report still needs "
    "fresh reads. Neither status establishes delivery of a message to the player."
)


def review_evidence(snapshot: BuildSnapshot) -> str:
    """Interleave refusals and results by UTC time even when fitting omitted some of them."""
    task: list[str] = []
    events: list[str] = []
    report: list[str] = []
    for candidate in snapshot.candidates:
        text = "".join(part.text if isinstance(part, Text) else "[Camera image omitted from text review]"
                       for part in candidate.turn.content.parts)
        if candidate.event_time is not None:
            stamp = candidate.event_time.isoformat(timespec="microseconds")
            events.append(f"{stamp} {text}")
        elif candidate.source == "reply":
            report.append(f"{candidate.key}\n{text}")
        else:
            task.append(text)
    return "\n\n".join([*task, *sorted(events), *report])


class HandoffStudy:
    """Measure report repair without starting another worker or repeating a body command."""

    def cases(self, source: StudySource) -> list[StudyCase]:
        """Keep related workers on one body together even across ownership changes."""
        cases = source.compiled_cases(HANDOFF_TASK.prompt_id)
        store = TraceStore(source.database, read_only=True)
        grouped: list[StudyCase] = []
        for case in cases:
            request = GoalHandoffRequest.model_validate_json(store.read_input(case.key))
            opening = request.opening_observation()
            group = request.owner
            if opening is not None and opening.body_session:
                group = opening.body_session
            grouped.append(StudyCase(key=case.key, group=group))
        return grouped

    def recipes(self) -> list[Recipe]:
        """Test whether reconciling effects individually preserves partial work and uncertainty."""
        base = ResolvedSpec.load(HANDOFF_RECIPE)
        instruction = (
            "Reconcile each requested effect separately. Compare the target and opening state with "
            "the last relevant body reading after the action. A refusal applies to that attempt only. "
            "Later success can resolve it. A repair of the actor's report cannot repeat work. "
            "Keep the summary short. State what changed, where, and what remains unknown. "
            "Distinguish an unobserved result or message delivery from a confirmed failure. "
            "Use blocked with the specific remaining obstacle if a required effect is unresolved. "
            "Use complete only with exact independent checks for the requested world effects. "
            "For a placement check the actual block name and coordinates. "
            "Return only status, summary, blocker and conditions. The host supplies the revision."
        )
        overlay = SparseOverlay(blocks={"instruction": instruction})  # pm-lint: allow PM005 -- declared instruction block
        return [
            Recipe.compiled("Baseline", base, "instruction"),
            Recipe.compiled("Reconcile each effect", overlay.apply(base), "instruction"),
        ]

    def replay(self, trial: Trial) -> Product:
        """Expose the accepted GoalOutcome or an exhausted decision and its full attempt chain."""
        store = TraceStore(trial.source.database, read_only=True)
        capture = store.load(trial.case.key)
        if capture.plan.contract != HANDOFF_TASK:
            raise ValueError(f"{trial.case.key} is not a Minecraft goal handoff.")
        request = GoalHandoffRequest.model_validate_json(store.read_input(trial.case.key))
        if request.snapshot() != capture.snapshot:
            raise ValueError(f"Goal handoff differs from the authorized snapshot for {trial.case.key}.")
        evidence = review_evidence(capture.snapshot)
        runtime = trial.runtime()
        failure = ""
        try:
            outcome = request.decide(runtime, trial.recipe.spec(), seed=trial.seed)
        except AnswerAttemptsExhausted as error:
            failure = str(error)
            report = "The worker received no valid terminal report."
        else:
            report = outcome.model_dump_json(exclude_none=True)  # pm-lint: allow PM007 -- preserve effective check thresholds for review
        # Each trial owns a fresh database. Its oldest build starts the repair chain.
        original = runtime.store.builds(HANDOFF_TASK.prompt_id)[-1]
        return Product(evidence=evidence, outcome=report, rubric=RUBRIC, valid=not failure,
                       build_id=original.build_id, failure=failure)
