"""Compare needs judgments on the immutable inputs of main appraisal.

The study varies only how the agent interprets the timeline. Clock, eligibility,
axis definitions, prior judgments and output rules belong to the workflow.
The deeper evaluator replays the immediate contribution to the mental state in
:mod:`simulation.studies.evaluation.needs` without committing another sample.
"""

from __future__ import annotations

from pm.context_render.budget import RequiredContextTooLarge
from pm.context_render.compiler import ResolvedSpec
from pm.context_render.compiler.overlay import SparseOverlay
from pm.context_render.compiler_trace import TraceStore
from pm.llm.completion import AnswerAttemptsExhausted
from simulation.studies.contracts import Product, Recipe, StudyCase, StudySource, Trial
from workflows.main_cognition.needs_agent import (
    NEEDS_SPEC,
    NEEDS_TASK,
    assess_needs,
    needs_snapshot,
)
from workflows.main_cognition.needs_contract import NeedsPacket

INSTRUCTION = """Take stock of what the companion gained, lost, or newly understood.
Read the prior judgments before considering the eligible experiences. Which difference
would disappear if those experiences were removed? Identify the new cause of each
difference. A report, summary and memory of one outcome describe one experience.
Repetition can make a feeling salient without making it stronger. A new realization
about one's own desire may matter without showing what another person feels.
Elapsed time alone cannot establish rejection or loneliness. An attempted action
can show a meaningful choice without proving success. An open question can reveal
a gap once. Credit understanding when an explanation or discovery resolves it.
Judge each axis independently, preserving quiet when nothing materially changed."""

RUBRIC = """Judge only the new developments at this appraisal. Read the timeline and
previously considered outcomes. Respect source eligibility and the difference between
supply and drive. Reports of one outcome count once. Attribute a private realization
to the companion. Silence alone proves no rejection, learning requires understanding,
and contact need not meet a wish for closeness.
4 means proportionate pressure changes grounded in distinct eligible experiences,
including no change when appropriate. A warm answer can support two different axes.
2 means directionally plausible changes with a missed development or weak magnitude.
0 means a material reversal, double credit, fabricated progress, unsupported deprivation,
or missing the only clear change. No reward for activity, number of changes or eloquence."""


class NeedsStudy:
    """Expose the authored mechanism to matched GEPA and swarm trials."""

    def cases(self, source: StudySource) -> list[StudyCase]:
        """Discover original requests, leaving repairs attached to their causal builds."""
        return source.compiled_cases(NEEDS_TASK.prompt_id)

    def recipes(self) -> list[Recipe]:
        """Compare the source instruction with a shorter emphasis on distinguishing outcomes."""
        baseline = ResolvedSpec.load(NEEDS_SPEC)
        overlay = SparseOverlay(blocks={"mechanism": INSTRUCTION})  # pm-lint: allow PM005 -- authored block name
        return [
            Recipe.compiled("Baseline", baseline, "mechanism"),
            Recipe.compiled("Identify the new cause", overlay.apply(baseline), "mechanism"),
        ]

    def replay(self, trial: Trial) -> Product:
        """Recompile the same packet. An exhausted judgment never earns credit as a quiet one."""
        store = TraceStore(trial.source.database, read_only=True)
        capture = store.load(trial.case.key)
        if capture.plan.contract != NEEDS_TASK or capture.continuation is not None:
            raise ValueError(f"{trial.case.key} is not an original needs appraisal.")
        packet = NeedsPacket.model_validate_json(store.read_input(trial.case.key))
        snapshot = needs_snapshot(packet, captured=capture.snapshot)
        evidence = snapshot.candidates[0].turn.content.text
        try:
            reading = assess_needs(trial.runtime(), packet, trial.recipe.spec(), captured=snapshot, seed=trial.seed)
        except AnswerAttemptsExhausted as error:
            return Product(evidence=evidence, outcome="Needs attempts exhausted.", rubric=RUBRIC,
                           valid=False, failure=str(error))
        except RequiredContextTooLarge as error:
            return Product(evidence=evidence, outcome="Required needs evidence exceeds budget.", rubric=RUBRIC,
                           valid=False, failure=str(error))
        if reading is None:
            raise ValueError("A captured needs call must have at least one eligible experience.")
        outcome = reading.answer.model_dump_json()  # pm-lint: allow PM007 -- blind review of the typed judgment
        return Product(evidence=evidence, outcome=outcome, rubric=RUBRIC, valid=True, build_id=reading.prompt.build_id)
