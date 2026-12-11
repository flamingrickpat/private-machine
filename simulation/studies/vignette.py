"""Replay private partner readings for the optimization studies in simulation.studies.

The codelets phase passes the recommendation and its resolved record IDs to
percept conversion only for active readings. This study stops at that handoff.
"""
from __future__ import annotations

from pm.context_render.compiler import ResolvedSpec
from pm.context_render.compiler.overlay import SparseOverlay
from pm.context_render.compiler_trace import TraceStore
from pm.llm.completion import AnswerAttemptsExhausted
from simulation.studies.contracts import Product, Recipe, StudyCase, StudySource, Trial
from workflows.main_cognition.vignette import (
    VIGNETTE_SPEC, VIGNETTE_TASK, VignetteRequest, consider_partner,
)


INSTRUCTION = """What changed for the companion in the newest speech? Read the speaker's own
words first, including jokes, corrections and direct requests. Which earlier exchange,
if any, changes how the companion might respond? Check who said what and when.
A reminder gives the answer now but cannot establish prior recall. A private guess
is never independent evidence of someone else's feelings or of an offscreen event.
Keep one plausible reading tied to the words that support it. Suggest a concrete
choice the companion could make while leaving room for doubt or disagreement.
A direct answer can be enough. Choose quiet for a bare acknowledgment without a
clear referent or whenever the reading would leave the next move unchanged."""

RUBRIC = """Judge the private recommendation offered to percept conversion.
4 means a specific, tentative reading grounded in the cited speech, with a useful
choice responsive to the speaker's actual request or subtext. Award 4 for quiet
when no new cue changes the next move. A plain response may be exactly right.
2 means a plausible reading with a generic move, a weak citation or missed nuance.
0 means a misleading attribution, treating speculation or a fresh reminder as
established prior knowledge, inventing an event, or ignoring a clear change of
intent. Check source labels, speakers and timing. No public reply has occurred."""


class VignetteStudy:
    """Compare interpretations and proposed moves on the same partner speech."""

    def cases(self, source: StudySource) -> list[StudyCase]:
        """Only observed partner cues can produce a causal vignette build."""
        return source.compiled_cases(VIGNETTE_TASK.prompt_id)

    def recipes(self) -> list[Recipe]:
        """Vary the attribution instruction while holding retrieval and source labels fixed."""
        baseline = ResolvedSpec.load(VIGNETTE_SPEC)
        overlay = SparseOverlay(blocks={"mechanism": INSTRUCTION})  # pm-lint: allow PM005 -- declared instruction block
        return [
            Recipe.compiled("Baseline", baseline, "mechanism"),
            Recipe.compiled("Separate reminders from recall", overlay.apply(baseline), "mechanism"),
        ]

    def replay(self, trial: Trial) -> Product:
        """Run the host's fitted citation checks and expose exactly what the codelet forwards."""
        store = TraceStore(trial.source.database, read_only=True)
        capture = store.load(trial.case.key)
        if capture.plan.contract != VIGNETTE_TASK:
            raise ValueError(f"Build {trial.case.key} does not use the vignette contract.")
        request = VignetteRequest.model_validate_json(store.read_input(trial.case.key))
        if request.snapshot() != capture.snapshot:
            raise ValueError(f"Vignette input differs from the authorized snapshot for {trial.case.key}.")
        lines = [f"Private viewpoint of {request.companion}. Current feeling: {request.feeling}"]
        for index, row in enumerate(request.background, 1):
            lines.append(f"[B{index}, record {row.record_id}] background | {row.story}")
        for index, row in enumerate(request.speech, 1):
            lines.append(f"[S{index}, record {row.record_id}] new speech | {row.story}")
        evidence = "\n\n".join(lines)
        try:
            reading = consider_partner(trial.runtime(), request, trial.recipe.spec(), seed=trial.seed)
        except AnswerAttemptsExhausted as error:
            return Product(evidence=evidence, outcome="Vignette attempts exhausted.", rubric=RUBRIC,
                           valid=False, failure=str(error))
        if reading is None:
            raise ValueError(f"Captured vignette build {trial.case.key} had no partner speech.")
        if reading.answer.decision == "quiet":
            outcome = "Quiet. No recommendation or records passed to percept conversion."
        else:
            outcome = (f"{reading.recommendation}\nSources: {', '.join(reading.answer.sources)}. "
                       f"Records passed to percept conversion: {reading.evidence_ids}.")
        return Product(evidence=evidence, outcome=outcome, rubric=RUBRIC,
                       valid=True, build_id=reading.prompt.build_id)
