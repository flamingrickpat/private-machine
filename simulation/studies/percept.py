"""Replay a codelet conversion for the optimization studies in simulation.studies.

The boundary is the variant handed to the codelets phase. The replay neither
reruns the recommending mechanism nor predicts which percept wins attention.
"""
from __future__ import annotations

from pm.context_render.compiler import ResolvedSpec
from pm.context_render.compiler.overlay import SparseOverlay
from pm.context_render.compiler_trace import TraceStore
from pm.llm.completion import AnswerAttemptsExhausted
from simulation.studies.contracts import Product, Recipe, StudyCase, StudySource, Trial
from workflows.main_cognition.codelet_percepts import MODEL_BY_TYPE
from workflows.main_cognition.percept_conversion import (
    PERCEPT_SPEC, PERCEPT_TASK, PerceptRequest, convert_recommendation,
)


EXCERPT_INSTRUCTION = """Find the reaction worth carrying into the companion's attention.
Read the final recommendation for an impulse, feeling, judgment or unresolved possibility.
If it only reports the scene, choose quiet. Even a small joke or hesitation can be a real cue.
For each distinct cue, select a passage that keeps its subject, emotional turn and any doubt.
Copy it directly from the final recommendation. Check the first and last words against it,
keeping names, pronouns, punctuation and emphasis exactly as written. Never join fragments.
Match the passage to an offered kind by its meaning. Leave unused kinds out.
Use earlier M lines only for attribution and endorse only directly relevant lines.
Set intensity and emotional sign for the companion's reaction. Keep appraisals sparse."""

RUBRIC = """Judge what the codelets phase would receive for possible attention.
Cue selection (0/2/4) — 0 suppresses a clear impulse or invents one, 2 captures only
the broad mood, 4 preserves the distinctive reaction or chooses quiet for a bare report.
Grounding (0/2/4) — 0 changes speaker, certainty or intent, 2 loses important context,
4 keeps the meaning intact with an apt target and relevant endorsements.
Usefulness (0/2/4) — 0 misleading kind or emotional sign, 2 redundant or poorly weighted,
4 distinct well-typed cues with proportionate salience, valence and appraisal.
A warranted quiet decision earns full credit on all three. Only active variants endorse
records. The host adds inherited endorsements automatically, outside the model's control."""


def review_evidence(request: PerceptRequest) -> str:
    """Keep the original authorized pool stable even when a recipe changes fitting."""
    lines = [
        f"Private mind of {request.companion}. Allowed targets: {', '.join(request.targets)}.",
        "Offered kinds",
    ]
    for kind in request.kinds:
        description = (MODEL_BY_TYPE[kind].__doc__ or "").strip().splitlines()[0]
        lines.append(f"{kind.value} — {description}")
    lines.append("Background records available for selection")
    for index, row in enumerate(request.evidence, start=1):
        inherited = " (inherited endorsement)" if row.record_id in request.agent_evidence_ids else ""
        lines.append(f"[M{index}, record {row.record_id}]{inherited} {row.story}")
    lines.append(f"Recommendation from {request.mechanism}\n{request.recommendation}")
    return "\n".join(lines)


class PerceptStudy:
    """Compare exact excerpts, affect and record endorsements on captured recommendations."""

    def cases(self, source: StudySource) -> list[StudyCase]:
        """Only initial conversions have an independent recommendation to reconsider."""
        return source.compiled_cases(PERCEPT_TASK.prompt_id)

    def recipes(self) -> list[Recipe]:
        """Hold fitting and offered choices fixed for the initial instruction comparison."""
        baseline = ResolvedSpec.load(PERCEPT_SPEC)
        overlay = SparseOverlay(blocks={"conversion": EXCERPT_INSTRUCTION})  # pm-lint: allow PM005 -- declared block name
        return [
            Recipe.compiled("Baseline", baseline, "conversion"),
            Recipe.compiled("Check exact excerpts", overlay.apply(baseline), "conversion"),
        ]

    def replay(self, trial: Trial) -> Product:
        """Use the host's fitted-label validation and preserve quiet versus rejected work."""
        store = TraceStore(trial.source.database, read_only=True)
        original = store.load(trial.case.key)
        if original.plan.contract != PERCEPT_TASK:
            raise ValueError(f"Build {trial.case.key} does not use the percept conversion contract.")
        request = PerceptRequest.model_validate_json(store.read_input(trial.case.key))
        if request.snapshot() != original.snapshot:
            raise ValueError(f"Percept request no longer reproduces the authorized snapshot for {trial.case.key}.")
        evidence = review_evidence(request)
        runtime = trial.runtime()
        try:
            conversion = convert_recommendation(runtime, request, trial.recipe.spec(), seed=trial.seed)
        except AnswerAttemptsExhausted as error:
            return Product(evidence=evidence, outcome="Rejected after exhausting conversion attempts.",
                           rubric=RUBRIC, valid=False, failure=str(error))

        variant = conversion.variant
        if variant is None:
            outcome = "Quiet. No percept, recommendation or endorsement enters the situational model."
        else:
            lines = [
                f"Active. Target {conversion.answer.target}. Endorsed records {variant.about_ids}.",
                "The full recommendation accompanies these percepts.",
            ]
            for percept in variant.percepts:
                # Preserve explicit zero salience and neutral valence. Details duplicate the excerpt.
                lines.append(percept.model_dump_json(exclude_unset=True, exclude={"details"}))  # pm-lint: allow PM007 -- blind review of the resolved percept
            outcome = "\n".join(lines)
        return Product(evidence=evidence, outcome=outcome, rubric=RUBRIC, valid=True,
                       build_id=conversion.prompt.build_id)
