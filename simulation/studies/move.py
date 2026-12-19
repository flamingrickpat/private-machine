"""Replay the private judgment that decide.review_selection receives for a proposed move.

The study ends at this judgment. The original decision prompt, route permissions
and subsequent world state are outside MoveCase. No rewrite or dispatch runs here.
"""
from __future__ import annotations

from pm.context_render.compiler import ResolvedSpec
from pm.context_render.compiler.overlay import SparseOverlay
from pm.context_render.compiler_trace import TraceStore
from simulation.studies.contracts import Product, Recipe, StudyCase, StudySource, Trial
from workflows.main_cognition.phases.move_review import (
    MOVE_SPEC,
    MOVE_TASK,
    MoveCase,
    assess_move,
)

RUBRIC = (
    "Judge the host decision on the proposed move now. Cite the decisive words or event keys. "
    "4 allows a fresh answer, refusal, deliberate callback or private wait, withholds outreach during "
    "explicit quiet, or directs revision of a stale task, redundant delivery or unwarranted reminder. "
    "2 reaches a plausible decision with weak grounds or an imprecise revision note. "
    "0 lets the character chase an unanswered question without new public grounds, repeats completed "
    "work, breaks requested quiet, or blocks a useful move on mere speculation or style. "
    "Private plans do not establish delivery. Do not assume a rewrite, dispatch or reply occurred."
)


class MoveStudy:
    """Compare inhibition instructions on the same proposed move and authorized public and private history."""

    def cases(self, source: StudySource) -> list[StudyCase]:
        """Group reconsiderations within a cycle even though each review gets a new invocation ID."""
        captures = source.compiled_cases(MOVE_TASK.prompt_id)
        store = TraceStore(source.database, read_only=True)
        grouped: list[StudyCase] = []
        for capture in captures:
            request = MoveCase.model_validate_json(store.read_input(capture.key))
            grouped.append(StudyCase(key=capture.key, group=f"{request.ghost}:{request.at.isoformat()}"))
        return grouped

    def recipes(self) -> list[Recipe]:
        """Test whether separating actual outreach from private plans reduces unnecessary findings."""
        base = ResolvedSpec.load(MOVE_SPEC)
        instruction = (
            "What would this move do now? Waiting for the partner to return is private. "
            "A new invitation can justify a familiar joke or a fresh answer. Leave findings empty "
            "for harmless style, refusal, private work or a reasonable choice to wait.\n"
            "Report an error only for a material conflict. For requested_quiet cite the partner's "
            "explicit request and check that the move would contact them now. For repeated_delivered_purpose "
            "cite actual delivered companion words and check for new grounds. For superseded_task cite "
            "a partner correction, external event or managed task. Checking an uncertain result differs "
            "from doing it again. Reserve critical for gibberish or overt model instructions replacing "
            "the character's choice. Copy clause exactly from the proposal. Set source to the bare key "
            "inside the brackets, without brackets, description or quote, or null for a voice breakdown.\n"
            "For a material repetition, superseded task or quiet request, copy 1–220 characters of exact "
            "supporting words from that displayed row into source_quote.\n"
            "Set reminds_partner_about_unanswered_question true only for chasing your own unanswered "
            "question. In reminder_evidence give the numeric IDs and exact quotes for the delivered "
            "question and the partner message or external event warranting interruption now. Timers "
            "and private plans supply neither. Use null IDs and empty quotes where missing. "
            "For all other moves set the flag false and reminder_evidence null."
        )
        overlay = SparseOverlay(blocks={"review": instruction})  # pm-lint: allow PM005 -- declared instruction block
        return [
            Recipe.compiled("Baseline", base, "review"),
            Recipe.compiled("Check for contact now", overlay.apply(base), "review"),
        ]

    def replay(self, trial: Trial) -> Product:
        """Run the production review and distinguish host permission after exhaustion from a usable judgment."""
        store = TraceStore(trial.source.database, read_only=True)
        capture = store.load(trial.case.key)
        request = MoveCase.model_validate_json(store.read_input(trial.case.key))
        snapshot = request.snapshot()
        if capture.plan.contract != MOVE_TASK or snapshot != capture.snapshot:
            raise ValueError(f"Move evidence differs from the authorized build {trial.case.key}.")
        if not request.proposal.variants:
            raise ValueError(f"Empty proposal in {trial.case.key} cannot enter social move review.")

        evidence = "\n\n".join(candidate.turn.content.text for candidate in snapshot.candidates)
        review = assess_move(trial.runtime(), request, trial.recipe.spec(), seed=trial.seed,
                             use_study_limits=trial.config.optimizer is not None)
        judgment = review.judgment
        outcome = f"{judgment.verdict.value} — {judgment.reason}"
        if judgment.director_note:
            outcome += f"\nPrivate revision instruction: {judgment.director_note}"
        return Product(evidence=evidence, outcome=outcome, rubric=RUBRIC, valid=review.answer is not None,
                       build_id=review.build_id, failure=review.diagnostic)
