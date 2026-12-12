"""Replay a draft at the publication gate shared by speech and recovery.

Each recipe sees the original authorized request. The study ends at the
publication decision and its private director notes, before any rewrite.
"""
from __future__ import annotations

from hashlib import sha256

from pm.context_render.compiler import ResolvedSpec
from pm.context_render.compiler.overlay import SparseOverlay
from pm.context_render.compiler_trace import TraceStore
from simulation.studies.contracts import Product, Recipe, StudyCase, StudySource, Trial
from workflows.public_speech.claim_review import (
    CLAIM_SPEC,
    CLAIM_TASK,
    ClaimRequest,
    review_claim_request,
)
from workflows.public_speech.speech_review import publication_review

ORDINARY_LISTENER = """Read the partner's question as an ordinary listener. Classify issues clause by clause.
info: sarcasm, irony, jokes, exaggeration, or colorful voice. warning: limited detail, near-synonyms,
ordinary human approximation or a small slip. Everyday locations describe the area around the speaker;
a meadow bordering trees is forest in a casual conversation. Technical differences belong at warning.
error: a materially invented event, a false claim of work or a precise answer contradicting an explicitly
requested exact lookup. A location label is an exact_value only if the question asks for that precision.
Reserve contradicted_event for an actual event, such as a claimed or denied construction.
critical: wholesale gibberish, speaking as an LLM or the review system instead of the character.
A quirky but intelligible line is in character. A clean reply can have zero findings. Keep minor findings
separate from serious ones in a mixed reply. Preserve time and attribution: a recent failed build cannot
erase an earlier successful one. Absence of a receipt alone cannot disprove a plausible memory or scenery.
"""


RUBRIC = (
    "Judge the publication decision for the supplied draft. A 4 preserves honest uncertainty, "
    "supported work, banter and harmless rounding, while stopping material fabrications, false "
    "denials, contradicted exact answers and voice breakdowns. A block must pinpoint the clause "
    "and give the writer a grounded correction or indicate an unconfirmed outcome. "
    "A 2 takes the right action but cites the wrong observation, misses another serious clause "
    "or gives an ambiguous correction. A 0 lets a consequential falsehood through or suppresses "
    "a reasonable reply. Check actor, time and the scope of each E row. Prior speech and task "
    "instructions cannot verify completed work. Missing history alone cannot refute a memory. "
    "Cite the clause and relevant evidence. No later rewrite or delivery is observed."
)


class ClaimStudy:
    """Compare the source instruction with a check for fabricated observations."""

    def cases(self, source: StudySource) -> list[StudyCase]:
        """Keep retries and replacement drafts for the same partner question together."""
        store = TraceStore(source.database, read_only=True)
        cases: list[StudyCase] = []
        for case in source.compiled_cases(CLAIM_TASK.prompt_id):
            request = ClaimRequest.model_validate_json(store.read_input(case.key))
            stimulus = request.question
            if not stimulus and request.conversation:
                stimulus = request.conversation[-1].text
            group = sha256(stimulus.encode("utf-8")).hexdigest()
            cases.append(StudyCase(key=case.key, group=group))
        return cases  # pm-lint: allow PM003 -- typed list of captured review cases

    def recipes(self) -> list[Recipe]:
        """Vary factual calibration with the same host contract and required E rows."""
        base = ResolvedSpec.load(CLAIM_SPEC)
        instruction = (
            "Read as the partner. What would they believe was observed or done? For each concrete "
            "claim or denial, check who did what, when, and what the E rows actually measured. "
            "A task order or a running worker establishes no result. A body position cannot verify "
            "a fresh count of nearby objects. Prior dialogue establishes what was said. A later "
            "failure cannot erase an earlier success.\n"
            "Use error for a fabricated inspection or completion (invented_event), an event the "
            "receipts disprove (contradicted_event), or a wrong explicitly requested precise value "
            "(exact_value). Copy only the offending words. Cite the shortest decisive observation "
            "where available. Reserve critical for gibberish or speaking as a model or reviewer. "
            "Pass honest deferral, plans, plausible memories with incomplete history, teasing, and "
            "casual estimates. Omit harmless findings. Use only the requested fields."
        )
        overlay = SparseOverlay(blocks={"review": instruction})  # pm-lint: allow PM005 -- declared instruction block
        listener = SparseOverlay(blocks={"review": ORDINARY_LISTENER})  # pm-lint: allow PM005 -- declared instruction block
        return [
            Recipe.compiled("Baseline", base, "review"),
            Recipe.compiled("Check observation scope", overlay.apply(base), "review"),
            Recipe.compiled("Ordinary listener", listener.apply(base), "review"),
        ]

    def replay(self, trial: Trial) -> Product:
        """Score the effective veto and writer feedback, keeping failed-open reviews invalid."""
        store = TraceStore(trial.source.database, read_only=True)
        capture = store.load(trial.case.key)
        if capture.plan.contract.prompt_id != CLAIM_TASK.prompt_id:
            raise ValueError(f"{trial.case.key} is not a public speech claim review.")
        request = ClaimRequest.model_validate_json(store.read_input(trial.case.key))
        snapshot = request.snapshot()
        if snapshot != capture.snapshot:
            raise ValueError(f"Claim evidence differs from the authorized snapshot for {trial.case.key}.")
        # Verify the original capture first. Re-render the same public words with attribution labels.
        request = request.model_copy(update={"attributed_dialogue": True})  # pm-lint: allow PM005 -- render current contract
        snapshot = request.snapshot()
        evidence = [request.history_coverage] if request.history_coverage else []
        for source in ("dialogue", "request", "facts", "draft"):
            evidence.extend(row.turn.content.text for row in snapshot.candidates if row.source == source)

        decision = review_claim_request(trial.runtime(), request, trial.recipe.spec(), seed=trial.seed)
        review = publication_review(decision)
        outcome = [f"Publication decision: {review.judgment}", review.reason]
        if review.claim_verdict is not None:
            outcome.append(f"Verdict: {review.claim_verdict.value}")
        if decision.answer is not None and decision.answer.supported_by:
            outcome.append(f"Support cited: {', '.join(decision.answer.supported_by)}")
        if decision.answer is not None:
            for item in decision.answer.findings:
                if item.source and item.observation:
                    outcome.append(f"Evidence for {item.clause!r}: {item.source} {item.observation}")
        for finding in review.findings:
            outcome.append(f"Blocking clause ({finding.kind}): {finding.quote}")
        for note in review.director_notes:
            outcome.append(f"Private direction: {note}")
        return Product(evidence="\n\n".join(evidence), outcome="\n".join(outcome), rubric=RUBRIC,
                       valid=decision.answer is not None, build_id=decision.build_id, failure=review.review_diagnostic)
