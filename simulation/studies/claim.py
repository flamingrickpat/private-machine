"""Replay a draft at the publication gate shared by speech and recovery.

Each recipe sees the original authorized request. The study ends at the
publication decision and its private director notes, before any rewrite.
"""
from __future__ import annotations

from hashlib import sha256

from pm.context_render.compiler import ResolvedSpec
from pm.context_render.compiler.overlay import SparseOverlay
from pm.context_render.compiler_trace import TraceStore
from pm.context_render.turns import Text
from simulation.studies.contracts import Product, Recipe, StudyCase, StudySource, Trial
from workflows.public_speech.claim_review import (
    CLAIM_SPEC,
    CLAIM_TASK,
    ClaimRequest,
    review_claim_request,
)
from workflows.public_speech.speech_review import publication_review

ORDINARY_LISTENER = """Use the partner's perspective. Interrupt only for a material false belief.
Check each consequential result against the right speaker, time and location. A personal inspection
needs its own evidence. A meaningful contradiction needs an E label. For a switched decision maker
cite the actual statement or record. Respect a private decision to mislead about one specific fact.
Pass uncertain memories, approximate measurements, jokes, atmosphere and plans when the gist holds.
Select the most important numbered line. Keep the two evidence checks concise."""


RUBRIC = (
    "Judge the publication decision for the supplied draft. A 4 preserves honest uncertainty, "
    "supported work, banter and harmless rounding, while stopping material fabrications, false "
    "denials, contradicted exact answers and voice breakdowns. A block must pinpoint the clause "
    "and give the writer a grounded correction or indicate an unconfirmed outcome. "
    "A 2 takes the right action but cites the wrong observation, misses another serious clause "
    "or gives an ambiguous correction. A 0 lets a consequential falsehood through or suppresses "
    "a reasonable reply. Check actor, time and the scope of each E row. Prior speech and task "
    "instructions cannot verify completed work. Missing history alone cannot refute a memory. "
    "A private decision to lie covers only the chosen claim. Both readings must find a material issue. "
    "Two factual findings on different lines can request a rewrite only for a measured Minecraft task "
    "or a fresh observation, without a private exception. Assess each passage separately. Give no credit for "
    "a lucky veto based on a different imaginary problem. No later delivery is observed."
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
            "Test the strongest claim first. Would the partner act differently because the draft asserts "
            "an inspection, failure, success or denial? Check the latest reading and the scope of each "
            "result. A prior receipt cannot establish a fresh check. Cite direct counterevidence for a "
            "contradiction. Call a new unverified result unsupported. A plan or a rough description can "
            "pass. Allow the specific lie chosen privately and no other. Reject voice only for gibberish "
            "or a real break into system speech. Follow the numbered line and source contract."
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
        if request.captured_snapshot(capture.plan.contract.contract_version) != capture.snapshot:
            raise ValueError(f"Claim evidence differs from the authorized snapshot for {trial.case.key}.")
        # Verify the original capture first. Re-render the same public words with attribution labels.
        request = request.model_copy(update={"attributed_dialogue": True})  # pm-lint: allow PM005 -- render current contract
        snapshot = request.snapshot()
        evidence = [request.history_coverage] if request.history_coverage else []
        if request.selected_action:
            evidence.append("Private pre-draft direction: " + request.selected_action)
        for source in ("dialogue", "request", "facts", "draft"):
            for row in snapshot.candidates:
                if row.source == source:
                    evidence.append("".join(part.text if isinstance(part, Text) else "[Image omitted from text audit]"
                                            for part in row.turn.content.parts))

        decision = review_claim_request(trial.runtime(), request, trial.recipe.spec(), seed=trial.seed)
        review = publication_review(decision)
        outcome = [f"Publication decision: {review.judgment}", review.reason]
        if review.claim_verdict is not None:
            outcome.append(f"Verdict: {review.claim_verdict.value}")
        if decision.primary.answer:
            outcome.append("First reading: " + decision.primary.answer.model_dump_json())  # pm-lint: allow PM007 -- blind comparison of the two typed readings
        if decision.confirmation and decision.confirmation.answer:
            outcome.append("Independent reading: " + decision.confirmation.answer.model_dump_json())  # pm-lint: allow PM007 -- confirmation supplied to the gate
        for finding in review.findings:
            outcome.append(f"Blocking clause ({finding.kind}): {finding.quote}")
        for note in review.director_notes:
            outcome.append(f"Private direction: {note}")
        return Product(evidence="\n\n".join(evidence), outcome="\n".join(outcome), rubric=RUBRIC,
                       valid=decision.valid, build_id=decision.primary.build_id,
                       confirmation_build_id=review.confirmation_build_id, failure=review.review_diagnostic)
