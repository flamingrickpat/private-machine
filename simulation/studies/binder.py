"""Replay private grouping decisions for the optimization study.

The original binder input is the evidence boundary. The judge sees that same
universe across recipes and the resolved drafts offered to attention. This
phase ends before coalition competition, attention ratings or memory writes.
"""
from __future__ import annotations

from pm.context_render.compiler import ResolvedSpec
from pm.context_render.compiler.overlay import SparseOverlay
from pm.context_render.compiler_trace import TraceStore
from simulation.studies.contracts import Product, Recipe, StudyCase, StudySource, Trial
from workflows.main_cognition.phases.structure_binder import BINDER, SPEC, BinderInput, StructureBinder
from workflows.main_cognition.schemas import BinderDisposition


RUBRIC = (
    "Judge what these groups would offer the character's attention now. "
    "A 4 identifies a consequential connection, preserves each member's perspective and uncertainty, "
    "and directs it to a useful shard. A deliberate no_group deserves 4 when only topic overlap exists. "
    "A 2 captures a plausible link but adds redundant members or leaves the current stakes vague. "
    "A 0 invents a relationship, treats fears as observations, or misses a clear consequential link. "
    "Optional links add value only if grounded. Cite member labels. No attention winner is known."
)


class BinderStudy:
    """Compare the source binder and a concise, explicitly shaped attention handoff."""

    def cases(self, source: StudySource) -> list[StudyCase]:
        """Select initial causal builds with a recorded inference opportunity."""
        return source.compiled_cases(BINDER)

    def recipes(self) -> list[Recipe]:
        """Keep eligibility and rendering fixed while clarifying group purpose and legal fields."""
        base = ResolvedSpec.load(SPEC)
        instruction = (
            "What would the character misunderstand right now if these memories stayed separate? "
            "Keep only members needed to explain that difference. In one sentence say what changes "
            "for attention, distinguishing an observation from a fear, hope or prediction. "
            "Leave structures empty when nothing changes.\n"
            "Use this exact shape for a group, substituting your own displayed labels and details:\n"
            '{"structures":[{"members":["M1","M2"],"theme":"short name","reason":"why now",'
            '"target":"self","relations":[]}]}\n'
            "The field is named relations. Leave it empty unless an explicit directed link helps."
        )
        overlay = SparseOverlay(blocks={"binding": instruction})  # pm-lint: allow PM005 -- declared instruction block
        return [
            Recipe.compiled("Baseline", base, "binding"),
            Recipe.compiled("Explain what changes", overlay.apply(base), "binding"),
        ]

    def replay(self, trial: Trial) -> Product:
        """Run the production binder and identify the fitted members of each resolved draft."""
        store = TraceStore(trial.source.database, read_only=True)
        capture = store.load(trial.case.key)
        if capture.plan.contract.prompt_id != BINDER:
            raise ValueError(f"{trial.case.key} is not a structure binder build.")
        request = BinderInput.model_validate_json(store.read_input(trial.case.key))
        snapshot = request.snapshot()
        if snapshot != capture.snapshot:
            raise ValueError(f"Binder input differs from the authorized snapshot for {trial.case.key}.")
        evidence = "\n\n".join(candidate.turn.content.text for candidate in snapshot.candidates)

        binder = StructureBinder(trial.runtime())
        result = binder.bind(request, candidate=trial.recipe.spec(), seed=trial.seed)
        receipt = result.receipt
        labels = {member.record_id: member.label for member in request.members}
        displayed = [labels[record_id] for record_id in receipt.displayed_ids]
        outcome = [f"Disposition: {receipt.disposition.value}", f"Fitted members: {', '.join(displayed)}"]
        targets = {key: label for label, key in request.targets.items()}
        for draft in result.structures:
            members = [labels[record_id] for record_id in draft.record_ids]
            if len(set(members)) < 2 or not set(members).issubset(displayed):
                raise ValueError(f"Binder returned an ineligible group {members} for {receipt.build_id}.")
            outcome.append(f"{targets[draft.target_shard]} | {draft.theme} | {', '.join(members)}\n{draft.reason}")
            for link in draft.relations:
                outcome.append(f"{labels[link.source_id]} {link.relation} {labels[link.target_id]}")

        failure = ""
        if receipt.disposition == BinderDisposition.Exhausted:
            failure = "Binder exhausted its answer attempts."
        elif receipt.disposition == BinderDisposition.InsufficientMembers and len(request.members) >= 2:
            failure = "Fitting left fewer than two selectable members on a feasible input."
        return Product(evidence=evidence, outcome="\n".join(outcome), rubric=RUBRIC,
                       valid=not failure, build_id=receipt.build_id or "", failure=failure)
