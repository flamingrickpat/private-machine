"""Replay a main-cycle batch before group rating or situational memory insertion.

The host resolves fitted labels to records. Translate those records back into
the frozen input's labels for review, leaving the ghost and its state untouched.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Self

from pm.constants import CSM_CANDIDATE_ACTIVATION, CSM_SELECTED_MEMORY_ACTIVATION
from pm.context_render.compiler import ResolvedSpec, TaskContract
from pm.context_render.compiler.overlay import SparseOverlay
from pm.context_render.compiler_trace import TraceStore
from pm.context_render.turns import Content
from pm.llm.completion import AnswerAttemptsExhausted
from simulation.studies.contracts import Product, Recipe, StudyCase, StudySource, Trial
from workflows.main_cognition.phases import event_selection, memory_selection
from workflows.main_cognition.phases.selection_input import (
    EVENT_TRIAGE,
    MEMORY_SELECTION,
    CycleDecisionInput,
)


@dataclass(frozen=True, slots=True)
class CycleCapture:
    """Keep the original event, history and recall pools fixed across recipes."""

    request: CycleDecisionInput
    evidence: Content

    @classmethod
    def load(cls, trial: Trial, contract: TaskContract, rules: str) -> Self:
        store = TraceStore(trial.source.database, read_only=True)
        capture = store.load(trial.case.key)
        request = CycleDecisionInput.model_validate_json(store.read_input(trial.case.key))
        snapshot = request.snapshot(contract, rules)
        if capture.plan.contract != contract or snapshot != capture.snapshot:
            raise ValueError(f"Cycle evidence does not match the authorized {contract.prompt_id} build {trial.case.key}.")
        evidence = Content()
        for row in snapshot.candidates:
            if row.source != "rules":
                evidence += "\n\n" + row.turn.content
        return cls(request, evidence.strip())


class EventStudy:
    """Assess one batch of events still awaiting classification after early triage."""

    rubric = (
        "Each stimulus group inherits its highest rating. Judge the contribution of this batch. "
        "4 distinguishes background noise, ordinary events (Moderate), actionable changes (Significant) "
        "and conflicts requiring reconsideration (Critical). Urgency, budget and evidence fit the stakes. "
        "2 identifies the change but inflates routine events or weakly supports priority. "
        "0 misses a consequential conflict, suppresses a meaningful event or forces a hold on speculation. "
        "Cite a specific E label. An unambiguous event can stand alone without history."
    )

    def cases(self, source: StudySource) -> list[StudyCase]:
        return source.compiled_cases(EVENT_TRIAGE.prompt_id)

    def recipes(self) -> list[Recipe]:
        base = ResolvedSpec.load(event_selection.SPEC)
        instruction = (
            "Read each new E event as the companion. Ask what changed since the history. "
            "Use Insignificant for background noise, Moderate for routine changes, Significant for "
            "a meaningful change or feeling you can act on now. Reserve Critical for a concrete "
            "conflict that would make following accepted guidance wrong. A timer alone is no new "
            "partner message. Explain the consequence briefly. Cite only the E or H labels that "
            "establish it, or use []. Numbers inside the prose are never labels.\n"
            'Return one JSON object with "items" (one object per new E event) and "codelet_budget".'
        )
        overlay = SparseOverlay(blocks={"decision": instruction})  # pm-lint: allow PM005 -- declared instruction block
        return [
            Recipe.compiled("Baseline", base, "decision"),
            Recipe.compiled("Identify the change", overlay.apply(base), "decision"),
        ]

    def replay(self, trial: Trial) -> Product:
        capture = CycleCapture.load(trial, EVENT_TRIAGE, event_selection.RULES)
        request = capture.request
        runtime = trial.runtime()
        assessment = event_selection.classify_events(runtime, request, trial.recipe.spec(), seed=trial.seed)
        displayed = set(runtime.store.load(assessment.build_id).built.presentation.displayed_keys)
        events = {event.record_id: f"E{i}" for i, event in enumerate(request.events, 1)}
        citations = events.copy()
        for i, row in enumerate(request.history, 1):
            if f"H{i}" in displayed:
                citations[row.record_id] = f"H{i}"
        result = assessment.result
        outcome = [f"Batch codelet budget: {result.codelet_budget}"]
        for item in result.items:
            references = [citations[key] for key in item.evidence_ids]
            outcome.append(
                f"{events[item.knoxel_id]} | {item.input_kind} | {item.category} | urgency {item.urgency} | "
                f"relevance {item.relevance} | evidence {references}\n{item.reasoning}"
            )
        return Product(evidence=capture.evidence, outcome="\n".join(outcome), rubric=self.rubric,
                       valid=assessment.exhaustion is None, failure=assessment.exhaustion or "",
                       build_id=assessment.build_id)


class MemoryStudy:
    """Review the selection handed to retrieval and the proposed partner reports."""

    rubric = (
        "Judge which memories deserve extra activation for the new events, plus goals and reported beliefs. "
        "4 selects decisive context, respects dates and distinguishes plans, successes, failures and later changes. "
        "Empty recall can earn 4 when nothing helps. Preserve the subject and scope of new reports. "
        "2 includes useful evidence with distracting duplicates or misses secondary context. "
        "0 omits a decisive available outcome, treats an intention as proof, invents a correction or "
        "turns a passing request into a durable trait. Cite specific M or E labels. "
        "Judge what was available in the full pool, including material lost in fitting."
    )

    def cases(self, source: StudySource) -> list[StudyCase]:
        return source.compiled_cases(MEMORY_SELECTION.prompt_id)

    def recipes(self) -> list[Recipe]:
        base = ResolvedSpec.load(memory_selection.SPEC)
        instruction = """Choose the memories that would help the companion interpret the new events in character.
When asked about an earlier outcome, prefer the original episode or observed result.
A plan, expectation, earlier request or repeated claim cannot show that something happened.
Distinguish success, failure and supersession. An old world observation describes its own time.
A character may recall nothing relevant. Select inputs by label, keeping only useful evidence.
"""
        overlay = SparseOverlay(blocks={"decision": instruction})  # pm-lint: allow PM005 -- declared instruction block
        return [
            Recipe.compiled("Baseline", base, "decision"),
            Recipe.compiled("Prioritize original episodes", overlay.apply(base), "decision"),
        ]

    def replay(self, trial: Trial) -> Product:
        capture = CycleCapture.load(trial, MEMORY_SELECTION, memory_selection.RULES)
        # Original snapshot checked above. Refit the unchanged, authorized pool under current policy.
        request = capture.request.model_copy(update={"prefer_workflow_evidence": True})  # pm-lint: allow PM005 -- current fit
        runtime = trial.runtime()
        try:
            selection = memory_selection.select_memories(runtime, request, trial.recipe.spec(), seed=trial.seed)
        except AnswerAttemptsExhausted as error:
            return Product(evidence=capture.evidence, outcome="No usable recall selection.", rubric=self.rubric,
                           valid=False, failure=str(error))

        result = selection.result
        memories = {row.knoxel_id: f"M{i}" for i, row in enumerate(request.memories, 1)}
        events = {event.record_id: f"E{i}" for i, event in enumerate(request.events, 1)}
        claims = {claim.claim_id: f"C{i}" for i, claim in enumerate(request.claims, 1)}
        if not set(result.candidate_ids).issubset(selection.displayed_ids):
            raise ValueError(f"Recall resolved a memory outside the fitted pool in {selection.build_id}.")
        fitted = [memories[key] for key in selection.displayed_ids]
        selected = [memories[key] for key in result.candidate_ids]
        boosted = [memories[key] for key in result.candidate_ids if key not in events]
        outcome = [
            f"Disposition: {selection.disposition.value}. Fitted memories: {fitted}. Selected: {selected}.",
            (f"Non-stimulus memories entering at {CSM_SELECTED_MEMORY_ACTIVATION}: {boosted}. "
             f"Other non-stimulus candidates enter at {CSM_CANDIDATE_ACTIVATION} before merging and pruning."),
            f"Active goals: {result.active_goals}",
            f"Proposed beliefs: {len(result.belief_updates)}",
        ]
        for check in result.correction_checks:
            outcome.append(
                f"Correction check: {events[check.source_id]} | speaker {check.speaker_entity_id} | "
                f"subject {check.subject_entity_id} | {check.belief_key} | target {claims[check.target_id]} | "
                f"{check.verdict}\n{check.quote}"
            )
        for update in result.belief_updates:
            targets = [claims[key] for key in update.correction_target_ids]
            outcome.append(
                f"{events[update.source_id]} | subject {update.subject_entity_id} | {update.entity_layer} | "
                f"{update.belief_key} | correction {update.correction} | targets {targets}\n{update.quote}"
            )
        return Product(evidence=capture.evidence, outcome="\n".join(outcome), rubric=self.rubric,
                       valid=selection.rejection is None, failure=selection.rejection or "",
                       build_id=selection.build_id)
