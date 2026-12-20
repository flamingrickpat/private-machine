"""Pure orchestration of the private thought cycle.

``run_cycle`` owns no prompts, no model calls, and no memory writes. It calls
the injected ``run_stage`` for each stage, validates every output into its
typed schema, and enforces the evidence rules:

- a cycle with no deterministic trigger commits nothing and calls no model;
- the chosen operation must be a delivered operation;
- every cited id must be one of the ids the host supplied with a revision;
- a thought keeps its evidence summary separate from its interpretation, and
  carries a reality label that never turns imagination into observation.

The parent report is data for the host. The host owns the commit boundary.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from workflows.inner_thought.stage_runner import PrivateStageRunner
    from workflows.inner_thought.host import PrivateInvocation
from typing import TYPE_CHECKING

from workflows.public_speech.public_context import EvidenceItem

from workflows.inner_thought.operations import validate_operation
from workflows.inner_thought.schemas import (
    GraphOutcomeRules,
    InnerReport,
    InnerRequest,
    IntegrationResult,
    REALITY_LABELS,
    ThoughtResult,

)

if TYPE_CHECKING:
    # The perspective specialization imports IntegrationError from this module,
    # so its types enter only for static checking and inside the function.
    from workflows.inner_thought.perspective import PerspectiveRevisionRequest

STAGE_ORDER = ("trigger", "thought", "integrate", "reflection")

#: The continuation choices a thought may carry. Only ``continue`` keeps an
#: episode open; it must name the next operation.
CONTINUATIONS = ("continue", "summarize", "suspend")

#: The progress kinds an integration may report. ``none`` is always valid.
PROGRESS_KINDS = ("new_evidence", "new_option", "artifact", "decision", "none")


class ModelProposalError(ValueError):
    """A model proposal violates an explicit semantic evidence rule.

    The host discards this cycle without a commit. Schema and Python errors
    remain separate and propagate to the application.
    """


class InquiryCorrectionRejected(ModelProposalError):
    """A thought exhausted its two samples. Keep the validator feedback separate from local paths."""

    def __init__(self, message: str, feedback: str) -> None:
        super().__init__(message)
        self.feedback: str = feedback


class IntegrationError(ModelProposalError):
    """A model proposal violates the expectation evidence contract."""


def citable_ids(request: InnerRequest) -> set[int]:
    """Return every id the model may cite, all read with a revision."""
    known: set[int] = set()
    known.update(int(item.knoxel_id) for item in request.candidates)
    known.update(item.knoxel_id for item in request.active_goal_records)
    known.update(item.knoxel_id for item in request.pending_expectations)
    known.update(item.knoxel_id for item in request.recent_thoughts)
    if request.main_frame.frame_id is not None:
        known.add(request.main_frame.frame_id)
    return known


def run_cycle(
    request: InnerRequest,
    run_stage: PrivateStageRunner,
    retrieve_memory: PrivateInvocation | None = None,
) -> InnerReport:
    """Run the three private stages and return the typed parent report."""
    # The trigger policy already decided this cycle has nothing to do. The
    # loop must not generate a thought to satisfy a quota.
    if not request.trigger_candidates:
        return InnerReport(
            run_id=request.run_id, operation="none",
            summary="no trigger fired; the private cycle stays idle",
        )

    from workflows.inner_thought.stages.thought.steps import ThoughtEnvelope
    from workflows.inner_thought.stages.integrate.steps import IntegrationEnvelope
    from workflows.inner_thought.request_views import OperationSuggestion
    trigger = run_stage.trigger(request)
    known = citable_ids(request)
    if trigger.operation == "none" or not trigger.operation:
        return InnerReport(
            run_id=request.run_id, operation="none", trigger=trigger.trigger,
            trigger_reason=trigger.reason,
            summary="the trigger stage chose no operation",
        )
    operation = validate_operation(trigger.operation)
    retrieved: list[EvidenceItem] = []
    if trigger.retrieval_query.strip():
        if retrieve_memory is None:
            raise ModelProposalError("Private recall requested an unavailable retrieval tool.")
        from workflows.inner_thought.schemas import ThoughtCandidate
        recall = retrieve_memory.retrieve_memory(trigger.retrieval_query)
        retrieved = list(recall.matches)
        existing = {item.knoxel_id for item in request.candidates}
        for item in retrieved:
            if item.knoxel_id not in existing:
                request.candidates.append(ThoughtCandidate(knoxel_id=item.knoxel_id,
                    text=item.text, revision=item.revision, kind="recalled_memory",
                    reason="deliberate private recall"))
                existing.add(item.knoxel_id)
        known = citable_ids(request)
        if request.reflection.records or request.reflection.episodes or request.reflection.experiments:
            source_ids = {item.knoxel_id for item in request.reflection.records}
            for item in recall.reflection_sources:
                if item.knoxel_id not in source_ids:
                    request.reflection.records.append(item)
                    source_ids.add(item.knoxel_id)
    narrowed = [int(item) for item in trigger.candidate_ids if int(item) in known] or [
        int(item.knoxel_id) for item in request.candidates]
    trigger = trigger.model_copy()
    trigger.candidate_ids = narrowed

    operation_choice = OperationSuggestion(name=operation.name)
    report = run_stage.thought(ThoughtEnvelope(request=request, trigger=trigger, operation=operation_choice))
    thought = report.thought
    if thought.reality not in REALITY_LABELS:
        raise ModelProposalError(f"the thought stage returned an unknown reality label: {thought.reality}")
    invalid = [int(item) for item in thought.evidence_ids if int(item) not in known]
    if invalid:
        raise ModelProposalError(f"the thought stage cited ids outside the frozen view: {invalid}")
    if thought.continuation not in CONTINUATIONS:
        raise ModelProposalError(f"the thought stage returned an unknown continuation: {thought.continuation}")
    if thought.next_operation.strip():
        try:
            validate_operation(thought.next_operation.strip())
        except KeyError:
            raise ModelProposalError(
                f"the thought stage named an unknown next operation: {thought.next_operation}")
    if thought.continuation == "continue" and not thought.next_operation.strip():
        raise ModelProposalError("a continuing thought must name its next operation")
    focus = operation.temporal_focus if trigger.temporal_focus not in {"past", "present", "future"} else trigger.temporal_focus

    integration = run_stage.integrate(IntegrationEnvelope(request=request, trigger=trigger,
        thought=thought, operation=operation_choice))
    validate_integration(integration, known, request)
    progress, progress_reason = concrete_progress(integration, thought, request)

    from workflows.reflection.schemas import ReflectionDecision
    reflection = ReflectionDecision()
    if operation.name == "reflection_review":
        reflection = run_stage.reflect(request)

    return InnerReport(
        run_id=request.run_id,
        operation=operation.name,
        trigger=trigger.trigger,
        trigger_reason=trigger.reason,
        temporal_focus=focus,
        candidate_ids=trigger.candidate_ids,
        thought=thought.thought,
        original_text=report.original_text,
        evidence_ids=[int(item) for item in thought.evidence_ids],
        evidence_summary=thought.evidence_summary,
        interpretation=thought.interpretation,
        uncertainty=thought.uncertainty,
        reality=thought.reality,
        alternatives=thought.alternatives,
        continuation=thought.continuation,
        continuation_reason=thought.continuation_reason,
        goal_changes=integration.goal_changes,
        expectation=integration.expectation,
        noticing=integration.noticing.strip(),
        disclosure=integration.disclosure,
        channels=request.channels,
        summary=integration.summary or thought.thought[:120],
        next_operation=thought.next_operation,
        topic_hints=thought.topic_hints,
        progress=progress,
        progress_reason=progress_reason,
        retrieved_memories=retrieved,
        reflection=reflection,
    )


def concrete_progress(integration: IntegrationResult, thought: ThoughtResult,
                      request: InnerRequest) -> tuple[str, str]:
    """Return progress only when it names a concrete difference from the episode.

    A model's self-rating alone cannot establish work. ``new_evidence`` needs a
    cited id not already in the episode frontier, ``new_option`` needs an unseen
    alternative text, ``decision`` needs a goal change, and ``artifact`` needs a
    thought text distinct from the episode's earlier thoughts. Otherwise the
    kind downgrades to ``none``. Rephrasing is not progress.
    """
    kind = integration.progress
    reason = integration.progress_reason
    if kind == "none":
        return "none", reason
    episode = request.episode.state
    if kind == "new_evidence":
        seen = set(episode.evidence_ids) if episode is not None else set[int]()
        if any(int(item) not in seen for item in thought.evidence_ids):
            return kind, reason
    elif kind == "new_option":
        seen_options = set(episode.alternatives) if episode is not None else set[str]()
        if any(item.text and item.text not in seen_options for item in thought.alternatives):
            return kind, reason
    elif kind == "decision":
        if integration.goal_changes:
            return kind, reason
    elif kind == "artifact":
        seen_thoughts = set(episode.thoughts) if episode is not None else set[str]()
        if thought.thought.strip() and thought.thought not in seen_thoughts:
            return kind, reason
    return "none", (reason + " (no concrete difference from earlier episode work)").strip()


def validate_integration(integration: IntegrationResult, known: set[int], request: InnerRequest,
                         *, focus_requested: bool = False,
                         perspective: PerspectiveRevisionRequest | None = None,
                         source_texts: Mapping[int, str] | None = None) -> None:
    """Reject unsupported expectation or focus proposals with IntegrationError. Accept no state.

    ``focus_requested`` is True only for the integration that ends deliberate
    mental work. Focus advice from any other integration is rejected, and
    requested advice may only name IDs in ``known``. ``perspective`` with its
    ``source_texts`` is supplied only for the integration at the outcome of a
    perspective inquiry; a revision that appears without that request is
    rejected, and every rule of the proposal is checked before it can be kept.
    """
    if integration.progress not in PROGRESS_KINDS:
        raise IntegrationError(f"unknown progress kind: {integration.progress}")
    revision = integration.perspective_revision
    if revision is not None:
        if perspective is None:
            raise IntegrationError(
                "a perspective revision was not requested for this thought; return perspective_revision as null")
        if source_texts is None:
            raise ValueError("Perspective revision validation requires the citable message texts.")
        # A local import keeps the perspective specialization out of the
        # pipeline's module-level dependencies, which would cycle.
        from workflows.inner_thought.perspective import validate_perspective_revision
        validate_perspective_revision(revision, perspective, source_texts)
    focus = integration.focus
    if focus is not None:
        if not focus_requested:
            raise IntegrationError("focus advice was not requested for this thought; return focus as null")
        outside = sorted(set(focus.promote_ids + focus.reduce_ids) - known)
        if outside:
            raise IntegrationError(f"focus advice named ids outside the frozen view: {outside}")
    update = integration.expectation
    if update.action == "open":
        if not (update.anticipation.strip() or update.expected_outcome.strip()):
            raise IntegrationError("an open expectation needs an anticipation or an expected outcome")
    elif update.action == "resolve":
        pending = {item.knoxel_id for item in request.pending_expectations}
        if update.expectation_id is None or int(update.expectation_id) not in pending:
            raise IntegrationError("a resolution must name a pending expectation from the frozen view")
        invalid = [int(item) for item in update.observation_ids if int(item) not in known]
        if invalid:
            raise IntegrationError(f"a resolution cited ids outside the frozen view: {invalid}")
        if not update.observation_ids:
            raise IntegrationError("a resolution without observations would invent an outcome")
        if update.status not in {"supported", "contradicted", "unmet"}:
            raise IntegrationError(f"unknown resolution status: {update.status}")


#: Disclosure modes a graph outcome may record (``capture_graph_outcome``).
GRAPH_DISCLOSURE_MODES = ("candid", "withhold")
#: Expectation actions a graph outcome may propose (``capture_graph_outcome``).
GRAPH_EXPECTATION_ACTIONS = ("none", "open", "resolve")


def validate_graph_outcome_rules(integration: IntegrationResult, rules: GraphOutcomeRules,
                                 known: set[int]) -> None:
    """Reject the model mistakes that a graph outcome's store owner would refuse.

    Runs inside the integrate stage's correction loop after
    :func:`validate_integration`, and again on the host. Each rule here mirrors
    one ``raise`` in ``graph_outcomes.capture_graph_outcome`` or
    ``graph_outcomes.stage_graph_outcome`` that a model answer alone can
    trigger. The store owners keep their own checks unchanged; this function
    only makes sure a wrong answer is corrected before it reaches them. Each
    message names the wrong value and what to use instead. ``known`` is the
    set of IDs the integration may cite.
    """
    mode = integration.disclosure.mode
    if mode not in GRAPH_DISCLOSURE_MODES:
        raise IntegrationError(f"disclosure.mode {mode!r} is not available; use 'candid' or 'withhold'")
    update = integration.expectation
    if update.action not in GRAPH_EXPECTATION_ACTIONS:
        raise IntegrationError(
            f"expectation.action {update.action!r} is not available; use 'none', 'open', or 'resolve'")
    supplied_goals = sorted(known.intersection(rules.intention_ids))
    wrong_goals = sorted(set(update.goal_ids) - set(supplied_goals))
    if wrong_goals:
        raise IntegrationError(
            f"expectation.goal_ids {wrong_goals} are not supplied goals. Attach only the supplied goal ids "
            f"{supplied_goals}, or leave goal_ids empty")
    outside = sorted(set(update.observation_ids) - known)
    if outside:
        raise IntegrationError(f"expectation.observation_ids {outside} are outside the frozen view; cite only supplied ids")
    if update.action == "resolve":
        if update.expectation_id not in known:
            raise IntegrationError("A resolution requires a displayed expectation. Use action='none' if none is shown.")
        observed = sorted(known.intersection(rules.observed_source_ids))
        not_observed = sorted(set(update.observation_ids) - set(rules.observed_source_ids))
        if not_observed:
            raise IntegrationError(
                f"expectation.observation_ids {not_observed} are thoughts, interpretations, or other derived "
                f"records, not observed events, so they cannot resolve an expectation. The observed records you "
                f"may cite are {observed}. Cite one of them, or set expectation.action to 'none'")
        for reaction in rules.reactions:
            if reaction.expectation_id != update.expectation_id:
                continue
            allowed = sorted(known.intersection(reaction.observation_ids))
            if not set(update.observation_ids).issubset(allowed):
                raise IntegrationError(
                    f"Only observation_ids {allowed} can resolve expectation {reaction.expectation_id}. "
                    "A reaction requires the right speaker after delivery. Use action='none' if none qualifies.")


__all__ = ["STAGE_ORDER", "CONTINUATIONS", "GRAPH_DISCLOSURE_MODES", "GRAPH_EXPECTATION_ACTIONS", "PROGRESS_KINDS",
           "ModelProposalError", "IntegrationError", "citable_ids", "concrete_progress", "run_cycle",
           "validate_graph_outcome_rules", "validate_integration"]
