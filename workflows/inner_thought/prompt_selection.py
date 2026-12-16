from __future__ import annotations

from dataclasses import dataclass, field

from pm.context_render.budget import TokenEstimator, evidence_excerpt
from pm.context_render.correction import render_regeneration_feedback
from pm.context_render.images import ImageCatalog, resolve_media
from pm.context_render.prompt import EvidenceDecision, RenderedPrompt, RenderSettings, require_rendered_prompt
from pm.context_render.records import RecordEvidence, render_record
from pm.context_render.turns import Role, Turn
from workflows.inner_thought.schemas import GraphOutcomeRules, InnerRequest
from workflows.main_cognition.affect import describe_mental_state


@dataclass(frozen=True, slots=True)
class PrivateEvidenceBlock:
    title: str
    text: str
    priority: float
    source_ids: tuple[int, ...] = ()
    required: bool = False


@dataclass(frozen=True, slots=True, order=True)
class RankedPrivateEvidence:
    optional: bool
    negative_priority: float
    input_order: int
    block: PrivateEvidenceBlock = field(compare=False)


@dataclass(frozen=True, slots=True)
class InquiryCitations:
    """Intersect the host's frozen authority with each trial selection before budgeting."""

    granted: frozenset[int]
    original: frozenset[int]
    nodes: frozenset[int]

    def render(self, displayed: set[int]) -> str:
        citable = displayed & self.granted
        return (
            "Citation guide. Use only these IDs, including in alternatives. A reference inside another "
            "record, frame or summary does not make that reference citable.\n"
            f"evidence_ids: {sorted(citable)}\n"
            f"Originals eligible for progress.inspected_source_ids: {sorted(citable & self.original)}\n"
            f"Evidence only, excluded from progress.inspected_source_ids: {sorted(citable - self.original)}\n"
            f"Graph nodes eligible for relations and progress.compared_node_ids: {sorted(displayed & self.nodes)}\n"
            "Cite each inspected original in evidence_ids. If you inspected no new original, leave "
            "inspected_source_ids empty. An empty list offers no IDs for that field."
        )


@dataclass(frozen=True, slots=True)
class PrivatePromptInput:
    operation: str
    system: str
    required_context: str
    evidence: tuple[PrivateEvidenceBlock, ...]
    correction: str = ""
    frame_id: int | None = None
    inquiry: InquiryCitations | None = None
    outcome: GraphOutcomeRules | None = None

    def turns(self, selected: list[str], displayed: set[int], images: ImageCatalog) -> tuple[Turn, ...]:
        """Measure the same field-specific citation choices the model receives."""
        text = "\n\n".join(selected)
        if self.inquiry is not None:
            text += "\n\n" + self.inquiry.render(displayed)
        if self.outcome is not None:
            if self.outcome.reactions:
                available = {key for reaction in self.outcome.reactions if reaction.expectation_id in displayed
                             for key in reaction.observation_ids}
                observations = sorted(displayed.intersection(available))
            else:
                observations = sorted(displayed.intersection(self.outcome.observed_source_ids))
            goals = sorted(displayed.intersection(self.outcome.intention_ids))
            text += (f"\n\nEligible expectation.observation_ids: {observations}. "
                     f"Eligible expectation.goal_ids: {goals}. "
                     "Use action='none' if no observed outcome warrants resolving a prediction.")
            if self.outcome.reactions:
                text += ("\nFor the following predictions use ONLY these later, attributed observations. "
                         "An empty list leaves the prediction open.")
                for reaction in self.outcome.reactions:
                    if reaction.expectation_id in displayed:
                        allowed = sorted(displayed.intersection(reaction.observation_ids))
                        text += f"\nExpectation {reaction.expectation_id}: {allowed}"
        return resolve_media((Turn(Role.System, self.system), Turn(Role.User, text)), images)


def select_private_evidence(input: PrivatePromptInput, settings: RenderSettings) -> RenderedPrompt:
    selected: list[str] = [input.required_context]
    frame: list[EvidenceDecision] = []
    if input.frame_id is not None:
        frame.append(EvidenceDecision(input.frame_id, 0, True, "current accepted frame"))
    decisions = frame.copy()
    optional: list[PrivateEvidenceBlock] = []
    selected_groups: list[str] = []
    seen: set[tuple[str, str]] = set()
    for block in input.evidence:
        if block.required:
            selected.append(f"{block.title}:\n{block.text}")
            selected_groups.append(block.title)
            seen.add((block.title, block.text))
            for key in block.source_ids:
                decisions.append(EvidenceDecision(key, block.priority, True, "required operation evidence"))
        else:
            optional.append(block)
    feedback_text = ""
    if input.correction:
        feedback = render_regeneration_feedback(input.operation, input.correction, settings)
        feedback_text = feedback.text
        selected.append(feedback_text)
        settings = settings.without_correction_reserve()
    images = ImageCatalog()
    estimator = TokenEstimator(estimate_factor=settings.estimate_factor)
    displayed = {decision.record_id for decision in decisions}
    turns = input.turns(selected, displayed, images)
    if estimator.estimate(turns) > settings.input_ceiling and selected_groups:
        selected = [input.required_context]
        if feedback_text:
            selected.append(feedback_text)
        optional = list(input.evidence)
        selected_groups = ["private evidence pins relaxed"]
        decisions = frame.copy()
        displayed = {decision.record_id for decision in frame}
        seen.clear()
        turns = input.turns(selected, displayed, images)
    require_rendered_prompt(input.operation, turns, settings, tuple(decisions))
    ranked: list[RankedPrivateEvidence] = []
    for index, block in enumerate(optional):
        ranked.append(RankedPrivateEvidence(not block.required, -block.priority, index, block))
    ranked.sort()
    # A reflection can contain hundreds of individually citable records. Measure all
    # candidates together first so a fitting reflection costs one tokenizer pass.
    if input.inquiry is not None:
        remaining: list[PrivateEvidenceBlock] = []
        identities = seen.copy()
        for entry in ranked:
            block = entry.block
            if (block.title, block.text) not in identities:
                remaining.append(block)
                identities.add((block.title, block.text))
        combined = [*selected, *(f"{block.title}:\n{block.text}" for block in remaining)]
        all_ids = displayed | {key for block in remaining for key in block.source_ids}
        complete = input.turns(combined, all_ids, images)
        if estimator.estimate(complete) <= settings.input_ceiling:
            for block in remaining:
                selected_groups.append(block.title)
                for key in block.source_ids:
                    decisions.append(EvidenceDecision(key, block.priority, True, "ranked operation evidence"))
            return require_rendered_prompt(input.operation, complete, settings, tuple(decisions),
                                           selected_groups=tuple(selected_groups))
    for entry in ranked:
        block = entry.block
        if (block.title, block.text) in seen:
            continue
        text = f"{block.title}:\n{block.text}"
        candidate_ids = displayed.union(block.source_ids)
        trial = input.turns([*selected, text], candidate_ids, images)
        admitted = estimator.estimate(trial) <= settings.input_ceiling
        excerpted = False
        if block.required and not admitted and len(block.source_ids) <= 1:
            # Only a single source can keep its identity through an excerpt. A
            # group excerpt could otherwise authorize records hidden in its middle.
            retained = min(len(block.text), settings.input_ceiling // 4)
            while retained >= 64:
                text = f"{block.title} (source IDs {block.source_ids}):\n" + evidence_excerpt(block.text, retained)
                trial = input.turns([*selected, text], candidate_ids, images)
                admitted = estimator.estimate(trial) <= settings.input_ceiling
                if admitted:
                    break
                retained //= 2
            excerpted = admitted
        if admitted:
            displayed = candidate_ids
            selected.append(text)
            selected_groups.append(block.title)
            seen.add((block.title, block.text))
            turns = trial
        for key in block.source_ids:
            reason = "outside operation budget"
            if admitted:
                reason = "source excerpt" if excerpted else "ranked operation evidence"
            decisions.append(EvidenceDecision(key, block.priority, admitted, reason))
    return require_rendered_prompt(input.operation, turns, settings, tuple(decisions), selected_groups=tuple(selected_groups))


def private_source_blocks(request: InnerRequest, *, required_ids: frozenset[int] = frozenset(),
                          include_thoughts: bool = True) -> tuple[PrivateEvidenceBlock, ...]:
    blocks: list[PrivateEvidenceBlock] = []
    for candidate in request.candidates:
        record = RecordEvidence(knoxel_id=candidate.knoxel_id, revision=candidate.revision,
            tick_id=candidate.tick_id, text=candidate.text, kind=candidate.kind)
        blocks.append(PrivateEvidenceBlock("Candidate evidence", render_record(record).text +
            "\nAttention reason: " + candidate.reason, 10 + candidate.urgency,
            (candidate.knoxel_id,), candidate.knoxel_id in required_ids))
    for goal in request.active_goal_records:
        record = RecordEvidence(knoxel_id=goal.knoxel_id, revision=goal.revision, tick_id=goal.tick_id,
            text=goal.text, kind="goal", reference_ids=goal.source_ids)
        blocks.append(PrivateEvidenceBlock("Active goal", render_record(record).text +
            f"\nFulfilment {goal.fulfilment:.3f}; valence {goal.affective_valence:.3f}",
            8 + abs(goal.affective_valence), (goal.knoxel_id,), goal.knoxel_id in required_ids))
    for expectation in request.pending_expectations:
        record = RecordEvidence(knoxel_id=expectation.knoxel_id, revision=expectation.revision,
            tick_id=expectation.tick_id, text=expectation.text, kind="expectation", reference_ids=expectation.source_ids)
        blocks.append(PrivateEvidenceBlock("Pending expectation", render_record(record).text +
            "\nAnticipation: " + expectation.anticipation + "\nExpected outcome: " + expectation.expected_outcome,
            8, (expectation.knoxel_id,), expectation.knoxel_id in required_ids))
    if include_thoughts:
        for index, thought in enumerate(reversed(request.recent_thoughts)):
            record = RecordEvidence(knoxel_id=thought.knoxel_id, revision=thought.revision,
                tick_id=thought.tick_id, text=thought.text, kind="private_thought", reference_ids=thought.source_ids)
            blocks.append(PrivateEvidenceBlock("Earlier private thought; not independent corroboration",
                render_record(record).text, 4 / (index + 1), (thought.knoxel_id,), thought.knoxel_id in required_ids))
    return tuple(blocks)


def private_frame(request: InnerRequest, settings: RenderSettings) -> str:
    field_chars = max(64, settings.input_ceiling // 12)
    frame = request.main_frame
    lines = [f"Companion: {request.companion_name}; partner: {request.user_name}",
        "Character:\n" + evidence_excerpt(request.character, field_chars),
        f"Current accepted frame [{frame.frame_id}]: {evidence_excerpt(frame.summary, field_chars)}",
        "Current internal state: " + evidence_excerpt(request.state_summary, field_chars)]
    if request.mental_state is not None:
        # The frozen state has no verified partner name. Give the private
        # loop the felt context without granting a new source to cite.
        feeling = describe_mental_state(request.mental_state, name=request.companion_name)
        lines.append(f"Last accepted feelings ({request.mental_state_age_seconds:.0f}s ago, background only). "
                     + evidence_excerpt(feeling, field_chars))
    if request.recent_experience is not None and request.recent_experience.text:
        lines.append(request.recent_experience.text)
    if request.inspection and request.inspection.runtime_orientation:
        lines.append(request.inspection.runtime_orientation)
    if request.context_limits:
        lines.append("Evidence limits: " + evidence_excerpt("; ".join(request.context_limits), field_chars))
    if request.seconds_since_user_input is not None:
        lines.append(f"Seconds since user input: {request.seconds_since_user_input:.0f}")
    episode = request.episode
    if episode.state is not None:
        state = episode.state
        lines.append(f"Retained linear episode {state.episode_id}; step {state.sequence}; stalled {state.stalled}; "
            f"closed {state.closed}; awaiting acknowledgment {episode.awaiting_acknowledgment}; "
            f"steps remaining {episode.steps_remaining}.\nContinuation: {evidence_excerpt(state.continuation, field_chars)}; next operation {state.next_operation}.")
    return "\n\n".join(lines)
