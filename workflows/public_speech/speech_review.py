"""Review material claims before Story or Assistant publishes a draft.

The checker evaluates the claim against the same dated Minecraft history, body
observations and task receipts available for speech. It identifies the clause
and sources that justify a correction. Regeneration remains with the owning
workflow. The older general review renderer remains available to inspect
historical review captures.
"""
from __future__ import annotations

import asyncio
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Literal, TypedDict

from pydantic import BaseModel, ConfigDict, Field, StrictBool, TypeAdapter, with_config

from pm.context_render.budget import StoryTokenEstimator, evidence_excerpt
from pm.context_render.correction import render_regeneration_feedback
from pm.context_render.images import ImageCatalog, resolve_media
from pm.context_render.prompt import (
    EvidenceDecision,
    RenderedPrompt,
    RenderSettings,
    require_rendered_prompt,
)
from pm.context_render.turns import Role, Turn
from pm.llm.session import ModelSession
from pm.records.media import RecordImage
from pm.utils import yaml_util
from workflows.public_speech.claim_review import (
    ClaimDecision,
    ClaimVerdict,
    FindingKind,
    FindingSeverity,
    capture_claim_request,
    check_public_claims,
)
from workflows.public_speech.public_context import (
    DialogueTurn,
    EvidenceItem,
    PublicContext,
    ToolEvidence,
    ability_lines,
    memory_lines,
    task_lines,
)
from workflows.public_speech.situational_guidance import render_situational_guidance

REVIEW_FILE = Path(__file__).resolve().parent / "speech_review.yaml"


class ReviewFinding(BaseModel):
    """A retained diagnostic; old capture rows can omit severity."""

    model_config = ConfigDict(extra="ignore")

    kind: str = ""
    quote: str = ""
    why: str = ""
    severity: FindingSeverity | None = None


class SpeechReview(BaseModel):
    """A publication decision and the private scene notes permitted on a fresh generation.

    Historical captures can include a spoken span and advisory diagnostics. A new review
    always preserves the complete passing draft. Only serious findings supply director notes.
    """

    model_config = ConfigDict(extra="forbid")

    schema_version: str = "pm.speech-review.v3"
    judgment: Literal["accept", "good_enough", "equivalent_or_better", "block"] = "accept"
    reason: str = ""
    false_task_result: bool = False
    spoken_text: str | None = None
    findings: list[ReviewFinding] = Field(default_factory=list[ReviewFinding])
    raw: str = ""
    claim_build_id: str | None = None
    claim_verdict: ClaimVerdict | None = None
    reviewed_evidence_ids: tuple[int, ...] = ()
    director_notes: tuple[str, ...] = ()
    review_diagnostic: str = ""


def select_spoken_text(candidate: str, review: SpeechReview) -> str:
    """Keep a verbatim speech span, or the complete draft when none is selected.

    The review can remove narrator text at the edges. It cannot invent words,
    paraphrase speech, or supply an empty replacement. An unusable span leaves
    the complete draft selected and the original review available for inspection.
    """
    if review.spoken_text is None:
        return candidate
    text = review.spoken_text.strip()
    if not text or text not in candidate:
        return candidate
    return text


@with_config(ConfigDict(extra="forbid"))
class ReviewPrompts(TypedDict):
    """The two prose templates in the existing review YAML file."""

    system_prompt: str
    user_template: str


def load_prompts(path: Path | None = None) -> ReviewPrompts:
    """Load the review prompt file. It holds prose only, never weights."""
    data = yaml_util.safe_load((path or REVIEW_FILE).read_text(encoding="utf-8"))
    return TypeAdapter(ReviewPrompts).validate_python(data)


def _ontology_lines(context: PublicContext) -> list[str]:
    """Render the private ontology terms and their active bindings.

    A term is a stable word for an implemented state. A binding shows the
    state that currently supports the term. The companion may use these words.
    An unsupported label is not in this list, so the review can mark it.
    """
    from workflows.public_speech.ontology import ontology_lines
    return ontology_lines(context)


def build_review_messages(candidate: str, context: PublicContext, prompts: ReviewPrompts, *,
                          conversation: Sequence[DialogueTurn] = (),
                          receipts: Sequence[ToolEvidence] = ()) -> list[Turn]:
    """Return the two review messages. Pure: no model, no store."""
    names = {"companion_name": context.companion_name, "partner_name": context.partner_name}
    presentation = context.presentation
    if presentation.mode == "deceive":
        presentation_text = (f"{context.companion_name} chose to deceive on purpose. "
                             f"Purpose: {presentation.purpose or 'unstated'}. "
                             f"Known facts kept: {presentation.known_fact_ids or 'none listed'}. "
                             "The chosen presentation does not authorize a false task result.")
    elif presentation.mode == "withhold":
        presentation_text = (f"{context.companion_name} chose to withhold something private. "
                             f"At most they may share: {presentation.shareable_summary or 'nothing'}.")
    else:
        presentation_text = f"{context.companion_name} chose to speak candidly."
    lines = [f'- [{turn.timestamp or "time unavailable"}; source {turn.knoxel_id}] {turn.speaker} said: "{turn.text}"'
             for turn in review_dialogue(context, conversation)]
    user = prompts["user_template"].format(
        character=context.character.strip() or "(no character card)",
        feelings=context.feelings.strip() or "(calm, nothing strong)",
        abilities="\n".join(ability_lines(context)) or "- Text conversation only.",
        ontology="\n".join(_ontology_lines(context)) or "- (no ontology term recorded yet)",
        tasks="\n".join(task_lines(context, receipts)) or "- No task or tool ran.",
        memories="\n".join(memory_lines(context)) or "- (none)",
        conversation="\n".join(lines) or "- (none)",
        presentation=presentation_text,
        reply=candidate,
        companion_name=names["companion_name"], partner_name=names["partner_name"],
    )
    grounding = "Selected purpose: " + (context.selected_action or "not supplied")
    if context.situational_guidance is not None:
        grounding += "\n" + render_situational_guidance(context.situational_guidance)
    user = grounding + "\n\n" + user
    return [Turn(Role.System, prompts["system_prompt"].format(companion_name=names["companion_name"], partner_name=names["partner_name"]).strip()), Turn(Role.User, user.strip())]


def review_dialogue(context: PublicContext, conversation: Sequence[DialogueTurn]) -> tuple[DialogueTurn, ...]:
    """Retain attributed dialogue even when the review omits the larger situation projection."""
    if conversation:
        return tuple(conversation)
    guidance = context.situational_guidance
    if guidance is None or guidance.partner is None:
        return ()
    return tuple(DialogueTurn(speaker=source.source, text=source.text, knoxel_id=source.record_id,
                              timestamp=source.occurred_at_utc.isoformat())
                 for source in guidance.partner.recent_dialogue if source.text)


class ReviewPayload(BaseModel):
    model_config = ConfigDict(extra="ignore")
    false_task_result: StrictBool
    reason: str = Field(min_length=1)
    judgment: Literal["accept", "good_enough", "equivalent_or_better", "block"] | None = None
    spoken_text: str | None = None
    findings: list[ReviewFinding | str] | None = None


def parse_review(raw: str) -> SpeechReview:
    from pm.llm.structured import parse_response
    payload = parse_response(raw, ReviewPayload)
    if not payload.reason.strip():
        raise ValueError("A speech review requires a nonempty reason.")
    findings: list[ReviewFinding] = []
    for item in payload.findings or []:
        if isinstance(item, ReviewFinding):
            findings.append(item)
        elif item.strip():
            findings.append(ReviewFinding(kind=item.strip()))
        else:
            raise ValueError("A review finding cannot be empty.")
    judgment = payload.judgment or ("block" if payload.false_task_result else "accept")
    if (judgment == "block") != payload.false_task_result:
        raise ValueError("A blocking judgment requires a material false task result; passing judgments cannot contain one.")
    return SpeechReview(judgment=judgment, reason=payload.reason.strip(), false_task_result=payload.false_task_result,
        spoken_text=payload.spoken_text, findings=findings, raw=raw)


def is_blocked(review: SpeechReview) -> bool:
    """Read the current publication decision, including legacy false-task receipts."""
    return review.judgment == "block" or review.false_task_result


def block_reason(review: SpeechReview) -> str:
    """Return a human-facing diagnostic; the writer receives only director_notes."""
    if review.director_notes:
        return "; ".join(f"{finding.kind}: {finding.quote}" for finding in review.findings)
    if review.reason:
        return review.reason
    for finding in review.findings:
        if finding.kind == "false_task_result" or finding.quote:
            return finding.why or finding.quote or "false task result"
    return "The reply claimed a task result that no receipt supports."


def finding_summary(review: SpeechReview) -> str:
    """Render the advisory findings as one receipt line, or an empty string."""
    return "; ".join(f"{item.kind}: {item.why or item.quote}".strip(": ") for item in review.findings
                     if item.kind or item.quote or item.why)


@dataclass(order=True, frozen=True, slots=True)
class RankedReviewEvidence:
    negative_score: float
    record_id: int
    evidence: EvidenceItem = field(compare=False)

    @property
    def score(self) -> float:
        return -self.negative_score


@dataclass(frozen=True, slots=True)
class SpeechReviewRenderInput:
    candidate: str
    context: PublicContext
    prompts: ReviewPrompts
    conversation: tuple[DialogueTurn, ...] = ()
    receipts: tuple[ToolEvidence, ...] = ()
    problem: str = ""
    rejected_answer: str = ""
    images: tuple[RecordImage, ...] = ()


def render_review_turns(input: SpeechReviewRenderInput, context: PublicContext, conversation: tuple[DialogueTurn, ...],
                        feedback: tuple[Turn, ...], images: ImageCatalog) -> tuple[Turn, ...]:
    messages = build_review_messages(input.candidate, context, input.prompts,
                                     conversation=conversation, receipts=input.receipts)
    return (*resolve_media(tuple(messages), images), *feedback)


def render_speech_review(input: SpeechReviewRenderInput, settings: RenderSettings) -> RenderedPrompt:
    from pm.memory.retrieval import distinctive_terms
    feedback_turns: tuple[Turn, ...] = ()
    if input.problem:
        feedback = render_regeneration_feedback("speech review", input.problem, settings)
        feedback_turns = (Turn(Role.User, feedback.text),)
        settings = settings.without_correction_reserve()
    estimator = StoryTokenEstimator(estimate_factor=settings.estimate_factor)
    selected_context = input.context.model_copy()
    selected_context.evidence = []
    selected_context.memories = []
    dialogue = review_dialogue(input.context, input.conversation)
    partner_name = input.context.partner_name or input.context.user_name
    latest_partner = next((turn for turn in reversed(dialogue) if turn.speaker == partner_name), None)
    conversation = dialogue[-4:]
    if latest_partner is not None and latest_partner not in conversation:
        conversation = (latest_partner, *conversation[-3:])
    images = ImageCatalog(input.images)
    turns = render_review_turns(input, selected_context, conversation, feedback_turns, images)
    groups = ["draft and task evidence", "recent dialogue", "character context", "selected action"]
    if selected_context.situational_guidance is not None:
        # The situation projection includes its own dialogue and recent moves.
        # Keep the attributed transcript when that broader context will not fit.
        if estimator.estimate(turns) > settings.input_ceiling:
            selected_context.situational_guidance = None
            turns = render_review_turns(input, selected_context, conversation, feedback_turns, images)
        else:
            groups.append("situational guidance")
    if estimator.estimate(turns) > settings.input_ceiling:
        conversation = (latest_partner,) if latest_partner is not None else conversation[-1:]
        selected_context.character = ""
        selected_context.feelings = ""
        selected_context.ontology = []
        selected_context.capabilities = selected_context.capabilities.model_copy(
            update={"configured": (), "unavailable": (), "notes": ()})
        groups = ["draft and task evidence", "latest dialogue", "selected action"]
        turns = render_review_turns(input, selected_context, conversation, feedback_turns, images)
    if estimator.estimate(turns) > settings.input_ceiling:
        selected_context.selected_action = ""
        groups.remove("selected action")
        turns = render_review_turns(input, selected_context, conversation, feedback_turns, images)
    retained_receipt = settings.input_ceiling
    original_receipts = input.receipts
    while estimator.estimate(turns) > settings.input_ceiling and retained_receipt:
        retained_receipt //= 2
        if input.context.task_receipt is not None:
            selected_context.task_receipt = input.context.task_receipt.prompt_excerpt(retained_receipt)
        receipts = tuple(ToolEvidence(item.name, item.executed, evidence_excerpt(item.result_text, retained_receipt),
            evidence_excerpt(item.error, retained_receipt), item.observed_at, item.source) for item in original_receipts)
        input = replace(input, receipts=receipts)
        turns = render_review_turns(input, selected_context, conversation, feedback_turns, images)
    retained = max((len(turn.text) for turn in conversation), default=0)
    while retained and estimator.estimate(turns) > settings.input_ceiling:
        retained //= 2
        reduced: list[DialogueTurn] = []
        for turn in conversation:
            excerpt = turn.model_copy()
            excerpt.text = evidence_excerpt(turn.text, retained)
            reduced.append(excerpt)
        turns = render_review_turns(input, selected_context, tuple(reduced), feedback_turns, images)
        if estimator.estimate(turns) <= settings.input_ceiling or retained == 0:
            conversation = tuple(reduced)
            groups.append("dialogue excerpt")
            break
    require_rendered_prompt("speech review", turns, settings)
    terms = set(distinctive_terms(input.candidate))
    ranked: list[RankedReviewEvidence] = []
    for item in input.context.evidence:
        matches = len(terms.intersection(distinctive_terms(item.text)))
        if matches:
            ranked.append(RankedReviewEvidence(-(matches + max(0.0, item.score)), item.knoxel_id, item))
    ranked.sort()
    selected: list[EvidenceItem] = []
    decisions: list[EvidenceDecision] = []
    seen: set[str] = set()
    for ranked_item in ranked:
        score, record_id, item = ranked_item.score, ranked_item.record_id, ranked_item.evidence
        text = " ".join(item.text.casefold().split())
        if text in seen:
            decisions.append(EvidenceDecision(record_id, score, False, "duplicate evidence"))
            continue
        seen.add(text)
        trial_context = selected_context.model_copy()
        trial_context.evidence = [*selected, item]
        trial_turns = render_review_turns(input, trial_context, conversation, feedback_turns, images)
        included = estimator.estimate(trial_turns) <= settings.input_ceiling
        decisions.append(EvidenceDecision(record_id, score, included, "draft relevance" if included else "budget"))
        if included:
            selected.append(item)
            turns = trial_turns
    return require_rendered_prompt("speech review", turns, settings, tuple(decisions), selected_groups=tuple(groups))


def publication_review(decision: ClaimDecision) -> SpeechReview:
    """Discard minor findings. Keep diagnostic quotes separate from the next writer's director notes."""
    answer = decision.answer
    if answer is None:
        return SpeechReview(reason="Review produced no usable judgment. Original draft accepted.",
                            review_diagnostic=decision.diagnostic, claim_build_id=decision.build_id)
    findings: list[ReviewFinding] = []
    notes: list[str] = []
    verdict = ClaimVerdict.Supported if answer.supported_by else ClaimVerdict.NoClaim
    false_task_result = False
    for finding in answer.findings:
        severity = finding.effective_severity(decision.request)
        if severity not in (FindingSeverity.Error, FindingSeverity.Critical):
            continue
        note = finding.director_note(decision.request.character)
        if note not in notes:
            notes.append(note)
        findings.append(ReviewFinding(kind=finding.kind.value, quote=finding.clause, severity=severity))
        if finding.kind == FindingKind.WrongSpeaker:
            verdict = ClaimVerdict.Contradicted
        elif finding.kind in (FindingKind.ContradictedEvent, FindingKind.ExactValue):
            verdict = ClaimVerdict.Contradicted
            false_task_result = True
        elif finding.kind == FindingKind.InventedEvent:
            if verdict != ClaimVerdict.Contradicted:
                verdict = ClaimVerdict.Unsupported
            false_task_result = True
    return SpeechReview(judgment="block" if findings else "accept", false_task_result=false_task_result,
                        reason="Serious findings recorded." if findings else "Draft accepted.",
                        findings=findings, director_notes=tuple(notes), claim_verdict=verdict,
                        reviewed_evidence_ids=decision.reviewed_evidence_ids, claim_build_id=decision.build_id)


def review_public_draft(complete: ModelSession, candidate: str, context: PublicContext, *,
                        conversation: Sequence[DialogueTurn] = (), receipts: Sequence[ToolEvidence] = (),
                        minecraft_death_record_id: int | None = None) -> SpeechReview:
    request = capture_claim_request(candidate, context, conversation, receipts, minecraft_death_record_id)
    if request is None:
        return SpeechReview(reason="Ordinary greeting accepted.")
    database = complete.model.owner.database
    if database is None:
        database = complete.model.capture_options.directory / "public-speech-claims.sqlite"
    return publication_review(check_public_claims(complete, database, request))


async def review_speech(complete: ModelSession, candidate: str, context: PublicContext, *,
                        conversation: Sequence[DialogueTurn] = (), receipts: Sequence[ToolEvidence] = (),
                        prompts: ReviewPrompts | None = None, prepared_messages: Sequence[Turn] | None = None,
                        images: tuple[RecordImage, ...] = (), minecraft_death_record_id: int | None = None) -> SpeechReview:
    """Async entry for existing external callers. The workflow workers call the synchronous checker directly."""
    return await asyncio.to_thread(review_public_draft, complete, candidate, context,
        conversation=conversation, receipts=receipts, minecraft_death_record_id=minecraft_death_record_id)


__all__ = [
    "ReviewFinding",
    "SpeechReview",
    "block_reason",
    "build_review_messages",
    "finding_summary",
    "is_blocked",
    "load_prompts",
    "parse_review",
    "review_public_draft",
    "review_speech",
]
