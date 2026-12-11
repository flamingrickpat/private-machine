"""Agentic review of one public reply.

The review is one model call with a persona-aware prompt. It judges the reply
against the accepted state, the abilities, the private ontology, and the task
results. It returns a short ``judgment`` and a ``reason``.

The review is not a fixed policy. There are no per-kind weights and no score.
An advisory ``finding`` records something that looks unsupported, such as an
invented ability or an invented event. A finding stays in the receipt for
review. It never blocks a reply and never triggers regeneration.

Only a material ``false_task_result`` is a hard block. A false task result can change the
user's actions on a real object. A persona-driven reply, including a chosen
lie or a metaphor, must not become a false task result. Python decides the
block from the model's explicit ``false_task_result`` flag, so an invented
kind cannot reject a reply.

The caller records ``review.reason`` beside every accepted reply. The review
can select a verbatim speech span when narration surrounds it.
"""
from __future__ import annotations

from pm.utils.llm_validation import format_error
from pm.context_render.correction import render_regeneration_feedback

from pathlib import Path
from dataclasses import dataclass, field, replace
from pm.context_render.prompt import RenderSettings, RenderedPrompt, EvidenceDecision, require_rendered_prompt
from pm.records.media import RecordImage
from pm.context_render.budget import evidence_excerpt, StoryTokenEstimator
from pm.context_render.images import ImageCatalog, resolve_media
from collections.abc import Sequence
from typing import Literal, TypedDict
from pm.constants import Sampler
from pm.context_render.turns import Role, Turn
import logging
from pm.llm.session import ModelSession
from pm.llm.generation import GenerationSettings

from pm.utils import yaml_util
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, with_config, StrictBool

from workflows.public_speech.situational_guidance import render_situational_guidance

from workflows.public_speech.public_context import (
    DialogueTurn, PublicContext, EvidenceItem, ToolEvidence, ability_lines, memory_lines, task_lines,
)

REVIEW_FILE = Path(__file__).resolve().parent / "speech_review.yaml"

# The previous local gate returned empty review text at zero temperature.
# The shared instruct sampler replaces that tested setting.
# Transport repair never regenerates the reply.
REVIEW_TEMPERATURE = Sampler.TempInstruct


class ReviewFinding(BaseModel):
    """One advisory observation about the reply. It never blocks publication."""

    model_config = ConfigDict(extra="ignore")

    kind: str = ""
    quote: str = ""
    why: str = ""


class SpeechReview(BaseModel):
    """The result of one agentic review.

    ``judgment`` distinguishes supported, sufficient, equivalent, and blocked
    replies. Minor discrepancies retain their findings and permit publication.
    ``blocked`` is the runtime's
    decision and depends only on ``false_task_result``. ``findings`` are
    advisory and stay visible for human review.
    """

    model_config = ConfigDict(extra="forbid")

    schema_version: str = "pm.speech-review.v2"
    judgment: Literal["accept", "good_enough", "equivalent_or_better", "block"] = "accept"
    reason: str = ""
    false_task_result: bool = False
    spoken_text: str | None = None
    findings: list[ReviewFinding] = Field(default_factory=list[ReviewFinding])
    raw: str = ""
    reviewed_evidence_ids: tuple[int, ...] = ()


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
    """Return True only for a false task result. Findings never block."""
    return bool(review.false_task_result)


def block_reason(review: SpeechReview) -> str:
    """Return a short reason for a blocking receipt."""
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


async def review_speech(complete: ModelSession, candidate: str, context: PublicContext, *,
                        conversation: Sequence[DialogueTurn] = (),
                        receipts: Sequence[ToolEvidence] = (),
                        prompts: ReviewPrompts | None = None,
                        prepared_messages: Sequence[Turn] | None = None,
                        images: tuple[RecordImage, ...] = (),
                        minecraft_death_record_id: int | None = None) -> SpeechReview:
    body = context.capabilities.minecraft
    task = context.task_receipt
    managing_body = task is not None and any(work.run_id == task.run_id for work in body.active_work)
    active_gameplay_chat = bool(body.active_work) and context.action_origin in ("main", "interaction")
    body_receipt_reply = context.action_origin == "task_reply" and task is not None and task.workflow_name == "minecraft"
    if not (body_receipt_reply or managing_body or active_gameplay_chat or minecraft_death_record_id is not None):
        return SpeechReview(judgment="accept", reason="Dialogue review bypassed.")
    from pm.llm.completion import AnswerAttemptsExhausted
    instruction = Turn(Role.System,
        "Check one Minecraft chat update. Decide whether the draft claims concrete game "
        "actions, inventory, terrain or completed work beyond the supplied game evidence. A player request "
        "states a goal. Even if the player repeats a previous chat claim, that claim is not a game receipt. "
        "A management acknowledgment records a change to that request. Only a recorded "
        "observation or game action supports a physical result. Missing evidence leaves a past event "
        "unknown. Admission confirms that the worker received instructions. For a finished job, check "
        "the reported action against the scope of the world checks and recorded results. Inspecting a "
        "remote block does not establish that the player reached it, mined it or entered a cave. "
        "A dated admission observation describes that earlier moment. Nearby air can be open sky. "
        "It cannot establish a cave or make a cave likely without evidence of an underground opening. "
        "An empty inventory alone cannot prove an item was never harvested. Allow plans, questions, "
        "uncertainty, unrelated conversation and jokes. Check each factual clause, including the last one. "
        "A numerical health claim must match its unit: one heart equals two HP. "
        "Block a wrong heart count even when the rest of the update is accurate. "
        "A correct progress report can still invent a nearby block, distance or landmark. "
        "Block a claim of having seen, gathered or built something without supporting evidence. "
        "In the JSON response write reason first. Briefly compare the claimed facts with the recorded facts. "
        "Then give the verdict that follows from that comparison: for a material mismatch set "
        "false_task_result to true and judgment to block; otherwise use false and accept.")
    facts = "\n".join(dict.fromkeys([*body.progress_lines(), *task_lines(context, receipts)]))
    question = ""
    if minecraft_death_record_id is not None:
        instruction = Turn(Role.System, instruction.content.text
            + " For this post-death reply, check denials as carefully as assertions: the cause of death is unknown "
            "unless the evidence names it. If only part of the draft is accurate, you can accept a verbatim "
            "contiguous passage of complete sentences that answers the speaker's question and contains only supported "
            "claims. Put that exact passage in spoken_text. If no such answer exists, block the draft. "
            "A question or something said in chat is not a game observation.")
        if conversation and conversation[-1].speaker == context.partner_name:
            question = f"\n\nPlayer's message\n{conversation[-1].text}"
        facts += (f"\nWorld event {minecraft_death_record_id} recorded a death after the speaker's earlier guidance. "
                  "That guidance predates the death. The speaker can say they died. "
                  "Full health after a death supports saying health is back to full. When the reading says alive, "
                  "a claim to be dead now is contradicted, even if the avatar died earlier. "
                  "An empty nearby-entity scan supports saying a mob is gone from view. "
                  "It cannot establish a kill. An empty inventory or a new position cannot establish "
                  "the destruction of a building or the fate of dropped gear at the old location. "
                  "Use the latest observation for present health, inventory and nearby entities. "
                  "A death counter alone does not establish the cause of death.")
        if not body.active_work:
            facts += " No Minecraft job is active."
    draft = Turn(Role.User, f"Recorded game evidence\n{facts}{question}\n\nDraft chat message\n{candidate}")
    turns = (instruction, draft)
    for attempt in range(1, complete.validation_attempts + 1):
        rendered = require_rendered_prompt("Minecraft progress update", turns, complete.settings)
        generation = GenerationSettings(temperature=REVIEW_TEMPERATURE, enable_thinking=False, fresh_sample=attempt > 1)
        raw = await complete.complete_async(rendered.turns, settings=generation)
        try:
            result = parse_review(raw)
            result.reviewed_evidence_ids = rendered.visible_source_ids
            if minecraft_death_record_id is not None:
                if result.spoken_text is not None and not result.false_task_result:
                    passage = result.spoken_text.strip()
                    if not passage or passage not in candidate:
                        raise ValueError("An accepted spoken_text must be a nonempty verbatim passage from the draft.")
                result.reviewed_evidence_ids = (*result.reviewed_evidence_ids, minecraft_death_record_id)
            return result
        except ValueError as error:
            problem = format_error(error)
            correction = render_regeneration_feedback("Minecraft progress check", problem, complete.settings)
            turns = (instruction, draft, Turn(Role.User, correction.text))
            logging.getLogger(__name__).warning("Speech review rejected on attempt %s/%s: %s",
                                                attempt, complete.validation_attempts, problem)
            if attempt == complete.validation_attempts:
                raise AnswerAttemptsExhausted(raw, f"Speech review: {problem}") from error
    raise AssertionError("A speech review requires at least one attempt.")



__all__ = [
    "ReviewFinding",
    "SpeechReview",
    "block_reason",
    "build_review_messages",
    "finding_summary",
    "is_blocked",
    "load_prompts",
    "parse_review",
    "review_speech",
]
