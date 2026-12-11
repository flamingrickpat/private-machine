"""Story dialogue role.

Entry point: ``run(context)``. The role builds interleaved Story messages,
generates and reviews companion lines until one passes the agentic review.
It writes a full report to ``outbox/report.yaml``.
Runtime ownership is described in [the Story host overview][workflows.dialogue_story.host].

The source recipe puts the companion's public speech into assistant turns.
Other speakers and private evidence enter labelled user turns in event order.
The accepted GWT guidance stays at its snapshot frontier. The partner's
current message closes the prompt after the evidence and disclosure rules.
Archived shared-transcript recipes can still render the original layout.

The review (``speech_review.yaml``):

- Empty output, classifier-only output, and blocked speech share one configured draft budget.
- Each valid companion line receives a review. A false task result receives correction feedback.
- Each review returns a judgment, a reason, and advisory findings.
- Only ``false_task_result`` blocks the reply. A finding such as an invented
  ability or an invented event stays in the receipt for review.
- The reason of the accepted review is recorded in the report and in the
  published reply.

The workflow never stores a model-invented next user utterance. No tool call
is requested from the generation model. ``build_story_messages`` is pure and
is tested directly without a kernel, model, or MemoryStore.
"""
from __future__ import annotations

import asyncio
import re
from collections.abc import Collection
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, TypedDict

from pydantic import TypeAdapter

from pm_workflows.python_role import RoleContext
from pm.utils.llm_validation import format_error
from pm.context_render.turns import Turn
from pm import vclock
from pm.llm.session import ModelSession
from pm.llm.completion import AnswerAttemptsExhausted, SampleBudget
from pm.llm.generation import GenerationSettings
from pm.llm.role_model import role_model
from pm_workflows.working_target import WorkingEnvironment
from pm.llm.http_client import EmptyCompletionError
from pm.host.durable_files import atomic_json

from pm.utils import yaml_util
from pm.memory.retrieval import utc_time
from pm.memory.reconsolidation.assessment import StoryHistoryObservation
from pm.records.enums import FeatureType
from workflows.public_speech.public_context import (
    ability_lines, memory_sections, plain_memory_text, task_lines, time_lines,
)
from workflows.public_speech.public_context import Presentation, PublicContext, PromptNames
from workflows.public_speech.situational_guidance import render_situational_guidance
from workflows.public_speech.story_rendering import (
    ArtifactLine, DialogueLine, dialogue_lines, render_interleaved_story,
)
from workflows.minecraft_body.capabilities import CapabilitySnapshot
from workflows.public_speech.speech_text import (
    CLASSIFIER_OUTPUT_ERROR, contains_tool_protocol, strip_classifier_report, strip_narrator_setup,
)
from workflows.public_speech.speech_review import (
    block_reason, finding_summary, is_blocked, load_prompts as load_review_prompts, review_speech,
    select_spoken_text, ReviewPrompts,
)

from workflows.dialogue_story.schemas import (
    DialogueTurn,
    OntologyVerdict,
    StoryAttempt,
    StoryReport,
    StoryReplayRequest,
    StoryRequest,
    StoryPrompts,
)

DO_REVIEW_REPAIR = False
WORKFLOW_DIR = Path(__file__).resolve().parent

def load_prompts(path: Path | None = None) -> StoryPrompts:
    """Validate the existing YAML fields before any rendering or model call."""
    data = yaml_util.safe_load((path or WORKFLOW_DIR / "prompts.yaml").read_text(encoding="utf-8"))
    return TypeAdapter(StoryPrompts).validate_python(data)


def render_prior_dialogue(turns: list[DialogueTurn], prompts: StoryPrompts | None = None) -> str:
    """Render prior turns verbatim as one story transcript, both speakers included.

    Speech renders as ``says: "..."`` and the companion's earlier private
    thoughts as ``thinks: *...*``, the established story-element forms. A day
    marker such as ``*(30 May 2026)*`` precedes the first turn of each day, so
    a window that spans several days does not read as one evening.
    """
    speech = prompts.get("speaker_line", '{speaker} says: "{text}"') if prompts is not None else '{speaker} says: "{text}"'
    thought = prompts.get("thought_line", "{speaker} thinks: *{text}*") if prompts is not None else "{speaker} thinks: *{text}*"
    marker = prompts.get("day_marker", "*({date})*") if prompts is not None else "*({date})*"
    lines: list[str] = []
    day = None
    for turn in turns:
        if turn.timestamp:
            moment = utc_time(turn.timestamp)
            if moment.date() != day:
                day = moment.date()
                lines.append(marker.format(date=f"{moment.day} {moment.strftime('%B %Y')}"))
        lines.append((thought if turn.kind == "thought" else speech).format(speaker=turn.speaker, text=turn.text))
    return "\n".join(lines)


def _section(title: str, lines: list[str]) -> str:
    body = "\n".join(line for line in lines if line.strip())
    return f"{title}\n{body}" if body else ""


def _inner_lines(request: StoryRequest, prompts: StoryPrompts, names: PromptNames) -> list[str]:
    """Render the required private state and disclosure choice for generation."""
    lines: list[str] = []
    if request.feelings:
        lines.append(prompts["inner_feelings"].format(feelings=request.feelings, companion_name=names.companion_name, partner_name=names.partner_name))
    if request.regulation in prompts["inner_regulation"]:
        lines.append(prompts["inner_regulation"][request.regulation].format(companion_name=names.companion_name, partner_name=names.partner_name))
    if request.workspace.strip():
        lines.append(prompts["inner_mind"].format(workspace=request.workspace.strip(), companion_name=names.companion_name, partner_name=names.partner_name))
    if request.selected_action.strip():
        lines.append(prompts["inner_intent"].format(intent=request.selected_action.strip(), companion_name=names.companion_name, partner_name=names.partner_name))
    presentation = request.public_context.presentation if request.public_context else Presentation()
    lines.append(prompts["presentation"][presentation.mode].format(
        summary=presentation.shareable_summary or "nothing",
        purpose=presentation.purpose or "unstated", companion_name=names.companion_name, partner_name=names.partner_name))
    return lines


def build_context_message(request: StoryRequest, prompts: StoryPrompts, *, avoid: str = "") -> str:
    """Render the user message: every derived or summarized piece of context.

    Verbatim dialogue never appears here. Memories that duplicate a verbatim
    transcript line, or the current message, are left out.

    A reply that main cognition chose shows the workspace shards of its
    cycle in the words of the cycle's story prefix (``shard_story`` of the
    public context). A standalone situation has no shards and shows its
    planned memory lanes instead.
    """
    names = PromptNames(request.companion_name, request.partner_name)
    context = request.public_context
    shown = {turn.knoxel_id for turn in request.prior_dialogue if turn.knoxel_id is not None}
    if request.current_message_id is not None:
        shown.add(request.current_message_id)
    fallback_title = prompts["memory_lanes"][-1]["title"].format(companion_name=names.companion_name, partner_name=names.partner_name)
    shard_story = context.shard_story.strip() if context is not None else ""
    if context is not None:
        abilities = ability_lines(context)
        from workflows.public_speech.ontology import term_lines
        ontology_terms = term_lines(context)
        transcript_texts = [turn.text for turn in request.prior_dialogue] + [request.current_user_message]
        memory_blocks = memory_sections(context, prompts["memory_lanes"], exclude_ids=shown,
                                        exclude_texts=transcript_texts)
        if not memory_blocks and not shard_story:
            # Plain memory strings are the fallback when the action carried no
            # evidence records, for example in a standalone situation.
            shown_texts = {" ".join(text.split()) for text in transcript_texts}
            memory_blocks = [_section(fallback_title, [f"- {plain_memory_text(item)}" for item in request.memories
                                                       if plain_memory_text(item)
                                                       and plain_memory_text(item) not in shown_texts])]
        tasks = task_lines(context) or [
            "- No current task receipt or direct tool observation is supplied. "
            "Current position, health and inventory are unknown without an observation."
        ]
    else:
        abilities = [f"- {item}" for item in request.supported_capabilities]
        abilities += [f"- Cannot: {item}" for item in request.unsupported_capabilities]
        abilities += [f"- Note: {item}" for item in request.capability_notes]
        ontology_terms = []
        memory_blocks = [_section(fallback_title, [f"- {item}" for item in request.memories])]
        tasks = []
    memory_blocks = [part for part in memory_blocks if part]
    if memory_blocks:
        memory_blocks.insert(0, prompts["memories_note"].strip())
    parts = [
        prompts["context_start"].format(companion_name=names.companion_name, partner_name=names.partner_name).strip(),
        _section(prompts["character_title"], [request.character_card_story.strip()]),
        _section(prompts["architecture_title"].format(companion_name=names.companion_name, partner_name=names.partner_name), [prompts["architecture_text"].format(companion_name=names.companion_name, partner_name=names.partner_name).strip()]),
        _section(prompts["abilities_title"].format(companion_name=names.companion_name, partner_name=names.partner_name), abilities),
        _section(prompts["ontology_title"].format(companion_name=names.companion_name, partner_name=names.partner_name), ontology_terms),
        _section(prompts["time_title"], time_lines(request.now, request.prior_dialogue, prompts, names)),
        render_situational_guidance(context.situational_guidance)
            if context is not None and context.situational_guidance is not None else "",
        _section(prompts["shards_title"].format(companion_name=names.companion_name, partner_name=names.partner_name),
                 [prompts["shards_note"].format(companion_name=names.companion_name, partner_name=names.partner_name).strip(), shard_story]) if shard_story else "",
        *memory_blocks,
        _section(prompts["goals_title"].format(companion_name=names.companion_name, partner_name=names.partner_name), [f"- {goal}" for goal in request.goals]),
        _section(prompts["tasks_title"], tasks),
        _section(prompts["inner_title"].format(companion_name=names.companion_name, partner_name=names.partner_name), _inner_lines(request, prompts, names)),
        _section(prompts["regeneration_title"], [avoid]) if avoid else "",
        prompts["context_end"].format(companion_name=names.companion_name, partner_name=names.partner_name).strip(),
    ]
    return "\n\n".join(part for part in parts if part)


def build_story_messages(request: StoryRequest, prompts: StoryPrompts, *, avoid: str = "") -> list[Turn]:
    """Return the interleaved Story turns: system, opening, alternating blocks, directive."""
    dialogue = _split_dialogue(request, prompts)
    artifacts = story_artifact_lines(request, prompts) + _thought_lines(dialogue.private_thoughts, prompts)
    if request.guidance is not None:
        artifacts.append(_guidance_line(request, prompts))
    directive = build_directive_text(request, prompts, avoid=avoid)
    if dialogue.current_input is not None:
        incoming = "Message to answer now\n" + dialogue.current_input.text
        directive = "\n\n".join(part for part in (directive, incoming) if part)
    return render_interleaved_story(
        system_text=build_system_text(request, prompts),
        opening_text=build_opening_text(request, prompts),
        dialogue=dialogue.speech,
        artifacts=artifacts,
        directive_text=directive or None,
        guidance_frontier=request.guidance.through_record_id if request.guidance is not None else None,
    )


def _guidance_line(request: StoryRequest, prompts: StoryPrompts) -> ArtifactLine:
    """Keep the accepted frame before every later delivered or incoming line."""
    guidance = request.guidance
    assert guidance is not None
    names = PromptNames(request.companion_name, request.partner_name)
    parts = [f"Private context when {request.companion_name} took stock here:",
             guidance.shard_story,
             _section(prompts["goals_title"].format(companion_name=names.companion_name, partner_name=names.partner_name), [f"- {goal}" for goal in guidance.goals]),
             prompts["inner_feelings"].format(feelings=guidance.feelings, companion_name=names.companion_name, partner_name=names.partner_name),
             prompts["inner_regulation"][guidance.regulation].format(companion_name=names.companion_name, partner_name=names.partner_name),
             prompts["inner_mind"].format(workspace=guidance.workspace, companion_name=names.companion_name, partner_name=names.partner_name)]
    if guidance.selected_action:
        parts.append(f"The immediate move chosen here: {guidance.selected_action}")
    return ArtifactLine(timestamp=guidance.observed_at_utc, record_id=guidance.through_record_id,
                        lane="main_guidance", text="\n\n".join(part for part in parts if part))


def build_system_text(request: StoryRequest, prompts: StoryPrompts) -> str:
    """System turn: story-writer instruction + architecture + abilities + ontology."""
    names = PromptNames(request.companion_name, request.partner_name)
    parts = [prompts["system_prompt"].strip()]
    if request.workflow_deferred:
        parts.append("Answer the conversational part of the latest message now. The requested work is pending a decision. "
                     "There is no receipt for starting, updating, or completing it.")
    parts.append(_section(prompts["architecture_title"].format(companion_name=names.companion_name, partner_name=names.partner_name),
                          [prompts["architecture_text"].format(companion_name=names.companion_name, partner_name=names.partner_name).strip()]))
    context = request.public_context
    if context is not None:
        abilities = ability_lines(context)
        from workflows.public_speech.ontology import term_lines
        ontology_terms = term_lines(context)
    else:
        abilities = [f"- {item}" for item in request.supported_capabilities]
        abilities += [f"- Cannot: {item}" for item in request.unsupported_capabilities]
        abilities += [f"- Note: {item}" for item in request.capability_notes]
        ontology_terms = []
    parts.append(_section(prompts["abilities_title"].format(companion_name=names.companion_name, partner_name=names.partner_name), abilities))
    parts.append(_section(prompts["ontology_title"].format(companion_name=names.companion_name, partner_name=names.partner_name), ontology_terms))
    if request.guidance is not None:
        # Actual capability, disclosure, and task boundaries still apply now;
        # old emotional guidance is carried only by its dated story artifact.
        if context is not None:
            parts.append(_section(prompts["tasks_title"], task_lines(context)))
        presentation = context.presentation if context is not None else Presentation()
        parts.append(prompts["presentation"][presentation.mode].format(
            summary=presentation.shareable_summary or "nothing",
            purpose=presentation.purpose or "unstated", companion_name=names.companion_name, partner_name=names.partner_name))
    return "\n\n".join(part for part in parts if part)


def build_opening_text(request: StoryRequest, prompts: StoryPrompts) -> str:
    """Opening user turn: story instruction + character card + time."""
    names = PromptNames(request.companion_name, request.partner_name)
    parts = [
        prompts["story_instruction"].format(companion_name=names.companion_name, partner_name=names.partner_name).strip(),
        _section(prompts["character_title"], [request.character_card_story.strip()]),
        _section(prompts["time_title"], time_lines(request.now, request.prior_dialogue, prompts, names)),
    ]
    return "\n\n".join(part for part in parts if part)


def build_directive_text(request: StoryRequest, prompts: StoryPrompts, *, avoid: str = "") -> str:
    """Final user turn: shards + goals + tasks + inner state + continue directive."""
    names = PromptNames(request.companion_name, request.partner_name)
    context = request.public_context
    directive: list[str] = []
    if context is not None:
        body = context.capabilities.minecraft
        if body.active_work:
            # A mental move can describe an imagined result in the past tense.
            # Put the frozen server reading and work status after that move.
            directive.append(_section("Minecraft at the time of this reply", body.progress_lines()))
            directive.append("Speak from the recorded game results above. If the job is running, "
                         "describe only its observed progress. If a private thought imagines "
                         "more, leave that part open until the worker confirms it.")
        elif body.status == "connected" and body.observation_summary:
            directive.append(_section("Latest Minecraft observation", [body.observation_summary]))
            directive.append("No Minecraft job is active. If you mention the game, use this dated reading for your current situation.")
        if request.minecraft_death_record_id is not None:
            directive.append("Your character in Minecraft died after the scene in your earlier thoughts. "
                             "Give the player a brief update in your own voice from the latest reading. "
                             "Report what you can see and do now. The cause of death and the fate of structures, "
                             "creatures, and dropped gear at the old location require separate observations.")
    if request.guidance is not None:
        if avoid:
            directive.append(_section(prompts["regeneration_title"], [avoid]))
        return "\n\n".join(directive)
    shard_story = context.shard_story.strip() if context is not None else ""
    parts: list[str] = []
    if shard_story:
        parts.append(_section(prompts["shards_title"].format(companion_name=names.companion_name, partner_name=names.partner_name),
                              [prompts["shards_note"].format(companion_name=names.companion_name, partner_name=names.partner_name).strip(), shard_story]))
    if context is not None:
        tasks = task_lines(context)
        if context.situational_guidance is not None:
            parts.append(render_situational_guidance(context.situational_guidance))
    else:
        tasks = []
    parts.append(_section(prompts["goals_title"].format(companion_name=names.companion_name, partner_name=names.partner_name), [f"- {goal}" for goal in request.goals]))
    parts.append(_section(prompts["tasks_title"], tasks))
    parts.append(_section(prompts["inner_title"].format(companion_name=names.companion_name, partner_name=names.partner_name), _inner_lines(request, prompts, names)))
    parts.extend(directive)
    if avoid:
        parts.append(_section(prompts["regeneration_title"], [avoid]))
    parts.append(prompts["continue_directive"].format(companion_name=names.companion_name, partner_name=names.partner_name).strip())
    return "\n\n".join(part for part in parts if part)


@dataclass(frozen=True, slots=True)
class StoryDialogueParts:
    """Spoken transcript lines and the private turns rendered as artifacts."""

    speech: list[DialogueLine]
    private_thoughts: list[DialogueTurn]
    current_input: DialogueLine | None


def _split_dialogue(request: StoryRequest, prompts: StoryPrompts) -> StoryDialogueParts:
    """Separate spoken lines and thoughts from prior dialogue and current speech.

    Private thoughts are rendered as artifacts. The speaker-turn recipe holds
    the current partner utterance apart so its place is independent of sorting
    and the dates available for older records.
    """
    turns = list(request.prior_dialogue)
    if request.current_user_message:
        timestamp: str | None = None
        if request.public_context is not None:
            current = next((item for item in request.public_context.evidence
                            if item.knoxel_id == request.current_message_id), None)
            if current is not None:
                timestamp = current.timestamp
        turns.append(DialogueTurn(speaker=request.partner_name, text=request.current_user_message,
                                  knoxel_id=request.current_message_id, timestamp=timestamp))
    speech_turns = [t for t in turns if t.kind != "thought"]
    thought_turns = [t for t in turns if t.kind == "thought"]
    speech = dialogue_lines(speech_turns, prompts, companion_name=request.companion_name)
    current_input = None
    if request.current_user_message and prompts.get("dialogue_layout") == "speaker_turns":
        current_input = speech.pop()
    return StoryDialogueParts(speech, thought_turns, current_input)


def _thought_lines(thought_turns: list[DialogueTurn], prompts: StoryPrompts) -> list[ArtifactLine]:
    """Render the companion's earlier thoughts as user artifact lines."""
    template = prompts.get("thought_line", "{speaker} thinks: *{text}*")
    lines: list[ArtifactLine] = []
    for turn in thought_turns:
        ts = None
        if turn.timestamp:
            try:
                ts = utc_time(turn.timestamp)
            except (ValueError, TypeError):
                pass
        lines.append(ArtifactLine(timestamp=ts, record_id=turn.knoxel_id or 0, lane="thought",
                                  text=f"- {template.format(speaker=turn.speaker, text=turn.text)}"))
    return lines


def story_artifact_lines(request: StoryRequest, prompts: StoryPrompts) -> list[ArtifactLine]:
    """Evidence records as ArtifactLine items, excluding verbatim transcript lines."""
    context = request.public_context
    if context is None:
        return []
    shown = {turn.knoxel_id for turn in request.prior_dialogue if turn.knoxel_id is not None}
    if request.current_message_id is not None:
        shown.add(request.current_message_id)
    transcript_texts = [turn.text for turn in request.prior_dialogue] + [request.current_user_message]
    shown_texts = {" ".join(text.split()) for text in transcript_texts}
    lines: list[ArtifactLine] = []
    for item in context.evidence:
        if item.knoxel_id in shown:
            continue
        body = plain_memory_text(item.text)
        if not body or body in shown_texts:
            continue
        ts = None
        if item.timestamp:
            try:
                ts = utc_time(item.timestamp)
            except (ValueError, TypeError):
                pass
        lines.append(ArtifactLine(timestamp=ts, record_id=item.knoxel_id,
                                  lane=item.lane or "focus", text=f"- {body}"))
    return lines


def _line_start(text: str, marker: str) -> int | None:
    """Return the index where marker opens a line, or None. An inline match is not a turn boundary."""
    match = re.search(rf"^[ \t]*{re.escape(marker)}", text, flags=re.MULTILINE | re.IGNORECASE)
    return match.start() if match else None


def clean_reply(raw: str, companion_name: str, partner_name: str, *, prefill: str = "",
                other_speakers: Collection[str] = ()) -> str:
    """Keep only the companion's continuation.

    ``prefill`` is the exact transcript sent in the final assistant turn.
    Remove its full echo before speaker and day-marker checks.
    The partner, the home user and named speakers from the supplied history
    can be different people. Cut at their first turn or a non-public state line. This prevents a
    model-invented next user turn from becoming stored dialogue.

    A marker only ends the reply when it opens a line, so no punctuation and no
    inline mention of another speaker can truncate a spoken utterance. One leading
    day header such as ``*(3 June 2026)*`` is removed before these checks, because a
    completion may copy the transcript's own day marker. Every
    companion bubble before that boundary is kept, in order, one per line.
    """
    reply = (raw or "").lstrip()
    if prefill and reply.startswith(prefill):
        reply = reply[len(prefill):]
    # A provider report can quote either speaker. Check before parsing its lines as turns.
    reply = strip_classifier_report(reply.strip())
    # The transcript opens every day with "*(3 June 2026)*", so a completion can copy that
    # header in front of its own bubble. Drop one leading header here so the speech after
    # it is still speech. A completion that is only a header, or narration from a marker
    # line, has nothing left and is rejected by the same checks below.
    if reply.startswith("*("):
        header_end = reply.find(")*")
        if header_end != -1:
            reply = reply[header_end + 2:].lstrip()
    leading_marker = False
    for prefix in (f"{companion_name} says:", f"{companion_name}:"):
        if reply.lower().startswith(prefix.lower()):
            reply = reply[len(prefix):].lstrip()
            if reply.startswith('"'):
                reply = reply[1:]
            leading_marker = True
            break

    if reply.startswith((f"{companion_name} thinks:", "StateUpdate:", "Narrative:", "Fact:",
                         "*(", "<tool_call>", "<function=")):
        return ""

    # Cut at the first other-speaker or non-public marker before trimming any
    # preamble. A model-invented user turn is never kept, even when the model
    # later reopens the companion line. Each marker counts only at a line start:
    # the companion quoting someone inside its own sentence is speech, and
    # cutting there would deliver half an utterance.
    nonpublic_markers = [
        "StateUpdate:", "Narrative:", "Fact:",
        # The transcript shows earlier private thoughts. A continuation that
        # starts a new thought line is not speech.
        f"{companion_name} thinks:",
        # A new day marker is narration, not speech.
        "*(",
    ]
    foreign_cut = len(reply)
    for name in {partner_name, *other_speakers}:
        if name and name.casefold() != companion_name.casefold():
            # A complete turn can also be enclosed in angle brackets by the writer.
            label = rf"{re.escape(name)}(?: says| thinks)?:"
            boundary = re.search(rf"^[ \t]*(?:{label}|<{label}[^\n]*>[ \t]*\r?$)",
                                 reply, flags=re.MULTILINE | re.IGNORECASE)
            if boundary is not None:
                foreign_cut = min(foreign_cut, boundary.start())
    cut = foreign_cut
    for marker in nonpublic_markers:
        index = _line_start(reply, marker)
        if index is not None:
            cut = min(cut, index)
    if cut < len(reply):
        reply = reply[:cut].strip()
        # A heading or a transcript omission before somebody else's turn is not a spoken bubble.
        if cut == foreign_cut and not leading_marker and not prefill:
            if reply in {"[...]", "[…]"} or re.fullmatch(r"#{1,6}[ \t]+Continuing the Story", reply, re.IGNORECASE):
                return ""

    # Keep every own bubble up to that boundary, in order. Keeping only the text
    # after the last own marker delivered the fourth line of a multi-line
    # completion and dropped the first one, which was the line that answered
    # the user (run bz_p_e2e_live_7530, call 502).
    own_bubbles = re.split(rf"^{re.escape(companion_name)}(?: says)?[ \t]*:", reply, flags=re.MULTILINE)
    lead, segments = own_bubbles[0], own_bubbles[1:]
    bubbles: list[str] = []
    # The marker strip above already removed a leading own marker, so that lead
    # is spoken text. A lead before an unstripped marker is model preamble.
    if lead.strip() and (prefill or leading_marker or not segments):
        bubbles.append(lead)
    bubbles.extend(segments)
    cleaned: list[str] = []
    for bubble in bubbles:
        bubble = bubble.strip()
        if bubble.startswith('"') and bubble.endswith('"') and len(bubble) > 1:
            bubble = bubble[1:-1].strip()
        elif bubble.endswith('"') and bubble.count('"') % 2 == 1:
            bubble = bubble[:-1].rstrip()
        elif bubble.startswith('"') and bubble.count('"') % 2 == 1:
            bubble = bubble[1:].lstrip()
        if bubble:
            cleaned.append(bubble)
    reply = "\n".join(cleaned)
    speech = strip_narrator_setup(reply, partner_name)
    return strip_classifier_report(speech)


def review_context(request: StoryRequest) -> PublicContext:
    """Build a minimal public context when the caller supplied none.

    The standalone path has abilities and memories but no task receipt or
    durable ontology. The review still returns one judgment and one reason.
    """
    return PublicContext(
        companion_name=request.companion_name, user_name=request.partner_name,
        partner_name=request.partner_name, character=request.character_card_story, feelings=request.feelings,
        capabilities=CapabilitySnapshot(configured=tuple(request.supported_capabilities),
            unavailable=tuple(request.unsupported_capabilities), notes=tuple(request.capability_notes)),
        memories=list(request.memories),
    )


def review_conversation(request: StoryRequest) -> list[DialogueTurn]:
    """Return the recent speech plus the current user line for the review."""
    recent = [turn for turn in request.prior_dialogue if turn.kind == "speech"][-6:]
    return [*recent, *([DialogueTurn(speaker=request.partner_name, text=request.current_user_message)]
                      if request.current_user_message else [])]


@dataclass(frozen=True, slots=True)
class StoryAttemptRecorder:
    environment: WorkingEnvironment
    kernel_data: Path
    phase: str
    attempt_number: int

    def record(self, number: int, attempt: StoryAttempt) -> None:
        self.environment.write_text(f"scratch/story-attempt-{number:02}.json", attempt.model_dump_json(indent=2))  # pm-lint: allow PM007 -- per-attempt workspace receipt
        path = self.kernel_data / "story-attempts" / f"{self.phase}-{self.attempt_number}-{number:02}.json"
        atomic_json(path, attempt.model_dump(mode="json"))  # pm-lint: allow PM007 -- durable kernel attempt receipt


@dataclass(frozen=True, slots=True)
class StoryReviewDependencies:
    """Explicit review inputs supplied by standalone generation and runtime capture."""

    context: PublicContext | None = None
    review_prompts: ReviewPrompts | None = None
    conversation: tuple[DialogueTurn, ...] = ()
    recorder: StoryAttemptRecorder | None = None


def generate_reviewed(request: StoryRequest, prompts: StoryPrompts, generate: ModelSession,
                      review_complete: ModelSession,
                      review_deps: StoryReviewDependencies = StoryReviewDependencies()) -> tuple[list[StoryAttempt], StoryAttempt]:
    """Revise rejected speech until the review accepts a draft.

    Each rejection adds the draft and review reason to the generation context.
    Empty and blocked drafts share the configured generation attempt budget.
    Retries print their progress to stdout. No tool actions or memory commits occur.
    Transport, cancellation, recording, and programming errors propagate.
    ``on_attempt`` records each attempt before review and after its result.
    Runtime prompts select optional evidence against their full rendered layout.
    Generation includes required repair turns. Review includes the complete
    candidate. Their separate selection receipts remain on ``StoryAttempt``.
    """
    context = review_deps.context or request.public_context or review_context(request)
    review_prompts: ReviewPrompts | None = None
    conversation: list[DialogueTurn] = []
    if DO_REVIEW_REPAIR:
        review_prompts = review_deps.review_prompts or load_review_prompts()
        conversation = list(review_deps.conversation) if review_deps.conversation else review_conversation(request)
    problem = ""
    rejected_answer = ""
    prefill = ""  # The interleaved layout has no assistant prefill.
    recorder = review_deps.recorder
    budget = SampleBudget(generate.validation_attempts)
    attempts: list[StoryAttempt] = []
    while True:
        while True:
            generate.check_cancelled()
            selection = None
            from workflows.dialogue_story.context import StoryRenderInput, render_story
            from pm.context_render.budget import SelectionReceipt
            render_input = StoryRenderInput(request, prompts, problem, rejected_answer)
            rendered = render_story(render_input, generate.settings)
            messages = list(rendered.turns)
            selection = SelectionReceipt(
                included=tuple(dict.fromkeys((*rendered.selected_groups,
                    *(f"memory:{item.record_id}" for item in rendered.evidence if item.included)))),
                omitted=tuple(f"memory:{item.record_id}" for item in rendered.evidence if not item.included),
                estimated_tokens=rendered.estimated_tokens,
                source_ids=rendered.visible_source_ids, episode_ids=())
            error = ""
            try:
                generation = prompts.get("generation", GenerationSettings()).for_request(fresh_sample=bool(attempts))
                raw = asyncio.run(generate.complete_async(messages, settings=generation, budget=budget))
            except EmptyCompletionError as failure:
                raw, error = "", format_error(failure)
            other_speakers = {context.user_name}
            other_speakers.update(turn.speaker for turn in request.prior_dialogue)
            if rendered.temporal_history is not None:
                other_speakers.update(item.source for item in rendered.temporal_history.items
                                      if item.kind == "feature" and item.feature_type == FeatureType.Dialogue)
            candidate = clean_reply(raw, request.companion_name, request.partner_name, prefill=prefill,
                                    other_speakers=other_speakers)
            classifier_only = not candidate and bool(raw.strip()) and not strip_classifier_report(raw)
            if classifier_only:
                error = CLASSIFIER_OUTPUT_ERROR
            if contains_tool_protocol(candidate):
                error = "The completion contains serialized tool calls instead of speech."
                candidate = ""
            coverage = rendered.temporal_history
            measurement = rendered.temporal_history_measurement
            observation = None
            if coverage is not None and measurement is not None:
                observation = StoryHistoryObservation(observed_at=vclock.utcnow(),
                    current_message_id=request.current_message_id, covered_features=len(coverage.covered_feature_ids),
                    omitted_features=len(coverage.omitted_feature_ids),
                    minimum_cover_prompt_tokens=measurement.minimum_cover_prompt_tokens,
                    selected_prompt_tokens=rendered.estimated_tokens, available_history_tokens=measurement.available_history_tokens)
            attempt = StoryAttempt(raw_completion=raw, candidate=candidate, history_observation=observation,
                message_roles=[message.role.value for message in messages],
                context_selection=selection,
                generation_error=error or ("" if candidate else "The completion contains no new public speech."))
            attempts.append(attempt)
            if recorder is not None:
                recorder.record(len(attempts), attempt)
            if candidate:
                break
            if budget.exhausted:
                raise AnswerAttemptsExhausted(raw, attempt.generation_error)
            print(f"[dialogue_story] Attempt {len(attempts)} returned no speech; asking again.", flush=True)
            problem = prompts["empty_completion_recovery"].format(
                companion_name=request.companion_name, partner_name=request.partner_name)
            rejected_answer = "" if classifier_only else raw
        if not DO_REVIEW_REPAIR:
            return attempts, attempt

        # The gameplay check reads the frozen body state. Dialogue history cannot prove a world effect.
        review = asyncio.run(review_speech(review_complete, candidate, context, conversation=conversation,
                                           prompts=review_prompts, images=request.images,
                                           minecraft_death_record_id=request.minecraft_death_record_id))
        candidate = select_spoken_text(candidate, review)
        attempt.candidate = candidate
        attempt.review = review
        attempt.blocked = is_blocked(review)
        if recorder is not None:
            recorder.record(len(attempts), attempt)
        if not attempt.blocked:
            if len(attempts) > 1:
                print(f"[dialogue_story] Reply accepted after {len(attempts)} attempts.", flush=True)
            return attempts, attempt
        reason = block_reason(review)
        print(f"[dialogue_story] Reply rejected (attempt {len(attempts)}): {reason}", flush=True)
        if budget.exhausted:
            raise AnswerAttemptsExhausted(raw, reason)
        problem = prompts["rejected_reply_recovery"].format(reason=reason)
        rejected_answer = raw


class StoryRoleResult(TypedDict):
    """The kernel role result; the reviewed speech stays in its separate report."""

    status: Literal["done"]
    summary: str


def run(context: RoleContext) -> StoryRoleResult:
    """Kernel entry point. Runs synchronously on the calling thread."""
    runtime = context.runtime
    assert runtime is not None, "The Story role requires its workflow runtime."
    environment = runtime.environment
    request_decoder: TypeAdapter[StoryRequest | StoryReplayRequest] = TypeAdapter(StoryRequest | StoryReplayRequest)
    payload = request_decoder.validate_python(
        yaml_util.safe_load(environment.read_text("inbox/request.yaml"))
    )
    if isinstance(payload, StoryReplayRequest):
        request = payload.request
        prompts = payload.prompts
        prompts["generation"] = prompts.get("generation", GenerationSettings()).for_request(fresh_sample=True)
    else:
        request = payload
        prompts = load_prompts()
    atomic_json(context.kernel_data / "story-request.json", request.model_dump(mode="json"))  # pm-lint: allow PM007 -- frozen input for dialogue replay
    session = role_model(runtime)
    settings = session.render_settings()
    request = request.model_copy(deep=True)
    request.input_budget_tokens = settings.input_ceiling
    request.current_user_message = session.summarize_long_source(request.current_user_message,
        f"current message {request.current_message_id}", settings.input_ceiling // 3)
    recorder = StoryAttemptRecorder(environment, context.kernel_data, context.phase, context.attempt)
    attempts, chosen = generate_reviewed(request, prompts, session, session, StoryReviewDependencies(recorder=recorder))
    accepted = bool(chosen.candidate) and not chosen.blocked
    review = chosen.review
    verdict = OntologyVerdict(
        version="speech-review-v2", accepted=accepted,
        facts_checked=len(review.reviewed_evidence_ids) if review is not None else 0,
        fact_conflicts=[finding_summary(review)] if review is not None and review.findings else [],
    )
    report = StoryReport(
        companion_name=request.companion_name,
        message_roles=chosen.message_roles,
        reply_prefix="",
        raw_completion=chosen.raw_completion,
        candidate=chosen.candidate,
        accepted=accepted,
        ontology=verdict,
        attempts=attempts,
        speech_review=review,
        review_reason=review.reason if review is not None else "",
    )
    environment.write_text(
        "scratch/report.yaml",
        yaml_util.safe_dump(report.model_dump(mode="json"), sort_keys=False, allow_unicode=True),  # pm-lint: allow PM007 -- kernel outbox protocol
    )
    environment.move("scratch/report.yaml", "outbox/report.yaml")
    return StoryRoleResult(status="done", summary=f"story candidate {'accepted' if accepted else 'blocked'} "
                           f"after {len(attempts)} attempts, review {review.judgment if review else 'none'}")


__all__ = [
    "build_directive_text",
    "build_opening_text",
    "build_story_messages",
    "build_system_text",
    "clean_reply",
    "generate_reviewed",
    "load_prompts",
    "render_prior_dialogue",
    "review_context",
    "review_conversation",
    "run",
]
