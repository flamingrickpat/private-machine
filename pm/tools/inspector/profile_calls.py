"""Identify the work behind a model interval for the profiler and flow views.

The compiler records a prompt ID. Older direct workflow calls sometimes record
only the name of the owning workflow. Recognizable task instructions give these
calls a display name with an explicit inference qualifier. They never assign a
cycle, parent, or knoxel. Those links belong to profile_spans.ProfileSpanIndex.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from pydantic import BaseModel, Field, ValidationError


class MessagePart(BaseModel):
    """Only captured text can become a preview. Image payloads stay on disk."""

    text: str | None = None


class MessagePreview(BaseModel):
    role: str
    content: str | list[MessagePart] | None = None

    def text(self) -> str:
        if isinstance(self.content, str):
            return self.content
        return "\n".join(part.text for part in self.content or [] if part.text)


class ChatPreview(BaseModel):
    messages: list[MessagePreview] = Field(default_factory=list[MessagePreview])


class ProposedAction(BaseModel):
    action: str


class ProposedActions(BaseModel):
    """The returned actions are proposals. A later call handles routing."""

    plans: list[ProposedAction]


@dataclass(frozen=True, slots=True)
class CallOperation:
    """A display name and its evidence. Only a compiler can supply a real prompt ID."""

    key: str
    label: str
    basis: str


@dataclass(frozen=True, slots=True)
class CallPreview:
    operation: CallOperation
    input_text: str
    input_basis: str
    output_text: str
    constraint: str


def excerpt(text: str) -> str:
    """Keep enough evidence for the card while leaving exact messages in Agents."""
    compact = " ".join(text.split())
    return compact if len(compact) <= 380 else compact[:379] + "…"


def direct_operation(agent: str, instruction: str, task: str) -> CallOperation:
    """Recognize task instructions from the saved system and final user messages.

    A quoted phrase elsewhere in a dialogue is insufficient to identify a call.
    Restrict matches to their workflow and template position.
    """
    inferred = "Inferred from recorded prompt"
    if agent == "dialogue" and instruction.startswith("You are an expert story writer."):
        return CallOperation("story", "Write dialogue", inferred)
    if agent == "inner_thought":
        if instruction.startswith("You generate possible private questions"):
            return CallOperation("private_nomination", "Nominate private questions", inferred)
        if instruction.startswith("You allocate the private attention"):
            return CallOperation("private_attention", "Private attention", inferred)
        if instruction.startswith("You are the private integration stage"):
            return CallOperation("private_integration", "Integrate private findings", inferred)
        inquiry = re.match(r"Perform (\w+) \([^)]+\) as .+'s private inquiry\.", instruction)
        if inquiry:
            return CallOperation("private_inquiry", "Inquiry · " + inquiry[1].replace("_", " "), inferred)
    if agent in ("main_cog", "interaction"):
        if instruction.startswith("Rewrite this message as a short memory search query"):
            return CallOperation("memory_query", "Memory search query", inferred)
        if task.startswith("Before these events, ") and "Your task: act as the expectation check" in task:
            return CallOperation("expectation_review", "Check expectations", inferred)
        if task.startswith("The new events of this moment, with their triage:"):
            return CallOperation("appraisal", "Appraisal", inferred)
        if task.startswith("I have a list of mental mechanisms that can shape "):
            return CallOperation("codelet_selection", "Select codelets", inferred)
        if task.startswith("These thoughts and impressions are active in "):
            name = re.search(r"^Mechanism: (\w+)$", task, re.MULTILINE)
            return CallOperation("codelet", name[1] if name else "Codelet assessment", inferred)
        if task.startswith("This is how ") and "Your task: act as the attention mechanism" in task:
            return CallOperation("attention", "Rate structures for attention", inferred)
        if "Your task: act as the goal mechanism" in task:
            return CallOperation("intentions", "Review intentions", inferred)
        if task.startswith("This choice is about ") and "Your task: act as the choice mechanism" in task:
            return CallOperation("action_selection", "Action selection", inferred)
        if re.match(r"[^\n]+ decided about [^\n]+:\n", task):
            return CallOperation("action_routing", "Route action", inferred)
        if "Your task: act as the anticipation mechanism" in task:
            return CallOperation("expectations", "Form expectations", inferred)
    return CallOperation("", "Model call", "No recorded prompt ID or recognizable task instruction")


def prompt_constraint(key: str, task: str, chat: ChatPreview) -> str:
    """Quote limits present in this call, independently of the current code or config."""
    match key:
        case "action_selection":
            found = re.search(r'^Return one JSON object with "plans", an array of exactly [^\n]+', task, re.MULTILINE)
        case "attention":
            found = re.search(r"Of these \d+\s+structures, at most \d+ can become conscious [^\n]+? right now\.", task)
        case "expectations":
            found = re.search(r"Write between \d+ and \d+ specific, plausible expectations\.", task)
        case "structure_binder" | "cycle_event_triage" | "needs_appraisal":
            if len(chat.messages) < 3 or chat.messages[2].role != "user":
                return ""
            criteria = chat.messages[2].text()
            found = re.search(
                r"^Choose zero to \d+ groups\.[^\n]+?Target shards: [^.]+\."
                r"|^Return JSON with items and codelet_budget [^.]+\."
                r"|^Include at most one net change per axis\.",
                criteria,
                re.MULTILINE,
            )
        case _:
            return ""
    return excerpt(found[0]) if found else ""


def action_excerpt(answer: str) -> str:
    """Put the action before its potentially long situation. Keep unparseable answers visible."""
    candidate = answer.strip().removeprefix("```json").removeprefix("```").removesuffix("```")
    try:
        plan = ProposedActions.model_validate_json(candidate)
    except ValidationError:
        return excerpt(answer)
    count = len(plan.plans)
    if not count:
        return "0 proposed actions"
    label = "1 proposed action" if count == 1 else f"{count} proposed actions"
    return excerpt(label + " · " + " · ".join(item.action for item in plan.plans))


def describe_call(
    agent: str, prompt_id: str, request: str | None, answer: str | None, compiler_excerpt: str
) -> CallPreview:
    """Select a human-readable input excerpt and distinguish generation from compaction."""
    chat = ChatPreview.model_validate_json(request) if request else ChatPreview()
    instruction = chat.messages[0].text() if chat.messages and chat.messages[0].role == "system" else ""
    task = next((message.text() for message in reversed(chat.messages) if message.role == "user"), "")
    compacting = any(
        message.role == "user" and message.text().startswith("Extract information from the preceding assistant answer")
        for message in chat.messages[-2:]
    )
    if prompt_id:
        label = prompt_id.replace("_", " ").capitalize()
        if prompt_id.endswith("_compact"):
            label = "Compact " + prompt_id.removesuffix("_compact").replace("_", " ")
        if prompt_id in ("cycle_event_triage", "cycle_memory_selection"):
            label = label.removeprefix("Cycle ").capitalize()
        if prompt_id == "tom_vignette":
            label = "ToM vignette"
        basis = "Recorded compiler prompt ID"
        if prompt_id == "subjective_experience" and compacting:
            label = "Compact subjective experience"
            basis += " · compaction inferred from recorded instruction"
        operation = CallOperation(prompt_id, label, basis)
    else:
        operation = direct_operation(agent, instruction, task)
    preview = compiler_excerpt or task
    source = "Compiler excerpt" if compiler_excerpt else "Last user-role message"
    if compacting:
        preceding = next((message.text() for message in reversed(chat.messages) if message.role == "assistant"), "")
        if preceding:
            preview = preceding
            source = "Assistant message supplied for compaction"
    output = action_excerpt(answer) if operation.key == "action_selection" and answer else excerpt(answer or "")
    constraint = prompt_constraint(operation.key, task, chat)
    return CallPreview(operation, excerpt(preview), source if preview else "", output, constraint)
