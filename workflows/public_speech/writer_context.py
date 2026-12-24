"""Select the shareable part of one decision for both speech writers.

The public dialogue host freezes the complete grant. Selection here is read-only:
review and publication still have the original evidence. No writer needs the
option debate, raw thought window or a copy of every workspace shard.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from pm.context_render.window import RecentThought
from pm.memory.evidence import EvidenceItem
from pm.memory.retrieval import utc_time
from pm.records.cycle_records import SelfExpression
from workflows.public_speech.public_context import PublicContext, task_lines

# Targets for optional background, independent of the model's much larger hard ceiling.
DIALOGUE_TOKENS = 1600
MEMORY_TOKENS = 300


@dataclass(frozen=True, slots=True)
class WriterContext:
    """The purpose, selected recollections and current personal evidence, in reading order."""

    purpose: str
    facts: tuple[str, ...]
    personal: tuple[str, ...]
    activity: bool
    source_ids: tuple[int, ...]


def preceding_thought(context: PublicContext, timestamp: str | None, message_id: int | None) -> RecentThought | None:
    """Find the last thought before the question, never skipping a withholding decision."""
    window = context.shard_window
    if window is None:
        return None
    cutoff = utc_time(timestamp) if timestamp else None
    for thought in reversed(window.thoughts):
        if cutoff is not None and utc_time(thought.timestamp) > cutoff:
            continue
        if message_id is not None and thought.record_id >= message_id:
            continue
        return thought
    return None


def asks_about_thought(message: str) -> bool:
    """Distinguish a direct question from a voluntary personal aside."""
    return bool(re.search(r"\bon your mind\b|\byou (?:been |just )?thinking\b|\byour thoughts right now\b"
                          r"|\bwhat (?:went|was going) through your (?:head|mind)\b", message.casefold()))


def personal_topics(context: PublicContext, message: str) -> set[SelfExpression]:
    """The winner can volunteer personal news. Explicit questions also work on receipt replies."""
    topics: set[SelfExpression] = set(context.action_plan.self_expression) if context.action_plan else set()
    words = message.casefold().replace("’", "'")
    if asks_about_thought(words):
        topics.add(SelfExpression.THOUGHT)
    if re.search(r"\bhow (?:are|do|did) you feel|\bhow are you\b|\byour mood\b", words):
        topics.add(SelfExpression.FEELING)
    if (context.task_receipt or context.minecraft_history or re.search(
            r"\bminecraft\b|\bwhat (?:are|have) you (?:doing|been (?:doing|up to))\b|\bhow.s (?:the )?build\b", words)):
        topics.add(SelfExpression.ACTIVITY)
    if context.action_plan is None and (context.capabilities.minecraft.active_work
                                       or context.capabilities.minecraft.observation_summary):
        topics.add(SelfExpression.ACTIVITY)
    if re.search(r"\bhow (?:does your (?:mind|memory)|do you) work\b|\bwhat can you do\b", words):
        topics.add(SelfExpression.IDENTITY)
    return topics


def spoken_result(text: str) -> str:
    """Translate a server sleep flag without treating an attempted sleep as a success."""
    return re.sub(r"\bslept\s*=\s*false\b", "did not sleep",
                  re.sub(r"\bslept\s*=\s*true\b", "slept successfully", text, flags=re.I), flags=re.I)


def short_feelings(feelings: str) -> str:
    """Use the leading accepted emotions for tone. Missing affect has no default."""
    emotions = feelings.partition(";")[0]
    return ", ".join(emotions.split(", ")[:3])


def select_writer_context(context: PublicContext, message: str, timestamp: str | None, message_id: int | None,
                          selected_action: str) -> WriterContext:
    """Use only the winning speech purpose and evidence appropriate to this turn."""
    plan = context.action_plan
    topics = personal_topics(context, message)
    purpose = plan.speech_purpose if plan and plan.speech_purpose else selected_action
    facts = tuple(dict.fromkeys(spoken_result(fact) for fact in plan.shareable_facts)) if plan else ()
    lines: list[str] = []
    sources: list[int] = []
    presentation = context.presentation
    if context.relationship:
        lines.append(f"Relationship with {context.partner_name}: {context.relationship}")
    if context.feelings:
        lines.append("Feeling now: " + short_feelings(context.feelings))
    elif SelfExpression.FEELING in topics:
        lines.append("No distinct feeling is established. Leave room for uncertainty.")
    if plan and plan.parallel_activity:
        lines.append("Independent work is only proposed. Its start and outcome are unknown. "
                     "Leave any report of it until observed.")
    if presentation.mode == "withhold":
        facts = ()
        purpose = "Respond while keeping the private subject to yourself."
        if presentation.shareable_summary:
            lines.append("At most you can share: " + presentation.shareable_summary)
    elif presentation.mode == "deceive":
        lines.append("Keep the deliberate bluff within this purpose: " + presentation.purpose)
    elif SelfExpression.THOUGHT in topics:
        thought = preceding_thought(context, timestamp, message_id)
        if thought is None:
            if asks_about_thought(message):
                lines.append("No earlier train of thought is established. Don't make one up.")
        else:
            if thought.mode == "withhold":
                if asks_about_thought(message):
                    sources.append(thought.record_id)
                    purpose = ("Keep the thought private. Decline to share it in your own voice. "
                               "Give no topic, hint, substitute thought or explanation. No callbacks.")
                facts = ()
            elif thought.shareable_summary.strip():
                sources.append(thought.record_id)
                status = "Still unresolved" if thought.mode == "continuing" else "On your mind"
                lines.append(f"{status} at {thought.timestamp:%Y-%m-%d %H:%M:%S}: {thought.shareable_summary}")
            elif asks_about_thought(message):
                lines.append("There was a thought, but no details are available to share.")
    if SelfExpression.IDENTITY in topics:
        capabilities = context.capabilities
        lines.extend(capabilities.configured)
        lines.extend(f"Cannot: {value}" for value in capabilities.unavailable)
        lines.extend(capabilities.notes)
        if capabilities.runtime_orientation:
            lines.append(capabilities.runtime_orientation)
    if not message.strip() and len(facts) > 1:
        facts = facts[:1]
    activity = SelfExpression.ACTIVITY in topics
    history = context.minecraft_history
    has_history = history is not None and bool(history.records)
    task = context.task_receipt
    status_check = task is not None and task.status_source_id is not None
    if activity and context.recent_outcomes and not has_history and (task is None or status_check):
        latest = select_outcome(context.recent_outcomes, message)
        outcome = progress_fact(latest.text, message, context.companion_name)
        lines.append(f"Earlier task report ({latest.timestamp} world time). {outcome}")
        if status_check and presentation.mode != "withhold":
            purpose += (" When asked about both progress and location, report the earlier result "
                        "in the past tense first. Then give the present reading. Standing near "
                        "the same spot now doesn't imply staying there throughout.")
        sources.append(latest.knoxel_id)
    if status_check and not has_history and not context.recent_outcomes and task is not None and not task.evidence:
        lines.append("There is no record here of earlier progress. A missing result cannot establish "
                     "that nothing happened. Leave past outcomes open.")
    return WriterContext(purpose, facts, tuple(lines), activity, tuple(sources))


def select_outcome(outcomes: tuple[EvidenceItem, ...], message: str) -> EvidenceItem:
    """Prefer a relevant dated report. A generic progress check gets the latest one."""
    terms = memory_terms(message)
    best = outcomes[0]
    best_score = (-1, "")
    for row in outcomes:
        score = (len(terms.intersection(memory_terms(row.text))), row.timestamp or "")
        if score > best_score:
            best, best_score = row, score
    return best


def progress_fact(report: str, message: str, companion_name: str) -> str:
    """Keep the relevant server outcome separate from a worker's suggested dialogue."""
    if memory_limit(message) == 1 and re.search(r"\b(?:bed|sleep|slept)\b", message.casefold()):
        results = re.findall(r"\bslept\s*=\s*(true|false)\b", report, re.I)
        if results and len(set(value.casefold() for value in results)) == 1:
            if results[0].casefold() == "true":
                return f"{companion_name} got into the bed and slept. The game confirmed it."
            return f"{companion_name} tried to sleep but the attempt did not succeed."
    return spoken_result(report)


def writer_tasks(context: PublicContext, *, activity: bool, message: str, observations: bool,
                 life_changed: bool = False) -> list[str]:
    """Keep actual task receipts, with present and historical evidence separately dated."""
    lines: list[str] = []
    body = context.capabilities.minecraft
    if activity or life_changed:
        lines.extend(context.capabilities.body_status(life_changed=life_changed))
    elif body.active_work:
        lines.append("Minecraft work is running independently. Chat leaves it running.")
    lines.extend(task_lines(context, shown_request=message, include_observations=observations))
    if context.minecraft_history and context.minecraft_history.records:
        lines.append("Answer past progress from the dated results. Use the latest view for present "
                     "conditions. A return to the same place does not cancel earlier work.")
    return [spoken_result(line) for line in dict.fromkeys(lines)]


def usable_memory(item: EvidenceItem) -> bool:
    """Only factual lanes can supplement the selector's already condensed recollections."""
    return (item.lane in {"facts", "rules", "summaries"}
            and item.memory_kind not in {"internal_state", "interpretation", "speculation", "utterance"}
            and item.evidence_role not in {"internal_state", "interpretation", "companion_utterance", "user_report"})


def memory_terms(text: str) -> set[str]:
    """Include short topic words such as cat and bed in the retrieval prefilter."""
    from pm.memory.retrieval import distinctive_terms
    short = set(re.findall(r"\b\w{3}\b", text.casefold()))
    short.difference_update({"the", "and", "her", "him", "his", "you", "she", "for", "are", "was", "did",
                             "how", "why", "who", "can", "our", "had", "has", "not", "but", "its", "any"})
    return short.union(distinctive_terms(text))


def memory_limit(message: str) -> int:
    """Reserve more independent references for explicit requests for detail."""
    if re.search(r"\b(recap|everything|details|all the|list|remind me|summari[zs]e)\b", message.casefold()):
        return 6
    return 1
