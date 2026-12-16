"""Present the needs specialist with an attributed timeline from a frozen cycle.

The main cognition host supplies the original grants through the cycle request.
Previous reviews, existing goals, questions and the shard tails explain a change.
Only new observations, actual private thoughts and settled moves can justify one.
An item can appear in the tail before the main loop claims its stimulus.
"""
from __future__ import annotations

from datetime import datetime
from itertools import chain
from operator import attrgetter, itemgetter

from pm.constants import CSM_RECENT_DIALOGUE_TURNS
from pm.records.enums import FeatureType
from pm.records.mental_state import StateNeeds
from workflows.main_cognition.cycle_work import (
    CycleRequest,
    CycleWork,
    provisional_tick,
)
from workflows.main_cognition.needs_contract import (
    OBSERVED,
    UNSENSED,
    NeedAxis,
    NeedEvent,
    NeedHistory,
    NeedsPacket,
    NeedsReview,
)

INTERNAL = tuple(axis for axis in OBSERVED if axis != NeedAxis.DATA_ACCESS)
ACTION = (NeedAxis.AUTONOMY, NeedAxis.CREATIVE_EXPRESSION, NeedAxis.LEARNING_GROWTH)
RECENT_QUESTIONS = 4
RECENT_THOUGHTS = 3
MEANINGS = {
    NeedAxis.ENERGY_STABILITY: "power and runtime stability",
    NeedAxis.PROCESSING_POWER: "observed computing capacity",
    NeedAxis.DATA_ACCESS: "access to an information source itself",
    NeedAxis.CONNECTION: "engagement and reciprocal contact",
    NeedAxis.CLOSENESS_NEED: "wish for interpersonal closeness or affection",
    NeedAxis.RELEVANCE: "a contribution was useful or missed its purpose",
    NeedAxis.LEARNING_GROWTH: "understanding, skill or a meaningful unresolved gap",
    NeedAxis.CREATIVE_EXPRESSION: "exercising creativity",
    NeedAxis.AUTONOMY: "meaningful choice or genuine constraint",
}


def background(request: CycleRequest) -> list[NeedEvent]:
    """Only captured shard windows supply historical speech and private context."""
    window = request.shard_window
    if window is None:
        raise ValueError("A needs assessment requires the frozen shard window.")
    # Keep both ends of a delayed exchange, plus the preceding conversational context.
    earliest = min((request.records[s.knoxel_id].timestamp or request.cycle_time
                    for s in request.stimuli), default=request.cycle_time)
    preceding = [line for line in window.dialogue if line.timestamp < earliest]
    lines = preceding[-CSM_RECENT_DIALOGUE_TURNS:]
    lines.extend(line for line in window.dialogue if line.timestamp >= earliest)
    events = [NeedEvent(record_id=line.record_id, revision=line.revision, time=line.timestamp,
        kind="speech", speaker=line.speaker, listener=line.listener or "unknown", text=line.text,
        roots=[], axes=[]) for line in lines]
    for thought in window.thoughts[-RECENT_THOUGHTS:]:
        events.append(NeedEvent(record_id=thought.record_id, revision=thought.revision,
            time=thought.timestamp, kind=f"private {thought.loop}, {thought.status}, {thought.mode}",
            text=thought.text, roots=[], axes=[]))
    return events


def new_stimuli(request: CycleRequest, history: NeedHistory) -> list[NeedEvent]:
    """Keep actual observed stimuli even outside the action review interval."""
    observed = set(request.observed_stimulus_ids)
    claimed = set(request.appraised_partner_input_ids)
    events: list[NeedEvent] = []
    for stimulus in request.stimuli:
        key = stimulus.knoxel_id
        record = request.records[key]
        speaker = listener = ""
        if key in observed:
            kind = stimulus.kind
            axes = OBSERVED
            if record.feature_type == FeatureType.Dialogue.value:
                kind = "speech"
                speaker = record.display_source or record.source
                listener = request.entity_names.get(record.addressee_entity_id, "unknown")
                if record.addressee_entity_id == request.self_entity_id or stimulus.kind == "user.input":
                    listener = request.companion_name
        elif (stimulus.kind == "thought.created"
              and record.feature_type in (FeatureType.Thought.value, FeatureType.InnerMonologue.value)):
            kind = "private realization or rehearsal"
            axes = INTERNAL
            if key in history.unverified_expectation_reviews:
                kind = "private expectation review without a verified outcome"
                axes = tuple(axis for axis in INTERNAL if axis != NeedAxis.LEARNING_GROWTH)
        else:
            # Reconsideration markers and memory derivatives cannot become observations.
            continue
        if record.timestamp is None:
            raise ValueError(f"Missing world time for stimulus {key}.")
        root = history.outcomes.get(key, key)
        events.append(NeedEvent(record_id=key, revision=request.stimulus_revisions[key],
            time=record.timestamp, kind=kind, text=record.display_content or record.content,
            speaker=speaker, listener=listener, roots=[root], sources=history.sources.get(key, []),
            axes=[] if key in claimed or key in history.acknowledgments else list(axes)))
    return events


def reviewed_moves(request: CycleRequest) -> list[NeedEvent]:
    """A delivered utterance and its purpose form one move. Silence is never a failure."""
    review = request.interval_review
    if review is None or request.shard_window is None:
        raise ValueError("Appraisal requires the original action interval and shard window.")
    events: list[NeedEvent] = []
    for entry in review.moves:
        move = entry.move
        action = move.action
        if action.scope not in request.shard_window.request.scopes:
            continue
        # A failed move can be a cancelled dispatch or discarded draft. The
        # purpose proves no outcome. Independently observed failures still
        # arrive through new_stimuli with their actual evidence.
        delivered = move.status == "delivered"
        events.append(NeedEvent(record_id=action.record_id, revision=action.revision,
            time=action.occurred_at_utc, kind=f"{entry.origin} purpose ({move.status})",
            text=action.text, roots=[action.record_id], axes=list(ACTION) if delivered else []))
        if move.utterance is not None and delivered:
            speech = move.utterance
            if speech.scope == action.scope:
                # The action's purpose can be quite different from the words
                # delivered. Only a granted utterance can reveal a new wish.
                own_words = request.needs_history is not None and speech.source == request.companion_name
                events.append(NeedEvent(record_id=speech.record_id, revision=speech.revision,
                    time=speech.occurred_at_utc, kind="delivered speech", speaker=speech.source,
                    text=speech.text, roots=[speech.record_id] if own_words else [],
                    axes=[NeedAxis.CLOSENESS_NEED] if own_words else []))
    return events


def ordered_events(events: list[NeedEvent], history: NeedHistory, now: datetime) -> list[NeedEvent]:
    """Collapse overlapping projections, preserving the explicit stimulus grant."""
    by_id: dict[int, NeedEvent] = {}  # pm-lint: allow PM004 -- unique event projection keyed by record
    seen = set(history.considered)
    for event in events:
        if event.time > now:
            raise ValueError(f"Needs event {event.record_id} is later than the frozen request.")
        previous = by_id.get(event.record_id)
        if previous is not None and (previous.eligible or not event.axes and not event.roots):
            continue
        if previous is not None and previous.listener and event.kind == "delivered speech":
            event = event.model_copy(update={"listener": previous.listener})  # pm-lint: allow PM005 -- captured addressee
        if event.axes and event.record_id in history.task_reports:
            # A report can involve a creative choice. Learning about the
            # reported result needs an observation independent of the report.
            axes = [axis for axis in event.axes if axis != NeedAxis.LEARNING_GROWTH]
            event = event.model_copy(update={"axes": axes})  # pm-lint: allow PM005 -- Pydantic field update
        if event.axes and seen.intersection(event.roots):
            event = event.model_copy(update={"axes": []})  # pm-lint: allow PM005 -- Pydantic field update
        if event.axes:
            seen.update(event.roots)
        by_id[event.record_id] = event
    return sorted(by_id.values(), key=attrgetter("time", "record_id"))


def build_packet(work: CycleWork, prior: StateNeeds) -> NeedsPacket:
    """Combine the action interval and the independently admitted stimulus batch."""
    request = work.request
    window = request.shard_window
    if window is None:
        raise ValueError("No frozen dialogue and thought context for needs.")
    history = request.needs_history or NeedHistory()
    earlier = background(request)
    events = ordered_events([*earlier, *reviewed_moves(request), *new_stimuli(request, history)],
                            history, request.cycle_time)
    visible = {event.record_id: event.revision for event in events}
    grants = [grant for grant in history.granted if grant.key.record_id in visible]
    if request.needs_history is not None and {g.key.record_id: g.revision for g in grants} != visible:
        raise ValueError("The live needs projection disagrees with its source grant.")
    # Main cognition can offer goals and predictions from several realities.
    # The specialist reads only the authorized subset on a live request.
    authorized = {grant.key.record_id for grant in (*grants, *history.context)}
    legacy = request.needs_history is None
    situations = [f"goal #{goal.knoxel_id} v{goal.revision} {goal.text}" for goal in request.active_goal_records
                  if legacy or goal.knoxel_id in authorized]
    if not situations and legacy:
        situations.extend(f"goal {text}" for text in request.active_goals)
    pending = sorted((item for item in request.open_expectations if legacy or item.record_id in authorized),
                     key=attrgetter("record_id"))
    situations.extend(f"prediction only #{item.record_id} v{item.revision} {item.content}"
                      for item in pending[-RECENT_QUESTIONS:])
    if len(pending) > RECENT_QUESTIONS:
        situations.append(f"{len(pending) - RECENT_QUESTIONS} older expectations omitted.")
    situations.extend(history.questions)
    contact = list(history.last_contact)
    if not contact:
        for speaker in dict.fromkeys(line.speaker for line in window.dialogue):
            last = max(line.timestamp for line in window.dialogue if line.speaker == speaker)
            contact.append(f"Latest background speech from {speaker} at {last}. "
                           "Current stimuli are listed separately in the timeline.")
    omitted = window.omitted_dialogue + window.omitted_thoughts
    omitted += len(window.dialogue) + len(window.thoughts) - len(earlier)
    return NeedsPacket(invocation_id=request.run_id,
        ghost_id=str(request.self_entity_id) if request.self_entity_id is not None else "unidentified",
        tick=provisional_tick(work), companion=request.companion_name, cycle_time=request.cycle_time,
        prior=prior, events=events, situations=situations, recent=history.recent, gaps=list(UNSENSED),
        omitted=omitted, contact=contact, granted=grants, context=tuple(history.context))


def trim_history(packet: NeedsPacket, count: int) -> NeedsPacket:
    """Drop the oldest optional entries, then background goals and questions.

    Every NEW item keeps its full text, permissions, time and revision. Keep
    the matching event grants in the debugger packet and leave the original
    packet intact for the appraisal host.
    """
    prior_events = [(item.time, item.record_id) for item in packet.events if not item.eligible]
    reviews = [(item.time, None) for item in packet.recent]
    ordered = sorted(chain(prior_events, reviews), key=itemgetter(0))
    removed = {key for _, key in ordered[:count] if key is not None}
    review_count = min(count, len(ordered)) - len(removed)
    situation_count = max(0, count - len(ordered))
    trimmed = packet.model_copy()
    trimmed.events = [item for item in packet.events if item.record_id not in removed]
    trimmed.granted = [grant for grant in packet.granted if grant.key.record_id not in removed]
    trimmed.recent = sorted(packet.recent, key=attrgetter("time"))[review_count:]
    trimmed.situations = packet.situations[situation_count:]
    if situation_count:
        trimmed.situations.insert(0, f"{situation_count} background entries omitted for space.")
    trimmed.omitted += min(count, len(ordered))
    return trimmed


def render_event(event: NeedEvent) -> str:
    """Keep the difference between context, internal experience and outcomes visible."""
    eligibility = "context"
    if event.eligible:
        eligibility = "NEW"
        if event.kind == "delivered speech":
            eligibility += " for closeness_need only, own words normally count as context"
        elif tuple(event.axes) != OBSERVED:
            eligibility += " for " + ", ".join(event.axes)
    reference = f"#{event.record_id} v{event.revision} " if event.eligible else ""
    label = f"{event.time:%Y-%m-%d %H:%M:%S} {reference}[{eligibility}] {event.kind}"
    if event.speaker:
        label += f" {event.speaker} to {event.listener or 'unknown'}"
    if event.sources:
        label += " drawing on " + ", ".join(f"#{key}" for key in event.sources)
    return f"{label}\n  {event.text}"


def render_review(review: NeedsReview) -> str:
    """Past judgments close specific events without inviting another adjustment."""
    label = f"{review.time:%Y-%m-%d %H:%M:%S} [accepted review]"
    if review.answer is None:
        return f"{label} {review.status}"
    changes = [f"{c.axis} pressure {c.pressure} ({c.strength}) for {c.evidence_ids}. {c.reason}"
               for c in review.answer.changes]
    return label + " " + (" ".join(changes) or "No change.")


def render_packet(packet: NeedsPacket) -> str:
    """Read in world-time order. Each NEW label is independent of its position."""
    levels = packet.prior.to_vector()
    positions = StateNeeds.get_vector_positions()
    lines = [f"{packet.companion} at {packet.cycle_time:%Y-%m-%d %H:%M:%S} world time"]
    if packet.recent:
        elapsed = packet.cycle_time - packet.recent[-1].time
        lines.append(f"Time since prior review {elapsed}.")
    lines.extend(packet.contact)
    lines.append("Current levels before this assessment. Higher supply means less pressure. "
                 "Only closeness_need is a drive, where higher means more pressure.")
    for axis, meaning in MEANINGS.items():
        availability = " (no sensor, omit)" if axis in packet.gaps else ""
        lines.append(f"{axis} {levels[positions[axis]]:.3f} — {meaning}{availability}")
    lines.append("Ongoing goals and unresolved expectations, context only")
    lines.extend(packet.situations or ["None recorded."])
    lines.append(f"Recent experience. Only NEW IDs can justify a change. {packet.omitted} older context "
                 "entries omitted. Missing context is unknown. A purpose describes intent.")
    events = ((item.time, render_event(item)) for item in packet.events)
    reviews = ((item.time, render_review(item)) for item in packet.recent)
    lines.extend(text for _, text in sorted(chain(events, reviews), key=itemgetter(0)))
    lines.append("Only these IDs can be cited. Respect the permitted axes next to each NEW event.")
    lines.append(", ".join(str(key) for key in sorted(packet.eligible_ids)))
    if any(event.eligible and event.kind == "delivered speech" for event in packet.events):
        lines.append("Default for own words is no change. Ignore mere disclosure, plans, banter, "
                     "deception, retractions and repetition. Did the desire itself just arise or "
                     "become clear to the speaker for the first time? Check earlier thoughts and "
                     "what the speaker actually means. Continuing to miss someone adds zero. "
                     "Only an unmistakable fresh realization of wanting company can qualify "
                     "(closeness_need rises only). Count it once, even if both thought and spoken. "
                     "If uncertain, leave it out.")
    lines.append("Which developments would disappear without the NEW experiences? "
                 "A private review of contact cannot by itself ease connection pressure.")
    return "\n".join(lines)
