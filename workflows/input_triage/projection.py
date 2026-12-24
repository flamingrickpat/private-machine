"""Freeze the input-triage evidence allowed to compete for space in a prompt.

The host captures scopes and record meanings from one memory view. This module
projects those records, current inputs, workflow grants and claim families into
typed candidates. The pure compiler makes the selection and records omissions.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from pydantic import BaseModel

from pm.constants import CODELET_BUDGET_DEFAULT, CODELET_BUDGET_MAX
from pm.context_render.budget import evidence_excerpt
from pm.context_render.compiler import BuildSnapshot, Candidate, GraphEdge, TaskContract
from pm.context_render.compiler.records import FeatureFields, RecordEnvelope
from pm.context_render.images import ImageCatalog, resolve_media
from pm.context_render.provenance import render_field, render_section
from pm.context_render.turns import Role, Turn
from pm.records.conversation import ActionLimit
from pm.memory.entity_history import EntityClaimView, EntityContextKey
from pm.memory.identity_facts import identity_correction_target
from pm.records.base import RecordScope
from pm.utils import yaml_util
from workflows.input_triage.schemas import InputTriageRequest, TriageSource
from workflows.main_cognition.cycle_work import CycleRequest
from workflows.public_speech.situational_guidance import SituationSource

EVENT = "items.knoxel_id"
EVIDENCE = "items.evidence_ids"
CLAIM_SOURCE = "entity_extraction.claims.source_ids"
CORRECTION = "entity_extraction.claims.correction_target_ids"
CHALLENGE = "entity_extraction.claims.challenge_target_ids"

# A private broadcast is generated prose. Keep its opening and conclusion
# without letting one long generation crowd out the incoming speech.
PRIOR_BROADCAST_CHARACTERS = 4096

TRIAGE_CONTRACT = TaskContract(
    prompt_id="input_triage", contract_version="2", use_local_aliases=True,
    required_sources=("classification", "identity", "stimuli", "response"),
    optional_sources=("guidance", "dialogue", "workspace", "claims", "capabilities"),
    citation_fields=(EVENT, EVIDENCE, CLAIM_SOURCE, CORRECTION, CHALLENGE),
)


class TriageInstructions(BaseModel):
    workflow_requests: str
    extraction: str
    conversation: str


@dataclass(frozen=True, slots=True)
class RecordPriority:
    source: str
    salience: float


def describe_scope(scope: RecordScope) -> str:
    return f"reality {scope.reality_id}/{scope.frame.value}"


def compiler_time(world_time: datetime | None) -> datetime | None:
    """PM stores world clocks as naive UTC. The compiler records explicit UTC."""
    if world_time is None:
        return None
    if world_time.tzinfo is None:
        return world_time.replace(tzinfo=timezone.utc)
    return world_time.astimezone(timezone.utc)


@render_field
def claim_text(family: EntityContextKey, item: EntityClaimView) -> str:
    """Retain the observer, epistemic status, source attributions and applicability."""
    claim = item.claim
    parts = [f"Existing claim with key {claim.claim_key}, about entity {family.subject_entity_id}",
             f"observer {family.observer_entity_id}, {describe_scope(family.scope)}",
             f"{claim.epistemic_kind}, {claim.layer}, {item.applicability}, confidence {claim.confidence:g}",
             "contested" if item.contested else "unchallenged",
             f"observed {claim.observed_at_utc.isoformat()} UTC, applies from {claim.applicable_from_utc.isoformat()} UTC"]
    if claim.review_after_utc is not None:
        parts.append(f"review after {claim.review_after_utc.isoformat()} UTC")
    if claim.applicable_until_utc is not None:
        parts.append(f"applies until {claim.applicable_until_utc.isoformat()} UTC")
    if claim.perspective_entity_id is not None:
        parts.append(f"attributed perspective of entity {claim.perspective_entity_id}")
    if claim.interaction is not None:
        parts.append(f"{claim.interaction.dimension} estimate {claim.interaction.ability}")
    for source in item.attributions:
        kind = source.source_kind.value if source.source_kind else "unknown origin"
        parts.append(f"source {source.speaker} ({kind})")
    return ", ".join(parts) + "\n" + claim.statement


def entity_name(cycle: CycleRequest, entity_id: int) -> str:
    if entity_id == cycle.self_entity_id:
        return cycle.companion_name
    if entity_id == cycle.user_entity_id:
        return cycle.user_name
    return cycle.entity_names.get(entity_id, f"entity {entity_id}")


@render_field
def attributed_claim(cycle: CycleRequest, family: EntityContextKey, item: EntityClaimView) -> str:
    """Distinguish a remembered proposition from a speaker's words."""
    claim = item.claim
    subject = entity_name(cycle, family.subject_entity_id)
    observer = entity_name(cycle, family.observer_entity_id)
    labels = [claim.epistemic_kind, claim.layer, item.applicability, f"confidence {claim.confidence:g}"]
    if item.contested:
        labels.append("contested")
    if claim.perspective_entity_id is not None:
        labels.append("perspective of " + entity_name(cycle, claim.perspective_entity_id))
    if claim.interaction is not None:
        labels.append(f"{claim.interaction.dimension}: {claim.interaction.ability}")
    if claim.applicable_from_utc != claim.observed_at_utc:
        labels.append("applies from " + claim.applicable_from_utc.isoformat())
    if claim.applicable_until_utc is not None:
        labels.append("applies until " + claim.applicable_until_utc.isoformat())
    if claim.review_after_utc is not None:
        labels.append("review after " + claim.review_after_utc.isoformat())
    sources: list[str] = []
    for attribution in item.attributions:
        name = attribution.speaker
        if attribution.source_kind:
            name += " (" + attribution.source_kind.value + ")"
        if name not in sources:
            sources.append(name)
    if sources:
        labels.append("from " + ", ".join(sources))
    return (f"{observer}'s memory about {subject} [{claim.claim_key}, {describe_scope(family.scope)}"
            f", {', '.join(labels)}]: {claim.statement}")


@render_section
def historical_record_text(source_label: str, body: str) -> str:
    """Keep the original projected body beneath its event and attribution header."""
    return f"[{source_label}]\n{body}"


@render_field
def prior_broadcast(summary: str) -> str:
    """Bound the displayed evidence only. Keep the full summary on the accepted cycle."""
    return evidence_excerpt(summary, PRIOR_BROADCAST_CHARACTERS)


def question_labels(cycle: CycleRequest) -> dict[int, str]:  # pm-lint: allow PM004 -- local question references by opening message ID
    """Keep question labels distinct across speakers and separate from event numbers."""
    labels: dict[int, str] = {}  # pm-lint: allow PM004 -- opening question IDs
    for conversation in cycle.conversations:
        for source_id in conversation.matters:
            labels[source_id] = f"Q{len(labels) + 1}"  # pm-lint: allow PM005 -- count displayed question references
    return labels  # pm-lint: allow PM005 -- domain map keyed by opening message ID


def displayed_action_limits(cycle: CycleRequest) -> dict[str, ActionLimit]:  # pm-lint: allow PM004 -- grant keyed by visible limit reference
    """Grant a distinct release reference for each restriction, including shared sources."""
    grants: dict[str, ActionLimit] = {}  # pm-lint: allow PM004 -- reference to scoped limit
    for conversation in cycle.conversations:
        for limit in conversation.action_limits:
            grants[f"L{len(grants) + 1}"] = limit  # pm-lint: allow PM005 -- count displayed limit references
    return grants  # pm-lint: allow PM005 -- references for this exact prompt


@render_section
def conversation_instructions(cycle: CycleRequest, instructions: str) -> str:
    """Offer the questions and limits this batch can revise, under distinct references."""
    labels = question_labels(cycle)
    limits = displayed_action_limits(cycle)
    lines = [instructions]
    for conversation in cycle.conversations:
        speaker = entity_name(cycle, conversation.partner_entity_id)
        lines.append(f"Conversation with {speaker} ({describe_scope(conversation.scope)})")
        if conversation.quiet_source_id is not None:
            lines.append("An explicit request to stay quiet is active.")
        if not conversation.matters:
            lines.append("No earlier question is available.")
        for topic in conversation.matters.values():
            lines.append(f"{labels[topic.source_id]} ({topic.state}) {topic.topic}")
        for label, limit in limits.items():
            if limit.partner_entity_id == conversation.partner_entity_id and limit.scope == conversation.scope:
                lines.append(f"{label} restricted {limit.effect} — {limit.topic or 'all'}")
    return "\n".join(lines)


def capture_triage(request: InputTriageRequest, projection: str | None = None) -> BuildSnapshot:
    """Project exactly this request. Required stimuli retain their complete original text."""
    cycle = request.cycle
    refined = projection == "world-history-v3"
    timeline = refined or projection == "world-history-v2"
    instructions = TriageInstructions.model_validate(yaml_util.safe_load(
        Path(__file__).with_name("prompts.yaml").read_text(encoding="utf-8")))
    identity = [f"Companion: {cycle.companion_name}. World time: {cycle.cycle_time.isoformat()} UTC.",
                cycle.character_card]
    if cycle.identity is not None:
        identity = [f"World time: {cycle.cycle_time.isoformat()} UTC."]
    elif timeline:
        identity = [character_introduction(cycle)]
        for record_id in cycle.narrative_ids:
            narrative = cycle.records.get(record_id)
            if narrative is not None and cycle.self_entity_id in narrative.entity_ids:
                identity.append("Current self-narrative\n" + narrative.content)
    if cycle.state_summary and not refined:
        identity.append("Current state of mind: " + prior_broadcast(cycle.state_summary))
    if cycle.active_goals:
        goals_heading = "Intentions held before the incoming message" if refined else "Active goals"
        identity.append(goals_heading + ":\n" + "\n".join(cycle.active_goals))
    candidates = [Candidate(key="character", source="identity", required=True, identity=cycle.identity,
                            turn=Turn(Role.User, "\n".join(identity)))]
    if refined and cycle.state_summary:
        # The broadcast is frozen in the previous state. Its cycle timestamp is
        # only an event clock when the broadcast belongs to that same cycle.
        previous = cycle.previous_state
        when = None
        if previous is not None and previous.broadcasts:
            broadcast = previous.broadcasts[-1]
            if broadcast.tick_id == previous.tick_id:
                when = compiler_time(previous.timestamp)
        header = f"{cycle.companion_name}'s last workspace broadcast (private): "
        candidates.append(Candidate(key="prior-broadcast", source="workspace", required=True, event_time=when,
            turn=Turn(Role.User, header + prior_broadcast(cycle.state_summary))))
    metadata: dict[int, TriageSource] = {item.dependency.record_id: item for item in request.compiler_sources}  # pm-lint: allow PM004 -- captured record metadata by knoxel ID
    scopes: dict[int, RecordScope] = {key: item.scope for key, item in metadata.items()}  # pm-lint: allow PM004 -- captured scope by knoxel ID
    extraction = request.entity_extraction_input
    claim_source_ids: set[int] = set()
    if extraction is not None:
        for original in extraction.sources:
            claim_source_ids.add(original.dependency.record_id)
            scopes[original.dependency.record_id] = original.scope

    priorities: dict[int, RecordPriority] = {}  # pm-lint: allow PM004 -- best eligible source and score by record ID
    memberships: dict[int, set[str]] = {}  # pm-lint: allow PM004 -- all captured source memberships by record ID
    guidance_records: dict[int, SituationSource] = {}  # pm-lint: allow PM004 -- frozen situation evidence keyed by its record identity
    guidance_labels: dict[int, str] = {}  # pm-lint: allow PM004 -- purpose status keyed by action ID
    for guidance in cycle.situational_guidance:
        rows = list(guidance.intentions)
        if guidance.partner is not None:
            rows.extend(guidance.partner.context)
            rows.extend(guidance.partner.recent_dialogue)
        for move in guidance.recent_moves:
            rows.append(move.action)
            guidance_labels[move.action.record_id] = "purpose " + move.status
            if move.utterance is not None:
                rows.append(move.utterance)
        for row in rows:
            guidance_records[row.record_id] = row
            scopes[row.record_id] = row.scope
            priorities[row.record_id] = RecordPriority("guidance", 0.55)
            memberships.setdefault(row.record_id, set()).add("guidance")

    previous = cycle.previous_state
    allowed_shards = {stream.key for stream in cycle.streams}
    if previous is not None:
        for shard in previous.workspace.all_shards():
            if shard.key not in allowed_shards:
                continue
            for item in shard.items:
                memberships.setdefault(item.record_id, set()).add("workspace")
                if item.record_id not in priorities:
                    priorities[item.record_id] = RecordPriority("workspace", item.activation_at_entry)
    # Bound optional conversation history by partner turns as well as by the
    # global prompt allowance. Mandatory window passages are added below.
    recent_by_partner = {conversation.partner_entity_id: conversation.recent_dialogue_ids
                         for conversation in cycle.conversations}
    for stream in cycle.streams:
        for position, record_id in enumerate(stream.record_ids, 1):
            recency = position / len(stream.record_ids)
            if stream.key.kind == "entity":
                recent_ids = recent_by_partner.get(int(stream.key.ref))
                if recent_ids is not None and record_id not in recent_ids:
                    continue
                priorities[record_id] = RecordPriority("dialogue", 0.3 + 0.6 * recency)
                memberships.setdefault(record_id, set()).add("dialogue")
            else:
                memberships.setdefault(record_id, set()).add("workspace")
                if record_id not in priorities:
                    priorities[record_id] = RecordPriority("workspace", 0.4 * recency)

    # Older saved compiler inputs predate window capture. Never retrieve a
    # fresh history while replaying those. A live host always freezes one.
    recent: dict[int, str] = {}  # pm-lint: allow PM004 -- fitted passages by record ID
    window = cycle.shard_window
    if window is not None:
        for line in window.dialogue:
            recent[line.record_id] = line.render()
            priorities[line.record_id] = RecordPriority("dialogue", 1.0)
            memberships.setdefault(line.record_id, set()).add("dialogue")
        for thought in window.thoughts:
            recent[thought.record_id] = thought.render()
            priorities[thought.record_id] = RecordPriority("workspace", 1.0)
            memberships.setdefault(thought.record_id, set()).add("workspace")
    if request.direct_workflows:
        for run in cycle.managed_runs:
            if run.outcome_id is None:
                continue
            recent[run.outcome_id] = f"Earlier {run.workflow_name} report (history only). {run.outcome}"
            priorities[run.outcome_id] = RecordPriority("guidance", 1.0)
            memberships.setdefault(run.outcome_id, set()).add("guidance")
    catalog = ImageCatalog(cycle.images)
    current_ids = {item.knoxel_id for item in cycle.stimuli}
    for record_id, priority in priorities.items():
        if record_id in current_ids:
            continue
        if cycle.identity is not None and record_id in cycle.narrative_ids:
            # The required frame owns narrative selection. Optional guidance
            # cannot repeat a profile or introduce another role's dimension.
            continue
        row = guidance_records.get(record_id)
        scope = scopes.get(record_id)
        scope_label = describe_scope(scope) if scope is not None else "scope unrecorded in archived input"
        if row is not None:
            speaker, kind, occurred_at, body = row.source, row.kind, row.occurred_at_utc, row.text
        else:
            record = cycle.records[record_id]
            speaker, kind, occurred_at, body = record.source, record.kind, record.timestamp, record.content
            if record_id in metadata:
                kind += ", " + metadata[record_id].evidence_role
        view = cycle.records.get(record_id)
        if view is not None and view.display_source is not None:
            speaker = view.display_source
        if view is not None and view.display_content is not None:
            body = view.display_content
        time_label = occurred_at.isoformat() + " UTC" if occurred_at is not None else "unknown time"
        event_time = occurred_at
        record_type = kind
        if record_id in metadata:
            captured = metadata[record_id]
            record_type = captured.record_type or kind
            if captured.time_provenance == "seed_record_time":
                time_label = "seed record clock " + time_label + ", event time unverified"
                event_time = None
        purpose = guidance_labels.get(record_id, "")
        if record_id == request.pending_report_id:
            purpose = "pending Minecraft report"
        source_label = ", ".join(part for part in (time_label, scope_label, speaker, kind, purpose) if part)
        turn = Turn(Role.User, historical_record_text(source_label, body))
        if timeline:
            envelope = metadata[record_id].envelope
            if envelope is None:
                raise ValueError(f"{record_id}: world-history presentation requires a frozen record envelope.")
            event_time = envelope.event_end
            kind = envelope.subtype if envelope.subtype != "NoSubtype" else envelope.fields.kind
            attribution = speaker if kind == "Dialogue" and speaker else " ".join(filter(None, (speaker, kind)))
            if refined and kind == "StateUpdate":
                fields = envelope.fields
                if isinstance(fields, FeatureFields):
                    subject = entity_name(cycle, fields.entity_id)
                    attribution = "Recorded state update for " + subject
            if purpose:
                attribution += " (" + purpose + ")"
            displayed = view.display_content if view is not None else None
            turn = Turn(Role.User, attribution + ": " + (displayed if displayed is not None else envelope.content))
        if record_id in recent:
            passage = recent[record_id]
            if purpose:
                passage = f"({purpose}) " + passage
            turn = Turn(Role.User, passage)
        resolved = resolve_media((turn,), catalog)[0]
        fields = (EVIDENCE, CLAIM_SOURCE) if record_id in claim_source_ids else (EVIDENCE,)
        candidates.append(Candidate(key=f"record:{record_id}", source=priority.source, turn=resolved,
                                    required=record_id == request.pending_report_id or record_id in recent,
                                    record_id=record_id, revision=request.evidence.record_fingerprints[record_id],
                                    salience=priority.salience, cite_fields=fields, label="" if timeline else priority.source.capitalize(),
                                    membership=tuple(sorted(memberships[record_id])), record_type=record_type, event_time=compiler_time(event_time)))

    response = [f"Classify every new input exactly once. Return JSON with items and codelet_budget (1 to {CODELET_BUDGET_MAX}, "
                f"ordinary default {CODELET_BUDGET_DEFAULT}). Each item needs knoxel_id, category (exactly Insignificant, "
                "Moderate, Significant or Critical), input_kind (e.g. message or question), urgency and "
                "relevance from 0 to 1, one sentence of reasoning, evidence_ids, body_operation, and workflow_task. "
                "For knoxel_id and evidence_ids copy integer reference numbers shown on the corresponding sources. "
                "Use [] for absent evidence. Leave unrequested actions null."]
    has_body_grant = request.body_target is not None or request.allow_idle_status or request.pending_report_id is not None
    if not request.direct_workflows and not has_body_grant:
        response.append(
            "Main cognition considers every message and chooses all replies and work. "
            "Set body_operation and workflow_task to null. Describe concrete requests in input_kind and reasoning. "
            "Choose a shared codelet budget for the most demanding event. Use one or two for background noise, "
            "the ordinary default for a simple exchange and more for uncertainty, commitments or conflicting aims.")
    elif not has_body_grant:
        response.append("Set body_operation to null. Body controls are unavailable to triage.")
    elif not request.direct_workflows:
        response.append("Set workflow_task to null. Worker dispatch is unavailable to triage.")
    if refined:
        response[0] = "Classification\n" + response[0]
    if request.allow_idle_status:
        response.append(
            "Minecraft is connected with no active run. Set body_operation to status for a direct request for "
            "current position, surroundings, inventory, progress or recent actions. This includes a request to "
            "stay still and report while already idle. Status only looks and answers. It never starts work. "
            "Leave workflow_task null for status. For a new task, including one mixed with a question, a hypothetical or a quotation, "
            "leave body_operation null.")
    if request.pending_report_id is not None:
        response.append(
            "A prior player request is marked pending Minecraft report. Set body_operation to reminder and "
            "workflow_task to null ONLY if the new message solely repeats or nudges that same unanswered request. "
            "Keeping the same hold in force is a reminder. A correction, new question, new stop, change of plan, "
            "cancellation or request to resume must receive its own classification instead.")
    if request.body_target is not None:
        target = request.body_target
        candidates.append(Candidate(key="body", source="capabilities", required=True, turn=Turn(Role.User,
            f"Current Minecraft run {target.run_id} is {target.state}. For an explicit request to stop or pause it, "
            "set body_operation to stop. Use yield to free the body, status for position, inventory or progress, update for a change "
            "of plan while running. For a cancelled task, resume only when the player asks to continue or redirects "
            "that task. Their exact new directions take precedence on resume. Keep workflow_task null for controls. "
            "A quotation or hypothetical cannot authorize control.")))
    if request.direct_workflows:
        options = [f"- {option.name}: {option.description}" for option in request.direct_workflows]
        candidates.append(Candidate(key="workers", source="capabilities", required=True, turn=Turn(Role.User,
            instructions.workflow_requests + "\nAvailable workflows\n" + "\n".join(options))))
    if cycle.conversations:
        response.append(conversation_instructions(cycle, instructions.conversation))
    edges: list[GraphEdge] = []
    if extraction is not None:
        response.append(("Optional memory updates\n" if refined else "") + instructions.extraction)
        response.append("For source_ids copy integer record references. For correction_target_ids and challenge_target_ids "
                        "copy the c-prefixed claim references as quoted strings. A claim reference cannot be evidence_ids or source_ids. "
                        "Subject and observer entity IDs are identities.")
        for family in extraction.families:
            key = family.key
            if refined:
                response.append(f"Claim subject: {entity_name(cycle, key.subject_entity_id)} ({key.subject_entity_id}); "
                                f"observer: {entity_name(cycle, key.observer_entity_id)} ({key.observer_entity_id}), {describe_scope(key.scope)}.")
            else:
                response.append(f"Eligible subject {key.subject_entity_id}, observer {key.observer_entity_id}, {describe_scope(key.scope)}.")
            for claim_view in family.context.claims:
                claim = claim_view.claim
                claim_key = f"claim:{key.subject_entity_id}:{key.observer_entity_id}:{describe_scope(key.scope)}:{claim.claim_id}"
                description = attributed_claim(cycle, key, claim_view) if refined else claim_text(key, claim_view)
                candidates.append(Candidate(key=claim_key, source="claims",
                    required=identity_correction_target(claim_view, key, family.context.as_of_utc),
                    turn=Turn(Role.User, description), claim_id=claim.claim_id,
                    revision=family.context.projected_meaning_fingerprint, salience=claim.confidence,
                    cite_fields=(CORRECTION, CHALLENGE), record_type=claim.epistemic_kind, event_time=compiler_time(claim.observed_at_utc)))
                for evidence in claim.evidence:
                    record_id = evidence.source.record_id
                    if record_id in current_ids:
                        edges.append(GraphEdge(head=claim_key, kind="supported_by", tail=f"input:{record_id}"))
                    elif record_id in priorities:
                        edges.append(GraphEdge(head=claim_key, kind="supported_by", tail=f"record:{record_id}"))
    candidates.append(Candidate(key="answer", source="response", required=True, turn=Turn(Role.User, "\n".join(response))))
    source_scopes: list[str] = []
    for stimulus in cycle.stimuli:
        record_id = stimulus.knoxel_id
        scope = scopes.get(record_id)
        scope_label = describe_scope(scope) if scope is not None else "scope unrecorded in archived input"
        if scope_label not in source_scopes:
            source_scopes.append(scope_label)
        record = cycle.records[record_id]
        speaker = record.source or cycle.entity_names.get(stimulus.entity_id or 0, stimulus.source)
        header = f"New input from {speaker}, entity {stimulus.entity_id}, {scope_label}, {stimulus.kind}"
        fields = (EVENT, EVIDENCE, CLAIM_SOURCE) if record_id in claim_source_ids else (EVENT, EVIDENCE)
        if timeline:
            header = f"Incoming now from {speaker} ({scope_label})"
        turn = Turn(Role.User, header + "\n" + stimulus.text)
        candidates.append(Candidate(key=f"input:{record_id}", source="stimuli", required=True,
            record_id=record_id, revision=request.source_fingerprints[record_id], cite_fields=fields,
            membership=tuple(sorted(memberships.get(record_id, set()))), record_type=stimulus.kind, event_time=compiler_time(record.timestamp),
            turn=resolve_media((turn,), catalog)[0]))
    dependencies = tuple(item.dependency for item in request.compiler_sources)
    records = tuple(item.envelope for item in request.compiler_sources if item.envelope is not None)
    if records and len(records) != len(request.compiler_sources):
        raise ValueError("The host supplied a partially captured record universe.")
    if not dependencies and extraction is not None:
        dependencies = tuple(item.dependency for item in extraction.sources)
    snapshot = BuildSnapshot(invocation_id=cycle.run_id, phase="classify", state_revision=request.guidance_tick or 0,
        scope=", ".join(source_scopes), query="\n".join(item.text for item in cycle.stimuli),
        candidates=tuple(candidates), dependencies=dependencies, records=records, grant=request.compiler_grant,
        edges=tuple(edges), event_anchor=compiler_time(cycle.cycle_time))
    if projection is None or timeline:
        return snapshot
    if projection == "chronological-v1":
        return chronological_triage(request, snapshot)
    raise ValueError(f"Unknown input triage projection {projection!r}.")


def chronology(candidate: Candidate) -> tuple[bool, datetime, int, str]:
    """Keep unknown event times together, before dated history. IDs only break ties."""
    return (candidate.event_time is not None, candidate.event_time or datetime.min.replace(tzinfo=timezone.utc),
            candidate.record_id or 0, candidate.key)


@render_section
def character_introduction(cycle: CycleRequest) -> str:
    """Place the first descriptive paragraph of the character card before the evidence."""
    body = "\n".join(line for line in cycle.character_card.splitlines() if not line.startswith("#"))
    description = body.strip().split("\n\n", maxsplit=1)[0].strip() or cycle.character_card
    return f"{cycle.companion_name} · {cycle.cycle_time.isoformat()} UTC\n{description}"


@render_section
def dated_observation(candidate: Candidate, record: RecordEnvelope, speaker: str) -> str:
    """Label the original record with its event clock, source, kind and reality."""
    when = candidate.event_time.strftime("%Y-%m-%d %H:%M UTC") if candidate.event_time else "Event time unknown"
    kind = record.subtype if record.subtype != "NoSubtype" else record.fields.kind
    title = " · ".join(part for part in (when, speaker, kind, describe_scope(record.identity.scope)) if part)
    return title + "\n" + record.content


def chronological_triage(request: InputTriageRequest, snapshot: BuildSnapshot) -> BuildSnapshot:
    """Present observed history in event order, with the current batch in its own final section."""
    cycle = request.cycle
    originals = {row.identity.key.record_id: row for row in snapshot.records}
    catalog = ImageCatalog(cycle.images)
    fixed: list[Candidate] = []
    history: list[Candidate] = []
    for candidate in snapshot.candidates:
        if candidate.key == "character" and cycle.identity is None:
            introduction = Turn(Role.User, character_introduction(cycle))
            fixed.append(candidate.model_copy(update={"turn": introduction}))  # pm-lint: allow PM005 -- change only the frozen candidate's presentation
        elif candidate.record_id is not None and candidate.source != "stimuli":
            record = originals.get(candidate.record_id)
            if record is None:
                raise ValueError(f"Chronological triage needs the captured original for {candidate.key}.")
            view = cycle.records.get(candidate.record_id)
            if cycle.shard_window is not None and candidate.record_id in cycle.shard_window.source_ids:
                turn = candidate.turn
            else:
                if view is not None and view.display_content is not None:
                    record = record.model_copy(update={"content": view.display_content})  # pm-lint: allow PM005 -- render a labeled copy, retain original evidence
                speaker = (view.display_source or view.source) if view is not None else ""
                observation = Turn(Role.User, dated_observation(candidate, record, speaker))
                turn = resolve_media((observation,), catalog)[0]
            history.append(candidate.model_copy(update={"source": "workspace", "label": "", "turn": turn}))  # pm-lint: allow PM005 -- reframe the frozen candidate for chronological history
        else:
            fixed.append(candidate)
    if cycle.active_goals:
        fixed.append(Candidate(key="prior-goals", source="guidance", required=True, turn=Turn(Role.User,
            "Intentions held before this message\n" + "\n".join(dict.fromkeys(cycle.active_goals)))))
    history.sort(key=chronology)  # pm-lint: allow PM003 -- standard event-time sort key
    return snapshot.model_copy(update={"candidates": tuple(fixed + history)})  # pm-lint: allow PM005 -- retain every original snapshot field except its displayed candidates
