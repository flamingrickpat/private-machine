"""Resolve field-specific prompt references to the original triage record IDs.

The model sees small local numbers for evidence and opaque claim references.
Entity identities remain domain identities. Only the displayed field grants may
convert a response reference to durable memory. No prose is searched for IDs.
"""

from __future__ import annotations

from dataclasses import dataclass

from pm.context_render.compiler import BuiltPrompt, Detail
from pm.context_render.turns import Text
from pm.llm.structured import ModelFormatError
from pm.records.base import RecordScope
from pm.records.conversation import ActionLimit, ConversationChange, ConversationContext
from workflows.entity_context.schemas import EntityClaimDraft
from workflows.input_triage.projection import (
    CHALLENGE, CLAIM_SOURCE, CORRECTION, EVENT, EVIDENCE, displayed_action_limits, question_labels,
)
from workflows.input_triage.schemas import InputClassification, InputTriageCheck, InputTriageRequest
from workflows.main_cognition.schemas import TriageItem, TriageResult


@dataclass(frozen=True, slots=True)
class TriageReferences:
    event_ids: dict[int, int]  # pm-lint: allow PM004 -- current-event record ID by model-facing reference
    evidence_ids: dict[int, int]  # pm-lint: allow PM004 -- evidence record ID by model-facing reference
    claim_source_ids: dict[int, int]  # pm-lint: allow PM004 -- claim-evidence record ID by model-facing reference
    correction_ids: dict[str, str]  # pm-lint: allow PM004 -- correction target claim ID by model-facing reference
    challenge_ids: dict[str, str]  # pm-lint: allow PM004 -- challenge target claim ID by model-facing reference
    event_parts: dict[int, list[str]]  # pm-lint: allow PM004 -- displayed event text parts by local event alias
    claim_parts: dict[int, list[str]]  # pm-lint: allow PM004 -- displayed claim-source text parts by durable record ID

    @classmethod
    def from_prompt(cls, request: InputTriageRequest, prompt: BuiltPrompt) -> TriageReferences:
        grants = prompt.citations
        events = {int(entry.display): entry.record_id for entry in grants.targets(EVENT) if entry.record_id is not None}
        evidence = {int(entry.display): entry.record_id for entry in grants.targets(EVIDENCE) if entry.record_id is not None}
        sources: dict[int, int] = {}  # pm-lint: allow PM004 -- record IDs by local reference
        corrections: dict[str, str] = {}  # pm-lint: allow PM004 -- correction claim IDs by local reference
        challenges: dict[str, str] = {}  # pm-lint: allow PM004 -- challenge claim IDs by local reference
        if request.entity_extraction_input is not None:
            sources = {int(entry.display): entry.record_id for entry in grants.targets(CLAIM_SOURCE) if entry.record_id is not None}
            corrections = {entry.display: entry.claim_id for entry in grants.targets(CORRECTION) if entry.claim_id is not None}
            challenges = {entry.display: entry.claim_id for entry in grants.targets(CHALLENGE) if entry.claim_id is not None}
        event_keys = {entry.key: int(entry.display) for entry in grants.targets(EVENT)}
        claim_keys: set[str] = {entry.key for entry in grants.targets(CLAIM_SOURCE)} if request.entity_extraction_input is not None else set()
        decisions = {row.key: row for row in prompt.decisions}
        event_parts: dict[int, list[str]] = {}  # pm-lint: allow PM004 -- separately granted text spans by event alias
        claim_parts: dict[int, list[str]] = {}  # pm-lint: allow PM004 -- separately granted text spans by source record ID
        for item in prompt.semantic.occurrences:
            if item.key not in event_keys and item.key not in claim_keys:
                continue
            decision = decisions[item.key]
            if not decision.included or decision.detail is None or item.record_id is None:
                raise ValueError(f"{item.key}: a triage quotation grant requires a displayed record.")
            if decision.detail is Detail.Full:
                if any(view.detail is Detail.Full for view in item.views):
                    raise ValueError(f"{item.key}: ambiguous full representation for quotation validation.")
                shown = item.turn
            else:
                views = [view for view in item.views if view.detail == decision.detail
                         and set(item.protected_fields).issubset(view.preserved_fields)]
                if len(views) != 1:
                    raise ValueError(f"{item.key}: expected one displayed {decision.detail.value} representation.")
                shown = views[0].turn
            parts = [part.text for part in shown.content.parts if isinstance(part, Text)]
            if item.key in event_keys:
                event_parts.setdefault(event_keys[item.key], []).extend(parts)
            if item.key in claim_keys:
                claim_parts.setdefault(item.record_id, []).extend(parts)
        return cls(events, evidence, sources, corrections, challenges, event_parts, claim_parts)  # pm-lint: allow PM005 -- field-specific maps keyed by display reference or record ID

    def validation(self, request: InputTriageRequest) -> InputTriageCheck:
        originals = {item.knoxel_id: item.text for item in request.cycle.stimuli}
        required_ids = tuple(originals.keys())
        if set(self.event_ids.values()) != set(required_ids):
            raise ValueError(f"Required stimuli {required_ids} differ from displayed events {tuple(self.event_ids.values())}.")
        scopes = {item.dependency.record_id: item.scope for item in request.compiler_sources}
        if request.entity_extraction_input is not None:
            for source in request.entity_extraction_input.sources:
                scopes[source.dependency.record_id] = source.scope
        wire_scopes: dict[int, RecordScope] = {}  # pm-lint: allow PM004 -- actual captured scope by local reference
        for alias, record_id in self.evidence_ids.items():
            if record_id in scopes:
                wire_scopes[alias] = scopes[record_id]
        shown_inputs = {alias: "\n".join(parts) for alias, parts in self.event_parts.items()}
        original_inputs = {alias: originals[record_id] for alias, record_id in self.event_ids.items()}
        events = {item.knoxel_id: item for item in request.cycle.stimuli}
        conversations: dict[int, ConversationContext] = {}  # pm-lint: allow PM004 -- visible conversation for each current input
        partner_lines: dict[int, frozenset[int]] = {}  # pm-lint: allow PM004 -- permitted evidence aliases by event
        for alias, record_id in self.event_ids.items():
            event = events[record_id]
            for conversation in request.cycle.conversations:
                if event.entity_id == conversation.partner_entity_id and event.scope == conversation.scope:
                    conversations[alias] = conversation
                    prior: set[int] = set()
                    for key in conversation.recent_dialogue_ids:
                        if key == record_id:
                            break
                        source = request.cycle.records.get(key)
                        if source is not None and source.source == request.cycle.entity_names[conversation.partner_entity_id]:
                            prior.add(key)
                    partner_lines[alias] = frozenset(ref for ref, key in self.evidence_ids.items() if key in prior)
        questions = {label: key for key, label in question_labels(request.cycle).items()}
        return InputTriageCheck(stimulus_ids=tuple(self.event_ids), shown_evidence_ids=frozenset(self.evidence_ids),
            conversations=conversations, question_ids=questions,  # pm-lint: allow PM005 -- captured alias grants
            limit_targets=displayed_action_limits(request.cycle), partner_lines=partner_lines,  # pm-lint: allow PM005 -- scoped grant
            workflow_task_names=frozenset(option.name for option in request.direct_workflows),
            classify_body_operation=request.body_target is not None,
            allow_idle_status=request.allow_idle_status,
            allow_report_reminder=request.pending_report_id is not None and len(request.cycle.stimuli) == 1
                                  and request.pending_report_id in self.evidence_ids.values(),
            shown_inputs=shown_inputs, original_inputs=original_inputs, shown_input_parts=self.event_parts, record_scopes=wire_scopes)  # pm-lint: allow PM005 -- validator maps keyed by local reference

    def resolve_conversation(self, result: InputClassification, check: InputTriageCheck,
                             request: InputTriageRequest) -> tuple[ConversationChange, ...]:
        """Restore original message identities in source order, regardless of model output order."""
        items = {item.knoxel_id: item for item in result.items}
        aliases = {record_id: alias for alias, record_id in self.event_ids.items()}
        changes: list[ConversationChange] = []
        for event in request.cycle.stimuli:
            alias = aliases[event.knoxel_id]
            for draft in result.conversation_changes:
                if draft.knoxel_id != alias:
                    continue
                context = check.conversations[alias]
                target: int | None = None
                if draft.action == "open":
                    target = event.knoxel_id
                elif draft.target is not None:
                    target = check.question_ids[draft.target]
                evidence: list[int] = []
                # The classifier can cite its own private thoughts for appraisal.
                # A reminder about the speaker's question uses only their speech.
                for reference in items[alias].evidence_ids:
                    source_id = self.evidence_ids[reference]
                    source = request.cycle.records.get(source_id)
                    if (source is not None and source_id in context.recent_dialogue_ids
                            and source_id not in aliases and source.source == request.cycle.entity_names[context.partner_entity_id]):
                        evidence.append(source_id)
                changes.append(ConversationChange(partner_entity_id=context.partner_entity_id,
                    scope=context.scope, source_id=event.knoxel_id, action=draft.action, matter_id=target,
                    topic=draft.topic or "", weight=items[alias].relevance, evidence_ids=tuple(evidence)))
        return tuple(changes)

    def resolve_action_limits(self, result: InputClassification, check: InputTriageCheck,
                              request: InputTriageRequest) -> tuple[ActionLimit, ...]:
        """Bind validated instructions to sources in intake order. Releases copy their exact target."""
        aliases = {record_id: alias for alias, record_id in self.event_ids.items()}
        changes: list[ActionLimit] = []
        for event in request.cycle.stimuli:
            alias = aliases[event.knoxel_id]
            for draft in result.action_limits:
                if draft.knoxel_id != alias:
                    continue
                context = check.conversations[alias]
                prior = check.limit_targets[draft.release] if draft.release is not None else None
                evidence = () if prior else tuple(dict.fromkeys(self.evidence_ids[ref] for ref in draft.evidence_ids))
                changes.append(ActionLimit(partner_entity_id=context.partner_entity_id, scope=context.scope,
                    source_id=event.knoxel_id, quote=draft.quote, effect=draft.effect,
                    topic=prior.topic if prior else draft.topic, evidence_ids=evidence,
                    release_source_id=prior.source_id if prior else None))
        return tuple(changes)

    def resolve_items(self, result: TriageResult) -> TriageResult:
        """Restore evidence IDs and fence older work even when a refusal sounded casual."""
        restricted: set[int] = set()
        if isinstance(result, InputClassification):
            restricted.update(change.knoxel_id for change in result.action_limits if change.release is None)
        items: list[TriageItem] = []
        for wire in result.items:
            native = wire.model_copy()
            if wire.knoxel_id in restricted:
                native.category = "Critical"
                native.workflow_task = None
                if native.body_operation not in ("stop", "yield"):
                    native.body_operation = None
            native.knoxel_id = self.event_ids[wire.knoxel_id]
            native.evidence_ids = [self.evidence_ids[alias] for alias in wire.evidence_ids]
            items.append(native)
        return TriageResult(items=items, codelet_budget=result.codelet_budget)

    def resolve_claim(self, proposed: EntityClaimDraft) -> EntityClaimDraft:
        """Keep a model-proposed claim only if each typed reference is authorized."""
        try:
            claim = proposed.model_copy()
            claim.source_ids = [self.claim_source_ids[alias] for alias in proposed.source_ids]
            claim.correction_target_ids = [self.correction_ids[alias] for alias in proposed.correction_target_ids]
            claim.challenge_target_ids = [self.challenge_ids[alias] for alias in proposed.challenge_target_ids]
        except KeyError as error:
            raise ModelFormatError(f"Claim {proposed.claim_key} used unauthorized reference {error.args[0]!r}.") from error
        return claim
