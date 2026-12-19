"""Compile and assess one frozen needs timeline during main appraisal.

The main cycle owns the evidence, clock, and eventual sample. The editable
mechanism can change the interpretation. All new evidence and citation rules
are mandatory. Older context fits around them before the packet is frozen.
See :mod:`workflows.main_cognition.host` for ownership of the accepted cycle.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Self

from pm_workflows.python_role import RoleContext
from pydantic import ValidationInfo, model_validator

from pm.context_render.budget import RequiredContextTooLarge
from pm.context_render.compiler import (
    BuildSnapshot,
    BuiltPrompt,
    Candidate,
    Plan,
    PromptInputs,
    ResolvedSpec,
    TaskContract,
)
from pm.context_render.compiler.records import CommittedRecordKey, ReadGrant
from pm.context_render.turns import Role, Turn
from pm.llm.generation import GenerationSettings, ResponseFormat
from pm.llm.prompt_compiler import CompilerRuntime
from workflows.main_cognition.needs_contract import (
    NeedsAnswer,
    NeedsPacket,
    validate_answer,
)
from workflows.main_cognition.needs_evidence import render_packet, trim_history
from workflows.main_cognition.phases.selection_input import cycle_compiler

NEEDS_SPEC = Path(__file__).with_name("needs_appraisal.yaml")
NEEDS_TASK = TaskContract(
    prompt_id="needs_appraisal", contract_version="1",
    required_sources=("experience", "answer"), optional_sources=(), citation_fields=(),
)
NEEDS_GENERATION = GenerationSettings(response_format=ResponseFormat(type="json_object"))

ANSWER_RULES = """Return one JSON object. Use {"changes":[]} when no need changed.
Include at most one net change per axis. Use pressure "rises" or "eases" and strength
"small", "clear" or "major". Name the development in one short reason. Cite the
newly eligible record IDs supporting that change. Never copy an example ID.
Illustrative format for a change, using a fictitious ID:
{"changes":[{"axis":"learning_growth","pressure":"eases","strength":"clear","evidence_ids":[321],"reason":"A new explanation resolved the question about the unfamiliar work."}]}"""


class GroundedNeedsAnswer(NeedsAnswer):
    """Raise a repairable validation error on unsupported claims before accepting the model output."""

    @model_validator(mode="after")
    def check_evidence(self, info: ValidationInfo) -> Self:
        """Check each citation and axis using the packet displayed by this particular build."""
        if not isinstance(info.context, NeedsPacket):
            raise TypeError("A needs judgment requires its frozen appraisal packet.")
        validate_answer(info.context, self)
        return self


@dataclass(frozen=True, slots=True)
class NeedsReading:
    """One validated judgment with the root debugger build and number of model samples."""

    prompt: BuiltPrompt
    answer: NeedsAnswer
    samples: int


def needs_snapshot(packet: NeedsPacket, *, captured: BuildSnapshot | None = None) -> BuildSnapshot:
    """Grant only the displayed revisions. Historical projections keep their exact prose.

    The debugger and optimizer supply a snapshot verified by TraceStore. The
    packet digest, grant, event anchor and fixed answer rules must still match.
    """
    displayed = {event.record_id: event.revision for event in packet.events}
    if len(displayed) != len(packet.events):  # pm-lint: allow PM005 -- cardinality of the knoxel revision map
        raise ValueError("A needs timeline may display each record only once.")
    for grant in packet.granted:
        if not isinstance(grant.key, CommittedRecordKey) or grant.key.ghost_id != packet.ghost_id:
            raise ValueError("The needs grant references an uncommitted record or another companion.")
        if displayed.get(grant.key.record_id) != grant.revision:
            raise ValueError("The needs grant references a record revision outside this timeline.")
    for grant in packet.context:
        if not isinstance(grant.key, CommittedRecordKey) or grant.key.ghost_id != packet.ghost_id:
            raise ValueError("Uncommitted background record or wrong companion.")
        if grant.key.record_id in displayed:
            raise ValueError("A needs source cannot appear as both an event and a background grant.")
        displayed[grant.key.record_id] = grant.revision
    revision = sha256(packet.model_dump_json().encode("utf-8")).hexdigest()  # pm-lint: allow PM007 -- packet identity
    if captured is not None and not captured.candidates:
        raise ValueError("The archived needs build has no timeline.")
    text = render_packet(packet) if captured is None else captured.candidates[0].turn.content.text
    timeline = Candidate(
        key="experience", source="experience", required=True, revision=revision,
        turn=Turn(Role.User, text),
    )
    rules = Candidate(key="answer", source="answer", required=True, turn=Turn(Role.User, ANSWER_RULES))
    snapshot = BuildSnapshot(
        invocation_id=packet.invocation_id, phase="appraise", state_revision=packet.tick,
        scope="Private needs appraisal", event_anchor=packet.cycle_time, candidates=(timeline, rules),
        grant=ReadGrant(ghost_id=packet.ghost_id, invocation_id=packet.invocation_id,
                        records=(*packet.granted, *packet.context)),
    )
    if captured is not None and snapshot != captured:
        raise ValueError("The archived needs evidence or answer contract differs from this build.")
    return snapshot


def fit_needs_history(plan: Plan, packet: NeedsPacket) -> NeedsPacket:
    """Fit whole optional entries against the pinned plan, without model calls.

    The normal plan has two mandatory sources and no external preparation.
    Search for the smallest omission that fits. The runtime journals only
    the final attempt, including a real overflow if NEW evidence alone is
    too large. Historical replays already have their exact displayed packet.
    """
    optional = len(packet.events) - len(packet.eligible_ids) + len(packet.recent) + len(packet.situations)
    if not optional or plan.spec.oracles:
        return packet
    inputs = PromptInputs()
    lower, upper = 0, optional
    count = 0
    while lower < upper:
        candidate = trim_history(packet, count) if count else packet
        snapshot = needs_snapshot(candidate)
        try:
            plan.build(snapshot, inputs.capture(plan, snapshot))
        except RequiredContextTooLarge:
            lower = count + 1
        else:
            upper = count
        count = (lower + upper) // 2
    return trim_history(packet, lower) if lower else packet


def assess_needs(
    runtime: CompilerRuntime,
    packet: NeedsPacket,
    recipe: ResolvedSpec | None = None,
    *,
    captured: BuildSnapshot | None = None,
    seed: int | None = None,
    max_attempts: int | None = None,
    experiment_generation: GenerationSettings | None = None,
) -> NeedsReading | None:
    """Pin the live mechanism or compare a recipe in isolation. Skip only an ineligible packet.

    A valid unchanged judgment produces a reading with no changes. Exhausted
    answer attempts propagate to the caller, preserving the original evidence
    and each rejection on the compiler journal.
    """
    if not packet.eligible_ids:
        return None
    if recipe is None and (experiment_generation is not None or captured is not None):
        raise ValueError("Sampling overrides and historical projections require an isolated candidate.")
    generation = experiment_generation if experiment_generation is not None else NEEDS_GENERATION
    binding = runtime.bind(NEEDS_TASK.prompt_id, GroundedNeedsAnswer, generation, seed=seed)
    if recipe is None:
        plan = runtime.pin(NEEDS_TASK, ResolvedSpec.load(NEEDS_SPEC), binding, packet.ghost_id)
    else:
        plan = runtime.candidate_plan(NEEDS_TASK, recipe, binding)
    if captured is None:
        packet = fit_needs_history(plan, packet)
    prompt = runtime.build(plan, needs_snapshot(packet, captured=captured))
    runtime.record_input(prompt, packet)
    if not set(NEEDS_TASK.required_sources).issubset(prompt.presentation.displayed_keys):
        raise ValueError("The fitted needs prompt lost its timeline or answer rules.")
    io = runtime.session.model.connection.io
    answer = runtime.complete(
        prompt, GroundedNeedsAnswer, packet, max_attempts=max_attempts, include_failed_output=True,
        max_attempts_before_disable_thinking=io.max_attempts_before_disable_thinking,
    )
    return NeedsReading(prompt, answer, runtime.last_accepted_samples)


def appraise_needs(context: RoleContext, packet: NeedsPacket) -> NeedsAnswer:
    """Produce the specialist's part of the appraisal. An empty grant has no possible changes."""
    reading = assess_needs(cycle_compiler(context, NEEDS_TASK.prompt_id), packet)
    if reading is None:
        return NeedsAnswer(changes=[])
    return reading.answer
