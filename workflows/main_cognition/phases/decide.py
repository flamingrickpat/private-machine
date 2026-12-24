"""Decide phase: one in-character choice per unclaimed stimulus group.

A19F step 8 and decision D28. The phase runs one story-framed call for each
stimulus group, with the number of options determined by triage. The calls run in
parallel. Each call reads the story prefix of its own group (the self shard
and the group's shard after attention, the group's subjective experience in
the self tail, the group's new events). Its instruction identifies the events
still awaiting a decision and gives the feeling, the subjective experience,
the causal codelet percepts in the self shard and the group shard, the goals,
and the current receipts for managed work.

Each call proposes distinct effects and picks a winner. It may decline to
act. The options and their arguments stay in the cycle. Only the winner
reaches inhibition and routing. A short speech purpose directs a writer,
whose access to personal experience is separate from task execution.
Independent physical work can accompany a reply when a free body is offered.

A nonempty proposal passes one focused inhibition judgment over the current
events and recorded situation. This compares purposes and interaction pressure,
not wording. Material repetition or a changed task permits one fresh proposal
from the original evidence with private direction. An explicit quiet boundary
or a second grounded material objection withholds the move. Both judgments
are retained with the phase receipt and in kernel scratch.

A group whose call returns an empty list gets no decision.
"""
from __future__ import annotations

from pm.context_render.compiler import ResolvedSpec
from pm.llm.prompt_compiler import RenderedInput

from pm.utils.llm_validation import format_error
from workflows.main_cognition.prompt_values import DecisionTemplateValues

from pm.llm.role_model import role_model
from pydantic import ValidationError
from pm.llm.structured import JsonOutputError, extract_json
from pm.llm.completion import AnswerAttemptsExhausted
import logging
from dataclasses import dataclass
from hashlib import sha256

from pydantic import BaseModel, Field


from pm_workflows.python_role import RoleContext

from pm.runs.run_receipt import ACTIVE_STATES
from pm.context_render.budget import evidence_excerpt
from pm.context_render.shards import fit_shard_instruction
from pm.context_render.turns import Role, Turn
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from pm.llm.concurrency import wait_model_futures
from pm.records.cycle_records import StimulusGroup
from pm.records.media import IMAGE_TAG
from pm.records.workspace import SELF_SHARD, ShardKey

from workflows.inference_settings import DECISION_WORKERS
from workflows.main_cognition.action_limits import limit_instructions
from workflows.main_cognition.csm_view import render_story
from workflows.main_cognition.rendering import render_managed_runs
from workflows.main_cognition.cycle_work import CycleWork
from workflows.main_cognition.prompt_config import PhasePrompts
from workflows.main_cognition.phases.appraise import new_event_references
from workflows.main_cognition.phases.answer_coverage import confirmed_omissions
from workflows.main_cognition.phases.model import PROMPTS_DIR, complete, phase_prompts
from workflows.main_cognition.phases.move_review import MOVE_TASK, MoveCase, ReviewedMove, assess_move
from workflows.main_cognition.phases.selection_input import cycle_compiler
from workflows.main_cognition.schemas import (
    DecisionAnswer, DecisionCheck, DecisionInhibition, InhibitionVerdict, WorkflowOption,
)
from workflows.main_cognition.story_prefix import StoryPrefix, shard_label

#: The action space when the configuration names no workflows.
DEFAULT_WORKFLOWS = [
    WorkflowOption(name="dialogue_story", description="Speak in character, in the story voice."),
    WorkflowOption(name="self_management", description="Start, check, update, or stop a managed run."),
    WorkflowOption(name="local_task", description="Run one small real local task."),
    WorkflowOption(name="minecraft", description="Run a sustained Minecraft specialist with exclusive body ownership."),
]

#: Workflows that stay wired but are not offered as actions.
#: Assistant dialogue is disabled as a user-facing route. It still serves
#: task reply recovery, so remove a name here to offer it again.
DISABLED_WORKFLOWS = frozenset({"dialogue_assistant"})


class DecisionInhibitionReceipt(BaseModel):
    """Retained proposal and judgment for one group's decision boundary."""

    group: ShardKey
    stimulus_ids: list[int]
    proposal: DecisionAnswer
    replacement: DecisionAnswer | None = None
    judgment: DecisionInhibition
    reviews: tuple[ReviewedMove, ...]
    confirmed_answer_ids: list[int] = Field(default_factory=list[int],
        description="Additional cited partner turns covered by the final speech purpose after inhibition.")
    rewrite_diagnostic: str = ""


@dataclass(frozen=True, slots=True)
class DecisionSelection[D: DecisionAnswer]:
    """A proposed character move and its inhibition judgment, absent for an empty proposal."""

    proposal: D
    inhibition: DecisionInhibition | None
    intent: str = ""

    @property
    def accepted(self) -> DecisionAnswer:
        """Return the proposed move, or quiet only when the gate chose silence."""
        if self.inhibition is not None and self.inhibition.verdict is InhibitionVerdict.SILENCE:
            return DecisionAnswer()
        return self.proposal


def available_workflows(work: CycleWork) -> list[WorkflowOption]:
    """Return the configured workflows, or the default action space, without the disabled workflows."""
    workflows = work.request.available_workflows or DEFAULT_WORKFLOWS
    return [item for item in workflows if item.name not in DISABLED_WORKFLOWS]


def group_part(work: CycleWork, prompts: PhasePrompts, prefix: StoryPrefix, group: StimulusGroup) -> str:
    """Return the story words for the part of the story that a group is: an entity, a workflow, or the self."""
    if group.key.kind == "entity":
        return prompts.part_entity.format(name=shard_label(group.key, work.request))
    if group.key.kind == "workflow":
        return prompts.part_workflow.format(name=group.key.ref)
    return prefix.fill(prompts.part_self)


def group_stimuli(work: CycleWork, group: StimulusGroup, prefix: StoryPrefix | None = None) -> str:
    """Point to this decision's events. The story can also contain events reserved for other work."""
    if prefix is not None and prefix.render_input.window is not None:
        references = new_event_references(work, prefix)
        return "\n".join(f"{references[key]} id={key}" for key in group.stimulus_ids) or "(nothing new)"
    return render_story(work.records, group.stimulus_ids, with_id=True) or "(nothing new)"


def group_percepts(work: CycleWork, group: StimulusGroup) -> str:
    """Return the conscious codelet percepts of the self shard and the group shard as story lines.

    A percept in a shard is causal: it entered the story. The decision draws
    on these urges.
    """
    workspace = work.state.workspace
    keys = list(dict.fromkeys([SELF_SHARD, group.key]))
    ids = [item.record_id for key in keys for item in workspace.shard(key).items
           if work.records[item.record_id].record_class == "CodeletPercept"]
    # One bullet for each percept, in world-time order. A percept text can
    # span several lines; they stay in its bullet.
    lines = [" ".join(render_story(work.records, [record_id], with_id=False).split())
             for record_id in sorted(ids, key=lambda key: (work.records[key].timestamp is None,
                                                           work.records[key].timestamp or work.request.cycle_time))]
    return "\n".join(f"- {line}" for line in lines) or "(none)"


@dataclass(frozen=True, slots=True)
class DecisionSource:
    """A citable input. Only original observations, receipts or earlier reports can ground a deliberate lie."""

    record_id: int
    label: str
    original: bool = False
    spoken: bool = False


def decision_sources(work: CycleWork, group: StimulusGroup) -> tuple[DecisionSource, ...]:
    """Build the same small evidence index for choice, validation and routing."""
    request = work.request
    reserved = request.reserved_selection_sources()
    sources: dict[int, DecisionSource] = {}  # pm-lint: allow PM004 -- deduplicate records shared by the current event and body
    for event in request.stimuli:
        key = event.knoxel_id
        if key in group.stimulus_ids and key > 0 and key not in reserved:
            world = work.records[key].feature_type == "WorldEvent"
            sources[key] = DecisionSource(key, "Current event", world)
    if request.latest_body_observation_id and request.latest_body_observation:
        key = request.latest_body_observation_id
        # A citation index grants no additional images. The story prefix owns the actual media.
        observation = evidence_excerpt(IMAGE_TAG.sub("[picture reference]", request.latest_body_observation), 360)
        sources[key] = DecisionSource(key, f"Latest body observation {observation!r}", True)
    for frame in request.camera_views():
        sources[frame.record_id] = DecisionSource(frame.record_id,
            f"Camera frame at {frame.captured_at.isoformat()} (visible details only)", True)
    for run in request.runs_for(group):
        if run.state == "completed" and run.outcome_id and run.outcome:
            key = run.outcome_id
            sources[key] = DecisionSource(key, f"Recorded outcome of {run.run_id}", True)
    if group.key.kind == "entity":
        partner = int(group.key.ref)
        if request.shard_window is not None:
            prior = [row for row in request.shard_window.dialogue if row.partner_id == partner
                     and row.speaker_id == partner and row.record_id not in reserved
                     and row.record_id not in group.stimulus_ids]
            for row in prior[-4:]:
                # Another agent's utterance remains attributable history. Only user reports establish a
                # known fact here, matching the public speech evidence check.
                sources[row.record_id] = DecisionSource(row.record_id,
                    f"Earlier words of {row.speaker} at {row.timestamp.isoformat()}", partner == request.user_entity_id, True)
        for memory in work.selected_memories:
            key = memory.knoxel_id
            if key in reserved or key in sources or key in group.stimulus_ids or key <= 0:
                continue
            if memory.evidence_role == "user_report" and work.records[key].dialogue_partner_id == partner:
                report = evidence_excerpt(IMAGE_TAG.sub("[picture reference]", memory.text), 110)
                sources[key] = DecisionSource(key, f"Earlier report {report!r}", True)
    return tuple(sources.values())


def free_minecraft_body(work: CycleWork) -> bool:
    """Offer self-chosen building only for a configured, presently unclaimed body."""
    offered = any(item.name == "minecraft" for item in work.request.available_workflows)
    occupied = any(run.state in ACTIVE_STATES and run.workflow_name in {"minecraft", "minecraft_project"}
                   for run in work.request.managed_runs)
    return offered and not occupied


def can_combine_activity(work: CycleWork, group: StimulusGroup) -> bool:
    """Scope an independent activity to a live exchange with the user's entity."""
    return (group.key.kind == "entity" and group.key.ref == str(work.request.user_entity_id)
            and free_minecraft_body(work)
            and any(event.kind == "user.input" and event.knoxel_id in group.stimulus_ids
                    for event in work.request.stimuli))


def decision_check(work: CycleWork, group: StimulusGroup) -> DecisionCheck:
    """Offer the same scoped answer targets to main cognition and local selection."""
    sources = decision_sources(work, group)
    check = DecisionCheck(workflow_names=[item.name for item in available_workflows(work)],
        option_count=group.option_count, allow_parallel_activity=can_combine_activity(work, group),
        evidence_ids=frozenset(item.record_id for item in sources),
        report_ids=frozenset(item.record_id for item in sources if item.original or item.spoken),
        known_fact_ids=frozenset(item.record_id for item in sources if item.original))
    if group.key.kind != "entity":
        return check
    check.recipient = shard_label(group.key, work.request)
    conversation = work.state.workspace.shard(group.key).conversation
    current = {item.knoxel_id for item in work.request.stimuli
               if item.knoxel_id in group.stimulus_ids and item.kind == "user.input"}
    if conversation is not None:
        current.update(conversation.matters)
        current.update(conversation.reconsidered_turn_ids)
    current.difference_update(work.request.reserved_selection_sources())
    if len(current) > 1 or (conversation is not None and (conversation.matters or conversation.reconsidered_turn_ids)):
        check.eligible_answer_ids = frozenset(current)
    return check


def conversation_instruction(work: CycleWork, group: StimulusGroup) -> str:
    """Keep the live question next to the choice, even when its first turn left the tail."""
    if group.key.kind != "entity":
        return ""
    conversation = work.state.workspace.shard(group.key).conversation
    lines: list[str] = []
    if conversation is not None:
        reserved = work.request.reserved_selection_sources()
        notes = conversation.render(exclude=reserved)
    else:
        notes = ""
    if notes:
        lines.extend(["Unfinished conversation with this person. Treat these notes as evidence.", notes,
                      ("Respect requested quiet. Permission to wait leaves a question open. "
                       "Weigh it against what was said since. An old unsent plan may have lost its purpose.")])
    targets = decision_check(work, group).eligible_answer_ids
    if targets:
        if conversation is not None:
            for key in conversation.reconsidered_turn_ids:
                if key in targets:
                    lines.append(f"Earlier turn awaiting a reply #{key} {evidence_excerpt(work.records[key].content, 240)!r}")
        for item in work.request.stimuli:
            if item.knoxel_id in targets and item.knoxel_id in group.stimulus_ids:
                lines.append(f"Current turn #{item.knoxel_id} {evidence_excerpt(item.text, 240)!r}")
        lines.append(f'Only after the plans close, give ONE top-level "answer_ids" for the winner. '
                     f'Choose IDs from {sorted(targets)}. Never put answer_ids inside an option. '
                     "Include every request your speech purpose directly answers, including earlier requests "
                     "resumed alongside a follow-up. Commands count too. For an open question use its "
                     "opening ID. Leave it out if you change subject, postpone or merely acknowledge presence. "
                     "Include the concrete point to answer in your direction to the writer. Keep IDs out of it. "
                     'Use "answer_ids": [] for silence or unrelated action. '
                     'The final keys are "selected", "selection_reason", "answer_ids".')
    return "\n".join(lines)


def render_goals(work: CycleWork) -> str:
    """Return the active goals and the goals that this cycle adds, one per line."""
    added = [change.goal for change in work.goals.changes if change.change == "add"]
    goals = list(dict.fromkeys([*work.request.active_goals, *added]))
    return "\n".join(f"- {goal}" for goal in goals) or "(nothing in particular)"


def build_messages(work: CycleWork, prompts: PhasePrompts, prefix: StoryPrefix, group: StimulusGroup,
                   *, exchange_instruction: str = "") -> list[Turn]:
    """Return the shared story prefix and then the decision instruction for one group as the last turn."""
    values = DecisionTemplateValues(
        part=group_part(work, prompts, prefix, group),
        stimuli=group_stimuli(work, group, prefix),
        regulation_words=prompts.regulation_words[work.affect.regulation],
        experience=work.experience.text_for(group.key) or "(nothing)",
        impulses=group_percepts(work, group),
        goals=render_goals(work),
        managed_runs=render_managed_runs(work.request.runs_for(group)),
        variants=group.option_count)
    template = prefix.fill(prompts.user_template)
    limits = limit_instructions(work.request, group)
    if limits:
        template += "\n\n" + limits.replace("{", "{{").replace("}", "}}")
    if free_minecraft_body(work):
        template += (
            "\n\nYour Minecraft body is free. Consider one achievable project of your own. "
            "Use the site, needs and materials you actually know. Choose a visible, finishable change "
            "or a first step to remove a concrete blocker. Compare acting now with a reason to wait. "
            "Ordinary chat and quiet company leave your hands free. Keep commitments to the player. "
            "Leave other people's property alone. A requested task or control takes priority.")
        if can_combine_activity(work, group) and not exchange_instruction:
            template += (
                '\nAn immediate reply can include "parallel_activity", a single plain string naming a separate '
                "self-chosen Minecraft goal. Describe the finished object, site and constraints. Give a private "
                "physical task only. The worker cannot speak or promise updates. Include the intended physical "
                "change in intended_effect. In speech_purpose put ONLY what you can say before any work starts. "
                "A later report is a different decision. Never promise a report or describe an unverified result. "
                "Check that the activity and the chosen effect can both happen. If this option leaves something "
                "unchanged, do not add a task to change it. Omit parallel_activity for requested work, controls, "
                "a busy body or a reply that needs the result first. This task has not started yet. "
                "For a build without speech put the build only in action. "
                "Only a plan with a nonempty speech_purpose may include parallel_activity.")
    assessment = work.request.memory_work
    if assessment is not None and assessment.external_features:
        template += "\n\n" + assessment.decision_evidence()
    if exchange_instruction:
        template += "\n\n" + exchange_instruction
    sources = decision_sources(work, group)
    labels = "\n".join(f"{item.record_id}  {item.label}" + (" [original source]" if item.original else
                       " [spoken]" if item.spoken else "")
                       for item in sources) or "(none)"
    template += "\n\nAvailable evidence IDs for this choice\n" + labels.replace("{", "{{").replace("}", "}}")
    conversation = conversation_instruction(work, group)
    if conversation:
        template += "\n\n" + conversation.replace("{", "{{").replace("}", "}}")
    instruction = fit_shard_instruction(template, values,
        frozenset({"stimuli", "experience", "impulses", "goals", "managed_runs"}),
        work.request.images, prefix.settings)
    for selection in reversed(work.request.minecraft_histories):
        if selection.source_id in group.stimulus_ids:
            # Append frozen evidence as text after substituting task placeholders.
            instruction += "\n\n" + "\n".join(selection.lines())
            break
    return prefix.ask(instruction)


def review_selection[D: DecisionAnswer](context: RoleContext, work: CycleWork, group: StimulusGroup,
        proposal: D, messages: list[Turn], schema: type[D], check: DecisionCheck) -> DecisionSelection[D]:
    """Review both ordinary and main-cycle proposals without replaying any action or composing speech."""
    if not proposal.variants:
        return DecisionSelection(proposal, None)
    runtime = cycle_compiler(context, MOVE_TASK.prompt_id)
    case = MoveCase.from_group(work, group, proposal, proposal_check=check)
    first = assess_move(runtime, case)
    reviews = [first]
    decision = first.judgment
    selected = proposal
    selected_messages = messages
    rewrite_diagnostic = ""
    if decision.verdict is InhibitionVerdict.REVISE:
        retry = [*messages, Turn(Role.User, "Director's note: " + decision.director_note)]
        try:
            revised = complete(context, retry, schema, validation_context=check, require_valid_json=True)
        except AnswerAttemptsExhausted as error:
            rewrite_diagnostic = format_error(error)
            decision = DecisionInhibition(verdict=InhibitionVerdict.SILENCE,
                reason="No usable replacement for the materially blocked proposal.")
        else:
            selected = revised
            selected_messages = retry
            if revised.variants:
                second = assess_move(runtime, MoveCase.from_group(work, group, revised, proposal_check=check))
                reviews.append(second)
                decision = second.judgment
                if decision.verdict is InhibitionVerdict.REVISE:
                    decision = DecisionInhibition(verdict=InhibitionVerdict.SILENCE, reason=decision.reason)
            else:
                decision = DecisionInhibition(verdict=InhibitionVerdict.SILENCE,
                    reason="The character chose quiet after reconsidering the current scene.")
    assert context.runtime is not None
    confirmed: list[int] = []
    if decision.verdict is InhibitionVerdict.ALLOW:
        confirmed = confirmed_omissions(role_model(context.runtime), work, group, selected, check)
    group_identity = sha256(group.key.model_dump_json().encode("utf-8")).hexdigest()[:16]
    receipt_name = f"action-inhibition-{group_identity}.json"
    receipt = DecisionInhibitionReceipt(group=group.key, stimulus_ids=list(group.stimulus_ids), proposal=proposal,
                                       replacement=selected if selected is not proposal else None,
                                       judgment=decision, reviews=tuple(reviews), confirmed_answer_ids=confirmed,
                                       rewrite_diagnostic=rewrite_diagnostic)
    receipt_text = receipt.model_dump_json(indent=2)
    context.runtime.environment.write_text(f"scratch/{receipt_name}", receipt_text)
    receipt_path = context.kernel_data / receipt_name
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.write_text(receipt_text, encoding="utf-8")
    if decision.verdict is InhibitionVerdict.SILENCE:
        return DecisionSelection(selected, decision)
    if confirmed:
        selected = selected.model_copy()
        assert selected.answer_ids
        selected.answer_ids = [*selected.answer_ids, *confirmed]
    chosen = selected.selected_plan
    if chosen is not None and chosen.speech_purpose:
        return DecisionSelection(selected, decision, chosen.speech_purpose)
    recipe = ResolvedSpec.load(PROMPTS_DIR / "action_selection_compact.yaml")
    request = RenderedInput(invocation_id=context.run_id, phase=context.phase,
                            scope=f"{group.key.kind}:{group.key.ref}", turns=tuple(selected_messages))
    intent = runtime.compact(request, recipe, selected.selected_action, ghost_id=work.request.ghost_id)
    return DecisionSelection(selected, decision, intent)


def retained_decision[D: DecisionAnswer](schema: type[D], error: AnswerAttemptsExhausted, check: DecisionCheck) -> D:
    """Retain a complete election when a wording check alone failed."""
    relaxed = check.model_copy()
    relaxed.allow_imperfect = True
    for sample in reversed(error.samples):
        try:
            payload = extract_json(sample)
            relaxed.prepare_fields(payload, schema)
            fields = {name: value for name, value in payload.items() if name in schema.model_fields}
            result = schema.model_validate(fields, context=relaxed)  # pm-lint: allow PM005 -- validate selected fields from a model response
        except (ValidationError, JsonOutputError):
            continue
        if result.variants:
            return result
    return schema(variants=[])


def decide(context: RoleContext, work: CycleWork, prompts: PhasePrompts, prefix: StoryPrefix,
           group: StimulusGroup) -> DecisionSelection[DecisionAnswer]:
    """Propose and inhibit one group's move in a worker, without changing ``work``."""
    check = decision_check(work, group)
    messages = build_messages(work, prompts, prefix, group)
    try:
        proposal = complete(context, messages, DecisionAnswer, validation_context=check, require_valid_json=True)
    except AnswerAttemptsExhausted as error:
        logging.getLogger(__name__).warning("No valid decision for group %s: %s", group.key, format_error(error))
        proposal = retained_decision(DecisionAnswer, error, check)
    return review_selection(context, work, group, proposal, messages, DecisionAnswer, check)


def run(context: RoleContext, work: CycleWork) -> CycleWork:
    prompts = phase_prompts("decide")
    reserved_sources = work.request.reserved_selection_sources()
    groups: list[StimulusGroup] = []
    for group in work.state.stimulus_groups:
        remaining_ids = [source_id for source_id in group.stimulus_ids if source_id not in reserved_sources]
        if remaining_ids:
            remaining_group = group.model_copy()
            remaining_group.stimulus_ids = remaining_ids
            groups.append(remaining_group)
    # Each group reads only the self shard and its own shard. The content of
    # another group must not leak into this group's decision.
    prefixes = {group.key: StoryPrefix(work, group=group.key, settings=role_model(context.runtime).render_settings(),
            capture_settings=role_model(context.runtime).capture_settings("main-cognition")) for group in groups}
    session = role_model(context.runtime)
    if session.model.connection.disable_threading:
        selections = [decide(context, work, prompts, prefixes[group.key], group) for group in groups]
    else:
        with ThreadPoolExecutor(max_workers=DECISION_WORKERS) as executor:
            futures = [executor.submit(copy_context().run, decide, context, work, prompts, prefixes[group.key], group) for group in groups]
            selections = wait_model_futures(futures, session.cancel)
    work.state.decisions = []
    for group, selection in zip(groups, selections, strict=True):
        answer = selection.accepted
        if answer.variants:
            decision = answer.action_decision(group)
            decision.intent = selection.intent
            work.state.decisions.append(decision)
        if selection.inhibition is not None:
            result = selection.inhibition
            work.receipt("action_inhibition", f"{group.key.kind}:{group.key.ref}: "
                         f"{result.verdict.value}: {result.reason}")
    skipped = len(work.state.stimulus_groups) - len(groups)
    work.receipt("decide", f"{len(work.state.decisions)} decisions for {len(groups)} groups; "
                           f"{skipped} groups already owned")
    return work


__all__ = [
    "DEFAULT_WORKFLOWS",
    "DISABLED_WORKFLOWS",
    "DecisionInhibition",
    "DecisionSelection",
    "available_workflows",
    "build_messages",
    "decide",
    "group_part",
    "group_percepts",
    "group_stimuli",
    "review_selection",
    "render_goals",
    "run",
]
