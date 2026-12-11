"""Decide phase: one in-character decision for each significant stimulus group.

A19F step 8 and decision D28. The phase runs one story-framed call for each
stimulus group that triage did not mark insignificant. The calls run in
parallel. Each call reads the story prefix of its own group (the self shard
and the group's shard after attention, the group's subjective experience in
the self tail, the group's new events) and then the group instruction: the group's stimuli, the feeling, the subjective experience,
the causal codelet percepts in the self shard and the group shard, the goals,
and the current receipts for managed work.

Each call returns zero or ``DECISION_VARIANTS`` decision texts. A decision
is a recommendation to the character in the story, in the character's voice
and attitude, for example "He has dodged choosing four times. Call him a
coward for it, then admit that you like the story unfinished too." It holds
no routing rules, no capability lists, and no workflow names. A text that
names a workflow or opens like a planner ticket fails validation and gets a
repair turn (``DecisionAnswer``). The route phase maps each decision to an
action.

A nonempty proposal passes one focused inhibition judgment over the current
events and recorded situation. This compares purposes and interaction pressure,
not wording. A blocked proposal becomes quiet for this cycle; it is never
resampled into another version of the same move. The judgment and its reason
are retained with the phase receipt and in kernel scratch.

An insignificant group gets no call and no decision. A group whose call
returns an empty list gets no decision: the character does nothing about it.
"""
from __future__ import annotations

from pm.utils.llm_validation import format_error
from workflows.main_cognition.prompt_values import DecisionTemplateValues, InhibitionTemplateValues

from pm.llm.role_model import role_model
from pydantic import ValidationError
from pm.llm.structured import JsonOutputError, extract_json
from pm.llm.completion import AnswerAttemptsExhausted
import logging
from dataclasses import dataclass
from hashlib import sha256

from pydantic import BaseModel


from pm_workflows.python_role import RoleContext

from pm.constants import DECISION_VARIANTS
from pm.context_render.shards import fit_shard_instruction
from pm.context_render.turns import Turn
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from pm.llm.concurrency import wait_model_futures
from pm.records.cycle_records import ActionDecision, StimulusGroup
from pm.records.workspace import SELF_SHARD, ShardKey

from workflows.inference_settings import DECISION_WORKERS
from workflows.main_cognition.csm_view import render_story
from workflows.main_cognition.rendering import render_managed_runs, render_cognition_guidance
from workflows.main_cognition.cycle_work import CycleWork
from workflows.main_cognition.prompt_config import PhasePrompts
from workflows.main_cognition.phases.model import complete, phase_prompts
from workflows.main_cognition.schemas import (
    DecisionAnswer, DecisionCheck, DecisionInhibition, InhibitionAssessment, InhibitionVerdict, WorkflowOption,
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
    judgment: DecisionInhibition
    assessment: InhibitionAssessment | None = None


@dataclass(frozen=True, slots=True)
class DecisionSelection:
    """A proposed character move and its inhibition judgment, absent for an empty proposal."""

    proposal: DecisionAnswer
    inhibition: DecisionInhibition | None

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


def group_stimuli(work: CycleWork, group: StimulusGroup) -> str:
    """Return the story lines of the group's stimuli, in world-time order."""
    return render_story(work.records, group.stimulus_ids, with_id=False) or "(nothing new)"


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
        stimuli=group_stimuli(work, group),
        affect=work.affect.felt or work.state_summary or "(no feeling recorded)",
        regulation_words=prompts.regulation_words[work.affect.regulation],
        experience=work.experience.text_for(group.key) or "(nothing)",
        impulses=group_percepts(work, group),
        goals=render_goals(work),
        managed_runs=render_managed_runs(work.request.managed_runs),
        variants=DECISION_VARIANTS)
    template = prefix.fill(prompts.user_template)
    assessment = work.request.memory_work
    if assessment is not None and assessment.external_features:
        template += "\n\n" + assessment.decision_evidence()
    if exchange_instruction:
        template += "\n\n" + exchange_instruction
    instruction = fit_shard_instruction(template, values,
        frozenset({"stimuli", "affect", "experience", "impulses", "goals", "managed_runs"}),
        work.request.images, prefix.settings)
    for selection in reversed(work.request.minecraft_histories):
        if selection.source_id in group.stimulus_ids:
            # Append frozen evidence as text after substituting task placeholders.
            instruction += "\n\n" + "\n".join(selection.lines())
            break
    return prefix.ask(instruction)


def inhibit_decision(context: RoleContext, work: CycleWork, proposal: DecisionAnswer,
                     group: StimulusGroup, prompts: PhasePrompts | None = None) -> DecisionInhibition:
    """Judge one proposal against delivered moves, without a replacement or retry on inhibition.

    The compact prompt keeps the group's attributed situation and new events,
    rather than recopying its whole workspace. Failed inference or malformed
    JSON follows the existing model boundary's repair/cancellation policy. A
    valid ``silence`` verdict is an accepted outcome, never a model-output failure. A ``revise`` verdict is
    accepted and carried as ``allow`` until a rewrite step exists.
    """
    if not proposal.variants:
        raise ValueError("Action inhibition requires a nonempty proposal.")
    selected_prompts = prompts or phase_prompts("decide")
    target_id = int(group.key.ref) if group.key.kind == "entity" else work.request.user_entity_id
    situations = [situation for situation in work.request.situational_guidance
                  if situation.partner is not None and situation.partner.entity_id == target_id]
    situation_text = render_cognition_guidance(situations, role_model(context.runtime).render_settings())
    values = InhibitionTemplateValues(
        companion_name=work.request.companion_name,
        character=work.request.character_card or "(character not supplied)",
        situation="\n".join((work.request.runtime_orientation, situation_text or "Partner availability and earlier delivery are unknown.")),
        stimuli=render_story(work.records, group.stimulus_ids, with_id=True) or "(nothing new)",
        proposals="\n".join(proposal.variants),
        managed_runs=render_managed_runs(work.request.managed_runs) if work.request.managed_runs else "(none)")
    prefix = StoryPrefix(work, group=group.key, settings=role_model(context.runtime).render_settings(),
                         capture_settings=role_model(context.runtime).capture_settings("inhibition"))
    instruction = fit_shard_instruction(selected_prompts.check_template, values,
        frozenset({"character", "situation", "stimuli", "proposals", "managed_runs"}),
        work.request.images, prefix.settings)
    messages = prefix.ask(instruction)
    try:
        assessment = complete(context, messages, InhibitionAssessment)
    except AnswerAttemptsExhausted as error:
        logging.getLogger(__name__).warning("Retaining proposal after inhibition validation exhausted: %s", format_error(error))
        return DecisionInhibition(verdict=InhibitionVerdict.ALLOW, reason="Inhibition exhausted its validation budget; using the original proposal.")
    result = DecisionInhibition(verdict=assessment.verdict, reason=assessment.reason)
    if assessment.verdict is not InhibitionVerdict.SILENCE and assessment.reminds_partner_about_unanswered_question:
        evidence = assessment.reminder_evidence
        questions: dict[int, str] = {}
        grounds: dict[int, str] = {}
        for situation in situations:
            for move in situation.recent_moves:
                if move.status == "delivered" and move.utterance is not None:
                    questions[move.utterance.record_id] = move.utterance.text
            if situation.partner is not None:
                for source in situation.partner.recent_dialogue:
                    if source.source == situation.companion_name:
                        questions[source.record_id] = source.text
                    elif source.source == situation.partner.name:
                        grounds[source.record_id] = source.text
        for record_id in group.stimulus_ids:
            record = work.records[record_id]
            if record.feature_type == "WorldEvent":
                grounds[record_id] = record.content
        if (evidence is None or evidence.question_record_id not in questions
                or not evidence.question_quote.strip()
                or evidence.question_quote not in questions[evidence.question_record_id]
                or evidence.partner_or_event_record_id not in grounds
                or not evidence.reason_to_interrupt_quote.strip()
                or evidence.reason_to_interrupt_quote not in grounds[evidence.partner_or_event_record_id]):
            result = DecisionInhibition(verdict=InhibitionVerdict.SILENCE,
                                        reason="Reminder lacks a verifiable delivered question "
                                               "or partner/external grounds for interrupting now.")
    assert context.runtime is not None
    group_identity = sha256(group.key.model_dump_json().encode("utf-8")).hexdigest()[:16]
    receipt_name = f"action-inhibition-{group_identity}.json"
    receipt = DecisionInhibitionReceipt(group=group.key, stimulus_ids=list(group.stimulus_ids),
                                        proposal=proposal, judgment=result, assessment=assessment)
    receipt_text = receipt.model_dump_json(indent=2)
    context.runtime.environment.write_text(f"scratch/{receipt_name}", receipt_text)
    receipt_path = context.kernel_data / receipt_name
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.write_text(receipt_text, encoding="utf-8")
    return result


def retained_decision[D: DecisionAnswer](schema: type[D], error: AnswerAttemptsExhausted, check: DecisionCheck) -> D:
    """Keep the newest usable proposal when only its wording or variant count failed."""
    relaxed = check.model_copy()
    relaxed.allow_imperfect = True
    for sample in reversed(error.samples):
        try:
            payload = extract_json(sample)
            fields = {name: value for name, value in payload.items() if name in schema.model_fields}
            result = schema.model_validate(fields, context=relaxed)  # pm-lint: allow PM005 -- validate selected fields from a model response
        except (ValidationError, JsonOutputError):
            continue
        if result.variants:
            return result
    return schema(variants=[])


def decide(context: RoleContext, work: CycleWork, prompts: PhasePrompts, prefix: StoryPrefix,
           group: StimulusGroup) -> DecisionSelection:
    """Propose and inhibit one group's move in a worker, without changing ``work``."""
    check = DecisionCheck(workflow_names=[item.name for item in available_workflows(work)])
    try:
        proposal = complete(context, build_messages(work, prompts, prefix, group), DecisionAnswer,
                            validation_context=check)
    except AnswerAttemptsExhausted as error:
        logging.getLogger(__name__).warning("No valid decision for group %s: %s", group.key, format_error(error))
        proposal = retained_decision(DecisionAnswer, error, check)
    inhibition = inhibit_decision(context, work, proposal, group, prompts) if proposal.variants else None
    return DecisionSelection(proposal=proposal, inhibition=inhibition)


def run(context: RoleContext, work: CycleWork) -> CycleWork:
    prompts = phase_prompts("decide")
    reserved_sources = work.request.reserved_selection_sources()
    groups: list[StimulusGroup] = []
    for group in work.state.stimulus_groups:
        remaining_ids = [source_id for source_id in group.stimulus_ids if source_id not in reserved_sources]
        if not group.insignificant and remaining_ids:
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
    answers = [selection.accepted for selection in selections]
    work.state.decisions = [
        ActionDecision(group=group.key, text=answer.variants[0], variants=list(answer.variants),
                       stimulus_ids=list(group.stimulus_ids))
        for group, answer in zip(groups, answers, strict=True) if answer.variants]
    for group, selection in zip(groups, selections, strict=True):
        if selection.inhibition is not None:
            result = selection.inhibition
            work.receipt("action_inhibition", f"{group.key.kind}:{group.key.ref}: "
                         f"{result.verdict.value}: {result.reason}")
    skipped = len(work.state.stimulus_groups) - len(groups)
    work.receipt("decide", f"{len(work.state.decisions)} decisions for {len(groups)} significant groups; "
                           f"{skipped} insignificant groups skipped")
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
    "inhibit_decision",
    "render_goals",
    "run",
]
