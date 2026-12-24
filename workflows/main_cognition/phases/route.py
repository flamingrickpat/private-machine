"""Route phase: map each decision to an action, check conflicts, and record expectations.

A19F step 8 and decision D28. Steps:

1. Routing (model). One story-framed call for each decision, in parallel.
   The call reads the story prefix of the decision's group, the decision, the group's
   stimuli, the memories, the goal changes, the managed-run receipts, the
   capabilities, and the available workflows. It holds every capability,
   Minecraft, task, and presentation rule. It returns the action type, the
   workflow, the arguments, and the presentation (``RouteAnswer``). It never
   writes the decision text.
2. Dispatches (Python). A quiet route makes no dispatch. Speech uses the
   selected purpose. A task keeps the reviewed move. An approved independent
   activity starts in a separate private exchange so that Minecraft never
   interprets the user's conversational turn as the worker's instructions.
3. Ordering and prerequisites (``workflows.main_cognition.dispatch``).
4. Conflict check (Python, :func:`resolve_conflicts`). Groups compete for
   one public move per recipient, including a task with a promised result.
   A free body can have only one owner. A primary move can coexist with
   a private inquiry or independent activity.
5. Expectations (model). For each released dispatch, one story-framed call
   writes the reaction that the companion now expects
   (:func:`workflows.main_cognition.expectations.anticipate`).

This phase has no external effect. The host stores the actions and the
expectations at commit and publishes the released dispatches after it.
"""
from __future__ import annotations

import hashlib
import json
import logging
import random
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime

from pm_workflows.python_role import RoleContext
from pydantic import ValidationError

from pm.constants import EXPECTATION_COUNT
from pm.context_render.shards import fit_shard_instruction
from pm.context_render.turns import Turn
from pm.llm.completion import AnswerAttemptsExhausted
from pm.llm.concurrency import wait_model_futures
from pm.llm.role_model import role_model
from pm.llm.structured import JsonOutputError, extract_json
from pm.records.cycle_records import (
    ActionDecision,
    ActionDispatchRef,
    ActionPlan,
    StimulusGroup,
)
from pm.records.media import IMAGE_TAG
from pm.records.workspace import ShardKey
from pm.utils.llm_validation import format_error
from workflows.inference_settings import DECISION_WORKERS
from workflows.main_cognition import expectations
from workflows.main_cognition.action_limits import apply_action_limits
from workflows.main_cognition.action_request import partner_key
from workflows.main_cognition.csm_view import Embedder
from workflows.main_cognition.cycle_work import CycleRequest, CycleWork, provisional_tick
from workflows.main_cognition.dispatch import resolve_prerequisites, resolve_same_cycle
from workflows.main_cognition.phases.commit import SPOKEN_ACTIONS
from workflows.main_cognition.phases.competition import DispatchPriority, dispatch_order
from workflows.main_cognition.phases.decide import (
    available_workflows,
    can_combine_activity,
    decision_sources,
    group_part,
)
from workflows.main_cognition.phases.intake import group_stimuli
from workflows.main_cognition.phases.model import complete, phase_prompts
from workflows.main_cognition.phases.selection_input import additional_memories
from workflows.main_cognition.prompt_config import PhasePrompts
from workflows.main_cognition.prompt_values import RouteTemplateValues
from workflows.main_cognition.rendering import render_goal_changes, render_managed_runs
from workflows.main_cognition.schemas import (
    QUIET_ACTIONS,
    ActionArguments,
    ActionDispatch,
    ExpectationDraft,
    RouteAnswer,
    RouteCheck,
    RouteChoice,
    RoutedDecision,
    WorkflowOption,
)
from workflows.main_cognition.story_prefix import StoryPrefix, shard_label

#: Workflows that hold a body lease for their whole run, by the body they claim.
BODY_WORKFLOWS = {"minecraft": "minecraft", "minecraft_project": "minecraft"}
#: Workflows whose goal is the decision text itself. Their dispatch drops a
#: routed ``instructions`` or ``instruction`` argument, so the start uses the
#: decision text unchanged. Other arguments (for example ``tool_goal``) stay.
DECISION_GOAL_WORKFLOWS = frozenset({"tool_call", "assistant"})


def stable_action_id(dispatch: ActionDispatch, index: int) -> str:
    """Return a durable identity for one proposed action.

    The same workflow, action type, decision text, and arguments get the same
    id across cycles, so a repeated start request can be recognised and
    suppressed. An action without content gets its list position, because
    it has no stable identity.
    """
    content = dispatch.content.strip()
    if not content:
        return f"action-{index}"
    material = json.dumps({
        "workflow_name": dispatch.workflow_name,
        "action_type": dispatch.action_type,
        "content": content,
        "arguments": dispatch.arguments.payload(),
    }, sort_keys=True, default=str)
    return "action-" + hashlib.sha1(material.encode("utf-8")).hexdigest()[:12]


def group_of(work: CycleWork, decision: ActionDecision) -> StimulusGroup:
    """Recompute attribution when another owner took part of the original group."""
    group = next(group for group in work.state.stimulus_groups if group.key == decision.group)
    if group.stimulus_ids == decision.stimulus_ids:
        return group
    selected = [item for item in work.request.stimuli if item.knoxel_id in decision.stimulus_ids]
    request = work.request.model_copy(update={"stimuli": selected})  # pm-lint: allow PM005 -- Pydantic copy of a typed cycle request
    remaining = group_stimuli(request)
    if len(remaining) != 1 or remaining[0].key != group.key:
        raise ValueError("A routed decision must still belong to its selected stimulus group.")
    return remaining[0]


def render_group_stimuli(work: CycleWork, group: StimulusGroup) -> str:
    """Index the new events in story order so routing can cite them without repeating their bodies."""
    events = [item for item in work.request.stimuli if item.knoxel_id in group.stimulus_ids]
    order: list[tuple[bool, datetime, int]] = []
    for index, event in enumerate(events):
        timestamp = work.records[event.knoxel_id].timestamp
        order.append((timestamp is None, timestamp or work.request.cycle_time, index))
    lines: list[str] = []
    for _, _, index in sorted(order):
        item = events[index]
        lines.append(f"- event {len(lines) + 1} id={item.knoxel_id} source={item.source} kind={item.kind}")
    return "\n".join(lines) or "(none)"


def render_memories(work: CycleWork, prefix: StoryPrefix) -> str:
    """Return additional memories with their ids and evidence roles."""
    lines = [f"- id={item.knoxel_id} kind={item.memory_kind} evidence_role={item.evidence_role} text={item.text!r}"
             for item in additional_memories(work, prefix)]
    return "\n".join(lines) or "(none)"


def build_messages(work: CycleWork, prompts: PhasePrompts, prefix: StoryPrefix, decision: ActionDecision) -> list[Turn]:
    """Return the shared story prefix and then the routing instruction for one decision as the last turn."""
    request = work.request
    group = group_of(work, decision)
    chosen = decision.text
    plan = decision.plan
    if plan is not None:
        # Infer presentation from the move independently. RouteCheck still needs the original
        # declaration and sources before it can grant a deliberate exception.
        chosen = IMAGE_TAG.sub("[picture reference]", plan.private_description(include_deception=False))
        originals = [f"{item.record_id}  {item.label}" for item in decision_sources(work, group)
                     if item.original and item.record_id in plan.evidence_ids]
        chosen += "\nOriginal sources cited for this choice\n" + ("\n".join(originals) or "(none)")
    values = RouteTemplateValues(
        part=group_part(work, prompts, prefix, group),
        decision=chosen,
        stimuli=render_group_stimuli(work, group),
        memories=render_memories(work, prefix),
        goals=render_goal_changes(work.goals) if work.goals.changes else "(none)",
        managed_runs=render_managed_runs(request.runs_for(group)),
        capabilities="\n".join(f"- {item}" for item in request.capabilities) or "(none)",
        workflows="\n".join(f"- {item.name}: {item.description}" for item in available_workflows(work)),
        wait_default_seconds=request.wait_default_seconds)
    instruction = fit_shard_instruction(prefix.fill(prompts.user_template), values,
        frozenset({"decision", "stimuli", "memories", "goals", "managed_runs", "capabilities"}),
        request.images, prefix.settings)
    return prefix.ask(instruction)


def route(context: RoleContext, work: CycleWork, prompts: PhasePrompts, prefix: StoryPrefix,
          decision: ActionDecision) -> RouteAnswer:
    """Run the routing call of one decision. Runs in a worker thread and does not change ``work``."""
    changed_goal = any(item.change in {"add", "complete", "defer", "refuse", "reprioritize"}
                       for item in work.goals.changes)
    change_sources = {item.knoxel_id for item in work.request.stimuli
                      if item.knoxel_id in decision.stimulus_ids and
                      (item.kind in {"user.input", "minecraft.world", "workflow.question", "workflow.event"}
                       or changed_goal and item.kind == "thought.created")}
    group = group_of(work, decision)
    runs = work.request.runs_for(group)
    check = RouteCheck(workflow_names=[item.name for item in available_workflows(work)],
        plan=decision.plan, recipient=shard_label(group.key, work.request) if group.key.kind == "entity" else "",
        known_fact_ids=frozenset(item.record_id for item in decision_sources(work, group) if item.original),
        visible_run_ids=frozenset(run.run_id for run in runs if run.run_id),
        updatable_run_ids=frozenset(run.run_id for run in runs if run.run_id and run.updates_open
            and run.state in {"running", "accepted", "waiting_for_input"}),
        pending_revision_run_ids=frozenset(run.run_id for run in runs if run.run_id and run.revision > run.applied_revision),
        player_body_requests={run.run_id: run.original_player_input_id for run in runs
                              if run.workflow_name == "minecraft" and run.run_id and run.original_player_input_id is not None},
        partner_sources=frozenset(item.knoxel_id for item in work.request.stimuli if item.kind == "user.input"),
        change_sources=frozenset(change_sources))
    try:
        return complete(context, build_messages(work, prompts, prefix, decision), RouteAnswer,
                        validation_context=check, require_valid_json=True)
    except AnswerAttemptsExhausted as error:
        assert context.runtime is not None
        decision_key = hashlib.sha256(decision.model_dump_json().encode()).hexdigest()[:16]
        context.runtime.environment.write_text(f"scratch/route-rejected-{decision_key}.txt",
            f"{format_error(error)}\n\n{error.raw_answer}")
        fallback = retained_route(error.samples, check, partner_reply=bool(check.partner_sources.intersection(decision.stimulus_ids)))
        logging.getLogger(__name__).warning("Route validation exhausted for %s: %s. Using %s %s.",
                                             decision_key, error, fallback.action_type, fallback.workflow_name)
        return fallback


@dataclass(frozen=True, slots=True)
class RouteTarget:
    action_type: str
    workflow_name: str
    operation: str
    managed_workflow: str
    run_id: str


def retained_route(samples: tuple[str, ...], check: RouteCheck, *, partner_reply: bool) -> RouteAnswer:
    """Choose among samples that still name an executable route and an authorized target."""
    relaxed = check.model_copy()
    relaxed.allow_imperfect = True
    choices: dict[RouteTarget, list[RouteAnswer]] = {}  # pm-lint: allow PM004 -- votes grouped by executable target
    for sample in samples:
        try:
            payload = extract_json(sample)
            if "action_type" not in payload:
                continue
            fields = {name: value for name, value in payload.items() if name in RouteAnswer.model_fields}
            candidate = RouteAnswer.model_validate(fields, context=relaxed)  # pm-lint: allow PM005 -- validate selected fields from a model response
        except (JsonOutputError, ValidationError):
            continue
        args = candidate.arguments
        target = RouteTarget(candidate.action_type, candidate.workflow_name, args.operation, args.workflow_name, args.run_id)
        choices.setdefault(target, []).append(candidate)
    if choices:
        most_votes = max(len(group) for group in choices.values())
        tied = [group for group in choices.values() if len(group) == most_votes]
        winners = random.choice(tied)
        return random.choice(winners)
    if partner_reply and "dialogue_story" in check.workflow_names:
        reply = RouteChoice(action_type="Reply", workflow_name="dialogue_story",
            reasoning="No executable route. Answer the partner without reporting a world action.")
        return RouteAnswer.model_validate(reply, from_attributes=True, context=relaxed)
    return RouteAnswer(action_type="Idle", reasoning="No executable route within the validation budget.")


def routed_decisions(work: CycleWork, answers: list[RouteAnswer]) -> list[RoutedDecision]:
    """Pair each decision with its group facts and its route."""
    routed: list[RoutedDecision] = []
    for decision, answer in zip(work.state.decisions, answers, strict=True):
        group = group_of(work, decision)
        plan = decision.plan
        text = decision.text
        # The router already inspected the complete plan. Only speech consumes the rewritten direction.
        if answer.action_type == "Reply" and decision.intent:
            text = decision.intent
            if plan is not None:
                plan = plan.model_copy(update={"action": text})  # pm-lint: allow PM005 -- preserve evidence and pending-work boundary
        routed.append(RoutedDecision(group=group.key, stimulus_ids=list(decision.stimulus_ids), answer_ids=decision.answer_ids,
                                     correlation_id=group.correlation_id, decision=text, plan=plan,
                                     route=RouteChoice(action_type=answer.action_type, workflow_name=answer.workflow_name,
                                         arguments=answer.arguments, presentation=answer.presentation, reasoning=answer.reasoning)))
        if answer.activity_review == "start":
            chosen = decision.plan
            if (answer.action_type != "Reply" or chosen is None or not chosen.parallel_activity
                    or not can_combine_activity(work, group)):
                raise ValueError("The chosen reply no longer has a free body and a reviewed activity.")
            activity = chosen.parallel_activity
            task_plan = ActionPlan(situation=chosen.situation, action=activity, intended_effect=activity,
                                   evidence_ids=chosen.evidence_ids)
            routed.append(RoutedDecision(group=group.key, stimulus_ids=list(decision.stimulus_ids),
                correlation_id=f"activity:{work.request.run_id}:{group.key.ref}", independent_activity=True,
                decision=activity, plan=task_plan,
                route=RouteChoice(action_type="ToolCall", workflow_name="minecraft",
                                  arguments=ActionArguments(instructions=activity), reasoning=answer.reasoning)))
        if answer.parallel_inquiry:
            related = answer.arguments.related_run_id or answer.arguments.run_id
            inquiry = None
            if plan is not None:
                inquiry = ActionPlan(situation=plan.situation, action=answer.parallel_inquiry,
                    intended_effect="Obtain a private observation for the open question.",
                    evidence_ids=plan.evidence_ids)
            routed.append(RoutedDecision(group=group.key, stimulus_ids=list(decision.stimulus_ids),
                correlation_id=group.correlation_id, decision=answer.parallel_inquiry, plan=inquiry,
                route=RouteChoice(action_type="ToolCall", workflow_name="assistant",
                                  arguments=ActionArguments(related_run_id=related),
                                  reasoning="Independent observation selected with the task.")))
    return routed


def action_dispatches(routes: list[RoutedDecision], decision_tick: int) -> list[ActionDispatch]:
    """Return one dispatch proposal for each route that is not quiet, without external effects.

    ``content`` is the decision text, unchanged. Quiet routes stay in the
    decision record. They cannot invoke a body or public workflow, even when
    they carry a valid workflow name.
    """
    dispatches: list[ActionDispatch] = []
    for index, item in enumerate(routes):
        answer = item.route
        if answer.action_type in QUIET_ACTIONS:
            continue
        dispatch = ActionDispatch(
            workflow_name=answer.workflow_name, action_type=answer.action_type, content=item.decision, plan=item.plan,
            arguments=decision_goal_arguments(answer.workflow_name, answer.arguments),
            presentation=deepcopy(answer.presentation),
            independent_activity=item.independent_activity,
            answer_ids=item.answer_ids if answer.action_type == "Reply" else None,
            group=item.group, stimulus_ids=list(item.stimulus_ids), correlation_id=item.correlation_id)
        dispatch.action_id = stable_action_id(dispatch, index)
        if dispatch.workflow_name == "memory_reconsolidation" and not dispatch.arguments.run_id:
            # The same sleep intention can recur when new history builds up.
            # Replays of this particular decision still address the same run.
            dispatch.action_id += f"-{decision_tick}"
        dispatches.append(dispatch)
    return dispatches


def decision_goal_arguments(workflow_name: str, arguments: ActionArguments) -> ActionArguments:
    """Return a copy of the routed arguments, without instructions for a decision-goal workflow.

    A direct target in ``DECISION_GOAL_WORKFLOWS`` and a self-management start
    of one both lose ``instructions`` and ``instruction``. Self-management then
    starts the run with the decision text, unchanged (decision D28).
    """
    target = arguments.workflow_name if workflow_name == "self_management" and arguments.operation == "start" else workflow_name
    if target not in DECISION_GOAL_WORKFLOWS or arguments.run_id:
        return deepcopy(arguments)
    return ActionArguments.model_validate({key: value for key, value in arguments.payload().items()
                                           if key not in {"instructions", "instruction"}})


def body_lease(dispatch: ActionDispatch, workflows: list[WorkflowOption] | None = None) -> str:
    """Return the body that a dispatch claims for its whole run, or empty text.

    A start of ``minecraft`` or ``minecraft_project``, directly or through
    ``self_management``, claims the ``minecraft`` body. An update or a stop
    of a running task claims nothing new. A read-only observation shares the
    body and claims nothing.
    """
    arguments = dispatch.arguments
    target = dispatch.workflow_name
    if target == "self_management" and arguments.operation == "start":
        target = arguments.workflow_name
    operation = arguments.operation or ("update" if arguments.run_id else "start")
    if operation != "start":
        return ""
    if workflows is None:
        return BODY_WORKFLOWS.get(target, "")
    return next((option.exclusive_resource for option in workflows if option.name == target), "")


def resolve_conflicts(dispatches: list[ActionDispatch], groups: list[StimulusGroup],
                      workflows: list[WorkflowOption] | None = None, *,
                      request: CycleRequest | None = None) -> list[ActionDispatch]:
    """Reject the dispatches that conflict with a dispatch of higher priority. Deterministic.

    The host addresses self and workflow speech to the user. Charge those
    moves against the same turn as a direct reply to that person. A task
    that promises a result competes as a whole. Never start it privately
    after rejecting the public move. Distinct recipients and independent
    work can proceed. Only a released action claims a resource.
    """
    user_entity_id = request.user_entity_id if request is not None else None
    speaking: dict[ShardKey | None, DispatchPriority] = {}  # pm-lint: allow PM004 -- winner per recipient
    resolved = list(dispatches)
    acting: dict[tuple[ShardKey, bool], str] = {}
    sleep_action: str | None = None
    leases: dict[str, str] = {}
    updates: set[str] = set()
    for priority in dispatch_order(dispatches, groups, request):
        index = priority.index
        dispatch = dispatches[index]
        lease = body_lease(dispatch, workflows)
        spoken = dispatch.action_type in SPOKEN_ACTIONS
        recipient = partner_key(dispatch.group, user_entity_id)
        blocked = [resolved[key].action_id for key in priority.predecessors if resolved[key].status != "dispatched"]
        reason = ""
        channel = (dispatch.group, dispatch.workflow_name == "assistant" or dispatch.independent_activity)
        starts_sleep = dispatch.starts_memory_sleep()
        if blocked:
            reason = "dependency not released: " + ", ".join(blocked)
        elif sleep_action is not None:
            reason = f"higher-priority action {sleep_action} puts the character to sleep"
        elif starts_sleep and acting:
            reason = "a higher-priority action needs the character awake this cycle"
        elif channel in acting:
            reason = f"group {dispatch.group.kind}:{dispatch.group.ref} already acts through {acting[channel]}"
        elif lease and lease in leases:
            reason = f"body lease {lease} already claimed by {leases[lease]}"
        elif spoken and recipient in speaking:
            winner = speaking[recipient]
            accepted = resolved[winner.index]
            target = f"entity:{recipient.ref}" if recipient is not None else "user"
            reason = (f"public turn for {target} already claimed by {accepted.action_id} "
                      f"from {accepted.group.kind}:{accepted.group.ref} ({winner.turn.name})")
        updating = dispatch.arguments.operation == "update" or (
            bool(dispatch.arguments.run_id) and not dispatch.arguments.operation and dispatch.workflow_name != "self_management")
        if updating and dispatch.arguments.run_id in updates:
            reason = f"another group already revised run {dispatch.arguments.run_id} this cycle"
        if reason:
            rejected = dispatch.model_copy()
            rejected.status = "rejected"
            rejected.rejection_reason = reason
            resolved[index] = rejected
            continue
        acting[channel] = dispatch.action_id
        if spoken:
            speaking[recipient] = priority
        if starts_sleep:
            sleep_action = dispatch.action_id
        if updating:
            updates.add(dispatch.arguments.run_id)
        if lease:
            leases[lease] = dispatch.action_id
    return resolved


def anticipation_job(work: CycleWork, prompts: PhasePrompts, prefix: StoryPrefix,
                     dispatch: ActionDispatch) -> tuple[str, str, list[int]]:
    """Return the action words, the target name, and the expected entities of one dispatch."""
    request = work.request
    if dispatch.group.kind == "entity":
        target, entities = shard_label(dispatch.group, request), [int(dispatch.group.ref)]
    else:
        target = request.user_name
        entities = [request.user_entity_id] if request.user_entity_id is not None else []
    action = prefix.fill(prompts.action_words[dispatch.action_type]).format(
        target=target, workflow=dispatch.workflow_name)
    return action, target, entities


def anticipate(context: RoleContext, work: CycleWork, prompts: PhasePrompts, prefix: StoryPrefix,
               dispatch: ActionDispatch) -> list[ExpectationDraft]:
    """Return the expectations of one released dispatch. Runs in a worker thread and does not change ``work``."""
    action, target, entities = anticipation_job(work, prompts, prefix, dispatch)
    return expectations.anticipate(context, work, prefix, prompts, decision=dispatch.content, action=action,
                                   target=target, count=EXPECTATION_COUNT, entity_ids=entities,
                                   embedder=Embedder(context, work.records))


def select_routes(context: RoleContext, work: CycleWork) -> CycleWork:
    """Route character decisions without anticipating or executing their effects."""
    prompts = phase_prompts("route")
    # The route of a decision reads the prefix of the decision's group, like the decision itself.
    prefixes = {decision.group: StoryPrefix(work, group=decision.group, settings=role_model(context.runtime).render_settings(),
            capture_settings=role_model(context.runtime).capture_settings("main-cognition")) for decision in work.state.decisions}
    stop = role_model(context.runtime).cancel
    if role_model(context.runtime).model.connection.disable_threading:
        answers = [route(context, work, prompts, prefixes[decision.group], decision)
            for decision in work.state.decisions]
    else:
        with ThreadPoolExecutor(max_workers=DECISION_WORKERS) as executor:
            futures = [executor.submit(copy_context().run, route, context, work, prompts, prefixes[decision.group], decision)
                       for decision in work.state.decisions]
            answers = wait_model_futures(futures, stop)
    work.routes = routed_decisions(work, answers)
    proposals = action_dispatches(work.routes, provisional_tick(work))
    dispatches = resolve_prerequisites(resolve_same_cycle(proposals), {})  # pm-lint: allow PM005 -- no prerequisite action IDs have completed at this stage
    apply_action_limits(role_model(context.runtime), work.request, dispatches)
    dispatches = resolve_conflicts(dispatches, work.state.stimulus_groups,
                                   work.request.available_workflows or None, request=work.request)
    work.dispatches = dispatches
    return work


def anticipate_dispatches(context: RoleContext, work: CycleWork) -> CycleWork:
    """Add expectations only for the dispatches this owner can release."""
    prompts = phase_prompts("route")
    prefixes = {decision.group: StoryPrefix(work, group=decision.group, settings=role_model(context.runtime).render_settings(),
            capture_settings=role_model(context.runtime).capture_settings("main-cognition")) for decision in work.state.decisions}
    released = [item for item in work.dispatches if item.status == "dispatched"]
    stop = role_model(context.runtime).cancel
    if role_model(context.runtime).model.connection.disable_threading:
        drafts = [anticipate(context, work, prompts, prefixes[item.group], item) for item in released]
    else:
        with ThreadPoolExecutor(max_workers=DECISION_WORKERS) as executor:
            futures = [executor.submit(copy_context().run, anticipate, context, work, prompts, prefixes[item.group], item) for item in released]
            drafts = wait_model_futures(futures, stop)
    for dispatch, expected in zip(released, drafts, strict=True):
        dispatch.expectations = expected
    work.state.dispatches = [ActionDispatchRef(group=item.group, correlation_id=item.correlation_id,
                                               workflow=item.workflow_name, action_type=item.action_type)
                             for item in released]
    work.receipt("route", f"routed {len(work.routes)} decisions; released {len(released)} of "
                          f"{len(work.dispatches)} dispatches; {sum(len(item) for item in drafts)} expectations")
    return work


def run(context: RoleContext, work: CycleWork) -> CycleWork:
    """Route decisions, resolve dispatch conflicts, and anticipate released actions."""
    return anticipate_dispatches(context, select_routes(context, work))


__all__ = [
    "BODY_WORKFLOWS",
    "DECISION_GOAL_WORKFLOWS",
    "action_dispatches",
    "anticipate",
    "anticipation_job",
    "body_lease",
    "build_messages",
    "decision_goal_arguments",
    "group_of",
    "render_group_stimuli",
    "render_memories",
    "resolve_conflicts",
    "route",
    "routed_decisions",
    "run",
    "stable_action_id",
]
