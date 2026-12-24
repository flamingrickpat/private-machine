"""Select an ordinary move through the existing character decision and route.

The host overview defines authority. This role writes proposals only.
It copies accepted mental state and never fabricates a new appraisal or GWT turn.
"""
from __future__ import annotations

from copy import deepcopy

from pm_workflows.python_role import RoleContext

from pm.context_render.budget import evidence_excerpt
from pm.context_render.turns import Turn
from pm.llm.completion import AnswerAttemptsExhausted
from pm.llm.role_model import role_model
from pm.records.cycle_records import ActionPlan
from pm.runs.role_io import write_report
from pm.utils import yaml_util
from pm.utils.llm_validation import format_error
from workflows.interaction.schemas import (
    InteractionDecision,
    InteractionOutcome,
    InteractionReceipt,
    InteractionRequest,
)
from workflows.main_cognition.affect import describe_mental_state, regulation_mode
from workflows.main_cognition.cycle_work import CycleRequest, CycleWork
from workflows.main_cognition.phases import decide, intake, route, triage
from workflows.main_cognition.phases.model import complete, phase_prompts
from workflows.main_cognition.schemas import (
    ActionArguments,
    AppraisalAffect,
    InhibitionVerdict,
    RouteChoice,
)
from workflows.main_cognition.story_prefix import StoryPrefix, shard_label
from workflows.public_speech.situational_guidance import GuidanceDisposition


def prepare_work(request: InteractionRequest) -> CycleWork:
    """Adapt accepted guidance to decision context without running cognitive phases."""
    previous = request.cycle.previous_state
    if previous is None:
        raise ValueError("Ordinary interaction requires accepted main guidance.")
    state = deepcopy(previous)
    state.stimulus_groups = intake.group_stimuli(request.cycle)
    if len(state.stimulus_groups) != 1:
        raise ValueError("An ordinary selection must cover exactly one partner group.")
    group = state.stimulus_groups[0]
    state.decisions = []
    state.dispatches = []
    state.workspace.ensure_shard(group.key)
    work = CycleWork(request=request.cycle, state=state, records=dict(request.cycle.records),
                     state_summary=request.cycle.state_summary)
    intake.set_tails(work)
    if request.cycle.early_triage is None:
        raise ValueError("Ordinary interaction requires accepted early triage.")
    work.triage = request.cycle.early_triage
    triage.rate_groups(work)
    relationship = state.mental_state.state_relationship
    partner_name = ""
    if relationship is not None and group.key.kind == "entity" and group.key.ref == str(relationship.entity_id):
        partner_name = shard_label(group.key, request.cycle)
    work.affect = AppraisalAffect(
        felt=describe_mental_state(state.mental_state, name=request.cycle.companion_name,
                                  partner_name=partner_name),
        regulation=regulation_mode(state.mental_state, state.mental_state),
    )
    return work


def classified_minecraft_start(cycle: CycleRequest, choice: RouteChoice) -> ActionArguments | None:
    """Recover the player's exact task when a triaged start reaches ordinary selection."""
    if choice.workflow_name != "minecraft" or choice.action_type != "ToolCallAndReply":
        return None
    if choice.arguments.operation not in {"", "start"} or choice.arguments.run_id or choice.arguments.workflow_name:
        return None
    if len(cycle.stimuli) != 1 or cycle.early_triage is None or len(cycle.early_triage.items) != 1:
        return None
    source = cycle.stimuli[0]
    item = cycle.early_triage.items[0]
    if source.entity_id is None or source.entity_id != cycle.user_entity_id or item.knoxel_id != source.knoxel_id:
        return None
    task = item.workflow_task
    if item.category == "Critical" or item.body_operation is not None or task is None or task.workflow_name != "minecraft":
        return None
    return ActionArguments(instructions=source.text, constraints=list(task.constraints))


def quiet_receipt(request: InteractionRequest, original: InteractionDecision,
                  selection: decide.DecisionSelection[InteractionDecision]) -> InteractionReceipt:
    """Keep the withheld proposal for interval review and the final guidance for reconsideration."""
    decision = selection.proposal
    inhibition = selection.inhibition
    if inhibition is not None and inhibition.verdict is InhibitionVerdict.SILENCE and not decision.variants:
        decision = decision.model_copy()
        decision.variants = list(original.variants)
        decision.plans = original.plans
    outcome = InteractionOutcome.Quiet
    if decision.guidance_disposition != GuidanceDisposition.Follow:
        outcome = InteractionOutcome.Reconsider
    return InteractionReceipt(selection_id=request.selection_id, source_ids=[item.knoxel_id for item in request.cycle.stimuli],
        outcome=outcome, decision=decision, inhibition=inhibition, dependencies=request.dependencies)


def selection_messages(work: CycleWork, prefix: StoryPrefix, *, later_reply: str | None) -> list[Turn]:
    """Render the ordinary choice with the same accepted-state prefix as main decisions."""
    exchange_instruction = (
        "This is an ordinary exchange after the accepted main context above. "
        "Choose whether to continue this conversation, stay quiet, or seek reconsideration. "
        "Earlier immediate purposes may already be fulfilled by delivered speech. "
        "Consider the newest turn together with unanswered questions. A follow-up can keep a question open. "
        "An unsent intention can be dropped, combined with a fresh answer or reconsidered. "
        "guidance_disposition is follow, decline, or suspend for this exchange. "
        "If the current situation makes prior guidance unsuitable, explain that mismatch in guidance_reason. "
        "This local choice does not rewrite durable intentions or establish a permanent wait. "
        "Set explicit_workflow_request=true only when the latest partner message directly asks you to perform "
        "the proposed task or requests status, an update, or cancellation of their existing run. "
        "Ideas, hypotheticals, questions about capability and your own initiatives do not qualify. "
        "Keep consequential task choices available for main cognition.\n"
        "The story writer receives your chosen action verbatim. Give only the move you want performed there. "
        "For an ordinary reply write a single short imperative sentence, usually under 20 words. "
        "Keep the purpose, any requested facts and essential constraints. Omit your reasoning, "
        "recaps and incidental details, even as examples of what to avoid. "
        "Repeated background details carry no obligation to mention them again. "
        "Example action after a concert: \"Admit you loved the encore, a little sheepishly.\" "
        "Choose silence with \"plans\": []. Never write an instruction to stay quiet as an action. "
        "Return the JSON object alone.")
    if later_reply is not None:
        # The decision template is filled after this text is appended. Keep
        # braces in quoted dialogue literal and leave room for the original ask.
        excerpt = evidence_excerpt(later_reply, prefix.settings.input_ceiling // 4)
        quoted = excerpt.replace("{", "{{").replace("}", "}}")
        exchange_instruction += (
            "\nYou are revisiting older input. You already answered a later message from this partner. "
            "Read your own words below. If they cover the older request, return plans=[] and stay quiet. "
            "An unanswered part, a distinct personal question or unfinished requested work can still matter. "
            "In that case choose only what remains, without repeating your report. "
            f"\nYour later reply was {quoted!r}")
    return decide.build_messages(work, phase_prompts("decide"), prefix, work.state.stimulus_groups[0],
                                 exchange_instruction=exchange_instruction)


def select_interaction(context: RoleContext, request: InteractionRequest) -> InteractionReceipt:
    """Choose one local reply, quiet outcome, or consequential reconsideration."""
    work = prepare_work(request)
    work.prepare_stimulus_summaries(role_model(context.runtime))
    group = work.state.stimulus_groups[0]
    prefix = StoryPrefix(work, group=group.key, settings=role_model(context.runtime).render_settings(),
        capture_settings=role_model(context.runtime).capture_settings("interaction"))
    messages = selection_messages(work, prefix, later_reply=request.later_reply)
    check = decide.decision_check(work, group)
    check.allow_parallel_activity = False
    try:
        answer = complete(context, messages, InteractionDecision, validation_context=check)
    except AnswerAttemptsExhausted as error:
        context.kernel_data.joinpath("interaction-decision-rejected.txt").write_text(format_error(error), encoding="utf-8")
        answer = decide.retained_decision(InteractionDecision, error, check)
        if not answer.variants and request.later_reply is None and not check.eligible_answer_ids:
            answer = InteractionDecision(plans=(ActionPlan(
                situation="There is a new message from the partner.",
                action="Answer the partner's latest message from the available evidence.",
                intended_effect="The partner receives a grounded response to this turn.",
                evidence_ids=tuple(key for key in group.stimulus_ids if key in check.evidence_ids)),))
    original = answer
    selection = decide.review_selection(context, work, group, original, messages, InteractionDecision, check)
    answer = selection.proposal
    inhibition = selection.inhibition
    if not answer.variants or (inhibition is not None and inhibition.verdict is InhibitionVerdict.SILENCE):
        return quiet_receipt(request, original, selection)
    source_ids = [item.knoxel_id for item in request.cycle.stimuli]
    decision = answer.action_decision(group)
    decision.intent = selection.intent
    work.state.decisions = [decision]
    work = route.select_routes(context, work)
    choice = work.routes[0].route
    classified_start = classified_minecraft_start(request.cycle, choice)
    explicit_request = (original.explicit_workflow_request and answer.explicit_workflow_request) or classified_start is not None
    classified_source_id: int | None = None
    # One ordinary decision has one primary route. An optional parallel assistant inquiry
    # cannot delay a partner's admissible request to start or update a worker.
    local_reply = choice.action_type == "Reply" and choice.workflow_name == "dialogue_story"
    dispatch = None
    if local_reply:
        work = route.anticipate_dispatches(context, work)
        dispatch = work.dispatches[0]
        dispatch.action_id = request.selection_id + ":reply"
        outcome = InteractionOutcome.Reply
    elif choice.workflow_name == "assistant" and choice.action_type == "ToolCall" and work.dispatches and work.dispatches[0].status == "dispatched":
        dispatch = work.dispatches[0]
        dispatch.action_id = request.selection_id + ":assistant"
        outcome = InteractionOutcome.WorkflowAction
    elif (explicit_request and answer.guidance_disposition == GuidanceDisposition.Follow
          and choice.action_type == "ToolCallAndReply" and work.dispatches
          and work.dispatches[0].status == "dispatched"
          and (choice.workflow_name == "self_management" and choice.arguments.operation in {"status", "update", "terminate"}
               or any(option.name == choice.workflow_name and option.routine_start
                      for option in decide.available_workflows(work)))):
        dispatch = work.dispatches[0]
        if classified_start is not None:
            classified_source_id = source_ids[0]
            dispatch.arguments = classified_start
        dispatch.action_id = request.selection_id + ":workflow"
        outcome = InteractionOutcome.WorkflowAction
    elif choice.action_type in {"Idle", "Ignore"} and answer.guidance_disposition == GuidanceDisposition.Follow:
        outcome = InteractionOutcome.Quiet
    else:
        outcome = InteractionOutcome.Reconsider
    return InteractionReceipt(selection_id=request.selection_id, source_ids=source_ids,
        outcome=outcome, decision=answer, intent=selection.intent, inhibition=inhibition, route=choice, dispatch=dispatch,
        dependencies=request.dependencies, classified_minecraft_source_id=classified_source_id)


def run(context: RoleContext) -> dict[str, str]:
    """Run the real kernel role and write its typed selection proposal."""
    assert context.runtime is not None, "Ordinary selection requires an active workflow runtime."
    request = InteractionRequest.model_validate(yaml_util.safe_load(
        context.runtime.environment.read_text("inbox/request.yaml")))
    result = select_interaction(context, request)
    write_report(context.runtime.environment, result)
    return {"status": "done", "summary": result.outcome.value}
