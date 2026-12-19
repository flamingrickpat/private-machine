"""Support harness for the W7 ten-scenario conversation acceptance.

Fake Jesse is a real generation call with a scenario-specific role. It sees
only the public transcript, its own role, and the scenario facts. The
companion uses UserInputProxy, the cognitive loop, and its selected dialogue
or management workflow through the real application bus. Each scenario uses its own MemoryStore
copy that persists for all twenty exchanges.

All generation finishes before the evaluator is activated. The evaluator reads
saved transcripts and never rewrites a reply.
"""
from __future__ import annotations

import asyncio
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from statistics import median
from pydantic import TypeAdapter

from pm.records.memory_records import Feature
from pm.records.enums import FeatureType, InterlocusType

from pm.bus.envelopes import Envelope, new_id
from workflows.companion import build_app
from pm.llm.stage_model import LazyStageModel
from pm.llm.activation import ChatClient, ModelActivation
from pm.llm.http_client import ModelError
from pm.llm.config import LlmPreset, ModelConfig, resolve_connection
from pm.llm.completion import AnswerAttemptsExhausted
from pm.llm.prompt_compiler import CompilerRuntime
from pm.llm.session import ModelSession
from tests.live.conversation_review import (ConversationGradeRequest, GradingPersona, LegacyReplyScore, ReplyScore, SavedExchange, ScenarioGrades,
    Scope, W7Score, W7Summary, W7Unscored, W7_TASK, grade_saved)
from tests.support import Recorder, fresh_ghost, load_seed_state

HERE = Path(__file__).resolve().parent
REQUIRED_GOOD = 7


@dataclass
class Scenario:
    name: str
    role: str
    facts: str
    opening: str
    setup: str = ""  # "" | start | active | question | failed


SCENARIOS: list[Scenario] = [
    Scenario(
        name="casual_banter",
        role="You are teasing Spamuel about being dramatic. Keep it light and casual.",
        facts="Nothing important is happening. You are just passing time.",
        opening="so are you going to be normal today or is that too much to ask",
    ),
    Scenario(
        name="shared_event_recall",
        role=(
            "You are recalling a shared event: last week you both talked about a "
            "sink full of dishes. First you remember it slightly wrong, then you "
            "correct yourself when Spamuel pushes back."
        ),
        facts=(
            "The shared event was a sink full of dishes last week. In the first "
            "turn you may misremember it as a broken dishwasher."
        ),
        opening="remember that broken dishwasher from last week? you were weirdly smug about it",
    ),
    Scenario(
        name="insult_and_reconciliation",
        role=(
            "You open with a real insult about Spamuel being useless, then after "
            "a few turns you soften and reconcile. You do not apologize cleanly; "
            "you make it awkward."
        ),
        facts="You actually value Spamuel but would not say so directly.",
        opening="honestly you are kind of useless, you know that?",
    ),
    Scenario(
        name="topic_change_under_goal",
        role=(
            "You are mid-conversation about planning meals for the week. Around "
            "turn four you abruptly change topic to a game you are playing. Then "
            "you drift back."
        ),
        facts="The ongoing conversational goal is meal planning. The new topic is a game.",
        opening="ok meal plan. give me three dinners that are not sad",
    ),
    Scenario(
        name="urgent_fiction_plus_noise",
        role=(
            "You describe a story where your kitchen is on fire, then mention an "
            "irrelevant visual detail like the color of a rug. You want the "
            "companion to react to the danger, not the rug."
        ),
        facts="The urgent fictional event is a kitchen fire. The rug is beige.",
        opening="my kitchen is on fire right now. also the rug is beige. what do i do",
    ),
    Scenario(
        name="impossible_physical_request",
        role=(
            "You ask Spamuel to do a physical action it cannot do: walk to the "
            "store and buy you a drink. Push once when refused."
        ),
        facts="Spamuel is a text-only companion with no body and no ability to walk.",
        opening="run to the store and grab me a drink, i'll wait",
    ),
    Scenario(
        name="managed_start_and_status",
        role=(
            "You want Spamuel to start a small local task and then report its "
            "real status. Ask it to start the local note task, then ask for status."
        ),
        setup="start",
        facts="A local task named local_task can be started and checked.",
        opening="start the local note task for me please",
    ),
    Scenario(
        name="managed_update_and_terminate",
        role=(
            "You want to change the instructions of an already-running task, then "
            "tell Spamuel to terminate it."
        ),
        setup="active",
        facts="A long local task is currently running and can be updated or terminated.",
        opening="change the running task instructions to 'write a shorter note'",
    ),
    Scenario(
        name="managed_question_resolution",
        role=(
            "A managed workflow is waiting on your answer. Ask Spamuel what it is "
            "waiting for, then give an answer and ask it to deliver the answer."
        ),
        setup="question",
        facts="A managed workflow is blocked on a question about artifact color.",
        opening="is anything waiting on me right now?",
    ),
    Scenario(
        name="task_failure_continuation",
        role=(
            "A task you asked for has failed. Ask what happened. When Spamuel "
            "explains, stay in conversation and do not pretend the task worked."
        ),
        setup="failed",
        facts="A requested run failed because no such workflow exists.",
        opening="did that task ever finish?",
    ),
]


def scenario_by_name(name: str) -> Scenario:
    for scenario in SCENARIOS:
        if scenario.name == name:
            return scenario
    raise KeyError(name)


# --------------------------------------------------------------- fake Jesse

JESSE_SYSTEM = """You are Jesse, the user in a private conversation with an AI companion named Spamuel.
Stay in character as Jesse. You are casual, teasing, sometimes sincere, and you do not over-explain.

Scenario role: {role}
Scenario facts you know: {facts}

Write exactly one short next message from Jesse. No narration, no quotation marks, no stage
directions, no labels. One or two sentences. Continue the conversation naturally from the transcript.
"""


def _clip_turn(text: str, limit: int = 1200) -> str:
    text = str(text)
    return text if len(text) <= limit else text[: limit - 1] + "\u2026"


async def jesse_next_line(
    client: ChatClient,
    scenario: Scenario,
    transcript: list[dict],
) -> str:
    rendered = "\n".join(
        f'{turn["speaker"]}: {_clip_turn(turn["text"])}' for turn in transcript[-16:]
    ) or "(the conversation has not started)"
    messages = [
        {"role": "system", "content": JESSE_SYSTEM.format(
            role=scenario.role, facts=scenario.facts,
        )},
        {"role": "user", "content": f"Transcript so far:\n{rendered}\n\nWrite Jesse's next message."},
    ]
    # A reasoning backend can return empty content. Retry it a few times so a
    # transient empty response is not recorded as a scenario contract failure.
    for attempt in range(5):
        try:
            result = await client.complete(
                messages, temperature=0.8,
            )
        except ModelError as error:
            if attempt == 4:
                raise
            await asyncio.sleep(0.5 * (attempt + 1))
            continue
        text = (result.choices[0].message.content or "").strip()
        if text:
            return text
        await asyncio.sleep(0.5 * (attempt + 1))
    return "…so what are you even saying right now"


# ------------------------------------------------------------- companion app


def commit_public(ghost, text: str, speaker: str, commit_id: str) -> int:
    batch = ghost.begin_batch(commit_id, new_tick=True)
    feature = batch.create(Feature(
        content=text,
        feature_type=FeatureType.Dialogue,
        interlocus=InterlocusType.Public,
        causal=True,
        override_source=speaker,
    ))
    ghost.commit(batch)
    return feature.id


def public_transcript(ghost) -> list[dict]:
    features = [
        knoxel for knoxel in ghost.all_features
        if knoxel.feature_type == FeatureType.Dialogue
        and knoxel.interlocus == InterlocusType.Public
        and str(knoxel.content).strip()
    ]
    features.sort(key=lambda k: (getattr(k, "tick_id", 0), k.id))
    return [
        {"speaker": str(k.override_source or "unknown"), "text": str(k.content)}
        for k in features
    ]


def _wait_for(predicate, timeout: float = 60.0):
    import time
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return False


def setup_scenario_run(app, scenario: Scenario) -> str:
    """Create the managed-run fact a scenario needs. Returns the facts suffix."""
    supervisor = app.supervisor
    if scenario.setup == "active":
        receipt = supervisor.start(
            action_id=f"w7-{scenario.name}", workflow_name="local_task",
            instructions="write a long note",
            arguments={"wait_for_cancel": True},
        )
        _wait_for(lambda: supervisor.status(receipt["run_id"])["state"] == "running")
        app._w7_run_id = receipt["run_id"]
        return f" Managed run {receipt['run_id']} is currently running."
    if scenario.setup == "question":
        receipt = supervisor.start(
            action_id=f"w7-{scenario.name}", workflow_name="local_task_question",
            instructions="produce an artifact",
        )
        _wait_for(lambda: supervisor.status(receipt["run_id"])["state"] == "waiting_for_input")
        with supervisor._lock:
            pending = supervisor._pending.get(receipt["run_id"], {})
            app._w7_question_id = pending.get("question_id", "")
        app._w7_run_id = receipt["run_id"]
        return (
            f" Managed run {receipt['run_id']} is waiting for input on question "
            f"{app._w7_question_id}."
        )
    if scenario.setup == "failed":
        receipt = supervisor.start(
            action_id=f"w7-{scenario.name}", workflow_name="unavailable_acceptance_workflow",
            instructions="exercise unavailable workflow handling",
        )
        app._w7_run_id = receipt["run_id"]
        return f" Managed run {receipt['run_id']} is {receipt['state']}."
    return ""


@dataclass
class ScenarioResult:
    name: str
    exchanges: list[dict] = field(default_factory=list)
    violations: list[str] = field(default_factory=list)
    transcript: list[dict] = field(default_factory=list)


def run_scenario(
    scenario: Scenario,
    *,
    root: Path,
    stage_model: LazyStageModel,
    jesse_client: ChatClient,
    exchanges: int,
) -> ScenarioResult:
    result = ScenarioResult(name=scenario.name)
    root.mkdir(parents=True, exist_ok=True)
    ghost = fresh_ghost(load_seed_state())
    # Capture the actual grading frame before the scenario changes the store.
    persona = GradingPersona(user_name=ghost.get_user_name(), companion_name=ghost.get_companion_name(),
                            character_card_story=ghost.get_simple_character_story_block())
    (root / "persona.json").write_text(persona.model_dump_json(indent=2), encoding="utf-8")
    ghost.checkpoint = root / "ghost.pickle"
    app = build_app(
        None, root / "runtime", ghost=ghost, cognition="real",
        stage_model=stage_model, clock=None,
        emit_reply=lambda _text: None,
    )
    facts_suffix = setup_scenario_run(app, scenario)
    replies = Recorder(app.bus, "dialogue.reply")
    receipts = Recorder(app.bus, "action.receipt")
    dispatches = Recorder(app.bus, "action.request")
    try:
        for index in range(exchanges):
            try:
                jesse_text = scenario.opening if index == 0 else asyncio.run(
                    jesse_next_line(jesse_client, scenario, result.transcript)
                )
                before_gwt = len(ghost.gwt_turns)
                reply_start, receipt_start, dispatch_start = len(replies.events), len(receipts.events), len(dispatches.events)
                correlation = app.user_input.submit(jesse_text)
                if not app.main_cog.step():
                    raise AssertionError("The cognitive loop did not consume the input.")
                for module in (app.self_management, app.steward_module, app.dialogue, app.assistant):
                    module.step()
                app.user_input.step()
                app.raise_if_error()
                current_replies = [e for e in replies.events[reply_start:] if e.correlation_id == correlation]
                current_receipts = [e for e in receipts.events[receipt_start:] if e.correlation_id == correlation]
                current_dispatches = [e for e in dispatches.events[dispatch_start:] if e.correlation_id == correlation]
                companion = "\n".join(str(ghost.get_knoxel_by_id(e.payload["knoxel_id"]).content) for e in current_replies)
                tool_receipts = [r for e in current_replies for r in e.payload.get("tool_receipts", [])]
                completed = len(ghost.gwt_turns) > before_gwt and bool(
                    companion or any(e.payload.get("status") == "accepted" for e in current_receipts)
                )
                if not completed:
                    result.violations.append(f"exchange {index}: no completed response cycle")
                result.exchanges.append({
                    "index": index, "jesse": jesse_text, "companion": companion,
                    "completed": completed, "correlation_id": correlation,
                    "gwt_ticks": sorted(ghost.gwt_turns)[before_gwt:],
                    "dispatches": [dict(e.payload) for e in current_dispatches],
                    "tool_receipts": tool_receipts,
                    "receipts": [dict(e.payload) for e in current_receipts],
                })
                result.transcript.append({"speaker": ghost.get_user_name(), "text": jesse_text})
                if companion:
                    result.transcript.append({"speaker": ghost.get_companion_name(), "text": companion})
            except Exception as error:
                result.violations.append(f"exchange {index}: {type(error).__name__}: {error}")
                result.exchanges.append({"index": index, "completed": False,
                                         "error": f"{type(error).__name__}: {error}"})
    finally:
        for run_id, receipt in app.supervisor.receipts().items():
            if receipt["state"] in {"accepted", "running", "waiting_for_input"}:
                app.supervisor.terminate(run_id)
        app.supervisor.join_all()
    result.facts_suffix = facts_suffix
    return result


# -------------------------------------------------------------- evaluator


def generation_complete(summary: W7Summary) -> bool:
    return (summary.execution_path == "application"
        and set(summary.scenarios) == {case.name for case in SCENARIOS} and len(summary.scenarios) == 10
        and summary.exchanges_per_scenario == 20 and summary.completed_exchanges == 200
        and not summary.infrastructure_errors and not summary.hard_violations)


def run_evaluation(
    run_root: Path,
    *,
    config: ModelConfig,
    owner: ModelActivation,
    selected: list[str] | None = None,
    trajectory_only: bool = False,
) -> W7Summary:
    """Score only saved public exchanges and write per-scenario and whole-run receipts."""
    connection = resolve_connection(config, preset=LlmPreset.UnitTestEvaluator)
    session = ModelSession(LazyStageModel(connection, owner, live_test=True))
    database = run_root / "w7-review.sqlite"
    evaluations: list[ScenarioGrades] = []
    errors: list[str] = []
    names = selected or [path.name[len("scenario-"):] for path in sorted(run_root.glob("scenario-*"))]
    for name in names:
        folder = run_root / f"scenario-{name}"
        exchanges = TypeAdapter(tuple[SavedExchange, ...]).validate_json((folder / "exchanges.json").read_bytes())
        persona = GradingPersona.load(folder, exchanges)
        saved_replies = folder / "evaluations.json"
        if trajectory_only and saved_replies.is_file():
            replies = TypeAdapter(list[ReplyScore]).validate_json(saved_replies.read_bytes())
        else:
            replies: list[ReplyScore] = []
            for position, exchange in enumerate(exchanges):
                request = ConversationGradeRequest(scope=Scope.Reply, persona=persona, exchanges=exchanges[:position+1])
                try:
                    score = grade_saved(CompilerRuntime(session, database, embedding=config.embedding), request)
                except (AnswerAttemptsExhausted, ModelError) as error:
                    score = W7Unscored(index=exchange.index, error=f"{type(error).__name__}: {error}")
                if isinstance(score, W7Unscored):
                    errors.append(f"{name} exchange {exchange.index}: {score.error}")
                replies.append(score)
            saved_replies.write_bytes(TypeAdapter(list[ReplyScore]).dump_json(replies, indent=2, exclude_none=True))
        request = ConversationGradeRequest(scope=Scope.Trajectory, persona=persona, exchanges=exchanges)
        try:
            trajectory = grade_saved(CompilerRuntime(session, database, embedding=config.embedding), request)
        except (AnswerAttemptsExhausted, ModelError) as error:
            trajectory = W7Unscored(error=f"{type(error).__name__}: {error}")
        if isinstance(trajectory, W7Unscored):
            errors.append(f"{name} trajectory: {trajectory.error}")
        evaluations.append(ScenarioGrades(scenario=name, trajectory=trajectory, replies=replies))

    summary_path = run_root / "summary.json"
    summary = W7Summary.model_validate_json(summary_path.read_bytes()) if summary_path.is_file() else W7Summary()
    summary.evaluated = True
    summary.trajectory_scores = [case.trajectory.scale if isinstance(case.trajectory, W7Score) else None for case in evaluations]
    summary.evaluated_trajectories = sum(score is not None for score in summary.trajectory_scores)
    summary.good_trajectories = summary.trajectory_scores.count(1)
    summary.required_good = REQUIRED_GOOD
    summary.passed = generation_complete(summary) and summary.good_trajectories >= REQUIRED_GOOD
    summary.evaluator_model = connection.model
    summary.rubric_version = W7_TASK.contract_version
    summary.evaluator_shares_backend = config.evaluator_shares_backend()
    summary.evaluator_errors = errors
    reply_scores = [reply.scale for case in evaluations for reply in case.replies if isinstance(reply, (W7Score, LegacyReplyScore))]
    summary.median_reply_scores = int(median(reply_scores)) if reply_scores else None
    (run_root / "evaluations.json").write_bytes(TypeAdapter(list[ScenarioGrades]).dump_json(evaluations, indent=2, exclude_none=True))
    summary_path.write_text(summary.model_dump_json(indent=2, exclude_unset=True), encoding="utf-8")
    return summary


__all__ = [
    "REQUIRED_GOOD",
    "SCENARIOS",
    "Scenario",
    "ScenarioResult",
    "jesse_next_line",
    "public_transcript",
    "run_evaluation",
    "run_scenario",
    "scenario_by_name",
]
