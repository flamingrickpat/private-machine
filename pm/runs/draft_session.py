"""Continue one native agent session until its workflow accepts the draft.

A workflow that needs a native agent keeps one conversation open: the agent
writes a draft, the workflow validates it, and a rejection returns repair
feedback into the same conversation. Tools, draft state, and the eventual
commit stay with the workflow; this module only owns the turn loop.

Each turn runs against a real MCP descriptor file, so the agent sees exactly
the scoped services of this run. A validated draft ends the loop. Exhausted validation returns the final rejection.
Cancellation stops inference and closes the listeners before it returns.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
import json
from pathlib import Path
import time
from typing import TYPE_CHECKING, Generic, Mapping, TypeVar, Protocol

from fastmcp import FastMCP
from pm_workflows.runtime import WorkflowRuntime, AgentModel
from pm_workflows.working_target import AgentTarget

from pm.utils.llm_validation import format_error
from pm.constants import DEFAULT_VALIDATION_ATTEMPTS
from pm.llm.completion import AnswerAttemptsExhausted, SampleBudget
from pm.llm.concurrency import inference_admission
from pm.llm.workflow_sessions import ConfiguredAgentModel, native_request_policy
from pm.host.mcp_listeners import serve_services
from pm.llm.prompt_log import log_directory
from pm.memory.agent_tools import MemoryReadSession
from pm.memory.snapshot import GhostConflict

if TYPE_CHECKING:
    from pm_coder import SessionStore, Settings, SkillLibrary
    from pydantic_ai import Agent

T = TypeVar("T")


@dataclass(frozen=True)
class DraftValidation(Generic[T]):
    """A workflow-owned turn decision and its precise repair feedback."""

    accepted: bool
    value: T | None = None
    feedback: str = ""


@dataclass(frozen=True)
class DraftSessionResult(Generic[T]):
    """The validated value and the native conversation that produced it."""

    value: T | None
    session_ref: str
    validation_attempts: int


class DraftValidator(Protocol[T]):
    def validate(self, response: str) -> DraftValidation[T]: ...


@dataclass(frozen=True)
class GuardedDraftValidator(Generic[T]):
    owner: DraftValidator[T]
    memory: MemoryReadSession | None

    def validate(self, response: str) -> DraftValidation[T]:
        decision = self.owner.validate(response)
        if decision.accepted and self.memory is not None:
            try:
                with self.memory.guard():
                    pass
            except GhostConflict as error:
                return DraftValidation(False, feedback=format_error(error))
        return decision


def run_draft_session(
    runtime: WorkflowRuntime,
    *,
    run_id: str,
    prompt: str,
    servers: Mapping[str, FastMCP],
    validator: DraftValidator[T],
    artifact_dir: Path,
    timeout_seconds: float = 7200,
    enable_write: bool = False,
    memory: MemoryReadSession | None = None,
    skill_library: SkillLibrary | None = None,
    budget: SampleBudget | None = None,
) -> DraftSessionResult[T]:
    """Run scoped MCP tools and validate each completed native turn.

    The workflow owns tools, draft state, validation, and its eventual commit.
    Rejection adds feedback to the same conversation. It does not reset tools
    or replay edits. The native agent reconnects its MCP sessions and retains
    its transcript and tool receipts across transient transport failures.

    Optional ``memory`` supplies a stable workflow grant on another listener.
    The caller owns that read session and closes it after this call. Inspected
    source conflicts request repair in the same conversation. Validators must
    return decisions without commits. The owner guards sources again at commit.

    The caller must supply an activated model connection. Configuration and
    provider adaptation remain in ``pm.llm``. Cancellation stops inference and
    awaits cleanup before listeners close. Synchronous validators must respect
    cancellation beside their own effects. Logic errors reach the caller.
    """
    runtime.check_cancelled()
    if runtime.agent_model is None:
        raise ValueError("A draft session requires an activated model connection.")
    artifact_dir = Path(artifact_dir)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    target = runtime.environment.agent_target(artifact_dir)
    scoped_servers = dict(servers)
    if memory is not None:
        if "memory" in scoped_servers:
            raise ValueError("The memory service name is reserved for scoped read tools.")
        scoped_servers["memory"] = memory.server()
    guarded_validator = GuardedDraftValidator(validator, memory)

    with serve_services(scoped_servers) as descriptors:
        config = artifact_dir / "draft-mcp.json"
        config.write_text(json.dumps({"mcpServers": descriptors}, indent=2), encoding="utf-8")
        return asyncio.run(_run(runtime, runtime.agent_model, target, run_id, prompt, guarded_validator, config,
                                artifact_dir, timeout_seconds, enable_write, budget, skill_library))


async def close_native_model(agent: Agent[None, str]) -> None:
    """pm-coder supplies its own AsyncOpenAI client. Its creating loop must close it."""
    from pydantic_ai.models.wrapper import WrapperModel
    from pydantic_ai.models.openai import OpenAIChatModel
    model = agent.model
    while isinstance(model, WrapperModel):
        model = model.wrapped
    if not isinstance(model, OpenAIChatModel):
        raise TypeError("Native PM sessions require the configured OpenAI-compatible model.")
    await model.client.close()


async def _run(runtime: WorkflowRuntime, connection: AgentModel, target: AgentTarget, run_id: str, prompt: str,
               validator: DraftValidator[T], config: Path, artifact_dir: Path,
               timeout_seconds: float, enable_write: bool, budget: SampleBudget | None,
               skill_library: SkillLibrary | None) -> DraftSessionResult[T]:
    """Watch cancellation and the deadline even while MCP is reconnecting."""
    from pm_coder import ModelRequestPolicy, SessionStore, build_agent, build_settings, discover_workspace

    policy = connection.request_policy
    if policy is None:
        if isinstance(connection, ConfiguredAgentModel):
            policy = native_request_policy(connection.connection, runtime.stop_event)
        else:
            policy = ModelRequestPolicy(inference_admission(connection.base_url), runtime.stop_event,
                                        DEFAULT_VALIDATION_ATTEMPTS)
    budget = budget if budget is not None else SampleBudget(policy.validation_attempts)
    settings = build_settings(cwd=target.cwd, base_url=connection.base_url,
        api_key=connection.api_key, model=connection.model, context_window=connection.context_window,
        enable_thinking=connection.enable_thinking, live_test=connection.live_test,
        enable_write=enable_write, workspace_discovery=False, mcp_config=config, request_policy=policy,
        skill_library=skill_library)
    discovery = discover_workspace(settings)
    session = SessionStore.open(settings.cwd, run_id, log_root=log_directory() / "agents")
    session.context_window = settings.context_window
    agent = build_agent(settings, discovery, session, bash_machine=target.bash_machine,
                        bash_machine_user=target.user, with_subagent_tool=False, capture_stream=True)
    deadline = time.monotonic() + timeout_seconds
    task = asyncio.create_task(_draft_turns(runtime, agent, settings, session, prompt, validator, artifact_dir, budget))
    try:
        while not task.done():
            runtime.check_cancelled()
            if time.monotonic() >= deadline:
                raise TimeoutError("The native draft session exceeded its observation deadline.")
            await asyncio.wait({task}, timeout=0.05)
        return task.result()
    finally:
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await close_native_model(agent)


async def _draft_turns(runtime: WorkflowRuntime, agent: Agent[None, str], settings: Settings,
                       session: SessionStore, prompt: str, validator: DraftValidator[T],
                       artifact_dir: Path, budget: SampleBudget) -> DraftSessionResult[T]:
    """Keep one native transcript through reconnects and workflow repair turns."""
    from pm_coder import ModelOutputExhausted, connected_agent, run_turn

    attempts = 0
    async with connected_agent(agent, session):
        while True:
            runtime.check_cancelled()
            budget.take()
            try:
                turn = await run_turn(agent, settings, session, prompt)
            except ModelOutputExhausted as error:
                # MCP edits are already on the draft. Its validator can accept them without another turn.
                decision = validator.validate("")
                runtime.check_cancelled()
                with (artifact_dir / "draft-turns.jsonl").open("a", encoding="utf-8") as journal:
                    journal.write(json.dumps(  # pm-lint: allow PM007 -- native failure receipt on disk
                        {"attempt": attempts + 1, "session_ref": session.run_id,  # pm-lint: allow PM005 -- final JSONL wire record
                         "error": format_error(error), "accepted": decision.accepted, "feedback": decision.feedback}) + "\n")
                if decision.accepted:
                    return DraftSessionResult(decision.value, session.run_id, attempts + 1)
                raise AnswerAttemptsExhausted("", f"{format_error(error)}. {decision.feedback}") from error
            runtime.check_cancelled()
            decision = validator.validate(turn.response)
            runtime.check_cancelled()
            attempts += 1
            with (artifact_dir / "draft-turns.jsonl").open("a", encoding="utf-8") as journal:
                journal.write(json.dumps({"attempt": attempts, "session_ref": session.run_id,
                    "response": turn.response, "accepted": decision.accepted,
                    "feedback": decision.feedback, "duration_seconds": turn.duration_seconds,
                    "tokens_used": turn.tokens_used}, ensure_ascii=False) + "\n")
            if decision.accepted:
                return DraftSessionResult(decision.value, session.run_id, attempts)
            if not decision.feedback:
                raise ValueError("A rejected draft needs workflow validation feedback.")
            if budget.exhausted:
                raise AnswerAttemptsExhausted(turn.response, decision.feedback)
            prompt = "The backend did not accept the draft. Retain your edits and repair these errors:\n" + decision.feedback


__all__ = ["DraftValidation", "DraftSessionResult", "run_draft_session"]
