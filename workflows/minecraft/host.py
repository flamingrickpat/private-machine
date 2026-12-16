"""Managed-run tools for the Minecraft body workflow.

This module owns the tool factories and request context that a Minecraft
managed run receives: the scoped body transport, the planning reasoner, the
body lease, the persona context, and the project memory grant. The body
workflow itself lives in ``workflows/minecraft`` and
``workflows/minecraft_project``; the transport lives in
``workflows/minecraft_body``. The assembly resolves the endpoint and passes it
here, so a real run needs no environment variable.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from workflows.minecraft_project.services import ProjectAuditOwner
from workflows.minecraft.persona import MinecraftPersona
from threading import Event
from typing import TYPE_CHECKING, Literal
from pydantic import BaseModel, Field, JsonValue
from pm import shard_constants, vclock
from pm.context_render.window import ShardContextCandidates, ShardContextRequest
from pm.records.base import RecordScope
from pm.records.memory_records import ActionSchemaRecord
from workflows.main_cognition.run_outcomes import RunAudience, include_outcomes, partner_runs, recent_runs
from pm.records.workspace import GlobalWorkspace, ShardKey
from pm.llm.mcp_config import MinecraftConfig
from pm.llm.stage_model import LazyStageModel
from pm.runs.role_runtime import PMWorkflowRuntime
from workflows.minecraft_body.mcp_client import DEFAULT_MCP_URL, MinecraftTransport, MinecraftTransportSettings
from workflows.minecraft_body.ownership import BodyOwnership
from workflows.minecraft.runtime import MinecraftBodyLease, MinecraftWorkflowRuntime
from pm.memory.agent_tools import MemoryToolConfig, MemoryRefreshScope, accepted_in_world_view

if TYPE_CHECKING:
    from pm.memory.embeddings import EmbeddingService
    from pm.memory.store import MemoryStore


@dataclass(frozen=True, slots=True)
class MinecraftRuntimeOwner:
    transport: MinecraftTransport
    project_audit: ProjectAuditOwner | None = None
    evidence_sources: dict[str, Path] = field(default_factory=dict[str, Path])

    ownership: BodyOwnership | None = None

    def build_runtime(self, runtime: PMWorkflowRuntime, run_id: str) -> MinecraftWorkflowRuntime:
        return MinecraftWorkflowRuntime(environment=runtime.environment, stop_event=runtime.stop_event,
            tools=runtime.tools, propagate_python_errors=runtime.propagate_python_errors,
            agent_model=runtime.agent_model, mcp_servers=runtime.mcp_servers, child_factory=runtime.child_factory,
            classification_models=runtime.classification_models, classification_session=runtime.classification_session,
            model_session=runtime.model_session, embedding_service=runtime.embedding_service,
            managed_boundary=runtime.managed_boundary, tool_call_config=runtime.tool_call_config,
            memory_store=runtime.memory_store, memory_context=runtime.memory_context,
            minecraft_transport=self.transport, body_lease=MinecraftBodyLease(self.transport.settings.endpoint, run_id, self.ownership, self.transport.leases),
            project_audit=self.project_audit, evidence_sources=self.evidence_sources.copy())


def build_minecraft_module_tools(plan_model: LazyStageModel | None = None,
                                 mcp_url: str | None = None, *,
                                 configuration: MinecraftConfig | None = None) -> MinecraftRuntimeOwner:
    """Build the transport for this configured body."""
    if configuration is None:
        settings = MinecraftTransportSettings(endpoint=mcp_url or DEFAULT_MCP_URL)
    else:
        settings = MinecraftTransportSettings(endpoint=configuration.mcp_url,
                                              worker_images=configuration.worker_images,
                                              request_timeout_seconds=configuration.request_timeout_seconds)
    return MinecraftRuntimeOwner(MinecraftTransport(settings, plan_model))


@dataclass(frozen=True, slots=True)
class ProjectMemoryOwner:
    embeddings: EmbeddingService | None

    def create(self, store: MemoryStore, cancel: Event) -> MemoryToolConfig:
        return project_memory_config(store, cancel, self.embeddings)


def project_memory_config(store: MemoryStore, cancel: Event,
                         embeddings: EmbeddingService | None = None) -> MemoryToolConfig:
    view = accepted_in_world_view(store)
    return MemoryToolConfig(store, view, semantic=True, lexical=True, graph=True,
        embeddings=embeddings, cancel=cancel, refresh_scope=MemoryRefreshScope.AcceptedInWorld)


class MinecraftDispatch(BaseModel):
    """The supervisor supplies these accepted IDs independently of model arguments."""
    action_id: int | None = Field(default=None, alias="_public_action_schema_id")
    original_id: int | None = Field(default=None, alias="_public_original_request_id")

class MinecraftRequestContext(BaseModel):
    persona_context: MinecraftPersona


@dataclass(frozen=True, slots=True)
class MinecraftContextOwner:
    """Capture a workflow's own shard at launch, resume or a new child session.

    First use can precede a workflow's first event in main cognition. Open
    that shard on a private copy and never mutate the accepted workspace.
    The supervisor pins the source IDs, not the wording of a model instruction.
    """

    workflow: Literal["minecraft", "minecraft_project"]

    def capture(self, store: MemoryStore, arguments: Mapping[str, JsonValue]) -> MinecraftRequestContext:  # pm-lint: allow PM004 -- serialized managed-run arguments
        """Use the accepted request's scope and omit the question supplied separately as the goal."""
        dispatch = MinecraftDispatch.model_validate(arguments)
        with store.lock:
            scope = RecordScope()
            excluded: frozenset[int] = frozenset()
            if dispatch.original_id is not None:
                scope = store.snapshot([dispatch.original_id]).get(dispatch.original_id).scope
                excluded = frozenset({dispatch.original_id})
            elif dispatch.action_id is not None:
                scope = store.snapshot([dispatch.action_id]).get(dispatch.action_id).scope
            partner = None
            if dispatch.action_id is not None:
                action = store.snapshot([dispatch.action_id]).get(dispatch.action_id)
                if not isinstance(action, ActionSchemaRecord) or action.scope != scope:
                    raise ValueError("The Minecraft task must share its dispatch action's scope.")
                partner = RunAudience.model_validate(action.metadata).partner
            return MinecraftRequestContext(persona_context=self.capture_persona(store, (scope,), excluded, partner))

    def refresh(self, runtime: MinecraftWorkflowRuntime, previous: MinecraftPersona) -> MinecraftPersona:
        """A new planner, body session or specialist keeps the grant and reads a new frontier."""
        if runtime.memory_store is None:
            raise RuntimeError(f"{self.workflow} requires the managed runtime's memory store to refresh its shard.")
        grant = previous.window.request
        with runtime.memory_store.lock:
            return self.capture_persona(runtime.memory_store, grant.scopes, grant.excluded_ids, previous.partner_entity_id)

    def capture_persona(self, store: MemoryStore, scopes: tuple[RecordScope, ...],
                        excluded_ids: frozenset[int], partner_entity_id: int | None = None) -> MinecraftPersona:
        """Render the window and native shard against exactly one membership under the store lock."""
        from workflows.main_cognition.action_request import prepare_request_workspace
        from workflows.main_cognition.schemas import ActionRequest, RequestShard
        from workflows.public_speech.shard_context import shard_story

        view = store.snapshot()
        main = store.latest_main_state(view)
        tick = main.tick_id if main is not None else None
        key = ShardKey(kind="workflow", ref=self.workflow)
        workspace = prepare_request_workspace(main.workspace if main is not None else GlobalWorkspace(), key, None)
        companion = store.get_companion_name()
        user = store.get_user_name()
        candidates = ShardContextCandidates.read(view, ShardContextRequest(
            companion_name=companion, user_name=user, main_tick=tick, as_of_utc=vclock.utcnow(),
            scopes=scopes, excluded_ids=excluded_ids))
        window = candidates.capture()
        # A long opening message can crowd older lines out of the persona.
        # They must not reappear as new activity after the first tool call.
        limit = shard_constants.RECENT_EXPERIENCE_ITEMS
        opening = (*candidates.dialogue[-limit:], *candidates.thoughts[-limit:])
        request = ActionRequest(group=key, gwt_tick=tick, shard_window=window,
            shards=[RequestShard(name=self.workflow, shard=workspace.shard(key))])
        reports: list[str] = []
        if partner_entity_id is not None:
            scope, = scopes
            runs = [run for run in partner_runs(store, partner_entity_id, scope, view)
                    if run.workflow_name in {"minecraft", "minecraft_project"}]
            for run in include_outcomes(view, recent_runs(runs), scope):
                if run.outcome_id is not None:
                    reports.append(f"Report #{run.outcome_id}. {run.outcome}")
        return MinecraftPersona(companion_name=companion, user_name=user,
            partner_entity_id=partner_entity_id, prior_reports=tuple(reports),
            character_card=store.get_simple_character_story_block(), workspace=shard_story(view, request, companion),
            window=window.receipt(), opening_activity_ids=tuple(item.record_id for item in opening))
