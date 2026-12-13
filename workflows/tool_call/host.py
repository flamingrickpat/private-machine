"""The managed-run binding of the tool_call workflow.

The assembly registers :func:`build_workflow_spec` under ``tool_call`` only
when the model configuration names at least one MCP server. Import and
specification construction open no connection and start no work.

:meth:`ToolCallContextCapture.capture` pins the session context to the cycle that chose the
action. Self-management stores the id of that action record in the run
arguments (``_public_action_schema_id``). The record holds the frozen action
request of that cycle: the decision, its stimuli, and its workspace shards.
A launch-time view of the store cannot name that cycle by itself.
"""
from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, JsonValue

from pm import vclock
from pm.context_render.records import RecordEvidence
from pm.context_render.window import (
    ShardContextRequest, WindowIdentities, capture_shard_context, native_private_feature, private_thought_text, public_line,
)
from pm.llm.mcp_config import ToolCallConfig
from pm.memory.store import MemoryStore
from pm.records.media import alt_text_view, image_ids, metadata_media, RecordImage
from pm.records.enums import FeatureType
from pm.records.memory_records import ActionSchemaRecord, Feature
from pm.records.workspace import SELF_SHARD, ShardKey
from pm.runs.workflow_spec import WorkflowSpec

from workflows.main_cognition.schemas import ManagedRunView, PendingDispatch
from workflows.tool_call.report import retain_interrupted_report
from workflows.tool_call.schemas import (
    ContextRecord, ToolContextEvidence, PinnedDispatch, SourceAction, SourceStimulus, ToolCallContext, TurnSummary,
)

WORKFLOW_NAME = "tool_call"

WORKFLOW_DESCRIPTION = (
    "Use the companion's own MCP tools for one concrete goal, in one continuous work session with every tool "
    "listed here. The decision text is the goal; arguments.tool_goal can add one short concrete goal. "
    "Returns the result, failures, artifacts, and uncertainty. Use ToolCallAndReply to speak about the result, "
    "ToolCall to use it privately. Tools available now:"
)


@dataclass(frozen=True, slots=True)
class ToolContextSettings:
    turn_limit: int


class ToolCallDispatch(BaseModel):
    tool_call_context: ToolCallContext
    tool_goal: str


@dataclass(frozen=True, slots=True)
class ToolCallContextCapture:
    settings: ToolContextSettings

    def capture(self, store: MemoryStore, arguments: Mapping[str, JsonValue]) -> ToolCallDispatch:  # pm-lint: allow PM004 -- serialized managed-run arguments
        """Return the ``tool_call_context`` request field for one launch.

        With a pinned source action, the context is that cycle's decision,
        stimuli, workspace shard story, feeling, and the GWT turns up to that
        cycle. A pinned dispatch keeps its original window, even if a newer
        thought or dialogue turn exists by launch. A missing shard or source
        is an invalid dispatch. A direct operator run reads the launch window
        and newest GWT turns. The supervisor calls this under the store
        lock. It makes no commit, model call, or network request.
        """
        pinned = PinnedDispatch.model_validate(arguments)
        companion = store.get_companion_name()
        source = None
        records: list[ContextRecord] = []
        if pinned.action_schema_id is not None:
            action = store.get_knoxel_by_id(pinned.action_schema_id)
            if not isinstance(action, ActionSchemaRecord):
                raise ValueError(f"The pinned source action {pinned.action_schema_id} is not an action record.")
            stored = PendingDispatch.model_validate(action.metadata)
            request = stored.dispatch_payload
            tick = request.gwt_tick
            required = {SELF_SHARD, request.group}
            if request.partner_entity_id is not None:
                required.add(ShardKey(kind="entity", ref=str(request.partner_entity_id)))
            absent = required.difference(item.shard.key for item in request.shards)
            if absent:
                raise KeyError(f"Tool call {action.id} at main tick {tick} requires missing shards {absent}.")
            window = request.shard_window
            if window is None:
                raise ValueError(f"Tool call {action.id} at main tick {tick} has no captured shard window.")
            if tick is None:
                raise ValueError(f"Tool call {action.id} has no main guidance tick.")
            if request.group.kind == "entity":
                window = window.for_partner(int(request.group.ref))
            elif request.partner_entity_id is not None and any(
                    line.partner_id != request.partner_entity_id for line in window.dialogue):
                window = window.addressed()
            revisions = window.source_revisions()
            stimulus_ids = {item.knoxel_id for item in request.stimuli}
            ids = stimulus_ids.union(revisions)
            weighted: dict[int, float] = {}  # pm-lint: allow PM004 -- activation by accepted record ID
            tail_ids: set[int] = set()
            partner_ids: set[int] = set()
            for shard in request.shards:
                ids.update(shard.shard.item_ids())
                ids.update(shard.shard.tail_ids)
                if shard.shard.key.kind == "entity" and int(shard.shard.key.ref) == request.partner_entity_id:
                    partner_ids.update(shard.shard.item_ids())
                    partner_ids.update(shard.shard.tail_ids)
                for item in shard.shard.items:
                    weighted[item.record_id] = max(weighted.get(item.record_id, 0.0), item.activation_at_entry)
                tail_ids.update(shard.shard.tail_ids)
            missing = ids.difference(store.revisions)
            if missing:
                raise KeyError(f"Tool call {action.id} at main tick {tick} requires missing records {sorted(missing)}.")
            # Only resolve the two names needed by the pinned native entity
            # tail. No history that arrived after dispatch can join this view.
            identity_ids = {key for key in (store.get_entity_id(companion), request.partner_entity_id)
                            if key is not None and key <= window.frontier_id}
            view = store.snapshot(ids | identity_ids)
            identities = WindowIdentities.from_view(view, window.request)
            records = [ContextRecord(record_id=key, revision=revisions.get(key, view.revisions[key]),
                                     record_class=type(view.get(key)).__name__) for key in sorted(ids | identity_ids)]
            evidence: list[ToolContextEvidence] = []
            for record_id in sorted(ids - stimulus_ids - revisions.keys()):
                record = view.get(record_id)
                if not window.request.visible(record):
                    continue
                text = record.content
                if isinstance(record, Feature):
                    if not native_private_feature(record, companion, identities.companion_id):
                        continue
                    if record.feature_type == FeatureType.Dialogue:
                        if record_id not in partner_ids or record_id > window.frontier_id:
                            continue
                        line = public_line(view, record, window.request, identities)
                        if line is None or line.partner_id != request.partner_entity_id:
                            continue
                        text = line.with_listener(window.request.address_dialogue).render()
                    else:
                        text = private_thought_text(record, companion)
                evidence.append(ToolContextEvidence(record=RecordEvidence(knoxel_id=record_id,
                    revision=view.revisions[record_id], tick_id=record.tick_id, text=text,
                    kind=type(record).__name__, provenance=record.provenance),
                    activation=weighted.get(record_id, 0.0), in_recent_tail=record_id in tail_ids))
            source = SourceAction(
                action_schema_id=action.id, action_id=stored.action_id, tick_id=tick,
                correlation_id=stored.dispatch_correlation, decision=action.content,
                action_type=action.action_type.value, group=f"{request.group.kind}:{request.group.ref}",
                partner_name=request.partner_name,
                stimuli=[SourceStimulus(knoxel_id=item.knoxel_id, source=item.source, kind=item.kind, text=item.text)
                         for item in request.stimuli],
                shard_names=[item.name for item in request.shards],
                evidence=tuple(evidence),
                workspace=request.workspace, affect=request.affect)
        else:
            view = store.snapshot()
            main = store.latest_main_state(view)
            window = capture_shard_context(view, ShardContextRequest(
                companion_name=companion, user_name=store.get_user_name(), as_of_utc=vclock.utcnow(),
                main_tick=main.tick_id if main is not None else None))
            records = [ContextRecord(record_id=key, revision=revision, record_class=type(view.get(key)).__name__)
                       for key, revision in window.source_revisions().items()]
        turns = [store.gwt_turns[tick_id] for tick_id in sorted(store.gwt_turns)]
        if source is not None:
            turns = [turn for turn in turns if turn.tick_id <= source.tick_id]
        required_images = set(image_ids(window.render()))
        if source is not None:
            for stimulus in source.stimuli:
                required_images.update(image_ids(stimulus.text))
            for entry in source.evidence:
                required_images.update(image_ids(entry.record.text))
            required_images.update(image_ids(source.workspace))
        images: dict[str, RecordImage] = {}
        for record in store.all_knoxels.values():
            for image in metadata_media(record.metadata).images:
                if image.id in required_images:
                    images[image.id] = deepcopy(image)
        if required_images - images.keys():
            raise ValueError(f"Tool context references missing images: {sorted(required_images - images.keys())}")
        context = ToolCallContext(
            context_source="dispatch" if source is not None else "launch",
            captured_tick_id=store.current_tick_id, companion_name=companion, user_name=store.get_user_name(),
            character_card=store.get_simple_character_story_block(), source_action=source,
            gwt_turns=[TurnSummary(tick_id=turn.tick_id, summary=alt_text_view(turn.summary))
                       for turn in turns[-self.settings.turn_limit:]],
            records=records, shard_window=window, images=tuple(images[key] for key in sorted(images.keys())))
        if pinned.related_run_id:
            run = ManagedRunView.model_validate(store.read_run_receipts()[pinned.related_run_id])
            context.related_run_id = pinned.related_run_id
            context.original_assignment = run.original_instructions or run.instructions or ""
            context.current_assignment = run.instructions or ""
        return ToolCallDispatch(tool_call_context=context, tool_goal=pinned.tool_goal)




def build_workflow_spec(config: ToolCallConfig, *, private: bool = False) -> WorkflowSpec:
    """Build the specification of the ``tool_call`` workflow.

    Every header reference is resolved once here, so a missing environment
    variable stops the application start with McpConfigError instead of
    failing later inside a session. The specification keeps the references,
    not the secrets; the session resolves them again. Automatic resume stays
    disabled, because an interrupted MCP call can leave external effects
    that a replay would repeat.
    """
    config.validate_headers()
    selected = deepcopy(config)

    return WorkflowSpec(
        manifest=(Path(__file__).parent.parent / "assistant/assistant.workflow.md" if private
                  else Path(__file__).with_name("tool_call.workflow.md")),
        namespace="assistant" if private else WORKFLOW_NAME,
        routine_start=private,
        tool_call_config=selected,
        dispatch_context_owner=ToolCallContextCapture(ToolContextSettings(selected.gwt_turn_limit)),
        on_interrupted=retain_interrupted_report,
        resumable=False,
    )


__all__ = ["WORKFLOW_DESCRIPTION", "WORKFLOW_NAME", "build_workflow_spec", "ToolCallContextCapture"]
