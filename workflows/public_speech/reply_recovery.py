"""Resume selected task replies from durable run and exchange evidence.

A managed task outlives the cycle that started it, so its public answer
cannot come from that cycle. This module rebuilds the missing request from
durable evidence: the accepted user exchange, the selected action, and the
admission or terminal run receipt. The action identifies whether its worker
owes a public reply.

Inputs are bus envelopes (``workflow.event``, ``workflow.question``,
``action.receipt``, ``public.resume``) and the supervisor's receipts. Outputs
are ``action.request`` envelopes for the assistant workflow, plus retained
reply actions that make the recovery idempotent. ``task_evidence`` is the
only place that decides whether a receipt proves the work it claims.

Invariants:

- A reply is dispatched only when the original action selected public speech
  (``_public_reply_requested``) and the reply action still resolves.
- One identity per run revision yields one reply action, so a replayed resume
  cannot speak twice.
- Evidence that escapes its task folder raises ValueError instead of being
  accepted or silently dropped.
"""
from __future__ import annotations

from pathlib import Path
from dataclasses import dataclass
from pm.host.application import Application
import json
from typing import TYPE_CHECKING
from pydantic import AliasPath, BaseModel, ConfigDict, Field, JsonValue
from workflows.public_speech.task_receipts import AdmissionObservation, TaskReceipt, TaskReportEvidence, TaskVerificationEvidence, recent_body_effects

from pm.utils import yaml_util
from pm import vclock

from pm.bus.envelopes import Envelope, new_id
from pm.records.base import RecordBase
from pm.memory.observations import task_observation_ids
from pm.runs.run_receipt import ManagedRunData
from pm.records.memory_records import ActionSchemaRecord, Feature
from pm.records.enums import ActionType
from workflows.public_speech.publication import exchange_record, publish_reply
from pm.host.application import BusModule

if TYPE_CHECKING:
    from pm.memory.snapshot import Snapshot
    from pm.memory.store import MemoryStore
    from pm.runs.supervisor import ManagedRunSupervisor
    from workflows.main_cognition.schemas import ActionRequest
    from workflows.main_cognition.host import MainCogLoop
    from workflows.cognitive_control.host import CognitiveControl

TERMINAL = frozenset({"completed", "failed", "cancelled", "interrupted"})


class ManagementOutcome(BaseModel):
    operation: str
    status: str


class TaskReplyRouting(BaseModel):
    """Durable authority for addressing a managed result and retaining its evidence."""

    parent_correlation: str = ""
    source_id: int | None = Field(default=None, validation_alias=AliasPath("arguments", "_public_action_schema_id"))
    requested: bool = Field(default=False, validation_alias=AliasPath("arguments", "_public_reply_requested"))
    operation_result: ManagementOutcome | None = None
    revision: int = 0

    model_config = ConfigDict(extra="ignore")
    causal_commit_id: str | None = None
    input_record_ids: list[int] = Field(default_factory=list[int])
    input_commit_ids: list[str] = Field(default_factory=list[str])
    request_ids: list[str] = Field(default_factory=list[str])
    resume_requests: list[str] = Field(default_factory=list[str])


@dataclass(frozen=True, slots=True)
class PublicRedirect:
    """An accepted player revision can own the result without changing the original task ID."""

    action: ActionSchemaRecord
    exchange: Feature
    correlation: str


def latest_public_redirect(ghost: MemoryStore, original: Feature, run_id: str,
                           history: TaskReplyRouting) -> PublicRedirect | None:
    """Resolve the latest accepted update or resume for this player in this scope.

    Status, stop, rejected revisions and controls from other speakers never
    take the result. The request IDs and dispatch records survive a restart.
    """
    from workflows.main_cognition.schemas import PendingDispatch, change_request_id

    accepted = set(history.request_ids).union(history.resume_requests)
    if not accepted:
        return None
    source_update = any(key.startswith(f"change:{run_id}:") for key in history.request_ids)
    latest: PublicRedirect | None = None
    with ghost.lock:
        for record in ghost.all_knoxels.values():
            if (not isinstance(record, ActionSchemaRecord) or record.action_type != ActionType.ToolCallAndReply
                    or record.scope != original.scope or record.id <= original.id
                    or (record.metadata.get("action_id") not in accepted
                        and not (source_update and record.metadata.get("dispatch_correlation")))):
                continue
            dispatch = PendingDispatch.model_validate(record.metadata)
            args = dispatch.dispatch_payload.arguments
            if args.run_id != run_id or args.operation not in {"update", "resume"}:
                continue
            source_id = args.change_source_id if args.operation == "update" and args.expected_epoch is None else None
            if source_id is not None:
                if change_request_id(run_id, source_id) not in history.request_ids:
                    continue
            elif dispatch.action_id not in accepted:
                continue
            exchange = exchange_record(ghost, dispatch.dispatch_correlation)
            if (not isinstance(exchange, Feature) or exchange.id <= original.id
                    or (source_id is not None and exchange.id != source_id) or exchange.scope != original.scope
                    or exchange.source != original.source or exchange.entity_id != original.entity_id):
                continue
            if latest is None or exchange.id > latest.exchange.id:
                latest = PublicRedirect(record, exchange, dispatch.dispatch_correlation)
    return latest


def attach_task_workspace(ghost: MemoryStore, view: Snapshot, request: ActionRequest) -> None:
    """Freeze a directed request built outside main cognition, under the store lock.

    The producer owns these new copies. Refresh the partner's native tail
    and keep the window receipt, without giving a task the decision authority
    of the borrowed workspace tick. A later writer takes its own live window.
    """
    from pm.records.workspace import GlobalWorkspace, SELF_SHARD
    from workflows.main_cognition.action_request import partner_key, prepare_request_workspace, request_shards
    from workflows.public_speech.shard_context import capture_reply_window

    main = ghost.latest_main_state(view)
    partner = partner_key(request.group, request.partner_entity_id)
    base = main.workspace if main is not None else GlobalWorkspace()
    workspace = prepare_request_workspace(base, request.group, partner)
    window = capture_reply_window(view, request, ghost.get_companion_name(), ghost.get_user_name(),
                                  vclock.utcnow(), main.tick_id if main is not None else None)
    labels = {SELF_SHARD: "self"}
    if partner is not None:
        labels[partner] = request.partner_name
        workspace.shard(partner).tail_ids = [line.record_id for line in window.dialogue]
    request.shards = request_shards(workspace, request.group, partner, labels)  # pm-lint: allow PM005 -- shard names by exact shard key
    request.workspace_receipt = window.receipt()


def user_reply_request(ghost: MemoryStore, *, knoxel_id: int, action_id: str,
                       exchange: RecordBase, task_receipt: TaskReceipt,
                       workspace: str = "") -> ActionRequest:
    """Return the typed request of a task reply to the user, outside a cycle.

    The reply answers the speaker of ``exchange``. It carries the self
    shard and the speaker's shard of the latest accepted main cycle. An
    inner turn can be newer but has no public workspace. The writer captures
    recent dialogue and thoughts when it actually starts drafting the reply.
    """
    from workflows.main_cognition.schemas import ActionRequest, Stimulus
    with ghost.lock:
        if not isinstance(exchange, Feature):
            raise TypeError(f"Task reply requires a dialogue source, got {exchange.id}.")
        partner_name = exchange.source or ghost.get_user_name()
        view = ghost.snapshot(capture=False)
        partner_entity_id = exchange.entity_id or ghost.get_entity_id(partner_name)
        request = ActionRequest(
            knoxel_id=knoxel_id, action_id=action_id, workflow_name="dialogue_assistant",
            partner_entity_id=partner_entity_id, partner_name=partner_name,
            stimuli=[Stimulus(knoxel_id=exchange.id, text=exchange.content, source="user_input",
                              entity_id=partner_entity_id, correlation_id=str(exchange.metadata["exchange_correlation"]))],
            action_origin="task_reply", task_receipt=task_receipt, workspace=workspace)
        attach_task_workspace(ghost, view, request)
        return request


def task_evidence(receipt: TaskReceipt) -> TaskReceipt:
    result = receipt.model_copy(deep=True)
    result.task_verified = False
    if not receipt.artifact_path:
        return result
    root = Path(receipt.artifact_path).resolve()
    if receipt.workflow_name in {"minecraft", "minecraft_project"} and receipt.state in TERMINAL:
        result.evidence = tuple(dict.fromkeys((*recent_body_effects(root), *result.evidence)))
    report_path = root / "outbox" / "report.yaml"
    if not report_path.is_file():
        return result
    header = TaskReportEvidence.model_validate(yaml_util.safe_load(report_path.read_text(encoding="utf-8")))
    if header.schema_name == "pm.tool-call-report.v1":
        from workflows.tool_call.report import read_reply_evidence
        tool_evidence = read_reply_evidence(root)
        result.report = tool_evidence.report
        result.file_checks = tool_evidence.file_checks
        return result
    result.report = header
    if not header.verified:
        return result
    match header.schema_name:
        case "pm.minecraft-goal-report.v1":
            from workflows.minecraft_project.acceptance import GoalEvidence
            facts = GoalEvidence.model_validate_json((root / "outbox/goal-evidence.json").read_bytes())
            result.task_verified = receipt.state == "completed" and facts.goal == header.goal and facts.verified()
            checks = facts.checks()
            predicates = [
                condition.model_dump_json(exclude={"id", "description", "node_id"}, exclude_none=True)
                for condition in facts.outcome.conditions if checks[condition.id]
            ]
            result.minecraft_verification = TaskVerificationEvidence(verified=result.task_verified, checks=checks,
                scope="Passing world checks establish these facts at verification time:\n" + "\n".join(predicates))
        case "pm.minecraft-project-report.v1":
            from workflows.minecraft_project.acceptance import verified_project
            verification = TaskVerificationEvidence.model_validate(verified_project(root))
            result.minecraft_verification = verification
            result.task_verified = receipt.state == "completed" and verification.verified
        case "pm.note-verification.v1":
            specification = header.note_spec
            if specification is None:
                raise ValueError("A verified note report requires its exact note specification.")
            path = (root / specification.path).resolve()
            if not path.is_relative_to(root / "outbox"):
                raise ValueError("The note evidence escaped its task outbox.")
            actual = path.read_bytes() if path.is_file() else None
            result.task_verified = receipt.state == "completed" and actual == specification.text.encode("utf-8")
            result.actual_hex = actual.hex() if actual is not None else None
        case "pm.minecraft-actor-report.v1":
            acceptance = header.acceptance
            if acceptance is None:
                raise ValueError("A verified actor report requires its original acceptance contract.")
            if acceptance.kind != "wood_return":
                return result
            if not header.journal:
                raise ValueError("A verified actor report requires its original journal path.")
            from workflows.minecraft.specialist_session import verify_wood_return
            journal = (root / header.journal).resolve()
            if not journal.is_relative_to(root / "scratch"):
                raise ValueError("The Minecraft journal escaped its task scratch directory.")
            rows = [json.loads(line) for line in journal.read_text(encoding="utf-8").splitlines()]
            calls = [row for row in rows if row["event"] == "result"]
            if (calls and calls[0]["tool"] == calls[-1]["tool"] == "minecraft_observe" and calls[0]["ok"] and calls[-1]["ok"]):
                verification = TaskVerificationEvidence.model_validate(verify_wood_return(calls,
                    calls[0]["result"], calls[-1]["result"], acceptance))
                result.minecraft_verification = verification
                result.task_verified = receipt.state == "completed" and verification.verified
        case _:
            return result
    return result


@dataclass(frozen=True, slots=True)
class ReplyRecoverySelection:
    ghost: MemoryStore
    control: CognitiveControl
    main_cognition: MainCogLoop

    def selected_source_ids(self) -> set[int]:
        from workflows.interaction.records import interaction_receipts
        return set(interaction_receipts(self.ghost.recovery_snapshot(capture=False)))

    def paused_source_ids(self) -> set[int]:
        return self.control.paused_source_ids() | self.main_cognition.entity_reconsider_source_ids()


class ReplyRecovery(BusModule):
    """Dispatch a terminal reply only when the prior action selected public speech."""

    DATA_TOPICS = frozenset({"workflow.event", "workflow.question", "action.receipt", "public.resume"})

    def __init__(self, module_id: str, application: Application, tick_seconds: float | None, *, ghost: MemoryStore,
                 supervisor: ManagedRunSupervisor) -> None:
        super().__init__(module_id, application, tick_seconds)
        self.ghost = ghost
        self.supervisor = supervisor
        self.selection: ReplyRecoverySelection | None = None

    def handle_batch(self, batch: list[Envelope]) -> None:
        """Acknowledge run events and dispatch the replies they owe."""
        for envelope in batch:
            if envelope.topic in {"workflow.event", "workflow.question"} and envelope.payload.get("event_id"):
                self.supervisor.acknowledge_event(envelope.payload["run_id"], envelope.payload["event_id"])
            if envelope.topic == "public.resume":
                self.resume()
            elif envelope.topic == "workflow.event" and envelope.payload.get("event") in TERMINAL:
                self.reply_to_task(self.supervisor.status(envelope.payload["run_id"]))
            elif (envelope.topic == "action.receipt" and envelope.payload.get("workflow_name") == "self_management"
                  and envelope.payload.get("public_reply_requested")):
                receipt = envelope.payload.get("receipt", {})
                if envelope.payload.get("operation") not in {None, "start"}:
                    operation = {**receipt, "run_id": receipt.get("run_id", "operation:" + envelope.id),
                                 "revision": receipt.get("revision", 0), "parent_correlation": envelope.correlation_id,
                                 "state": receipt.get("state", envelope.payload["status"]),
                                 "workflow_name": receipt.get("workflow_name", "self_management"),
                                 "artifact_path": receipt.get("artifact_path", ""),
                                 "operation_result": envelope.payload, "summary": envelope.payload["summary"],
                                 "arguments": {"_public_reply_requested": True,
                                               "_public_action_schema_id": envelope.payload.get("action_schema_id")}}
                    self.reply_to_task(operation)
                elif receipt.get("state") in TERMINAL:
                    self.reply_to_task(receipt)
                elif receipt.get("state") in {"accepted", "running", "waiting_for_input"}:
                    current = self.supervisor.status(receipt["run_id"])
                    if current["state"] not in TERMINAL:
                        self.reply_to_task(current, admission=True)
                elif envelope.payload.get("status") == "rejected":
                    self.fail_exchange(envelope.correlation_id, "The task request was rejected. "
                                       + envelope.payload.get("summary", "No task execution was verified."))

    def fail_exchange(self, correlation: str, text: str) -> None:
        """Request an agent-written explanation of an expected task rejection.

        The supplied text is evidence, not companion speech. Broken internal
        evidence still raises in reply_to_task before any request reaches here.
        """
        exchange = exchange_record(self.ghost, correlation)
        if exchange is None:
            raise ValueError(f"Task rejection has no user source: {correlation}")
        identity = f"task-rejection:{correlation}"
        changes = self.ghost.begin_batch(identity)
        action = changes.create(ActionSchemaRecord(action_type=ActionType.Reply,
            content="Explain the rejected task using its actual receipt, in your own voice.",
            metadata={"action_id": identity, "workflow_name": "dialogue_assistant"}))
        receipt = self.ghost.commit(changes)
        request = user_reply_request(self.ghost, knoxel_id=receipt.added_ids[0], action_id=identity,
            exchange=exchange, task_receipt=TaskReceipt(workflow_name="self_management", state="rejected", task_verified=False, summary=text))
        self.bus.put(Envelope(id=new_id(), source=self.module_id, kind="data", topic="action.request",
            correlation_id=correlation, target="dialogue_assistant", payload=request.payload()))

    def reply_to_task(self, receipt: ManagedRunData | dict[str, JsonValue],  # pm-lint: allow PM004 -- self-management bus receipt
                      *, admission: bool = False) -> str | None:
        """Return the exchange covered by the original action or an accepted redirect.

        A receipt that never asked for a public reply, or whose exchange is
        gone, produces nothing. A receipt whose selected action is missing or
        of the wrong type raises, because that is broken internal state.
        """
        routing = TaskReplyRouting.model_validate(receipt)
        if not routing.requested:
            return None
        correlation = routing.parent_correlation
        exchange = exchange_record(self.ghost, correlation)
        if exchange is None:
            return None
        source_id = routing.source_id
        source = self.ghost.get_knoxel_by_id(source_id) if source_id is not None else None
        if not isinstance(source, ActionSchemaRecord) or source.action_type != ActionType.ToolCallAndReply:
            raise ValueError(f"Task reply lost its selected action: {source_id}")
        evidence = TaskReceipt.model_validate(receipt)
        if (not admission and routing.operation_result is None and evidence.state in TERMINAL
                and evidence.workflow_name in {"minecraft", "minecraft_project"} and isinstance(exchange, Feature)):
            redirect = latest_public_redirect(self.ghost, exchange, evidence.run_id, routing)
            if redirect is not None:
                source = redirect.action
                exchange = redirect.exchange
                correlation = redirect.correlation
        if evidence.awaiting_stop_observation:
            # Self-management publishes the request for observers, then a second
            # receipt with either a settled body reading or the stop failure.
            return
        if admission:
            evidence.admission_only = True
            identity = f"task-admission:{evidence.run_id}:{source.id}"
            instruction = ("Briefly acknowledge the accepted background task in your own voice. If asked what you "
                           "see, use the dated body observation if available. Answer any independent conversational "
                           "question from the original message now, using the evidence already available.")
            workspace = ("This receipt confirms admission. Describe its actual state in one brief acknowledgment. "
                         "Any observation, work done, or result requires separate evidence. "
                         "The terminal outcome will be reported separately.")
        elif routing.operation_result is not None:
            operation = routing.operation_result.operation
            if operation in {"terminate", "stop_observed"}:
                evidence.stop_source_id = exchange.id
            elif operation == "status":
                evidence.status_source_id = exchange.id
            identity = f"management-reply:{operation}:{evidence.run_id}:{source.id}"
            instruction = "Answer the current question using the dated management report."
            if operation == "resume" and routing.operation_result.status == "accepted":
                instruction = "Acknowledge that the same worker task has resumed from the retained world. Jesse has already authorized it."
            if evidence.stop_observation is not None:
                instruction = ("Answer from the confirmed stop reading. Give the coordinates as digits in X, Y, Z "
                               "order when asked. Stick to what the player asked about. If a direction or block "
                               "was not measured, say so briefly in your own voice.")
            if (operation in {"status", "update", "resume", "terminate", "stop_observed"}
                    and routing.operation_result.status == "accepted" and not evidence.blocked_by_run_id
                    and evidence.workflow_name in {"minecraft", "minecraft_project"} and evidence.artifact_path):
                progress = recent_body_effects(Path(evidence.artifact_path).resolve())
                # The supervisor lists artifact paths. A status or stop report
                # needs the actual server returns from those artifacts.
                if evidence.report_source_id is not None:
                    evidence.evidence = progress
                else:
                    evidence.evidence = tuple(dict.fromkeys((*progress, *evidence.evidence)))
                if progress:
                    instruction += " Report requested past actions from the server returns, including partial results."
            workspace = evidence.summary
        else:
            evidence = task_evidence(evidence)
            identity = f"task-reply:{evidence.run_id}:{routing.revision}:{source.id}"
            if evidence.execution_epoch > 1:
                # Resuming without amending the task must not replay the old dispatch payload.
                identity += f":epoch-{evidence.execution_epoch}"
            instruction = "Answer the original request using this terminal task receipt. Explain verified work, failure, or uncertainty accurately."
            workspace = "The selected task reached a terminal boundary. Its receipt does not imply unverified instruction execution."
            if evidence.workflow_name == "minecraft":
                instruction = "Answer the player's latest instructions in the Minecraft receipt using the recorded results."
                workspace = ("A player can redirect a running body. Report the final requested work first. "
                             "A block inspection locates material. Describe reaching or mining it only with evidence of that action.")
        with self.ghost.lock:
            prior = next((item for item in self.ghost.all_knoxels.values()
                          if isinstance(item, ActionSchemaRecord) and item.metadata.get("action_id") == identity), None)
            if prior is None:
                changes = self.ghost.begin_batch(identity)
                changes.depend_on([source.id, exchange.id], authority=source.id)
                if not admission and routing.operation_result is None and evidence.state in TERMINAL:
                    evidence.observation_ids = task_observation_ids(
                        changes.view(), source.scope, evidence.run_id, routing.revision, evidence.execution_epoch)
                    if evidence.observation_ids:
                        evidence.observation_revision = routing.revision
                        changes.depend_on(evidence.observation_ids)
                if admission and evidence.workflow_name in {"minecraft", "minecraft_project"}:
                    observed = next((item for item in reversed(self.ghost.all_features)
                                     if item.scope == source.scope and item.metadata.get("origin") == "minecraft.world"), None)
                    if observed is not None:
                        evidence.admission_observation = AdmissionObservation(source_id=observed.id,
                            observed_at=observed.timestamp_world_begin, text=observed.content)
                        changes.depend_on([observed.id])
                changes.depend_on(routing.input_record_ids)
                changes.depend_on_commits(routing.input_commit_ids)
                if routing.causal_commit_id:
                    changes.depend_on_commits([routing.causal_commit_id])
                action = changes.create(ActionSchemaRecord(
                    action_type=ActionType.Reply,
                    content=instruction,
                    intention_ids=list(source.intention_ids), scope=source.scope,
                    metadata={**source.metadata, "action_id": identity, "workflow_name": "dialogue_assistant",
                              "source_action_schema_id": source.id, "task_run_id": evidence.run_id},
                ))
                request = user_reply_request(self.ghost, knoxel_id=action.id, action_id=identity,
                    exchange=exchange, task_receipt=evidence,
                    workspace=workspace)
                action.metadata = {**action.metadata, "dispatch_status": "pending", "dispatch_target": "dialogue_assistant",
                                   "dispatch_correlation": correlation, "dispatch_payload": request.payload()}
                self.ghost.commit(changes)
            else:
                from workflows.main_cognition.schemas import PendingDispatch
                request = PendingDispatch.model_validate(prior.metadata).dispatch_payload
        self.bus.put(Envelope(
            id=new_id(), source=self.module_id, kind="data", topic="action.request", correlation_id=correlation,
            target="dialogue_assistant", payload=request.payload(),
        ))
        return correlation

    def resume(self) -> None:
        """Replay pending publication and task replies after a checkpoint restart.

        Replay covers three sources: retained intents, publications left
        pending, and terminal receipts that still owe a reply. A user exchange
        that nothing else answers is redispatched as a fresh stimulus.
        """
        from workflows.main_cognition.dispatch_recovery import replay_intents
        handled = replay_intents(self.ghost, self.bus, self.supervisor)
        self.supervisor.replay_events()
        for item in self.ghost.all_features:
            if item.metadata.get("publication_status") == "pending":
                publish_reply(self.bus, self.module_id, item.metadata.get("reply_correlation", ""), item.id,
                              recovery_outcome="replayed")
        receipts = self.supervisor.receipts()
        for receipt in receipts.values():
            if receipt["state"] in TERMINAL:
                covered = self.reply_to_task(receipt)
                if covered:
                    handled.add(covered)
        waiting = {receipt.get("parent_correlation") for receipt in receipts.values()
                   if receipt.get("arguments", {}).get("_public_reply_requested")}
        waiting.update(handled)
        selected_sources = self.selection.selected_source_ids() if self.selection is not None else set()
        paused = self.selection.paused_source_ids() if self.selection is not None else set()
        for item in self.ghost.all_features:
            correlation = item.metadata.get("exchange_correlation")
            if (correlation and item.metadata.get("exchange_status") == "pending"
                    and correlation not in waiting and item.id not in paused and item.id not in selected_sources):
                self.bus.put(Envelope(id=new_id(), source="user_input", kind="data", topic="user.input",
                                     correlation_id=correlation, payload={"knoxel_id": item.id, "recovery_outcome": "redispatched"}))


__all__ = ["ReplyRecovery", "attach_task_workspace", "task_evidence", "user_reply_request"]
