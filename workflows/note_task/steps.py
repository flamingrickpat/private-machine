"""Select note content, write exact UTF-8 bytes, and independently verify them."""
from __future__ import annotations

import hashlib
import logging
from threading import Event
from typing import TYPE_CHECKING, Literal, TypedDict
from pm.host.folder_target import FolderEnvironment

from pm_workflows.python_role import RoleContext

from pm.constants import Sampler
from pm.llm.completion import AnswerAttemptsExhausted
from pm.llm.role_model import role_model
from pm.runs.role_runtime import PMWorkflowRuntime
from pm.utils import yaml_util
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from workflows.note_task.contracts import NOTE_REPORT, NoteSelection, NoteSpec
from workflows.main_cognition.action_limits import action_review, current_limits, refusal_reason

if TYPE_CHECKING:
    from pm.llm.stage_model import LazyStageModel


class NoteSource(BaseModel):
    """The host supplies these fields even if a prior route sent a malformed spec."""

    instruction: str
    action_id: int | None = Field(default=None, alias="_public_action_schema_id")
    original_request: str = Field(default="", alias="_public_original_request")
    original_request_id: int | None = Field(default=None, alias="_public_original_request_id")


class NoteRequest(NoteSource):
    """Validated task input. Preserve kernel control fields on serialization."""

    model_config = ConfigDict(extra="allow")
    note_spec: NoteSpec | None = None


class NoteResult(TypedDict):
    """Kernel completion after independent byte verification."""

    status: Literal["done"]
    summary: str


class NoteRejectionReport(TypedDict):
    """A completed decision without any note effect."""

    schema: str
    accepted: Literal[False]
    verified: Literal[False]
    rejection_reason: str
    summary: str
    original_request: str
    original_request_id: int | None


class NoteVerificationReport(BaseModel):
    """Compare the exact bytes with what the folder contains after writing."""

    schema_id: Literal["pm.note-verification.v1"] = Field(default="pm.note-verification.v1", alias="schema")
    accepted: bool
    summary: str
    note_spec: NoteSpec
    expected_hex: str
    actual_hex: str | None
    sha256: str | None
    verified: bool
    original_request: str
    original_request_id: int | None


def reject_note(context: RoleContext, request: NoteSource, reason: str) -> NoteResult:
    """Publish a negative report. The supervisor uses accepted=False to reject the task."""
    runtime = context.runtime
    assert runtime is not None, "A note role requires its workflow runtime."
    rejection = NoteRejectionReport(
        schema="pm.note-verification.v1", accepted=False, verified=False,
        rejection_reason=reason, summary=reason,
        # A refusal must not copy the protected text into an outbox report either.
        original_request="", original_request_id=request.original_request_id,
    )
    runtime.check_cancelled()
    runtime.environment.write_text(NOTE_REPORT, yaml_util.safe_dump(rejection, allow_unicode=True, sort_keys=False))
    return NoteResult(status="done", summary=reason)


def _write_note(context: RoleContext) -> NoteResult:
    """Write the selected note and publish independently verified evidence.

    Cancellation stops before the next cooperative boundary. File effects can
    already exist. A cancelled run cannot publish a success report.
    """
    runtime = context.runtime
    assert runtime is not None, "A note role requires its workflow runtime."
    environment = runtime.environment
    if not isinstance(environment, FolderEnvironment):
        raise TypeError("A note task requires its declared host-folder environment.")
    payload = yaml_util.safe_load(environment.read_text("inbox/request.yaml"))
    try:
        request = NoteRequest.model_validate(payload)
    except ValidationError as error:
        # A saved dispatch can predate validation at routing. A malformed host
        # envelope is still an internal error and must preserve its traceback.
        if any(issue["loc"][:1] != ("note_spec",) for issue in error.errors()):
            raise
        logging.getLogger(__name__).warning("Rejected note specification before writing: %s",
                                            error.errors(include_input=False, include_context=False))
        return reject_note(context, NoteSource.model_validate(payload), "Invalid note specification. No note was written.")
    original = request.original_request
    spec = None if original else request.note_spec
    if spec is None:
        selector = NoteToolAdapter(role_model(runtime).model)
        try:
            selection = selector.select_note(original or request.instruction, cancel=runtime.stop_event)
        except AnswerAttemptsExhausted as error:
            logging.getLogger(__name__).warning("Note selection exhausted its validation budget: %s", error)
            return reject_note(context, request, "The note selection failed validation. No note was written.")
        if not selection.requested:
            return reject_note(context, request, "The note selector found no request for a new note write.")
        spec = NoteSpec(path=selection.path, text=selection.text)
    path = spec.path
    environment.check_file_boundary(path, "outbox")
    expected = spec.text.encode("utf-8")
    # A worker may have selected different text, or been resumed after a
    # refusal. Check the actual content before even persisting the selection.
    if request.action_id is not None:
        if not isinstance(runtime, PMWorkflowRuntime) or runtime.memory_store is None:
            raise TypeError("A note with a committed action requires its companion memory.")
        ghost = runtime.memory_store
        review = action_review(ghost, request.action_id)
        limits = current_limits(ghost, review)
        if limits.pending:
            return reject_note(context, request, "A new partner message awaits review. No note was written.")
        for limit in limits.active:
            if limit.effect != "notes":
                continue
            for source_id in limit.evidence_ids:
                # Direct copies of protected lines need no semantic judgment.
                source = ghost.get_knoxel_by_id(source_id)
                if source is None:
                    raise ValueError(f"Partner restriction #{limit.source_id} cites missing evidence #{source_id}.")
                if source.content.strip() == spec.text.strip():
                    return reject_note(context, request, f"Partner restriction #{limit.source_id} bars this note.")
        if limits.active:
            reason = refusal_reason(role_model(runtime), limits.active, {"notes", "work"},
                                    f"Write to {path}\nExact note content:\n{spec.text}")
            if reason:
                return reject_note(context, request, reason)
        with ghost.lock:
            # Acceptance of new input uses this same lock. Never hold it during inference.
            if current_limits(ghost, review) != limits:
                return reject_note(context, request, "Partner instructions changed. No note was written.")
            write_selected_note(context, environment, request, spec, expected)
    else:
        write_selected_note(context, environment, request, spec, expected)
    runtime.check_cancelled()
    target = environment.root / path
    actual = target.read_bytes() if target.is_file() else None
    verified = actual == expected
    summary = (f"Verified {path}: {len(expected)} exact UTF-8 bytes." if verified
               else "The requested note bytes did not pass verification.")
    report = NoteVerificationReport(
        accepted=verified, summary=summary,
        note_spec=spec, expected_hex=expected.hex(),
        actual_hex=actual.hex() if actual is not None else None,
        sha256=hashlib.sha256(actual).hexdigest() if actual is not None else None,
        verified=verified, original_request=original, original_request_id=request.original_request_id,
    )
    runtime.check_cancelled()
    payload = report.model_dump(by_alias=True)  # pm-lint: allow PM007 -- serialize the verifier's report to YAML
    environment.write_text(NOTE_REPORT, yaml_util.safe_dump(payload, allow_unicode=True, sort_keys=False))
    if not verified:
        raise RuntimeError(f"Host note write did not preserve exact bytes: {path}")
    return NoteResult(status="done", summary=summary)


def write_selected_note(context: RoleContext, environment: FolderEnvironment, request: NoteRequest,
                        spec: NoteSpec, expected: bytes) -> None:
    """Persist the authorized selection and copy its exact bytes once."""
    runtime = context.runtime
    assert runtime is not None, "A note role requires its workflow runtime."
    request.note_spec = spec
    payload = request.model_dump(by_alias=True)  # pm-lint: allow PM007 -- persist the accepted kernel request as YAML
    environment.write_text("inbox/request.yaml", yaml_util.safe_dump(payload, allow_unicode=True))
    runtime.check_cancelled()
    environment.write_binary(spec.path, expected)


def run(context: RoleContext) -> NoteResult:
    """Execute the note; defects propagate to the application's fatal handler."""
    return _write_note(context)


class NoteToolAdapter:
    """Give the selector only the authoritative instruction and its model session."""

    def __init__(self, model: LazyStageModel | None) -> None:
        self.model = model

    def select_note(self, instruction: str, *, cancel: Event | None = None) -> NoteSelection:
        """Repair malformed model choices before any folder effect."""
        from pm.llm.session import ModelSession
        from pm.llm.structured import complete_json
        from pm.llm.generation import GenerationSettings
        from workflows.note_task.rendering import NoteRenderInput, render_note_selection
        if self.model is None:
            raise RuntimeError("Note selection requires the configured model.")
        session = ModelSession(self.model, cancel)
        settings = session.render_settings()
        input = NoteRenderInput(instruction)
        rendered = render_note_selection(input, settings)
        return complete_json(session, rendered.turns, NoteSelection, require_valid_json=True, cancel=cancel,
            settings=GenerationSettings(temperature=Sampler.TempInstruct, enable_thinking=False))



__all__ = ["NoteSpec", "run"]
