"""Classify the frozen input through the compiler and return the host's proposal."""

from __future__ import annotations

from typing import Literal, TypedDict

from pm_workflows.python_role import RoleContext

from pm.llm.prompt_compiler import CompilerRuntime
from pm.context_render.compiler_migration import import_legacy_journal
from pm.llm.role_model import role_model
from pm.runs.role_io import read_request, write_report
from pm.runs.role_runtime import PMWorkflowRuntime
from workflows.input_triage.compiler import InputTriageCompiler
from workflows.input_triage.schemas import InputTriageRequest


class ClassificationStatus(TypedDict):
    """JSON result required by the Python-role driver."""

    status: Literal["done"]
    summary: str


def run(context: RoleContext) -> ClassificationStatus:
    """Keep the live classification and its full replay trace at the checkpoint."""
    runtime = context.runtime
    if not isinstance(runtime, PMWorkflowRuntime):
        raise TypeError("Input triage requires the PM workflow runtime.")
    request = read_request(runtime.environment, InputTriageRequest)
    session = role_model(runtime)
    checkpoint = session.model.owner.database
    if checkpoint is not None:
        trace_path = checkpoint
        import_legacy_journal(checkpoint)
    else:
        trace_path = context.kernel_data.parent / "input-triage.sqlite"
    embedding = runtime.embedding_service.config if runtime.embedding_service is not None else None
    compiler = InputTriageCompiler(CompilerRuntime(session, trace_path, embedding=embedding))
    classified = compiler.classify(request)
    if classified.rejection is not None:
        runtime.environment.write_text("scratch/triage-rejected.txt", classified.rejection)
    write_report(runtime.environment, classified.assessment)
    return ClassificationStatus(status="done", summary=f"Classified {len(classified.assessment.source_ids)} partner inputs.")
