"""Triage instrumentation shared by the live compiler and the isolated playground."""

from pathlib import Path

from pm.context_render.compiler import BuildSnapshot, ResolvedSpec
from pm.context_render.compiler_trace import TraceStore
from pm.context_render.provenance import RuleCapture
from workflows.input_triage.projection import capture_triage
from workflows.input_triage.schemas import InputTriageRequest


def traced_triage_snapshot(store: TraceStore, request: InputTriageRequest, spec: ResolvedSpec) -> BuildSnapshot:
    """Retain the source files and observed renderer returns for this triage projection."""
    directory = Path(__file__).parent
    recipe = directory / "compiler.yaml"
    if spec.projection == "chronological-v1":
        recipe = directory / "chronological.yaml"
    elif spec.projection == "world-history-v3":
        recipe = directory / "chronological-refined.yaml"
    files = (directory / "compiler.py", directory / "host.py", directory / "projection.py", directory / "prompts.yaml",
             recipe, directory.parent / "entity_context/projection.py", directory.parent / "main_cognition/entity_shards.py")
    if spec.oracles and spec.projection in ("world-history-v2", "world-history-v3"):
        files += (directory / "hybrid.yaml",)
    store.source_files = tuple(dict.fromkeys((*store.source_files, *files)))
    tracing = RuleCapture((directory / "projection.py",))
    with tracing.recording():
        snapshot = capture_triage(request, spec.projection)
    store.observed_rules = (*request.renderer_returns, *tracing.returns)
    store.tracing_warning = "\n".join(filter(None, (request.tracing_warning, tracing.warning)))
    return snapshot
