"""Triage instrumentation shared by the live compiler and the isolated playground."""

from pathlib import Path

from pm.context_render.compiler import BuildSnapshot, ResolvedSpec
from pm.context_render.compiler_trace import TraceStore
from pm.context_render.provenance import RuleCapture
from workflows.input_triage.projection import capture_triage
from workflows.input_triage.schemas import InputTriageRequest


def layout_recipe(projection: str | None) -> Path:
    """Resolve the reviewed source for the fitted projection, including pinned v2 bundles."""
    directory = Path(__file__).parent
    if projection == "world-history-v2":
        return directory / "world-history-v2.yaml"
    if projection == "chronological-v1":
        return directory / "chronological.yaml"
    if projection is None or projection == "world-history-v3":
        return directory / "compiler.yaml"
    raise ValueError(f"No reviewed triage layout for {projection}.")


def hybrid_recipe(projection: str | None) -> Path:
    """Keep the embedding proposal on the exact projection already in use."""
    directory = Path(__file__).parent
    if projection == "world-history-v2":
        return directory / "hybrid-v2.yaml"
    if projection == "world-history-v3":
        return directory / "hybrid.yaml"
    raise ValueError(f"No reviewed hybrid triage recipe for {projection}.")


def traced_triage_snapshot(store: TraceStore, request: InputTriageRequest, spec: ResolvedSpec) -> BuildSnapshot:
    """Retain the source files and observed renderer returns for this triage projection."""
    directory = Path(__file__).parent
    recipe = layout_recipe(spec.projection)
    files = (directory / "compiler.py", directory / "host.py", directory / "projection.py", directory / "prompts.yaml",
             recipe, directory.parent / "entity_context/projection.py", directory.parent / "main_cognition/entity_shards.py")
    if spec.oracles and spec.projection in ("world-history-v2", "world-history-v3"):
        files += (hybrid_recipe(spec.projection),)
    store.source_files = tuple(dict.fromkeys((*store.source_files, *files)))
    tracing = RuleCapture((directory / "projection.py",))
    with tracing.recording():
        snapshot = capture_triage(request, spec.projection)
    store.observed_rules = (*request.renderer_returns, *tracing.returns)
    store.tracing_warning = "\n".join(filter(None, (request.tracing_warning, tracing.warning)))
    return snapshot
