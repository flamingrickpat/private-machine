import os.path
from pathlib import Path
from random import randint
from threading import Event
from uuid import uuid4

from pm_workflows.python_role import RoleContext

from pm.context_render.story import RecordView
from pm.llm.activation import ModelActivation
from pm.llm.config import load_config, resolve_connection
from pm.llm.session import ModelSession
from pm.llm.stage_model import LazyStageModel
from pm.records.enums import FeatureType
from pm.runs.role_io import PythonRoleFiles
from pm.runs.role_runtime import PMWorkflowRuntime


def context(phase: str = "debug") -> RoleContext:
    root = Path.cwd()
    while True:
        if os.path.exists(root / "config.yaml"):
            break
        root = root.parent

    connection = resolve_connection(load_config(root / "config.yaml"))
    run_id = f"debug-{uuid4().hex}"
    directory = root / ".runtime" / "dummy_data" / run_id
    directory.mkdir(parents=True)
    stop = Event()
    model = LazyStageModel(connection, ModelActivation(directory / "trace.sqlite"))
    runtime = PMWorkflowRuntime(
        environment=PythonRoleFiles(), stop_event=stop,
        tools={},  # pm-lint: allow PM005 -- pm-workflows requires an explicit empty tool grant
        model_session=ModelSession(model, stop), propagate_python_errors=True,
    )
    return RoleContext(
        run_id=run_id, task_id=phase, attempt=1, workspace=directory, task_dir=directory,
        base_dir=root, kernel_data=directory, role="debug", phase=phase, prompt="",
        task_text=phase, current_item=None, feedback=None, answer=None, runtime=runtime,
    )


def feature(record_id: int, source: str, kind: FeatureType, label: str) -> RecordView:
    return RecordView(
        record_id=record_id, kind="Feature", record_class="Feature", feature_type=kind.value,
        source=source, content=f"{label}{randint(1, 999)}",
    )
