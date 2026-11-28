from __future__ import annotations

from pathlib import Path
import posixpath
from pydantic import BaseModel
from pm_workflows.inputs import relative_path
from pm_workflows.working_target import CommandResult, WorkingEnvironment
from pm.utils import yaml_util


class PythonRoleFiles(WorkingEnvironment):
    """Invocation-local text files for Python roles that receive their evidence in the request."""

    def __init__(self) -> None:
        self.files: dict[str, str] = {}  # pm-lint: allow PM004 -- virtual file content keyed by relative POSIX path

    def read_text(self, path: str) -> str:
        try:
            return self.files[relative_path(path)]
        except KeyError as error:
            raise FileNotFoundError(path) from error

    def write_text(self, path: str, text: str) -> None:
        self.files[relative_path(path)] = text

    def move(self, source: str, destination: str) -> None:
        source_path = relative_path(source)
        destination_path = relative_path(destination)
        text = self.read_text(source_path)
        del self.files[source_path]
        self.files[destination_path] = text

    def list_files(self, directory: str) -> list[str]:
        folder = relative_path(directory, folder=True)
        return sorted(path for path in self.files if (posixpath.dirname(path) or ".") == folder)

    def exec(self, command: str) -> CommandResult:
        raise NotImplementedError("Python role files do not provide a shell.")


def load_yaml[T: BaseModel](path: str | Path, schema: type[T]) -> T:
    return schema.model_validate(yaml_util.safe_load(Path(path).read_text(encoding="utf-8")))


def read_request[T: BaseModel](environment: WorkingEnvironment, schema: type[T]) -> T:
    return schema.model_validate(yaml_util.safe_load(environment.read_text("inbox/request.yaml")))


def write_report(environment: WorkingEnvironment, report: BaseModel) -> None:
    environment.write_text("scratch/report.yaml", yaml_util.safe_dump(
        report.model_dump(mode="json"), sort_keys=False, allow_unicode=True))
    environment.move("scratch/report.yaml", "outbox/report.yaml")
