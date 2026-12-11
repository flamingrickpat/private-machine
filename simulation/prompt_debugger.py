"""Read recorded prompt builds and expose debugger availability."""
from pathlib import Path
from pydantic import BaseModel, JsonValue
from pm.llm.config import load_config
from pm.tools.timeline.studio import PromptInspector, StudioQuery
from pm.tools.timeline.studio_views import StudioStatus


class DebuggerError(BaseModel):
    error: str


class Playground:
    """Persist each explicit experiment with the captured input and the resulting prompt."""

    def __init__(self, path: Path, config: Path | None) -> None:
        self.source = path.resolve(strict=True)
        self.config = load_config(config) if config else None
    def read(self, query: StudioQuery) -> JsonValue:
        database = self.source
        if query.op == "status":
            status = StudioStatus(database=database.name, source=str(self.source), scratch="",
                playground=False, live=False, bytes=database.stat().st_size)
            return status.model_dump(mode="json")  # pm-lint: allow PM007 -- debugger HTTP status
        return PromptInspector(database).read(query)
