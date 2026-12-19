"""Read legacy usage streams. Open the full archived prompt only when selected."""
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from pydantic import BaseModel, JsonValue


class ArchivedUsage(BaseModel):
    call_id: str
    event: str
    route: str = ""
    model: str = ""
    module: str = ""
    owner_thread: str = ""
    thread_id: int | None = None
    pid: int | None = None
    invocation_id: str = ""
    started_at: str = ""
    time: str = ""
    elapsed_seconds: float | None = None
    error: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


class ArchivedWire(BaseModel):
    payload: JsonValue = None
    response: JsonValue = None


@dataclass(slots=True)
class ArchivedCall:
    directory: Path
    start: ArchivedUsage
    finish: ArchivedUsage | None = None
    process_id: int | None = None

    @property
    def agent(self) -> str:
        return self.start.module or self.start.owner_thread or "unattributed"


class ArchivedCalls:
    def __init__(self, home: Path) -> None:
        self.home = home
        self.rows: dict[str, ArchivedCall] = {}  # pm-lint: allow PM004 -- archived calls keyed by recorded ID
        self.loaded = False
        self.lock = Lock()

    def clear(self) -> None:
        with self.lock:
            # An in-flight query can finish iterating its original snapshot.
            self.rows = {}
            self.loaded = False

    def roots(self) -> list[Path]:
        directories = [self.home]
        if self.home.parent.name == "participants":
            attempts = self.home.parent.parent / "attempts"
            directories.extend(attempt / "evidence" / self.home.name for attempt in sorted(attempts.glob("*")) if attempt.is_dir())
        return directories

    def read(self) -> dict[str, ArchivedCall]:  # pm-lint: allow PM004 -- recorded call ID index
        with self.lock:
            if self.loaded:
                return self.rows
            for root in self.roots():
                directory = root / "logs" / "prompts"
                for stream in directory.glob("usage-*.jsonl"):
                    with stream.open("rb") as lines:
                        for line in lines:
                            if not line.endswith(b"\n"):
                                break
                            event = ArchivedUsage.model_validate_json(line)
                            if event.route != "chat/completions":
                                continue
                            if event.event == "start":
                                pid = stream.stem.removeprefix("usage-")
                                self.rows[event.call_id] = ArchivedCall(directory, event, process_id=event.pid or (int(pid) if pid.isdigit() else None))
                            elif event.event == "end" and event.call_id in self.rows:
                                self.rows[event.call_id].finish = event
            self.loaded = True
            return self.rows
