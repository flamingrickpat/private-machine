"""Model-facing note contracts shared by routing and the exact-byte writer.

The route can propose a complete note, or the worker can extract one from an
original message. Both proposals must pass the same checks before a write.
Filesystem confinement remains the responsibility of the working environment.
"""
from __future__ import annotations

import ntpath
from typing import Self

from pm_workflows.inputs import InputError, relative_path
from pydantic import BaseModel, ConfigDict, Field, StrictBool, field_validator, model_validator


NOTE_REPORT = "outbox/report.yaml"


class NoteSpec(BaseModel):
    """One exact UTF-8 note in this task's outbox. The host adds no newline."""

    model_config = ConfigDict(extra="forbid")
    path: str = "outbox/note.txt"
    text: str = Field(min_length=1)

    @field_validator("path")
    @classmethod
    def check_path(cls, path: str) -> str:
        """Reject ambiguous targets and names that would overwrite verification."""
        try:
            normalized = relative_path(path)
        except InputError as error:
            raise ValueError("Use a relative POSIX file path under outbox/ without traversal.") from error
        if normalized != path or not path.startswith("outbox/") or ntpath.isreserved(path):
            raise ValueError("A note path must name a file under outbox/, for example outbox/archive/entry.txt.")
        if path.split("/", 2)[1].casefold() == "report.yaml":
            raise ValueError("outbox/report.yaml belongs to the verifier. Choose a separate note file.")
        return path


class NoteSelection(BaseModel):
    """An affirmative selection must specify a writable note before repair ends."""

    model_config = ConfigDict(extra="forbid")
    requested: StrictBool
    path: str = "outbox/note.txt"
    text: str

    @model_validator(mode="after")
    def check_write(self) -> Self:
        """A negative answer can leave the path and text empty."""
        if self.requested:
            NoteSpec(path=self.path, text=self.text)
        return self
