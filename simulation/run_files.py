"""Parameter and metadata directories of one simulation, including older flat runs."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class RunFiles:
    parameters: Path
    metadata: Path

    @classmethod
    def create(cls, root: Path) -> "RunFiles":
        parameters = root / "parameters"
        metadata = root / "metadata"
        parameters.mkdir()
        metadata.mkdir()
        return cls(parameters, metadata)

    @classmethod
    def existing(cls, root: Path) -> "RunFiles":
        if (root / "parameters").is_dir():
            return cls(root / "parameters", root / "metadata")
        return cls(root, root)
