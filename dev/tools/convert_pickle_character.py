"""Convert a trusted local pickle character into a new SQLite file."""
from __future__ import annotations

import argparse
from pathlib import Path
import pickle
from tempfile import TemporaryDirectory

from pm.memory.checkpoint import Checkpoint, write_checkpoint
from pm.memory.store import MemoryStore
from pm.records.cycle_state import CycleStateModel


def convert(source: Path, destination: Path) -> None:
    if destination.exists():
        raise FileExistsError(destination)
    with source.open("rb") as stream:
        if stream.peek(64).lstrip().startswith(b"{"):
            state = MemoryStore.load(source, raw=True).checkpoint_data()
        else:
            state = pickle.load(stream)
    if isinstance(state, CycleStateModel):
        state = MemoryStore.from_state(state).checkpoint_data()
    if not isinstance(state, Checkpoint):
        raise ValueError(f"Unsupported legacy character type {type(state).__name__}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as directory:
        database = Path(directory) / "character.db"
        write_checkpoint(database, state)
        MemoryStore.from_checkpoint(database)
        database.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    convert(args.source, args.destination)
