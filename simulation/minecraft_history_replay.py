"""Freeze Minecraft evidence from a character checkpoint or replay a saved selection.

Use --ghost GHOST.db --source-id N on a checkpoint at the question, or
--snapshot packet.json for a matched recipe comparison without loading a ghost.
Each output contains the exact scoped candidates and the dated lines a speaker
and checker share. --required-id and --excluded-id score receipt selection.
--required-call scores whether individual server returns survived fitting.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from shutil import copyfile

from pydantic import BaseModel

from pm.memory.store import MemoryStore
from pm.runs.role_io import load_yaml
from workflows.public_speech.minecraft_history import (
    RECIPE, MinecraftHistoryInput, MinecraftHistoryRecipe, MinecraftHistorySelection,
)


class HistoryScore(BaseModel):
    required: tuple[int, ...]
    recovered: tuple[int, ...]
    missed: tuple[int, ...]
    excluded_but_selected: tuple[int, ...]
    required_calls: tuple[str, ...]
    recovered_calls: tuple[str, ...]
    missed_calls: tuple[str, ...]

    @classmethod
    def measure(cls, selection: MinecraftHistorySelection, required: list[int], excluded: list[int],
                calls: list[str]) -> HistoryScore:
        if set(required) & set(excluded):
            raise ValueError("A receipt cannot be both required and excluded.")
        chosen = {record.record_id for record in selection.records}
        returned = {call.call_id for record in selection.records for call in record.returns if call.facts}
        return cls(required=tuple(sorted(set(required))), recovered=tuple(sorted(chosen.intersection(required))),
            missed=tuple(sorted(set(required) - chosen)), excluded_but_selected=tuple(sorted(chosen.intersection(excluded))),
            required_calls=tuple(sorted(set(calls))), recovered_calls=tuple(sorted(returned.intersection(calls))),
            missed_calls=tuple(sorted(set(calls) - returned)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--ghost", type=Path)
    source.add_argument("--snapshot", type=Path)
    parser.add_argument("--source-id", type=int)
    parser.add_argument("--recipe", type=Path, nargs="+", default=[RECIPE])
    parser.add_argument("--required-id", type=int, nargs="+", default=[])
    parser.add_argument("--excluded-id", type=int, nargs="+", default=[])
    parser.add_argument("--required-call", nargs="+", default=[])
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    if options.ghost:
        if options.source_id is None:
            parser.error("--ghost requires --source-id")
        ghost = MemoryStore.from_checkpoint(options.ghost)
        packet = MinecraftHistoryInput.capture(ghost.snapshot(capture=False), options.source_id)
        if packet is None:
            parser.error("The source is outside the Minecraft retrospective selector's scope.")
    else:
        if options.source_id is not None:
            parser.error("A frozen snapshot already carries its question ID.")
        packet = MinecraftHistoryInput.model_validate_json(options.snapshot.read_bytes())
    output: Path = options.output
    output.mkdir(parents=True, exist_ok=False)
    (output / "snapshot.json").write_text(packet.model_dump_json(indent=2), encoding="utf-8")  # pm-lint: allow PM007 -- frozen selection packet
    for index, recipe_path in enumerate(options.recipe, start=1):
        folder = output / f"recipe-{index}"
        folder.mkdir()
        copyfile(recipe_path, folder / "recipe.yaml")
        recipe = load_yaml(folder / "recipe.yaml", MinecraftHistoryRecipe)
        selection = packet.select(recipe)
        (folder / "selection.json").write_text(selection.model_dump_json(indent=2), encoding="utf-8")  # pm-lint: allow PM007 -- selected receipt identities and scores
        (folder / "prompt.txt").write_text("\n".join(selection.lines()), encoding="utf-8")
        score = HistoryScore.measure(selection, options.required_id, options.excluded_id, options.required_call)
        (folder / "score.json").write_text(score.model_dump_json(indent=2), encoding="utf-8")  # pm-lint: allow PM007 -- frozen reference comparison
        print(f"{recipe_path}: {len(score.recovered)}/{len(score.required)} required, "
              f"{len(score.excluded_but_selected)} excluded receipts selected, "
              f"{len(score.recovered_calls)}/{len(score.required_calls)} required server returns visible.")


if __name__ == "__main__":
    main()
