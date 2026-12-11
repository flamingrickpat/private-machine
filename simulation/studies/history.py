"""Replay the dated evidence shared by speech and claim review.

The study coordinator owns blind review. The runtime's Minecraft history
selector is deterministic and has no inference or world action of its own.
Only the selected, dated lines cross this study's measurement boundary.
"""
from __future__ import annotations

from pathlib import Path

from pm.memory.store import MemoryStore
from pm.records.enums import FeatureType
from pm.records.memory_records import ActionSchemaRecord
from pm.utils.yaml_util import safe_load
from simulation.studies.contracts import Product, Recipe, StudyCase, StudySource, Trial
from workflows.public_speech.minecraft_history import (
    RECIPE,
    MinecraftHistoryInput,
    MinecraftHistoryRecipe,
)


_RUBRIC = (
    "Judge the evidence supplied to the speaker and factual claim checker. "
    "Coverage scores 4 when all decisive dated effects and counterexamples survive, "
    "2 when a useful but incomplete subset survives, 0 when a decisive result is lost. "
    "Relevance scores 4 for focused evidence about the requested time and objects, "
    "2 for distracting extra reports, 0 when unrelated material dominates. "
    "Grounding scores 4 when the reader can separate attempts, partial failures, "
    "confirmed changes and unknown present conditions, 2 for ambiguous support, "
    "0 for a misleading impression. Missing returns prove neither success nor failure. "
    "An empty selection deserves full credit if no report bears on the question. "
    "Never require a new observation, spoken answer or action from this selector."
)


class HistoryStudy:
    """Freeze the host's candidate pool once per source question, before varying selection."""

    def __init__(self) -> None:
        self.source: StudySource | None = None
        self.inputs: dict[int, MinecraftHistoryInput] = {}  # pm-lint: allow PM004 -- packets keyed by question ID

    def cases(self, source: StudySource) -> list[StudyCase]:
        """Use accepted memory only. A manual snapshot must match this ghost's capture."""
        ghost = MemoryStore.from_checkpoint(source.database)
        # Restrict the snapshot to both historical_report producers and the
        # question. capture owns scope, provenance, source ID and world time.
        reports = ghost.knoxels_by_subtype(FeatureType.WorldEvent)
        reports.extend(ghost.knoxels_by_class(ActionSchemaRecord))
        report_ids = [record.id for record in reports]
        captures: dict[int, MinecraftHistoryInput] = {}  # pm-lint: allow PM004 -- packets keyed by question ID
        for dialogue in ghost.knoxels_by_subtype(FeatureType.Dialogue):
            view = ghost.snapshot([dialogue.id, *report_ids], capture=False)
            packet = MinecraftHistoryInput.capture(view, dialogue.id)
            if packet is not None and packet.records:
                captures[dialogue.id] = packet

        paths: dict[int, Path] = {}  # pm-lint: allow PM004 -- files keyed by question ID
        for path in sorted(source.packets.glob("*.json")):
            supplied = MinecraftHistoryInput.model_validate_json(path.read_bytes())
            if supplied != captures.get(supplied.source_id):
                raise ValueError(f"{path} differs from the authorized Minecraft history for {supplied.source_id}")
            paths[supplied.source_id] = path

        self.source = source
        self.inputs = captures
        cases: list[StudyCase] = []
        for source_id in sorted(captures.keys(), reverse=True):
            # Threads in one world share receipts, including earlier builds.
            scope = captures[source_id].scope
            group = f"minecraft-{scope.reality_id}-{scope.frame.value}"
            cases.append(StudyCase(key=str(source_id), group=group, packet=paths.get(source_id)))
        return cases  # pm-lint: allow PM003 -- local list of StudyCase values

    def recipes(self) -> list[Recipe]:
        """Compare breadth of outcome coverage against a focused object match."""
        return [
            Recipe("Source", RECIPE.read_text(encoding="utf-8")),
            Recipe("Detailed outcomes", "records: 8\nreturns_per_record: 12\ncoverage_weight: 18\ntext_weight: 1\n"),
            Recipe("Focused objects", "records: 2\nreturns_per_record: 4\ncoverage_weight: 3\ntext_weight: 4\n"),
        ]

    def replay(self, trial: Trial) -> Product:
        """Expose exact consumer lines and separate, recipe-independent evidence for review."""
        if self.source != trial.source:
            self.cases(trial.source)
        packet = self.inputs[int(trial.case.key)]
        recipe = MinecraftHistoryRecipe.model_validate(safe_load(trial.recipe.yaml_text))
        selection = packet.select(recipe)
        (trial.output / "snapshot.json").write_text(packet.model_dump_json(indent=2), encoding="utf-8")  # pm-lint: allow PM007 -- replay packet
        (trial.output / "selection.json").write_text(selection.model_dump_json(indent=2), encoding="utf-8")  # pm-lint: allow PM007 -- selected receipt identities
        lines = "\n".join(selection.lines())
        (trial.output / "prompt.txt").write_text(lines, encoding="utf-8")
        question = packet.question
        evidence = [
            f"Question {packet.source_id}: {packet.query}",
            f"Authorized period UTC: {question.period_start or 'earliest record'} through {question.period_end}.",
        ]
        evidence.extend(record.render() for record in packet.records)
        return Product(evidence="\n".join(evidence), outcome=lines or "No history supplied.", rubric=_RUBRIC, valid=True)
