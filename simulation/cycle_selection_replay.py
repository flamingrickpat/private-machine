"""Compare recipes on one frozen cycle triage or recall decision without advancing the ghost."""
from __future__ import annotations

import argparse
from pathlib import Path
from shutil import copyfile
from time import monotonic

from pydantic import BaseModel, ConfigDict, Field, model_validator
from typing import Self

from pm.context_render.compiler import ResolvedSpec
from pm.context_render.compiler_trace import ReplayService, TraceStore
from pm.llm.activation import ModelActivation
from pm.llm.config import load_config, resolve_connection
from pm.llm.prompt_compiler import CompilerRuntime
from pm.llm.session import ModelSession
from pm.llm.stage_model import LazyStageModel
from workflows.main_cognition.phases.event_selection import EventAssessment, classify_events
from workflows.main_cognition.phases.memory_selection import RecallDisposition, RecallSelection, select_memories
from workflows.main_cognition.phases.selection_input import CycleDecisionInput, EVENT_TRIAGE, MEMORY_SELECTION
from workflows.main_cognition.schemas import TRIAGE_CATEGORIES


class CycleReference(BaseModel):
    """Preregister a disposition and material sources for recall, or categories by event ID for triage."""
    model_config = ConfigDict(extra="forbid")
    disposition: RecallDisposition | None = None
    required_memory_ids: frozenset[int] = frozenset()
    distractor_ids: frozenset[int] = frozenset()
    categories: dict[int, str] = Field(default_factory=dict[int, str])  # pm-lint: allow PM004 -- expected category keyed by event identity

    @model_validator(mode="after")
    def check_expectations(self) -> Self:
        if bool(self.categories) == (self.disposition is not None):
            raise ValueError("Provide either event categories or a recall disposition.")
        if self.categories and (self.required_memory_ids or self.distractor_ids):
            raise ValueError("Memory expectations belong to a recall capture.")
        if set(self.categories.values()) - set(TRIAGE_CATEGORIES) or self.required_memory_ids & self.distractor_ids:
            raise ValueError("Contradictory reference or unknown triage category.")
        if self.required_memory_ids and self.disposition != RecallDisposition.Selected:
            raise ValueError("Required memory IDs need a selected disposition.")
        return self

    def check_request(self, request: CycleDecisionInput, prompt_id: str) -> None:
        if prompt_id == EVENT_TRIAGE.prompt_id:
            if self.categories.keys() != {ev.record_id for ev in request.events}:
                raise ValueError("Predeclare one category for every event in this capture.")
        elif self.disposition is None or not (self.required_memory_ids | self.distractor_ids) <= {
                row.knoxel_id for row in request.memories}:
            raise ValueError("Recall expectations must reference this capture's memory candidates.")

    def checks(self, result: EventAssessment | RecallSelection) -> list[bool]:
        if isinstance(result, EventAssessment):
            checks = [result.exhaustion is None]
            checks.extend(row.category == self.categories[row.knoxel_id] for row in result.result.items)
            return checks
        chosen = set(result.result.candidate_ids)
        return [self.disposition == result.disposition, *(key in chosen for key in sorted(self.required_memory_ids)),
                *(key not in chosen for key in sorted(self.distractor_ids))]


class Trial(BaseModel):
    model: str
    seconds: float
    attempts: int
    tokens: int | None
    passed: int
    tested: int
    result: EventAssessment | RecallSelection


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ghost", required=True, type=Path)
    parser.add_argument("--build", required=True)
    parser.add_argument("--recipe", nargs="+", required=True, type=Path)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--preview", action="store_true", help="Render and compare without generation")
    options = parser.parse_args()
    store = TraceStore(options.ghost, read_only=True)
    capture = store.load(options.build)
    prompt_id = capture.plan.contract.prompt_id
    if prompt_id not in {MEMORY_SELECTION.prompt_id, EVENT_TRIAGE.prompt_id}:
        raise ValueError(f"{options.build} belongs to {prompt_id}.")
    request = CycleDecisionInput.model_validate_json(store.read_input(options.build))
    ref = CycleReference.model_validate_json(options.reference.read_bytes())
    ref.check_request(request, prompt_id)
    options.output.mkdir(parents=True, exist_ok=False)
    copyfile(options.reference, options.output / "reference.json")
    (options.output / "captured-prompt.txt").write_text(capture.built.rendered.raw_text, encoding="utf-8")
    binding = capture.plan.binding
    config = load_config(options.config)
    connection = resolve_connection(config)
    for index, recipe in enumerate(options.recipe, 1):
        folder = options.output / f"recipe-{index}"
        folder.mkdir()
        copyfile(recipe, folder / "recipe.yaml")
        candidate = ResolvedSpec.load(folder / "recipe.yaml")
        if candidate.prompt_id != prompt_id:
            raise ValueError(f"Recipe {recipe} declares {candidate.prompt_id}, expected {prompt_id}.")
        if options.preview:
            preview = ReplayService(store).reselect(options.build, candidate)
            (folder / "prompt.txt").write_text(preview.rendered.raw_text, encoding="utf-8")
            continue
        if connection.base_url != binding.endpoint_id or connection.model != binding.model_id:
            raise ValueError(f"Replay requires the captured route {binding.model_id} at {binding.endpoint_id}.")
        database = folder / "trace.sqlite"
        runtime = CompilerRuntime(ModelSession(LazyStageModel(connection, ModelActivation(database))),
                                  database, embedding=config.embedding)
        started = monotonic()
        if prompt_id == EVENT_TRIAGE.prompt_id:
            result = classify_events(runtime, request, candidate, seed=binding.seed)
        else:
            result = select_memories(runtime, request, candidate, seed=binding.seed)
        elapsed = monotonic() - started
        capture_result = runtime.store.load(result.build_id)
        (folder / "prompt.txt").write_text(capture_result.built.rendered.raw_text, encoding="utf-8")
        attempts = runtime.store.chain_attempts(result.build_id)
        tokens = [a.usage.total_tokens for a in attempts if a.usage is not None and a.usage.total_tokens is not None]
        checks = ref.checks(result)
        trial = Trial(model=connection.model, seconds=elapsed, attempts=len(attempts),
            tokens=sum(tokens) if len(tokens) == len(attempts) else None, passed=sum(checks), tested=len(checks), result=result)
        (folder / "result.json").write_text(trial.model_dump_json(indent=2), encoding="utf-8")
        print(f"{prompt_id} {recipe.name}: {trial.passed}/{trial.tested} checks, {trial.attempts} calls")


if __name__ == "__main__":
    main()
