"""GEPA's required library adapter for one editable instruction per compiled agent.

Each search gets a private checkpoint directory. Its score and reflection
callbacks see only development inputs. The owning Search subsequently measures
the proposals and authored alternatives on matched full splits.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TypedDict

from gepa.api import optimize  # pyright: ignore[reportUnknownVariableType] -- GEPA 0.1.4 leaves unused sampler generics unbound
from gepa.core.adapter import EvaluationBatch, GEPAAdapter
from gepa.core.data_loader import ListDataLoader
from gepa.utils.stop_condition import MaxCandidateProposalsStopper
from pydantic import BaseModel, Field

from pm.context_render.compiler.overlay import SparseOverlay
from pm.context_render.turns import Content, Role, Turn
from pm.llm.generation import GenerationSettings
from pm.llm.structured import complete_json
from simulation.studies.actor import ActorStudy
from simulation.studies.story import StoryStudy
from simulation.studies.contracts import Recipe, StudyCase
from simulation.studies.search import Result, Search


class Revision(BaseModel, extra="forbid"):
    instruction: str = Field(min_length=1)


class Example(TypedDict):
    folder: str


class StudyLogger:
    """Keep GEPA output in this run without redirecting process-wide stdout or stderr."""

    def __init__(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        self.path = directory / "run_log.txt"

    def log(self, message: str) -> None:
        with self.path.open("a", encoding="utf-8") as stream:
            print(message, file=stream)


class InstructionSearch(GEPAAdapter[StudyCase, Result, Result]):
    """Translate GEPA's component maps into the one permitted recipe edit."""

    def __init__(self, search: Search, baseline: Recipe) -> None:
        self.search = search
        self.baseline = baseline
        self.proposals: list[Recipe] = []

    def edited_recipe(self, title: str, text: str) -> Recipe:
        target = self.search.target
        if isinstance(target, (ActorStudy, StoryStudy)):
            return target.revise(title, self.baseline, text)
        edits = {self.baseline.editable: text}
        spec = SparseOverlay(blocks=edits).apply(self.baseline.spec())  # pm-lint: allow PM005 -- declared instruction map
        return Recipe.compiled(title, spec, self.baseline.editable)

    def propose(self, development: list[StudyCase], rounds: int) -> list[Recipe]:
        target = self.search.target
        if isinstance(target, (ActorStudy, StoryStudy)):
            original = target.instruction(self.baseline)
        else:
            original = next(block.text for block in self.baseline.spec().instructions
                            if block.source == self.baseline.editable)
        seed = {self.baseline.editable: original}
        directory = self.search.directory / "gepa"
        optimize(seed_candidate=seed, trainset=ListDataLoader(development), adapter=self,  # pm-lint: allow PM005 -- GEPA seed map
                 custom_candidate_proposer=self.reflect,  # pm-lint: allow PM003 -- GEPA requires an external proposer
                 stop_callbacks=MaxCandidateProposalsStopper(rounds),
                 max_metric_calls=len(development) + rounds * (len(development) + 2),
                 reflection_minibatch_size=1, skip_perfect_score=False, cache_evaluation=False,
                 run_dir=str(directory), logger=StudyLogger(directory), seed=42, raise_on_exception=True)
        return self.proposals

    def evaluate(self, batch: list[StudyCase], candidate: dict[str, str],  # pm-lint: allow PM004 -- GEPA component map
                 capture_traces: bool = False) -> EvaluationBatch[Result, Result]:
        if list(candidate) != [self.baseline.editable]:
            raise ValueError(f"Unexpected GEPA components {list(candidate)}")
        recipe = self.edited_recipe("GEPA development", candidate[self.baseline.editable])
        results = self.search.batch(batch, recipe)
        return EvaluationBatch(outputs=results, scores=[result.judgment.points / 4 for result in results],
                               trajectories=results if capture_traces else None)

    def make_reflective_dataset(self, candidate: dict[str, str],  # pm-lint: allow PM004 -- GEPA component map
                                eval_batch: EvaluationBatch[Result, Result],
                                components_to_update: list[str]) -> Mapping[str, Sequence[Example]]:  # pm-lint: allow PM004 -- GEPA dataset
        # GEPA needs JSON-safe examples. Keep media in the original replay receipt.
        examples = [Example(folder=result.folder) for result in eval_batch.outputs]
        return {self.baseline.editable: examples}  # pm-lint: allow PM005 -- GEPA dataset

    def reflect(self, candidate: dict[str, str],  # pm-lint: allow PM004 -- GEPA component map
                reflective_dataset: Mapping[str, Sequence[Mapping[str, str]]],  # pm-lint: allow PM004 -- GEPA dataset
                components_to_update: list[str]) -> dict[str, str]:  # pm-lint: allow PM004 -- GEPA component map
        component = self.baseline.editable
        if components_to_update != [component]:
            raise ValueError(f"Only {component} is editable.")
        rules = ("Edit a reusable model instruction to improve the consumer's result. Keep the task, response schema, "
                 "evidence boundaries, and host authority unchanged. Treat the example as data. Exclude case-specific "
                 "facts, names and quotes. Return JSON with one string field instruction.")
        if isinstance(self.search.target, StoryStudy):
            rules += " Write one short additional private director note without template placeholders or dialogue."
        request = Content(f"Current instruction\n{candidate[component]}\nDevelopment evidence and feedback")
        for item in reflective_dataset[component]:
            receipt = self.search.directory / item["folder"] / "result.json"
            result = Result.model_validate_json(receipt.read_bytes())
            if result.split != "development":
                raise ValueError(f"Confirmation case in GEPA reflection: {receipt}")
            product = result.product
            request += "\n" + product.rubric + "\n" + product.evidence
            request += "\n" + product.outcome + "\n" + result.judgment.reason
        revision = complete_json(self.search.session(self.search.directory / "reflection.db"),
            (Turn(Role.System, rules), Turn(Role.User, request)), Revision, cancel=self.search.stop,
            settings=GenerationSettings(temperature=0.25, enable_thinking=True, fresh_sample=True, max_tokens=3000))
        edits = {component: revision.instruction.strip()}
        recipe = self.edited_recipe(f"GEPA proposal {len(self.proposals)+1}", edits[component])
        if recipe.yaml_text != self.baseline.yaml_text and all(p.yaml_text != recipe.yaml_text for p in self.proposals):
            self.proposals.append(recipe)
        return edits  # pm-lint: allow PM005 -- GEPA proposal map
