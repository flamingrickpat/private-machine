"""Compare saved Story prompt YAMLs on one real, frozen dialogue request.

Run `python -m simulation.dialogue_replay --ghost <ghost.db> --request
<runtime/kernel/RUN/story-request.json> --prompts <baseline.yaml> <trial.yaml>
--output <new-folder>`. Use the ghost from the captured run. The kernel reads its
memory view, produces speech and records each draft without publishing a message.
For a batch, replace --ghost and --request with --manifest <cases.json>.
The manifest has a cases list. Each case names its conversation, reserved flag,
request and ghost file paths (relative to the manifest or absolute). Every turn in
a conversation belongs to one split. The output freezes the inputs, rotates the
generation order and records the development leader and reserved scores in result.json.

Each numbered candidate directory contains its YAML, report, model calls and
weighted judgment. Generation finishes before an independent reviewer sees the
same anonymous evidence for each reply. Wall time covers the standalone kernel
and tokens cover its completed provider calls. Both exclude reviewer costs.
"""
from __future__ import annotations

import argparse
import asyncio
from contextlib import closing
from hashlib import sha256
from pathlib import Path
from shutil import copyfile
import sqlite3
from threading import Event
from time import monotonic
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from pm.app.operator_config import default_config_path
from pm.host.durable_files import atomic_json
from pm.llm.activation import ChatClient, ModelActivation
from pm.llm.config import ModelConfig, load_config, resolve_connection
from pm.llm.prompt_log import invocation_scope
from pm.llm.session import ModelSession
from pm.llm.stage_model import LazyStageModel
from pm.memory.checkpoint import copy_database
from pm.memory.store import MemoryStore
from pm.records.memory_records import Feature
from pm.context_render.compiler import ResolvedSpec
from simulation.experience_scoring import OUTCOME_RECIPE, ExperienceProfile, Judgment, ScoredCase, StudyRanking, rank_outcomes, rate_outcome
from workflows.dialogue_story.history_rendering import historical_speakers, historical_utterance
from workflows.dialogue_story.schemas import StoryReplayRequest, StoryReport, StoryRequest
from workflows.dialogue_story.standalone import WORKFLOW_DIR, generate_story, make_environment
from workflows.dialogue_story.steps import load_prompts, render_prior_dialogue, review_context
from workflows.public_speech.public_context import DialogueTurn, ability_lines, order_dialogue, task_lines
from workflows.public_speech.utterances import public_utterance


class Generation(BaseModel):
    candidate: int
    prompts: Path
    model: str
    elapsed_seconds: float
    tokens: int | None
    report: StoryReport


class Evaluation(BaseModel):
    candidate: int
    reviewer: str
    judgment: Judgment
    score: float | None
    gate_failures: tuple[str, ...] = ()


class DialogueCase(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    name: str = Field(min_length=1)
    conversation: str = Field(min_length=1)
    reserved: bool
    request: Path
    ghost: Path


class DialogueManifest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    cases: tuple[DialogueCase, ...] = Field(min_length=2)

    @model_validator(mode="after")
    def check_conversations(self) -> Self:
        names: set[str] = set()
        splits: dict[str, bool] = {}  # pm-lint: allow PM004 -- assignment indexed by conversation ID
        for case in self.cases:
            if case.name in names:
                raise ValueError(f"Duplicate dialogue case {case.name!r}.")
            names.add(case.name)
            if splits.setdefault(case.conversation, case.reserved) != case.reserved:
                raise ValueError(f"Conversation {case.conversation!r} occurs in both splits.")
        if set(splits.values()) != {False, True}:
            raise ValueError("Supply both development and reserved conversations.")
        return self


class DialogueBatchResult(BaseModel):
    dataset: DialogueManifest
    ranking: StudyRanking
    outcomes: list[ScoredCase]


def rank_dialogue_batch(output: Path, dataset: DialogueManifest, versions: list[str]) -> DialogueBatchResult:
    """Rank the persisted, complete candidate judgments without repeating model calls."""
    outcomes: list[ScoredCase] = []
    for number, case in enumerate(dataset.cases, 1):
        for index, version in enumerate(versions, 1):
            receipt = output / f"case-{number}" / f"candidate-{index}" / "evaluation.json"
            evaluation = Evaluation.model_validate_json(receipt.read_bytes())
            if evaluation.candidate != index:
                raise ValueError(f"{receipt} belongs to candidate {evaluation.candidate}, expected {index}.")
            outcomes.append(ScoredCase(recipe=version, case=number, reserved=case.reserved,
                                       gate_failures=evaluation.gate_failures, score=evaluation.score))
    result = DialogueBatchResult(dataset=dataset, ranking=rank_outcomes(versions, outcomes), outcomes=outcomes)
    atomic_json(output / "result.json", result.model_dump(mode="json"))  # pm-lint: allow PM007 -- matched split scores
    return result


def generation_tokens(database: Path) -> int | None:
    """Total provider usage in a fresh candidate database, including rejected completions."""
    with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        rows = db.execute("""SELECT status, CASE WHEN json_valid(response) THEN
            coalesce(json_extract(response,'$.usage.total_tokens'),
                     json_extract(response,'$.usage.prompt_tokens') + json_extract(response,'$.usage.completion_tokens'))
            END FROM model_call_instances""")
        total = 0
        counted = False
        for status, tokens in rows:
            if status == "cached":
                raise ValueError("A fresh Story experiment unexpectedly replayed a cached completion.")
            if tokens is None:
                return None
            total += tokens
            counted = True
        return total if counted else None


def reviewer_history(request: StoryRequest) -> str:
    """Recover the last twenty public turns from the frozen transcript and lifetime history."""
    turns = [turn for turn in request.prior_dialogue if turn.kind == "speech"]
    represented = {turn.knoxel_id for turn in turns}
    context = request.public_context
    if context is not None and context.temporal_history is not None:
        speakers = historical_speakers(request)
        for item in context.temporal_history.items:
            if (historical_utterance(item, speakers)
                    and item.record_id != request.current_message_id and item.record_id not in represented):
                turns.append(DialogueTurn(speaker=item.source, text=item.content, knoxel_id=item.record_id,
                                          timestamp=item.started_at.isoformat()))
                represented.add(item.record_id)
    return render_prior_dialogue(order_dialogue(turns)[-20:]) or "(first exchange)"


def check_captured_input(ghost: MemoryStore, request: StoryRequest) -> None:
    """Match the incoming utterance against the checkpoint, including late speech whitespace folding."""
    if request.current_message_id is None:
        return
    view = ghost.snapshot()
    record = view.get_knoxel_by_id(request.current_message_id)
    incoming = public_utterance(view, record) if isinstance(record, Feature) else None
    if incoming is None or incoming.text.split() != request.current_user_message.split():
        raise ValueError(f"Ghost and Story request disagree on incoming dialogue record {request.current_message_id}.")


def compare_dialogue(ghost_path: Path, capture: Path, candidates: list[Path], profile_path: Path,
                     config: ModelConfig, output: Path, *, rotation: int = 0, judge_recipe: Path = OUTCOME_RECIPE) -> list[Evaluation]:
    """Generate each candidate on the same Story input, then blind-review its spoken reply."""
    request = StoryRequest.model_validate_json(capture.read_bytes())
    prompts = [load_prompts(path) for path in candidates]
    profile = ExperienceProfile.load(profile_path)
    connection = resolve_connection(config)
    endpoint = config.compiler_endpoints.get(profile.reviewer)
    reviewer = endpoint.resolve() if endpoint else resolve_connection(config, preset=profile.reviewer)
    ghost = MemoryStore.from_checkpoint(ghost_path)
    check_captured_input(ghost, request)
    output.mkdir(parents=True, exist_ok=False)
    copyfile(capture, output / "story-request.json")
    copyfile(profile_path, output / "profile.yaml")
    copyfile(judge_recipe, output / "outcome-review.yaml")
    frozen_judge = ResolvedSpec.load(output / "outcome-review.yaml")
    generated: list[Generation] = []
    sequence = list(range(len(candidates)))
    first = rotation % len(sequence)
    for position in sequence[first:] + sequence[:first]:
        index = position + 1
        path = candidates[position]
        candidate = prompts[position]
        folder = output / f"candidate-{index}"
        folder.mkdir()
        copyfile(path, folder / "prompts.yaml")
        database = folder / "calls.db"
        activation = ModelActivation(database)
        asyncio.run(activation.activate(connection))
        client = ChatClient(connection, activation)
        payload = StoryReplayRequest(request=request, prompts=candidate)
        environment = make_environment(ghost)
        print(f"Generating dialogue candidate {index} from {path}", flush=True)
        started = monotonic()
        with invocation_scope("dialogue_story.optimizer.generation", str(index)):
            _, report = generate_story(ghost, environment, client, payload, folder, "replay")
        elapsed = monotonic() - started
        generation = Generation(candidate=index, prompts=path.resolve(), model=connection.model, report=report,
                                elapsed_seconds=elapsed, tokens=generation_tokens(database))
        atomic_json(folder / "generation.json", generation.model_dump(mode="json"))  # pm-lint: allow PM007 -- persisted kernel outcome and measured cost
        generated.append(generation)
    judge = ModelSession(LazyStageModel(reviewer, ModelActivation(output / "reviewer.db")), Event())
    prior = reviewer_history(request)
    context = request.public_context or review_context(request)
    world = "\n".join([*ability_lines(context), *task_lines(context)])
    evaluations: list[Evaluation] = []
    for generation in generated:
        report = generation.report
        with invocation_scope("dialogue_story.optimizer.experience_review", str(generation.candidate)):
            judgment = rate_outcome(judge, profile, request.character_card_story, prior, request.current_user_message,
                                    report.candidate if report.accepted else None, None, world_evidence=world, recipe=frozen_judge)
        score = profile.score(judgment, generation.elapsed_seconds, generation.tokens) if report.accepted else None
        evaluation = Evaluation(candidate=generation.candidate, reviewer=reviewer.model, judgment=judgment, score=score,
                                gate_failures=() if report.accepted else ("Story kernel rejected the public reply.",))
        destination = output / f"candidate-{generation.candidate}" / "evaluation.json"
        atomic_json(destination, evaluation.model_dump(mode="json"))  # pm-lint: allow PM007 -- persisted blinded review
        evaluations.append(evaluation)
        print(f"Candidate {generation.candidate}: {score} / 100", flush=True)
    return evaluations


def compare_batch(manifest: Path, candidates: list[Path], profile: Path, config: ModelConfig, output: Path) -> DialogueBatchResult:
    """Pin each request and distinct ghost once before running the first comparison."""
    plan = DialogueManifest.model_validate_json(manifest.read_bytes())
    output.mkdir(parents=True, exist_ok=False)
    copyfile(manifest, output / "source-manifest.json")
    frozen = output / "inputs"
    frozen.mkdir()
    copies: dict[Path, Path] = {}  # pm-lint: allow PM004 -- one frozen backup per source ghost path
    requests: set[bytes] = set()
    cases: list[DialogueCase] = []
    for number, case in enumerate(plan.cases, 1):
        source = (manifest.parent / case.ghost).resolve(strict=True)
        if source not in copies:
            copies[source] = frozen / f"ghost-{number}.db"
            copy_database(source, copies[source])
        capture = frozen / f"case-{number}.json"
        copyfile(manifest.parent / case.request, capture)
        raw = capture.read_bytes()
        StoryRequest.model_validate_json(raw)
        digest = sha256(raw).digest()
        if digest in requests:
            raise ValueError(f"Repeated frozen request in case {case.name!r}.")
        requests.add(digest)
        cases.append(DialogueCase(name=case.name, conversation=case.conversation, reserved=case.reserved,
                                  request=capture.relative_to(output), ghost=copies[source].relative_to(output)))
    dataset = DialogueManifest(cases=tuple(cases))
    atomic_json(output / "manifest.json", dataset.model_dump(mode="json"))  # pm-lint: allow PM007 -- frozen case inventory
    profile_copy = frozen / "profile.yaml"
    copyfile(profile, profile_copy)
    judge_copy = frozen / "outcome-review.yaml"
    copyfile(OUTCOME_RECIPE, judge_copy)
    versions: list[str] = []
    pinned: list[Path] = []
    for index, path in enumerate(candidates, 1):
        version = f"V{index}"
        destination = frozen / f"{version}.yaml"
        copyfile(path, destination)
        pinned.append(destination)
        versions.append(version)
    for number, case in enumerate(dataset.cases, 1):
        split = "reserved" if case.reserved else "development"
        print(f"Case {number} · {case.conversation} · {case.name} ({split})", flush=True)
        compare_dialogue(output / case.ghost, output / case.request, pinned, profile_copy, config,
                         output / f"case-{number}", rotation=number - 1, judge_recipe=judge_copy)
    return rank_dialogue_batch(output, dataset, versions)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--request", type=Path)
    selection.add_argument("--manifest", type=Path)
    parser.add_argument("--ghost", type=Path, help="Matching source ghost for --request")
    parser.add_argument("--prompts", required=True, nargs="+", type=Path)
    parser.add_argument("--profile", default=WORKFLOW_DIR / "optimization.yaml", type=Path)
    parser.add_argument("--config", default=default_config_path(), type=Path)
    parser.add_argument("--output", required=True, type=Path, help="New directory for these independent generations")
    args = parser.parse_args()
    if args.manifest:
        if args.ghost:
            parser.error("--manifest takes its ghost paths from individual cases.")
        result = compare_batch(args.manifest, args.prompts, args.profile, load_config(args.config), args.output)
        print(f"Development leader: {result.ranking.development_winner}", flush=True)
        for row in result.ranking.rankings:
            development = "unscored" if row.development is None else f"{row.development:.1f}"
            reserved = "unscored" if row.confirmation is None else f"{row.confirmation:.1f}"
            print(f"{row.recipe} · development {development} · reserved {reserved}", flush=True)
    else:
        if args.ghost is None:
            parser.error("--request requires --ghost.")
        compare_dialogue(args.ghost, args.request, args.prompts, args.profile, load_config(args.config), args.output)


if __name__ == "__main__":
    main()
