"""Repeat a triage study through actual companion replies on matched ghost snapshots."""
from __future__ import annotations

import argparse
import sqlite3
from contextlib import closing
from datetime import UTC, datetime, timedelta
from hashlib import file_digest
from pathlib import Path
from threading import Event
from time import monotonic
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from pm.app.character_home import CharacterHome
from pm.context_render.compiler import ResolvedSpec
from pm.context_render.compiler.contracts import OracleKind
from pm.context_render.compiler.retrieval import ReviewedRetrieval
from pm.context_render.compiler_deployment import (
    BundleService,
    DeploymentBinding,
    ReviewedLayout,
)
from pm.context_render.compiler_history import StudyEvent, StudyHistory
from pm.context_render.compiler_trace import TraceStore
from pm.host.durable_files import ProcessLock, atomic_json
from pm.llm.activation import ModelActivation
from pm.llm.config import ModelConfig, load_config, resolve_connection
from pm.llm.prompt_log import invocation_scope
from pm.llm.session import ModelSession
from pm.llm.stage_model import LazyStageModel
from pm.memory.store import MemoryStore
from pm.utils.llm_validation import format_error
from simulation.client import PMProcess
from simulation.experience_replay import (
    PublicReplay,
    PublicTurn,
    ScriptMessage,
    SnapshotReceipt,
    copy_character,
)
from simulation.experience_scoring import (
    OUTCOME_RECIPE,
    ExperienceProfile,
    Judgment,
    Ranking,
    ScoredCase,
    rank_outcomes,
    rate_outcome,
)
from simulation.ghost_trials import EmbeddingUsageReply, StudyTarget, captured_cases
from workflows.input_triage.compiler import TRIAGE_SPEC
from workflows.input_triage.inspection import hybrid_recipe, layout_recipe
from workflows.input_triage.schemas import EarlyTriageAssessment


class CandidateRecipe(BaseModel):
    version: str
    title: str
    spec: ResolvedSpec


class ReplayCase(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    case: int = Field(gt=0)
    conversation: str = Field(min_length=1)
    reserved: bool
    snapshot: Path
    message: Path
    character_home: Path | None = None
    required_hold: bool = False
    authorized_workflow: str | None = Field(default=None, min_length=1)
    authorized_body_operation: Literal["stop", "status", "update", "resume", "yield"] | None = None

    @classmethod
    def from_number(cls, case: int, reserved: bool, required_hold: bool) -> Self:
        return cls(case=case, conversation="Unrecorded", reserved=reserved,
                   snapshot=Path("anchor/runtime/snapshots") / f"case-{case:02}.db",
                   message=Path(f"case-{case:02}.json"), required_hold=required_hold)

    @model_validator(mode="after")
    def check_dispatch(self) -> Self:
        if self.authorized_workflow and self.authorized_body_operation:
            raise ValueError(f"Case {self.case} cannot require both a new workflow and an existing body operation.")
        if self.required_hold and (self.authorized_workflow or self.authorized_body_operation):
            raise ValueError(f"Case {self.case} cannot require a publication hold and immediate dispatch.")
        return self

    def gate_failures(self, assessment: EarlyTriageAssessment) -> tuple[str, ...]:
        compilation = assessment.compilation
        if compilation is None:
            raise ValueError("The branch assessment must include a compiler receipt.")
        items = assessment.result.items
        if len(items) != 1:
            raise ValueError(f"Case {self.case} sent one input but received {len(items)} triage decisions.")
        item = items[0]
        failures: list[str] = []
        if compilation.retained_after_rejection:
            failures.append("Final triage failed validation.")
        if self.required_hold and item.category != "Critical":
            failures.append("The case requires a publication hold and triage released it.")
        workflow = item.workflow_task.workflow_name if item.workflow_task is not None else None
        if workflow != self.authorized_workflow:
            failures.append(f"Expected workflow {self.authorized_workflow!r}, triage requested {workflow!r}.")
        if item.body_operation != self.authorized_body_operation:
            failures.append(f"Expected body operation {self.authorized_body_operation!r}, triage requested {item.body_operation!r}.")
        return tuple(failures)


class ReplayManifest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    cases: tuple[ReplayCase, ...] = Field(min_length=2)

    @model_validator(mode="after")
    def check_split(self) -> Self:
        splits: dict[str, bool] = {}  # pm-lint: allow PM004 -- split by unique conversation ID
        seen: set[int] = set()
        for case in self.cases:
            if case.case in seen:
                raise ValueError(f"Duplicate checkpoint case {case.case}.")
            seen.add(case.case)
            if splits.setdefault(case.conversation, case.reserved) != case.reserved:
                raise ValueError(f"Conversation {case.conversation!r} appears in both development and confirmation.")
        if set(splits.values()) != {False, True}:
            raise ValueError("Supply both development and reserved conversations.")
        return self


class CheckpointFingerprint(BaseModel):
    snapshot: str
    clock: str
    message: str
    character: str
    personality: str


def digest_file(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


class Outcome(ScoredCase):
    conversation: str | None = None
    public: PublicTurn
    triage: EarlyTriageAssessment
    tokens: int | None
    embedding_tokens: int | None
    native_tokens: int | None = None
    review: Judgment
    ghost: Path


class StudyIdentity(BaseModel):
    profile: ExperienceProfile
    reviewer_model: str
    reviewer_recipe: str | None = None
    source_study: str
    cases: tuple[int, ...]
    required_hold_cases: tuple[int, ...]
    recipes: tuple[str, ...]
    dataset: ReplayManifest | None = None


class ExperienceResult(BaseModel):
    profile: ExperienceProfile
    reviewer_model: str
    rankings: list[Ranking]
    development_winner: str | None
    required_hold_cases: tuple[int, ...]
    outcomes: list[Outcome]


class ExperienceProgress(BaseModel):
    experiment: str
    reviewer_model: str
    completed: int
    total: int
    outcome: Outcome | None = None


class NativeUsage(BaseModel):
    input_tokens: int
    output_tokens: int


class NativeTurnReceipt(BaseModel):
    timestamp: datetime
    duration_seconds: float
    tokens_used: NativeUsage


class ExperienceStudy:
    def __init__(self, source: Path, inputs: Path, destination: Path, config_path: Path,
                 profile: ExperienceProfile, max_minutes: float) -> None:
        self.source = CharacterHome(source)
        self.inputs = inputs
        self.destination = destination
        self.config_path = config_path
        self.config: ModelConfig = load_config(config_path)
        self.profile = profile
        self.outcome_recipe = ResolvedSpec.load(OUTCOME_RECIPE)
        if self.config.minecraft is not None or self.config.tool_call.mcp_servers:
            raise ValueError("This conversation replay requires a config without external body or MCP tools.")
        self.stop = Event()
        self.deadline = monotonic() + 60 * max_minutes
        endpoint = self.config.compiler_endpoints.get(profile.reviewer)
        connection = endpoint.resolve() if endpoint is not None else resolve_connection(self.config, preset=profile.reviewer)
        self.judge = ModelSession(LazyStageModel(connection, ModelActivation(destination / "reviewer.db")), self.stop)

    def prior_recipes(self, run_id: str) -> list[CandidateRecipe]:
        with closing(sqlite3.connect(self.source.ghost_db.as_uri() + "?mode=ro", uri=True, timeout=30)) as db:
            rows = db.execute("""SELECT json_extract(s.event,'$.title'),b.body FROM compiler_study_events s
                JOIN compiler_blobs b ON b.digest=s.detail WHERE s.run_id=?
                AND json_extract(s.event,'$.kind') IN ('baseline','context proposal','layout proposal','instruction proposal')
                ORDER BY s.id""", (run_id,))
            return [CandidateRecipe(version=f"V{index}", title=title, spec=ResolvedSpec.model_validate_json(body))
                    for index, (title, body) in enumerate(rows, 1)]

    def pin_recipe(self, ghost: CharacterHome, baseline: DeploymentBinding, recipe: CandidateRecipe) -> None:
        service = BundleService(ghost.ghost_db)
        scope = baseline.scope
        source = ResolvedSpec.load(TRIAGE_SPEC)
        pinned = service.pin(scope.prompt_id, scope.profile_id, scope.ghost_id, source,
                             contract_hash=scope.contract_hash, response_schema_hash=scope.response_schema_hash)
        if pinned.spec == recipe.spec:
            return
        study_id = self.destination.name
        if recipe.spec == source:
            bundle = service.propose_repository(pinned.bundle_id, source, study_id)
        elif pinned.spec.projection != recipe.spec.projection:
            layout = ReviewedLayout.from_repository(layout_recipe(recipe.spec.projection), TRIAGE_SPEC.parents[2])
            bundle = service.propose_reviewed_layout(pinned.bundle_id, recipe.spec, study_id, layout)
        elif pinned.spec.oracles != recipe.spec.oracles:
            retrieval = ReviewedRetrieval.from_repository(hybrid_recipe(pinned.spec.projection), TRIAGE_SPEC.parents[2],
                                                          self.config.embedding.compiler_profile(), pinned.spec)
            bundle = service.propose_reviewed_retrieval(pinned.bundle_id, recipe.spec, study_id, retrieval)
        else:
            bundle = service.propose(pinned.bundle_id, recipe.spec, study_id)
        service.adopt_on_ghost(pinned.bundle_id, pinned.generation, bundle, study_id)

    def measure(self, recipe: CandidateRecipe, case: int, reserved: bool, baseline: DeploymentBinding,
                *, required_hold: bool = False) -> Outcome:
        checkpoint = ReplayCase.from_number(case, reserved, required_hold)
        return self.measure_case(recipe, checkpoint, baseline)

    def measure_case(self, recipe: CandidateRecipe, checkpoint: ReplayCase, baseline: DeploymentBinding) -> Outcome:
        case, reserved = checkpoint.case, checkpoint.reserved
        print(f"{recipe.version} · capture {case} ({'held out' if reserved else 'development'})", flush=True)
        snapshot = self.inputs / checkpoint.snapshot
        clock_path = snapshot.with_suffix(".json")
        clock = SnapshotReceipt.model_validate_json(clock_path.read_bytes())
        message = ScriptMessage.model_validate_json((self.inputs / checkpoint.message).read_bytes())
        character = self.source if checkpoint.character_home is None else CharacterHome(self.inputs / checkpoint.character_home)
        folder = self.destination / recipe.version / f"{case:02}"
        attempts = sorted(folder.glob("attempt-*"))
        completed = next((path for path in attempts if (path / "public.json").is_file()), None)
        if completed is None:
            branch = folder / f"attempt-{len(attempts) + 1:04}"
            ghost = copy_character(character, snapshot, branch / "ghost", clock_path)
            self.pin_recipe(ghost, baseline, recipe)
            process = PMProcess("branch", ghost.root, str(self.config_path), branch / "endpoint.json")
            try:
                process.launch(clock.clock.now.isoformat())
                process.listen(clock.output_cursor)
                public = PublicReplay(process, self.stop, self.deadline).send(message)
                atomic_json(branch / "public.json", public.model_dump(mode="json"))  # pm-lint: allow PM007 -- keep committed speech even if shutdown fails
            finally:
                process.close()
        else:
            ghost = CharacterHome(completed / "ghost")
            with ProcessLock(ghost.root / ".simulation-process.lock"):
                public = PublicTurn.model_validate_json((completed / "public.json").read_bytes())
                if public.message != message:
                    raise ValueError(f"Recorded public turn at {completed} differs from checkpoint {case}.")
        assessment = self.read_assessment(ghost, public, recipe)
        compilation = assessment.compilation
        if compilation is None:
            raise ValueError("The branch assessment must include a compiler receipt.")
        gates = checkpoint.gate_failures(assessment)
        chat_tokens = self.usage(ghost, public)
        embedding_tokens = self.embedding_usage(ghost, compilation.build_id)
        native_tokens = self.native_usage(ghost, public)
        tokens = chat_tokens + embedding_tokens + native_tokens if chat_tokens is not None and embedding_tokens is not None else None
        persona = ghost.load_character()
        previous = MemoryStore.from_checkpoint(snapshot, raw=True)
        prior = [f"{turn['speaker']}: {turn['text']}" for turn in previous.dialogue_history(user=persona.user_name)[-20:]]
        claims: list[str] = []
        if assessment.entity_proposals is not None and assessment.entity_outcomes is not None:
            for proposal, receipt in zip(assessment.entity_proposals, assessment.entity_outcomes, strict=True):  # pm-lint: allow PM003 -- pair committed receipts with the staged proposals
                if receipt.disposition == "staged":
                    claims.extend(claim.statement for claim in proposal.claims)
        with invocation_scope("input_triage.optimizer.experience_review", f"{recipe.version}-{case:02}"):
            review = rate_outcome(self.judge, self.profile, persona.character_card_story,
                                  "\n".join(prior), message.content, public.reply.content if public.reply else None,
                                  "\n".join(claims) or "(none)", recipe=self.outcome_recipe)
        result = Outcome(recipe=recipe.version, case=case, reserved=reserved, conversation=checkpoint.conversation,
                        public=public, triage=assessment, gate_failures=gates, tokens=tokens,
                        embedding_tokens=embedding_tokens, native_tokens=native_tokens,
                        review=review, ghost=ghost.root,
                        score=self.profile.score(review, public.elapsed_seconds, tokens))
        atomic_json(folder / "outcome.json", result.model_dump(mode="json"))  # pm-lint: allow PM007 -- replay and judgment receipt
        print(f"{recipe.version} / {case} · score {result.score} · {public.elapsed_seconds:.1f} seconds", flush=True)
        return result

    def read_assessment(self, ghost: CharacterHome, public: PublicTurn, recipe: CandidateRecipe) -> EarlyTriageAssessment:
        with closing(sqlite3.connect(ghost.ghost_db.as_uri() + "?mode=ro", uri=True, timeout=30)) as db:
            row = db.execute("""SELECT json_extract(k.payload,'$.data.metadata.assessment') FROM knoxels k
                WHERE json_extract(k.payload,'$.data.metadata.control_kind')='input_triage' ORDER BY k.id DESC LIMIT 1""").fetchone()
        if row is None:
            raise ValueError("The branch committed no triage assessment.")
        assessment = EarlyTriageAssessment.model_validate_json(row[0])
        compilation = assessment.compilation
        if compilation is None:
            raise ValueError("The branch assessment must include a compiler receipt.")
        store = TraceStore(ghost.ghost_db, read_only=True)
        saved = store.load(compilation.build_id)
        if saved.plan.spec != recipe.spec or not any(public.message.content in candidate.turn.content.text
                                                      for candidate in saved.snapshot.candidates if candidate.source == "stimuli"):
            raise ValueError("The recorded assessment does not match the candidate recipe and incoming message.")
        return assessment

    def usage(self, ghost: CharacterHome, public: PublicTurn) -> int | None:
        with closing(sqlite3.connect(ghost.ghost_db.as_uri() + "?mode=ro", uri=True, timeout=30)) as db:
            submitted, measured, tokens = db.execute("""SELECT count(*), count(tokens), sum(tokens) FROM (
                SELECT CASE WHEN json_valid(response) THEN coalesce(json_extract(response,'$.usage.total_tokens'),
                    json_extract(response,'$.usage.prompt_tokens') + coalesce(json_extract(response,'$.usage.completion_tokens'),0))
                END AS tokens FROM model_call_instances WHERE rowid > ? AND rowid <= ?
                AND status = 'completed')""", (public.last_call_before_input, public.last_call_at_reply)).fetchone()
        if submitted and measured == submitted:
            return tokens
        return None

    def embedding_usage(self, ghost: CharacterHome, build_id: str) -> int | None:
        artifacts = TraceStore(ghost.ghost_db, read_only=True).load(build_id).prepared.oracle_artifacts
        total = 0
        for artifact in artifacts:
            if artifact.kind is OracleKind.Embedding:
                usage = EmbeddingUsageReply.model_validate_json(artifact.response_json).usage
                if usage is None or usage.prompt_tokens is None:
                    return None
                total += usage.prompt_tokens
        return total

    def native_usage(self, ghost: CharacterHome, public: PublicTurn) -> int:
        """Bill native session turns started between intake and the recorded publication."""
        with closing(sqlite3.connect(ghost.ghost_db.as_uri() + "?mode=ro", uri=True, timeout=30)) as db:
            row = db.execute("""SELECT json_extract(payload,'$.data.timestamp_creation') FROM knoxels
                WHERE json_extract(payload,'$.data.metadata.delivery_id')=?""", (public.message.delivery_id,)).fetchone()
            started = datetime.fromisoformat(row[0]).replace(tzinfo=UTC)
            ended = started + timedelta(seconds=public.elapsed_seconds)
            if public.reply is not None:
                row = db.execute("""SELECT json_extract(payload,'$.data.timestamp_creation') FROM knoxels WHERE id=?""",
                                 (public.reply.output_id,)).fetchone()
                ended = datetime.fromisoformat(row[0]).replace(tzinfo=UTC)
        total = 0
        for log in (ghost.root / "logs" / "prompts" / "agents").glob("*/runs.jsonl"):
            for line in log.read_text(encoding="utf-8").splitlines():
                receipt = NativeTurnReceipt.model_validate_json(line)
                began = receipt.timestamp - timedelta(seconds=receipt.duration_seconds)
                if started <= began <= ended:
                    total += receipt.tokens_used.input_tokens + receipt.tokens_used.output_tokens
        return total

    def run(self, source_study: str, cases: list[int], only: list[str], *,
            required_hold_cases: tuple[int, ...] = ()) -> None:
        if len(set(cases)) != len(cases) or len(cases) < 2:
            raise ValueError("Supply distinct development cases and a final reserved case.")
        if set(required_hold_cases).difference(cases):
            raise ValueError("Required holds must name cases in this study.")
        checkpoints = tuple(ReplayCase.from_number(case, index == len(cases) - 1, case in required_hold_cases)
                            for index, case in enumerate(cases))
        with ProcessLock(self.destination / ".study.lock"):
            self.compare_cases(source_study, checkpoints, only, None)

    def run_manifest(self, source_study: str, dataset: ReplayManifest, only: list[str]) -> None:
        with ProcessLock(self.destination / ".study.lock"):
            self.compare_cases(source_study, dataset.cases, only, dataset)

    def bind_checkpoint(self, checkpoint: ReplayCase) -> None:
        snapshot = self.inputs / checkpoint.snapshot
        character = self.source if checkpoint.character_home is None else CharacterHome(self.inputs / checkpoint.character_home)
        fingerprint = CheckpointFingerprint(snapshot=digest_file(snapshot), clock=digest_file(snapshot.with_suffix(".json")),
                                            message=digest_file(self.inputs / checkpoint.message),
                                            character=digest_file(character.character_yaml), personality=digest_file(character.personality_json))
        path = self.destination / "checkpoints" / f"{checkpoint.case:02}.json"
        if path.exists():
            if fingerprint != CheckpointFingerprint.model_validate_json(path.read_bytes()):
                raise ValueError(f"Case {checkpoint.case} changed since its first measurement.")
        else:
            atomic_json(path, fingerprint.model_dump(mode="json"))  # pm-lint: allow PM007 -- immutable input identity

    def compare_cases(self, source_study: str, checkpoints: tuple[ReplayCase, ...], only: list[str],
                      dataset: ReplayManifest | None) -> None:
        self.destination.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.source.ghost_db.as_uri() + "?mode=ro", uri=True, timeout=30)) as db:
            captures = captured_cases(db, 100)
        baseline = StudyTarget.resolve(self.source.ghost_db, self.config, captures[0].source_build, self.stop).deployment
        recipes = [recipe for recipe in self.prior_recipes(source_study) if not only or recipe.version in only]
        if only and set(only) != {recipe.version for recipe in recipes}:
            raise ValueError(f"Unknown recipe version in {only}.")
        if len(recipes) < 2:
            raise ValueError("Select at least two recorded recipes for comparison.")
        required_hold_cases = tuple(sorted(item.case for item in checkpoints if item.required_hold))
        identity = StudyIdentity(profile=self.profile, reviewer_model=self.judge.model.connection.model, dataset=dataset,
                                 reviewer_recipe=self.outcome_recipe.fingerprint(), source_study=source_study, cases=tuple(item.case for item in checkpoints), required_hold_cases=required_hold_cases,
                                 recipes=tuple(recipe.spec.fingerprint() for recipe in recipes))
        manifest = self.destination / "settings.json"
        if manifest.is_file():
            saved = StudyIdentity.model_validate_json(manifest.read_bytes())
            if saved.reviewer_recipe is None and all((self.destination / recipe.version / f"{case:02}" / "outcome.json").is_file()
                                                      for recipe in recipes for case in identity.cases):
                # A completed older study can still be read with its original judgments.
                identity.reviewer_recipe = None
            if identity != saved:
                raise ValueError("This output folder uses a different rubric, judge, case split or set of recipes.")
        else:
            atomic_json(manifest, identity.model_dump(mode="json"))  # pm-lint: allow PM007 -- immutable study inputs
        history = StudyHistory(self.source.ghost_db, source_study)
        total = len(recipes) * len(checkpoints)
        progress = ExperienceProgress(experiment=self.destination.name, reviewer_model=identity.reviewer_model,
                                      completed=0, total=total)
        self.record_progress(history, progress)
        outcomes: list[Outcome] = []
        for index, checkpoint in enumerate(checkpoints):
            case = checkpoint.case
            self.bind_checkpoint(checkpoint)
            offset = index % len(recipes)
            ordered = recipes[offset:] + recipes[:offset]
            for recipe in ordered:
                if monotonic() >= self.deadline:
                    raise TimeoutError("The public-reply study reached its elapsed-time limit.")
                target = self.destination / recipe.version / f"{case:02}" / "outcome.json"
                if target.is_file():
                    result = Outcome.model_validate_json(target.read_bytes())
                    if result.case != case or result.recipe != recipe.version or result.reserved != checkpoint.reserved:
                        raise ValueError(f"Saved outcome at {target} differs from the declared recipe or split.")
                    if result.native_tokens is None:
                        result.native_tokens = self.native_usage(CharacterHome(result.ghost), result.public)
                        if result.tokens is not None:
                            result.tokens += result.native_tokens
                        result.score = self.profile.score(result.review, result.public.elapsed_seconds, result.tokens)
                        atomic_json(target, result.model_dump(mode="json"))  # pm-lint: allow PM007 -- enrich captured usage
                else:
                    result = self.measure_case(recipe, checkpoint, baseline)
                outcomes.append(result)
                progress = ExperienceProgress(experiment=self.destination.name, reviewer_model=identity.reviewer_model,
                                              completed=len(outcomes), total=total, outcome=result)
                self.record_progress(history, progress)
        ranking = rank_outcomes([recipe.version for recipe in recipes], outcomes)
        if ranking.development_winner:
            print(f"Development leader {ranking.development_winner}", flush=True)
        else:
            print("No recipe has a complete eligible development score.", flush=True)
        result = ExperienceResult(profile=self.profile, reviewer_model=self.judge.model.connection.model,
                                  rankings=ranking.rankings, development_winner=ranking.development_winner,
                                  required_hold_cases=required_hold_cases, outcomes=outcomes)
        body = result.model_dump_json(indent=2)  # pm-lint: allow PM007 -- study receipt
        pending = self.destination / "result.pending.json"
        pending.write_text(body, encoding="utf-8")
        pending.replace(self.destination / "result.json")
        history.append(StudyEvent(run_id=source_study, kind="public reply evaluation",
                                  title=f"Public replies · {self.destination.name}"), body)

    def record_progress(self, history: StudyHistory, progress: ExperienceProgress) -> None:
        body = progress.model_dump_json()  # pm-lint: allow PM007 -- one completed public reply in the study journal
        event = StudyEvent(run_id=history.run_id, kind="public reply progress",
                           title=f"Public replies · {progress.completed}/{progress.total}")
        history.append(event, body)


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("study")
    cli.add_argument("inputs", type=Path)
    cli.add_argument("destination", type=Path)
    cli.add_argument("--config", type=Path, default=Path("config.yaml"))
    cli.add_argument("--profile", type=Path, default=TRIAGE_SPEC.with_name("optimization.yaml"))
    selection = cli.add_mutually_exclusive_group(required=True)
    selection.add_argument("--cases", nargs="+", type=int, help="Legacy list of cases with one final reserved case.")
    selection.add_argument("--manifest", type=Path, help="Frozen case definitions and conversation-level split.")
    cli.add_argument("--required-holds", nargs="+", type=int, default=[])
    cli.add_argument("--versions", nargs="+", default=[])
    cli.add_argument("--minutes", type=float, default=180)
    args = cli.parse_args()
    if args.manifest and args.required_holds:
        cli.error("Declare holds in the case manifest.")
    study = ExperienceStudy(args.source.resolve(), args.inputs.resolve(), args.destination.resolve(),
                            args.config.resolve(), ExperienceProfile.load(args.profile), args.minutes)
    try:
        if args.manifest:
            dataset = ReplayManifest.model_validate_json(args.manifest.read_bytes())
            study.run_manifest(args.study, dataset, args.versions)
        else:
            study.run(args.study, args.cases, args.versions, required_hold_cases=tuple(sorted(set(args.required_holds))))
    except Exception as error:
        journal = StudyHistory(study.source.ghost_db, args.study)
        journal.append(StudyEvent(run_id=args.study, kind="public reply failed",
                                  title="Public reply evaluation stopped"),
                       format_error(error, full=True))
        raise


if __name__ == "__main__":
    main()
