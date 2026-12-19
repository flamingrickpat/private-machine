"""Preserve optimizer inputs alongside each quiescent participant checkpoint.

The controller owns scene boundaries. Wall-clock intervals cover generation
and rejected drafts before delivery. A restore follows the lineage recorded
at its barrier, never whichever attempt folder happens to be newest.
"""
from __future__ import annotations

from contextlib import closing
from datetime import datetime
from pathlib import Path
import shutil
import sqlite3
from typing import Self
from urllib.parse import urlsplit

from pydantic import AwareDatetime, BaseModel, Field, JsonValue

from pm.host.durable_files import atomic_json
from pm.llm.config import CompilerRoute, ConnectionConfig, ModelConfig
from pm.memory.checkpoint import copy_database
from simulation.actor_writer import ActorWriterRecipe
from simulation.run_files import RunFiles


class SceneWindow(BaseModel):
    """One interval of a scene, from its first generation through intervening activity."""

    run_id: str = Field(min_length=1)
    scene_id: str = Field(min_length=1)
    attempt: int = Field(ge=1)
    start_utc: AwareDatetime
    end_utc: AwareDatetime | None = None
    completed: bool = False


class AttemptWindow(BaseModel):
    """Packets outside the active branch must stay out of subsequent studies."""

    number: int = Field(ge=1)
    start_utc: AwareDatetime
    end_utc: AwareDatetime | None = None


class IncompleteScene(BaseModel):
    """An exhausted scene stays uncredited even when later scenes can proceed."""

    scene_id: str
    turns: int
    missing_fact_ids: tuple[str, ...]
    reason: str


class ControllerHistory(BaseModel):
    """Restore the controller database and scene attribution from the same branch."""

    study_attempts: list[AttemptWindow] = Field(default_factory=list[AttemptWindow])
    scene_windows: list[SceneWindow] = Field(default_factory=list[SceneWindow])
    incomplete_scenes: list[IncompleteScene] = Field(default_factory=list[IncompleteScene])

    def start_attempt(self, root: Path, number: int, at: datetime) -> None:
        if self.study_attempts:
            previous = self.study_attempts[-1].number
            if previous >= number:
                raise ValueError("A controller attempt must follow its predecessor.")
            if self.study_attempts[-1].end_utc is None:
                # A crash can leave an open interval. Bound it before appending
                # any new generation, even when resuming the very same scene.
                self.barrier(at)
            database = root / "attempts" / str(previous) / "simulation.db"
            if database.exists():
                # Keep the journal cumulative so the next director can trace
                # every accepted attempt, including pre-pause validation.
                copy_database(database, root / "attempts" / str(number) / "simulation.db")
        self.study_attempts.append(AttemptWindow(number=number, start_utc=at))

    def barrier(self, at: datetime) -> None:
        if at < self.study_attempts[-1].start_utc:
            raise ValueError("The controller wall clock moved backwards during an attempt.")
        self.close_scene(at)
        self.study_attempts[-1].end_utc = at

    def includes_packet(self, path: Path) -> bool:
        if not self.study_attempts:
            return True
        stamp = path.with_suffix(".utc")
        if not stamp.is_file():
            # Legacy evidence has no trustworthy branch identity after a restore.
            return self.study_attempts[-1].number == len(self.study_attempts)
        at = datetime.fromisoformat(stamp.read_text(encoding="utf-8"))
        return any(row.start_utc <= at and (row.end_utc is None or at < row.end_utc) for row in self.study_attempts)

    def enter(self, run_id: str, scene_id: str, at: datetime) -> bool:
        """A scene can span multiple turns and multiple resumed attempts."""
        attempt = self.study_attempts[-1].number
        if self.scene_windows:
            previous = self.scene_windows[-1]
            if previous.run_id != run_id:
                raise ValueError("A scene window belongs to a different run.")
            if previous.attempt == attempt and previous.end_utc is None:
                if previous.scene_id == scene_id:
                    return False
                self.close_scene(at)
        self.scene_windows.append(SceneWindow(run_id=run_id, scene_id=scene_id, attempt=attempt, start_utc=at))
        return True

    def complete_scene(self, run_id: str, scene_id: str) -> None:
        """All prior intervals of a resumed scene now belong to the same completed stage."""
        if (not self.scene_windows or self.scene_windows[-1].scene_id != scene_id
                or self.scene_windows[-1].run_id != run_id):
            raise ValueError(f"No current generation window for scene {scene_id}.")
        for window in self.scene_windows:
            if window.run_id == run_id and window.scene_id == scene_id:
                window.completed = True

    def close_scene(self, at: datetime) -> None:
        if self.scene_windows:
            window = self.scene_windows[-1]
            if window.attempt == self.study_attempts[-1].number and window.end_utc is None:
                if at < window.start_utc:
                    raise ValueError("The controller wall clock moved backwards during a scene.")
                window.end_utc = at


class ServingModel(BaseModel):
    """Allowlist the inference settings, excluding keys, startup scripts and endpoint paths."""

    name: str
    host: str | None
    model: str
    provider: str | None
    banned_providers: tuple[str, ...] = ()
    profile_revision: str | None
    context_window: int | None
    override_context: int | None
    context_input_fraction: float
    completion_token_limit: int | None
    retry_completion_token_limit: int | None
    require_reasoning: bool
    shared_context_tokens: int | None
    max_concurrent_requests: int

    @classmethod
    def capture(cls, name: str, connection: ConnectionConfig) -> Self:
        return cls(name=name, host=urlsplit(connection.base_url).hostname, model=connection.model,
                   banned_providers=connection.banned_providers,
                   provider=connection.provider, profile_revision=connection.profile_revision,
                   context_window=connection.context_window, override_context=connection.override_context,
                   context_input_fraction=connection.context_input_fraction,
                   completion_token_limit=connection.completion_token_limit,
                   retry_completion_token_limit=connection.retry_completion_token_limit,
                   require_reasoning=connection.require_reasoning,
                   shared_context_tokens=connection.shared_context_tokens,
                   max_concurrent_requests=connection.max_concurrent_requests)


class StudyProfile(BaseModel):
    """The frozen serving configuration for one attempt. Replays supply credentials independently."""

    revision: str
    chat: list[ServingModel]
    compiler_endpoints: list[ServingModel]
    compiler_routes: tuple[CompilerRoute, ...]
    embedding: ServingModel
    dimensions: int
    reasoning_effort: str | None
    validation_attempts: int
    max_attempts_before_disable_thinking: int
    actor_writer: ActorWriterRecipe

    @classmethod
    def capture(cls, revision: str, configuration: ModelConfig, actor: ActorWriterRecipe) -> Self:
        io = configuration.inference_io
        return cls(revision=revision,
                   chat=[ServingModel.capture(preset.value, route) for preset, route in configuration.chat.items()],
                   compiler_endpoints=[ServingModel.capture(key, route)
                                       for key, route in configuration.compiler_endpoints.items()],
                   compiler_routes=configuration.compiler_routes,
                   embedding=ServingModel.capture("embedding", configuration.embedding),
                   dimensions=configuration.embedding.dimensions, reasoning_effort=io.reasoning_effort,
                   validation_attempts=io.validation_attempts,
                   max_attempts_before_disable_thinking=io.max_attempts_before_disable_thinking, actor_writer=actor)

    def save(self, attempt: Path, source: Path) -> None:
        folder = attempt / "study-profile"
        folder.mkdir(parents=True, exist_ok=True)
        # The uncompiled writer has no deployment bundle in the database.
        shutil.copyfile(source / "workflows/dialogue_story/prompts.yaml", folder / "story.yaml")
        atomic_json(folder / "models.json", self.model_dump(mode="json"))  # pm-lint: allow PM007 -- allowlisted serving record


class ArchivedParticipant(BaseModel):
    """Keep the original record boundary but omit local homes and Minecraft endpoints."""

    id: str
    first_record_id: int
    cursor: str
    last_reaction_output_id: int | None = None


class ControllerSnapshot(ControllerHistory):
    """Preserve the controller ledger without machine-specific configuration or failure traces."""

    id: str
    title: str
    attempt: int
    participants: list[ArchivedParticipant]
    status: str
    step_index: int
    turn: int
    created_at: str
    clock: str
    time_multiplier: float
    actor_pacing: JsonValue
    timeline: list[JsonValue]
    transit: list[JsonValue]
    facts: JsonValue
    edges: list[JsonValue]
    pending_input: JsonValue = None
    pending_reaction: JsonValue = None


class AppliedRecipe(BaseModel):
    """Observed compiled recipe identities. The database retains the complete per-call plans."""

    prompt_id: str
    bundle_id: str
    model_profile: str
    model: str | None
    builds: int

    @classmethod
    def read(cls, database: Path, since: str) -> list[Self]:
        with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            if not db.execute("SELECT 1 FROM sqlite_master WHERE name='compiler_builds'").fetchone():
                return []
            rows = db.execute("""
                SELECT b.prompt_id, plan.body ->> '$.binding.bundle_id', plan.body ->> '$.binding.model_profile',
                       plan.body ->> '$.binding.model_id', count(*)
                  FROM compiler_builds b JOIN compiler_blobs snapshot ON snapshot.digest=b.digest
                  JOIN compiler_blobs plan ON plan.digest=snapshot.body ->> '$.plan'
                 WHERE b.created_utc >= ? AND plan.body ->> '$.binding.offline_experiment'=0
                 GROUP BY 1,2,3,4 ORDER BY 1,2,3,4""", (since,))
            return [cls(prompt_id=prompt, bundle_id=bundle, model_profile=profile, model=model, builds=count)
                    for prompt, bundle, profile, model, count in rows]


class StudyArchive(BaseModel):
    """Inventory of the portable optimization home. Written last after the databases close."""

    run_id: str
    participant: str
    attempt: int
    controller_database: bool
    actor_packets: int
    story_packets: int
    terminal_packets: int
    profiles: list[int]
    participant_recipes: list[AppliedRecipe]
    controller_recipes: list[AppliedRecipe]

    @classmethod
    def publish(cls, root: Path, state: ControllerSnapshot, participant: str, destination: Path) -> Self:
        """Extend the existing ghost backup without copying another character database."""
        plan = RunFiles.existing(root).parameters / "plan.json"
        shutil.copyfile(plan, destination / "plan.json")
        atomic_json(destination / "state.json", state.model_dump(mode="json"))  # pm-lint: allow PM007 -- portable ledger
        controller = root / "attempts" / str(state.attempt) / "simulation.db"
        controller_recipes: list[AppliedRecipe] = []
        if controller.is_file():
            frozen = destination / "simulation.db"
            copy_database(controller, frozen)
            controller_recipes = AppliedRecipe.read(frozen, state.created_at)
        profiles: list[int] = []
        actor = destination / "optimization-inputs" / "participant_actor"
        for interval in state.study_attempts:
            number = interval.number
            attempt = root / "attempts" / str(number)
            profile = attempt / "study-profile"
            if (profile / "models.json").is_file():
                profiles.append(number)
                folder = destination / "study-profiles" / str(number)
                folder.mkdir(parents=True)
                for name in ("models.json", "story.yaml"):
                    shutil.copyfile(profile / name, folder / name)
            packets = attempt / "actor-cases"
            if packets.is_dir():
                shutil.copytree(packets, actor / str(number))
        kernel = destination / "runtime" / "kernel"
        manifest = cls(run_id=state.id, participant=participant, attempt=state.attempt,
                       controller_database=controller.is_file(), profiles=profiles,
                       actor_packets=sum(1 for _ in actor.rglob("case.json")),
                       story_packets=sum(1 for _ in kernel.glob("*/story-request.json")),
                       terminal_packets=sum(1 for _ in kernel.glob("*/terminal-report-case.json")),
                       participant_recipes=AppliedRecipe.read(destination / "ghost.db", state.created_at),
                       controller_recipes=controller_recipes)
        atomic_json(destination / "study-archive.json", manifest.model_dump(mode="json"))  # pm-lint: allow PM007 -- archive manifest
        return manifest
