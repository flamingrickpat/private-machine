"""Frozen inputs and isolated model sessions for the studies coordinated by ghost_optimization."""
from __future__ import annotations

from bisect import bisect_right
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import cached_property
from hashlib import sha256
from pathlib import Path
import sqlite3
from threading import Event
from typing import Self

from pydantic import BaseModel, Field

from pm.context_render.compiler import ExecutionBinding, Plan, ResolvedSpec, TaskContract
from pm.context_render.compiler_trace import TraceStore
from pm.context_render.turns import Content
from pm.llm.activation import ModelActivation
from pm.llm.compiler_exchange import StudyPostBudget
from pm.llm.config import Connection, ModelConfig, resolve_connection
from pm.llm.prompt_compiler import CompilerRuntime
from pm.llm.session import ModelSession
from pm.llm.stage_model import LazyStageModel
from pm.memory.retrieval import utc_time
from simulation.study_archive import SceneWindow


class Delivery(BaseModel):
    delivery_id: str | None = None
    wall_at: datetime | None = None


class SceneTimeline(BaseModel, frozen=True):
    """The simulation clock is shared by all roles, including drafts that were never delivered."""

    id: str = ""
    timeline: list[Delivery] = Field(default_factory=list[Delivery])
    scene_windows: tuple[SceneWindow, ...] = ()

    @classmethod
    def read(cls, database: Path) -> Self:
        state = database.with_name("state.json")
        return cls.model_validate_json(state.read_bytes()) if state.is_file() else cls(timeline=[])

    @cached_property
    def sampled_at(self) -> float:
        """All roles in the batch share the same history horizon."""
        return datetime.now(timezone.utc).timestamp()

    @cached_property
    def starts(self) -> tuple[float, ...]:
        """Reject contradictory provenance instead of assigning the same instant to two stages."""
        boundaries: list[float] = []
        previous_end: float | None = None
        for scene in self.scene_windows:
            if not self.id or scene.run_id != self.id or not scene.scene_id:
                raise ValueError(f"Scene {scene.scene_id} has no matching controller run {self.id}.")
            start = utc_time(scene.start_utc).timestamp()
            if boundaries and (previous_end is None or start < previous_end):
                raise ValueError(f"Scene {scene.scene_id} overlaps an earlier stage of {self.id}.")
            boundaries.append(start)
            previous_end = utc_time(scene.end_utc).timestamp() if scene.end_utc is not None else None
            if previous_end is not None and previous_end < start:
                raise ValueError(f"Scene {scene.scene_id} ended before its own start.")
        return tuple(boundaries)

    def recorded_scene(self, at: float | None) -> str:
        """Only explicit generation intervals can establish research membership."""
        if at is None:
            return ""
        index = bisect_right(self.starts, at) - 1  # pm-lint: allow PM003 -- cached tuple of epoch times
        if index < 0:
            return ""
        scene = self.scene_windows[index]
        if scene.end_utc is not None and at >= utc_time(scene.end_utc).timestamp():
            return ""
        return scene.scene_id

    def scene(self, instant: datetime) -> str:
        """A last-delivery hint is sufficient for legacy replay with independent packet checks."""
        instant = utc_time(instant)
        if self.scene_windows:
            return self.recorded_scene(instant.timestamp())
        current = ""
        for delivery in self.timeline:
            if not delivery.delivery_id or not delivery.wall_at or utc_time(delivery.wall_at) > instant:
                continue
            _, separator, stage = delivery.delivery_id.partition(":stage:")
            if separator:
                current = stage.rsplit(":turn:", 1)[0]
        return current


def build_scenes(database: Path, keys: list[str], timeline: SceneTimeline | None = None) -> dict[str, str]:  # pm-lint: allow PM004 -- build ID to simulation stage
    """Map original compiler builds onto their controller's clock for stage reconstruction."""
    scenes: dict[str, str] = {}  # pm-lint: allow PM004 -- scene for each captured build
    if timeline is None:
        timeline = SceneTimeline.read(database)
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True, timeout=30)) as db:
        for key in keys:
            row = db.execute("SELECT created_utc FROM compiler_builds WHERE build_id=?", (key,)).fetchone()
            if row:
                stage = timeline.scene(datetime.fromisoformat(row[0]))
                if stage:
                    scenes[key] = stage
    return scenes  # pm-lint: allow PM005 -- actual build ID to scene ID map


class StudyCase(BaseModel, frozen=True):
    """One initial decision. Related decisions share a group for the holdout split."""

    key: str
    group: str = ""
    scene: str = ""
    packet: Path | None = None

    @property
    def split_group(self) -> str:
        return self.scene or self.group or self.key


@dataclass(frozen=True, slots=True)
class StudySource:
    database: Path
    packets: Path

    def compiled_cases(self, prompt_id: str) -> list[StudyCase]:
        """Keep the newest original invocation per exact input, excluding repairs and experiments."""
        with closing(sqlite3.connect(self.database.as_uri() + "?mode=ro", uri=True, timeout=30)) as db:
            if not db.execute("SELECT 1 FROM sqlite_master WHERE name='compiler_inputs'").fetchone():
                return []
            rows = db.execute("""
                SELECT b.build_id,i.digest,o.invocation FROM compiler_builds b
                JOIN compiler_inputs i USING(build_id)
                JOIN compiler_build_overviews o USING(build_id)
                JOIN compiler_blobs snapshot ON snapshot.digest=b.digest
                JOIN compiler_blobs plan ON plan.digest=json_extract(snapshot.body,'$.plan')
                WHERE b.prompt_id=? AND o.parent_build_id IS NULL
                  AND json_extract(plan.body,'$.binding.offline_experiment')=0
                  AND EXISTS (SELECT 1 FROM compiler_attempts a WHERE a.build_id=b.build_id)
                ORDER BY b.created_utc DESC,b.build_id""", (prompt_id,))
            seen: set[str] = set()
            cases: list[StudyCase] = []
            for build_id, digest, invocation in rows:
                if digest not in seen:
                    cases.append(StudyCase(key=build_id, group=invocation))
                    seen.add(digest)
            return cases


@dataclass(frozen=True, slots=True)
class Recipe:
    title: str
    yaml_text: str
    editable: str = ""
    resolved: ResolvedSpec | None = None

    @classmethod
    def compiled(cls, title: str, spec: ResolvedSpec, editable: str) -> Self:
        """Only the named instruction can be proposed by a model."""
        if editable not in {block.source for block in spec.instructions}:
            raise ValueError(f"{spec.prompt_id} has no instruction {editable!r}")
        return cls(title, spec.export_yaml(), editable, spec)  # pm-lint: allow PM003 -- ResolvedSpec is data

    def fingerprint(self) -> str:
        if self.resolved is not None:
            return self.resolved.fingerprint()
        return sha256(self.yaml_text.encode("utf-8")).hexdigest()

    def spec(self) -> ResolvedSpec:
        if self.resolved is None:
            raise ValueError(f"{self.title} uses a workflow-specific recipe.")
        return self.resolved


@dataclass(frozen=True, slots=True)
class StudyServing:
    """Keep replay on the selected PM endpoint and its ordinary serving limits."""

    config: ModelConfig
    connection: Connection
    binding: ExecutionBinding
    contract: TaskContract

    def verify(self, recipe: Recipe, observed: Plan) -> None:
        # Compiling can bind @required, order pools and negotiate output reservations.
        expected = CompilerRuntime.candidate_plan(self.contract, recipe.spec(), self.binding)
        if (not observed.binding.offline_experiment or observed.contract != self.contract or observed.spec != expected.spec
                or observed.binding.bundle_id != expected.binding.bundle_id):
            raise ValueError(f"{self.contract.prompt_id} did not measure the selected recipe in an isolated replay.")
        if (observed.binding.model_profile != expected.binding.model_profile
                or observed.binding.response_schema_hash != expected.binding.response_schema_hash
                or observed.binding.render_settings != expected.binding.render_settings
                or observed.binding.generation != expected.binding.generation):
            raise ValueError(f"{self.contract.prompt_id} changed model, serving limits, sampler or response schema during replay.")


@dataclass(frozen=True, slots=True)
class Trial:
    """A fresh replay directory keeps study attempts separate from causal workflow captures."""

    source: StudySource
    case: StudyCase
    recipe: Recipe
    output: Path
    seed: int
    config: ModelConfig
    stop: Event
    budget: StudyPostBudget
    config_path: Path
    embedding_cache: Path | None = None
    serving: StudyServing | None = None

    def runtime(self) -> CompilerRuntime:
        database = self.output / "replay.db"
        connection = self.serving.connection if self.serving is not None else resolve_connection(self.config)
        stage = LazyStageModel(connection, ModelActivation(database))
        runtime = CompilerRuntime(ModelSession(stage, self.stop), database, embedding=self.config.embedding)
        runtime.study_budget = self.budget
        return runtime  # pm-lint: allow PM003 -- concrete CompilerRuntime instance

    def verify_serving(self, product: Product) -> None:
        """A deployment result must match the measured endpoint even after fallback or reload."""
        if self.serving is None or not product.build_id:
            return
        store = TraceStore(self.output / "replay.db", read_only=True)
        observed = store.load(product.build_id)
        if observed.continuation is not None:
            observed = store.load(observed.continuation.parent_build_id)
        self.serving.verify(self.recipe, observed.plan)


class Product(BaseModel, frozen=True, ser_json_bytes="base64", val_json_bytes="base64"):
    """Evidence and consumer-visible effect for a blind judgment, including host exhaustion."""

    evidence: str | Content
    outcome: str
    rubric: str
    valid: bool
    build_id: str = ""
    confirmation_build_id: str | None = None
    failure: str = ""
