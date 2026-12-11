"""Two story days of Jesse conversation for inspecting and comparing real ghost captures."""

from contextlib import closing
from datetime import timedelta
import hashlib
from pathlib import Path
import sqlite3
from typing import Literal

from pydantic import BaseModel, Field

from pm.host.durable_files import atomic_json
from simulation.actors import load_profile
from simulation.engine import RunEngine
from simulation.plans import ActorPacing, DirectorSettings, ScenarioPlan, SceneCompletion, Step
from simulation.templates import SimulationTemplate, TemplateParticipant, create_run


class CaptureRequest(BaseModel):
    """The operator can change the situation for a new conversation or a continuation."""

    situation: str = Field(min_length=1, max_length=4000)


class ContinuationRequest(CaptureRequest):
    parent_participant: str = Field(pattern=r"^[A-Za-z0-9_-]+$")


class ParentGhost(BaseModel):
    run_id: str
    participant: str


class CaptureJobReceipt(BaseModel):
    status: Literal["running", "completed", "failed"]
    kind: Literal["capture", "continue"]
    run_id: str | None = None
    error: str | None = None
    traceback: str | None = None

    def save(self, root: Path) -> None:
        atomic_json(root / "state.json", self.model_dump(exclude_none=True))  # pm-lint: allow PM007 -- durable browser job receipt


class InheritedRecipe(BaseModel):
    """A deployed optimizer selection verified in the child's initial SQLite backup."""

    agent: str
    profile: str
    run_id: str
    bundle_id: str

    @classmethod
    def from_checkpoint(cls, checkpoint: Path) -> list["InheritedRecipe"]:
        with closing(sqlite3.connect(checkpoint.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            has_studies = db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='ghost_optimizations'").fetchone()
            has_bundles = db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='active_bundles'").fetchone()
            if not has_studies or not has_bundles:
                return []
            rows = db.execute("""SELECT json_extract(b.manifest,'$.scope.prompt_id'),
                    json_extract(b.manifest,'$.scope.profile_id'),g.run_id,b.bundle_id
                FROM active_bundles a JOIN deployment_bundles b ON a.bundle_id=b.bundle_id
                JOIN ghost_optimizations g ON g.run_id=json_extract(b.manifest,'$.provenance')
                WHERE g.state='completed' ORDER BY 1,2""")
            return [cls(agent=agent, profile=profile, run_id=study, bundle_id=bundle)
                    for agent, profile, study, bundle in rows]


class CaptureOrigin(BaseModel):
    """Identify the exact source home, its committed bytes and the simulation that owns it."""

    source_home: Path
    source_checkpoint_sha256: str
    fork_checkpoint_sha256: str
    parent_run: str | None
    parent_participant: str | None
    inherited_recipes: list[InheritedRecipe]


def create_capture(root: Path, source: Path, config: Path, request: CaptureRequest,
                   parent_run: str | None, parent_participant: str | None) -> RunEngine:
    """Fork this particular checkpoint and stop after five accepted user turns per day."""
    profile = load_profile(source)
    first_day = profile.continuity_at + timedelta(minutes=5)
    second_day = first_day + timedelta(days=1)
    # Resume at the parent's clock to keep its timers, pending environment and output cursor.
    # The simulation clock advances to Jesse's new scene after the ghost has loaded.
    start = profile.continuity_at if parent_run else first_day
    brief = request.situation.strip()
    if not brief:
        raise ValueError("Describe what Jesse wants to talk about.")
    title = f"{profile.speaker_name} and {profile.companion_name} · two days"
    director = DirectorSettings(duration_days=2, scenes_per_day=1, minimum_turns_per_scene=5)
    steps = [
        Step(id="first-day", at=first_day, target="primary", speaker=profile.speaker_name,
             instruction=brief, actor_intent="Talk it through with your companion in your own words.",
             completion="Five delivered user messages.", minimum_turns=5, completion_mode=SceneCompletion.MessageCount),
        Step(id="second-day", at=second_day, target="primary", speaker=profile.speaker_name,
             instruction=f"It is the next day after this situation: {brief}",
             actor_intent="Follow up on the conversation and share how things have changed.",
             completion="Five more delivered user messages.", minimum_turns=5, completion_mode=SceneCompletion.MessageCount),
    ]
    plan = ScenarioPlan(title=title, brief=brief, start_time=start, steps=steps, facts=[], director=director)
    immediate = ActorPacing(delayed_probability=0, delay_min_seconds=0, delay_max_seconds=0)
    template = SimulationTemplate(title=title, brief=brief, start_time=start, director=director, plan=plan, actor_pacing=immediate,
                                  participants=[TemplateParticipant(id="primary", home=str(source))])
    engine = create_run(template, root, str(config), profile_capture=True)
    snapshot = root / "participants" / "primary" / "runtime" / "snapshots" / "initial.db"
    with snapshot.open("rb") as initial:
        fork_digest = hashlib.file_digest(initial, "sha256").hexdigest()
    origin = CaptureOrigin(source_home=source.resolve(), source_checkpoint_sha256=profile.source_checkpoint_sha256,
                           fork_checkpoint_sha256=fork_digest,
                           parent_run=parent_run, parent_participant=parent_participant,
                           inherited_recipes=InheritedRecipe.from_checkpoint(snapshot))
    atomic_json(engine.files.metadata / "origin.json", origin.model_dump(mode="json"))  # pm-lint: allow PM007 -- persisted source provenance
    return engine
