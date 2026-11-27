"""Mara's first week with Iona. Launch with python -m simulation.mara_iona."""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path

from pm.app.character_cli import init_home
from pm.app.character_home import CharacterHome
from pm.memory.store import MemoryStore
from pm.memory.reconsolidation.assessment import StoryHistoryObservation
from pm.runs.run_receipt import ManagedRunReceipt
from pm.paths import REPO_ROOT
from simulation.actors import load_profile, world_time
from simulation.baseline import RunProgress
from simulation.simulation_launcher import Installation
from simulation.engine import RunEngine
from simulation.personas import DEFAULT_RUNS
from simulation.plans import ActorPacing, DirectorSettings, Fact, FactKind, ScenarioPlan, Step
from simulation.source import SimulationConfigOverrides, copy_simulation_config
from simulation.templates import SimulationTemplate, TemplateParticipant, create_run
from workflows.dialogue_story.schemas import StoryAttempt


def run_with_restart(engine: RunEngine) -> None:
    engine.start()
    assert engine.thread is not None
    while engine.thread.is_alive():
        engine.thread.join(timeout=2)
        progress = RunProgress.model_validate(engine.view())
        if progress.status == "running" and progress.attempt == 1 and progress.step_index >= 2:
            engine.pause()
            engine.thread.join()
            barrier = RunProgress.model_validate(engine.view())
            if barrier.status != "paused":
                raise RuntimeError(f"Checkpoint barrier ended with {barrier.status}.")
            home = engine.root / "participants/primary"
            before = load_profile(home)
            if not before.dialogue:
                raise RuntimeError("First shift ended without persisted dialogue.")
            engine = RunEngine(engine.root)
            engine.restore(barrier.attempt)
            if load_profile(home).dialogue != before.dialogue:
                raise RuntimeError("Restoring the first shift changed the public dialogue.")
            engine.start()
            assert engine.thread is not None
    status = RunProgress.model_validate(engine.view()).status
    if status != "completed":
        raise RuntimeError(f"Simulation ended with status {status}.")


def prepare(root: Path, config: Path) -> RunEngine:
    source = REPO_ROOT / "examples/characters/iona"
    home = CharacterHome(root / "seed")
    init_home(home, companion_name="Iona", user_name="Mara", card=source / "card.md",
              personality=source / "personality.json")
    profile = load_profile(home.root)
    if profile.dialogue:
        raise ValueError("First contact requires an empty dialogue history.")
    model = root / "model.yaml"
    copy_simulation_config(config, model, SimulationConfigOverrides(profile=True, overnight=True))
    voice = (REPO_ROOT / "examples/humans/mara/card.md").read_text(encoding="utf-8")
    director = DirectorSettings(duration_days=6, scenes_per_day=2, minimum_turns_per_scene=5,
                                actor_guidance=voice)
    scenes = [
        "You've downloaded PM from GitHub on your Windows laptop, configured DeepSeek via OpenRouter and created Iona. Send a tentative hello before work. You wonder what she knows about you already.",
        "During the quiet end of your shift, describe the lopsided blackbird somebody drew on the chalkboard. You'd like company while counting trays.",
        "Your boss wants a tidy printed menu. You offered to erase the bird and now regret volunteering. Find out whether Iona even likes it from your description.",
        "You blamed Kit for the bird. Your sister Sal drew it while collecting a spare key. Tell Iona how you found out; let the conversation wander.",
        "The first printed menu calls yesterday's buns heritage stock. You're laughing too hard to complain properly. Trade worse names if that sounds fun.",
        "You're home and everyone else is awake. You have three versions of a text to Sal about saving the bird and dislike all three. Decide whether you actually want advice.",
        "Sal says the bird was a pigeon. You took a photo before the board got wiped. Describe one detail that the photo preserves and one thing it misses.",
        "A trainee named Anil saved a batch by turning the trays halfway through. You got thanked at handover. Tell Iona why you let it stand in the moment.",
        "You gave Anil credit on the next shift. It went more awkwardly than you'd hoped. Stay with what happened before changing the subject.",
        "A child came looking for the bird and left a folded paper pigeon. Decide where it should live. Give Iona room to have terrible taste.",
        "Sal wants to know what you remembered about her drawing before checking the photo. Compare memories with Iona if she's game. Admit what you got wrong.",
        "It's quiet near dawn again. Pick up one unfinished thread because it still matters to you. Leave the rest alone and see what Iona brings up.",
    ]
    start = max(datetime.now(timezone.utc), profile.continuity_at).replace(microsecond=0)
    start = start.replace(hour=22, minute=0, second=0) + timedelta(days=1)
    facts: list[Fact] = []
    steps: list[Step] = []
    for index, scene in enumerate(scenes):
        at = start + timedelta(days=index // 2, hours=6 * (index % 2))
        key = f"shift-{index // 2 + 1}-visit-{index % 2 + 1}"
        event = scene.split(". ")[0]
        facts.append(Fact(id=key, text=event, kind=FactKind.Event, at=at))
        steps.append(Step(id=key, at=at, instruction=scene, actor_intent=scene,
                          completion="Mara has shared the current event and followed the actual conversation.",
                          fact_ids=[key], speaker="Mara", minimum_turns=5))
    title = "Mara and Iona on the bakery night shift"
    plan = ScenarioPlan(title=title, brief=title, start_time=start, facts=facts, steps=steps, director=director)
    template = SimulationTemplate(title=title, brief=title, start_time=start, director=director, plan=plan,
                                  participants=[TemplateParticipant(id="primary", home=str(home.root))],
                                  time_multiplier=5, actor_pacing=ActorPacing(delay_min_seconds=10, delay_max_seconds=90))
    return create_run(template, root / "run", str(model))


def review(root: Path) -> None:
    home = root / "run/participants/primary"
    store = MemoryStore.from_checkpoint(home / "ghost.pickle")
    observations: list[StoryHistoryObservation] = []
    for path in home.rglob("story-attempts/*.json"):
        attempt = StoryAttempt.model_validate_json(path.read_text(encoding="utf-8"))
        if attempt.candidate and attempt.history_observation is not None:
            observations.append(attempt.history_observation)
    observations.sort(key=lambda item: item.observed_at)
    runs = [ManagedRunReceipt.from_dict(row) for row in store.read_run_receipts().values()
            if row["workflow_name"] == "memory_reconsolidation"]
    if not observations:
        raise RuntimeError("No measured Story replies available for timing review.")
    if not runs:
        omissions = sum(obs.omitted_features > 0 for obs in observations)
        if not omissions and any(obs.covered_features for obs in observations):
            print(f"All {len(observations)} measured replies had full coverage. No reconsolidation occurred. "
                  "The pressure threshold was never exercised.")
            return
        raise RuntimeError(f"First reconsolidation unobserved; {omissions}/{len(observations)} replies omitted features.")
    first = min(runs, key=lambda row: row.created_at)
    if first.authority_record_id is None:
        raise RuntimeError(f"Missing decision authority on reconsolidation {first.run_id}.")
    authority = store.all_knoxels[first.authority_record_id]
    before = [obs for obs in observations if world_time(obs.observed_at) < world_time(authority.timestamp_world_begin)]
    if not before or not any(obs.covered_features and not obs.omitted_features for obs in before):
        raise RuntimeError("Missing full-history baseline before first reconsolidation.")
    last = before[-1]
    if not last.omitted_features:
        raise RuntimeError(f"Premature reconsolidation after fully covered Story at {last.observed_at}.")
    if first.state != "completed":
        raise RuntimeError(f"First reconsolidation {first.run_id} ended in {first.state}.")
    print(f"First reconsolidation {first.run_id} ({first.state}); preceding Story at {last.observed_at}: "
          f"{last.covered_features} covered, {last.omitted_features} omitted.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--config", type=Path, default=Path("config_simulation.yaml"))
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    root = (args.root or DEFAULT_RUNS / "mara-iona" / datetime.now().strftime("%Y%m%d-%H%M%S")).resolve()
    print(root, flush=True)
    installation = Installation.read(args.config)
    if args.resume:
        engine = RunEngine(root / "run")
    else:
        root.mkdir(parents=True, exist_ok=False)
        engine = prepare(root, (args.config.parent / installation.model_config_path).resolve())
    if args.prepare_only:
        return 0
    run_with_restart(engine)
    review(root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
