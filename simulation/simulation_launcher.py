"""Launch one versioned scenario with a private character seed and optional local Minecraft services."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from pydantic import Field

from pm.host.durable_files import ProcessLock
from pm.llm.config import load_config
from pm.memory.store import MemoryStore
from pm.paths import REPO_ROOT
from pm.utils.operating_system import OperatingSystem
from simulation.actor_writer import ActorWriterRecipe
from simulation.baseline import BaselineCampaign, Scenario
from simulation.baseline_minecraft import MinecraftSetup
from simulation.local_world import LocalWorld, Settings, SetupError
from simulation.personas import CANON, DEFAULT_RUNS, canon_home, write_home
from simulation.plans import ScenarioPlan
from simulation.source import SimulationConfigOverrides, copy_simulation_config
from simulation.templates import SimulationTemplate


class Installation(Settings):
    model_config_path: Path
    open_ended_minecraft: bool = False
    base_checkpoint: Path | None
    mcp_checkout: Path
    server_installation: Path
    require_capped_openrouter_key: bool | None = Field(default=None, exclude=True)  # Retired local setting.
    time_multiplier: float | None = Field(default=None, gt=0, allow_inf_nan=False,
        description="Story seconds per wall second. Omit to use the scenario's pacing.")
    # Older generated installation files can still supply these retired settings.
    reserve_gib: int | None = Field(default=None, exclude=True)
    participant_gib: int | None = Field(default=None, exclude=True)


def model_settings(source: Path, destination: Path) -> None:
    """Keep credentials local and enable trace capture in the run's private model configuration."""
    if not source.is_file():
        raise SetupError(f"Create {source} from {REPO_ROOT / 'config.yaml.example'}. Set chat and embedding endpoints there.")
    try:
        settings = load_config(source)
        for connection in settings.chat.values():
            connection.resolve()
        settings.embedding.resolve()
    except (ValueError, KeyError) as error:
        raise SetupError(f"Invalid model endpoint settings in {source}. Check the chat, embedding and API key settings.") from error
    copy_simulation_config(source, destination, SimulationConfigOverrides(profile=True))


def prepare_seed(checkpoint: Path | None, destination: Path, config: Path) -> Path:
    """Use a staged home so an interruption cannot leave a partially written seed."""
    if checkpoint is not None and checkpoint.name == "ghost.db":
        home = checkpoint.parent
        if (home / "character.yaml").is_file() and (home / "personality.json").is_file():
            return home
    with TemporaryDirectory(dir=destination.parent) as temporary:
        home = Path(temporary) / "seed"
        if checkpoint is None:
            canon_home(home, config=config)
        else:
            write_home(MemoryStore.from_checkpoint(checkpoint), home)
        # This seed belongs to the exact launch, including retries after a setup error.
        destination.mkdir(exist_ok=True)
        for name in ("ghost.db", "character.yaml", "personality.json"):
            (home / name).replace(destination / name)
    return destination


def open_ended_minecraft_plan(template: SimulationTemplate) -> ScenarioPlan:
    """Freeze the invitation, role and future chat motives without changing the scripted baseline."""
    plan = template.plan
    if plan is None:
        raise SetupError("Open-ended play requires a versioned Minecraft scenario.")
    openings = [next(step for step in plan.steps if step.target == member.id).model_copy()
                for member in template.participants]
    for step in openings:
        step.at = plan.start_time
    opening_facts = {key for step in openings for key in step.fact_ids}
    facts = [fact.model_copy() for fact in plan.facts if fact.id in opening_facts]
    for fact in facts:
        fact.at = plan.start_time
    director = plan.director.model_copy()
    if len(openings) == 1:
        # The scheduled solo scenario assigns a wood task and a progress report.
        # Replace its fact as well as its instruction so neither leaks into free play.
        invitation, = openings
        opening_fact, = facts
        opening_fact.text = ("Jesse is on her phone away from her PC. She invites Spamuel to choose "
                             "something he wants to build for himself in his survival world.")
        invitation.instruction = ("Invite him to start a Minecraft build of his own choosing while you're away "
                                  "from your PC. You can text while he plays. Skip requests for updates.")
        invitation.actor_intent = "Let him know you'd love him to go make something for himself."
        director.actor_guidance = (
            "You are Jesse (she/her), texting from your phone away from your PC. Spamuel (he/him) plays alone. "
            "You have no avatar, inventory, controls or view of his screen. His messages are your only view of the game. "
            "You have your own day away from the screen. Ordinary details of your day can develop as time passes. "
            "If a conversation winds down, you can get on with your day and let him play.")
        director.actor_writer_recipe = ActorWriterRecipe.load(Path(__file__).with_name("actor_writer_solo.yaml"))
        director.free_play_intents = (
            "You want to share a small moment from your day that has nothing to do with the game.",
            "Something caught your attention. You could share an opinion and see whether he agrees.",
            "If his last message left you wondering, you might ask what was on his mind before you texted.",
            "You have time for a quick reaction. It can stand on its own.",
            "A small decision in your own life could use a second opinion.",
            "If some time has passed, you might be curious what changed in his world or what got in the way.",
            "You feel like joking about something new, if the mood fits.",
            "Something you mentioned earlier may have moved on. Share the development if it matters.",
            "If he just shared a choice or a setback, you might be curious how he feels about it.",
            "You have a passing observation or an unrelated question about something you enjoy.",
            "Give him room to lead. Let your message be brief if you have little to add.",
        )
    return ScenarioPlan(title=plan.title, brief=f"{plan.title}. Ongoing survival play.",
                        start_time=plan.start_time, facts=facts, steps=openings,
                        director=director, open_ended_minecraft=True)


def launch(config: Path, sim_config: Path, run_id: str, preflight: bool, check_services: bool, resume: bool) -> bool:
    config = config.resolve()
    if not config.is_file():
        raise SetupError(f"Missing {config}. Copy config_simulation.yaml.example to {config}. "
                         "Set model_config_path to your PM endpoint configuration and run the same command again.")
    installation = Installation.read(config)
    suite = REPO_ROOT / "test_data/simulation/baseline-v1"
    try:
        scenario = Scenario(sim_config.stem)
    except ValueError as error:
        raise SetupError(f"Unknown scenario {sim_config}. Choose a numbered launcher in {REPO_ROOT / 'simulation'}.") from error
    if sim_config.resolve() != (suite / f"{scenario}.json").resolve():
        raise SetupError(f"Select one of the four versioned scenario files in {suite}.")
    campaign = BaselineCampaign(run_id, config, scenario)
    run = campaign.runs[0]
    if installation.open_ended_minecraft:
        if scenario not in (Scenario.Coplay, Scenario.Multiplayer):
            raise SetupError("Open-ended play requires a versioned Minecraft scenario.")
        run.template.plan = open_ended_minecraft_plan(run.template)
        run.template.brief = run.template.plan.brief
        run.template.director = run.template.plan.director
    if installation.time_multiplier is not None:
        run.template.time_multiplier = installation.time_multiplier
    root = DEFAULT_RUNS / "instances" / run.root.name
    with ProcessLock(root / "launcher.lock"):
        if run.root.exists() and not preflight and not check_services and not resume:
            raise SetupError(f"Run {run.root.name} already exists. Choose a new -RunId to start another simulation.")
        if resume and run.root.exists() and run.progress().status == "incomplete":
            print(f"{run.root.name} ended incomplete. Review Required facts in the simulation browser.")
            return False
        source = (config.parent / installation.model_config_path.expanduser()).resolve()
        campaign.config = root / "model-config.yaml"
        model_settings(source, campaign.config)
        checkpoint = installation.base_checkpoint
        if checkpoint is not None:
            checkpoint = (config.parent / checkpoint.expanduser()).resolve()
        if not (checkpoint or CANON).is_file():
            raise SetupError(f"Missing checkpoint {checkpoint or CANON}. Set base_checkpoint in {config}, "
                             "or set it to null to use the shipped Spamuel canon.")
        layout = MinecraftSetup.load(suite / "minecraft.json")
        setup = next((world for world in layout.worlds if world.scenario == scenario.value), None)
        world = None
        if setup is not None:
            purpose = "service-checks" if check_services else "launches"
            work_root = root / purpose / datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
            if not check_services:
                work_root = root / "world"
            world = LocalWorld(root, work_root, (config.parent / installation.server_installation.expanduser()).resolve(),
                               (config.parent / installation.mcp_checkout.expanduser()).resolve(), config, setup)
            world.validate()
        print(f"{run.root.name}\nScenario: {sim_config}\nLocal settings and service logs: {root}\nPM evidence: {run.root}", flush=True)
        if preflight:
            print("Local preflight passed. Start without -Preflight to launch. Paid endpoints were not contacted.")
            return True
        if (world is not None or not check_services) and not OperatingSystem.install_child_cleanup():
            raise SetupError("Windows could not attach the child processes to a cleanup job. Run the launcher in PowerShell.")
        try:
            if world is not None:
                print(f"Starting the private Fabric world and Minecraft bodies in {world.work_root}", flush=True)
                world.start()
                if not check_services:
                    from simulation.current import append_current
                    for body in world.layout.bodies:
                        append_current(f"{run.root.name} · {body.username} · Minecraft {body.server} · MCP {body.endpoint} · services in {world.work_root}")
                for body in world.layout.bodies:
                    member = next(member for member in run.template.participants if member.id == body.participant)
                    member.minecraft_mcp_url = body.endpoint
            if check_services:
                campaign.check_bodies([run], layout)
                print("Service check passed. Closing the check world. No simulation started.")
                return True
            seed = root / "seed"
            if not resume or not run.root.exists():
                seed = prepare_seed(checkpoint, seed, campaign.config)
            for member in run.template.participants:
                member.home = str(seed)
            from simulation.current import append_current
            append_current(f"{run.root.name} · starting scenario · evidence in {run.root}")
            confirmed = campaign.launch(resume=resume, layout=layout, services=world)
            append_current(f"{run.root.name} · {run.progress().status}")
            return confirmed
        finally:
            if world is not None:
                world.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--sim_config", type=Path, required=True)
    parser.add_argument("--run-id", default="local")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--check-services", action="store_true")
    mode.add_argument("--resume", action="store_true")
    arguments = parser.parse_args()
    try:
        confirmed = launch(arguments.config, arguments.sim_config, arguments.run_id,
                           arguments.preflight, arguments.check_services, arguments.resume)
    except SetupError as error:
        print(error, file=sys.stderr)
        return 2
    return 0 if confirmed else 1


if __name__ == "__main__":
    sys.exit(main())
