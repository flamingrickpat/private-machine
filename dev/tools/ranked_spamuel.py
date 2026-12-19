"""Validate the five ranked-agent scenarios, or start one isolated run explicitly."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Final

from pydantic import JsonValue, TypeAdapter

from pm.host.durable_files import ProcessLock
from pm.llm.mcp_config import McpServerConfig, ToolCallConfig
from pm.paths import REPO_ROOT
from pm.utils import yaml_util
from pm.utils.operating_system import OperatingSystem
from simulation.baseline import Scenario
from simulation.baseline_minecraft import MinecraftSetup, prepare_body
from simulation.local_world import LocalWorld
from simulation.personas import DEFAULT_RUNS, fresh_spamuel_source
from simulation.simulation_launcher import Installation
from simulation.source import SimulationConfigOverrides, copy_simulation_config
from simulation.templates import SimulationTemplate, create_run
from workflows.tool_call.catalogue import ToolCatalogue


SCENARIOS: Final = ("01-windbreak", "02-reverse", "03-interruption", "04-two-sites", "05-quotation")
TEMPLATES = REPO_ROOT / "test_data/simulation/ranked-eight"


def load_scenario(name: str) -> SimulationTemplate:
    return SimulationTemplate.model_validate_json((TEMPLATES / f"{name}.json").read_bytes())


def start_scenario(name: str, run_id: str, config: Path, installation_file: Path, tools_url: str) -> None:
    if not run_id.replace("-", "").replace("_", "").isalnum():
        raise ValueError("Choose a run ID containing letters, digits, hyphens or underscores.")
    run_root = DEFAULT_RUNS / "runs" / run_id
    template = load_scenario(name)
    installation = Installation.read(installation_file)
    installed = installation_file.resolve().parent
    setup = MinecraftSetup.load(REPO_ROOT / "test_data/simulation/baseline-v1/minecraft.json")
    layout = next(world for world in setup.worlds if world.scenario == Scenario.Coplay)
    layout.seed += SCENARIOS.index(name)
    server = McpServerConfig(name="demo", url=tools_url)
    tools = ToolCallConfig(mcp_servers=[server])
    offered = ToolCatalogue(tools).tools(server)
    if isinstance(offered, str) or not {"roll_dice", "make_test_image"}.issubset(tool.name for tool in offered):
        raise RuntimeError(f"The dice and PNG tools must be available at {tools_url}.")
    root = DEFAULT_RUNS / "instances" / run_id
    with ProcessLock(root / "launcher.lock"):
        if run_root.exists() or (root / "world").exists():
            raise FileExistsError(f"This ID already has a run or a world under {run_root} or {root}.")
        local_config = root / "model-config.yaml"
        copy_simulation_config(config, local_config, SimulationConfigOverrides(profile=True))
        # This file is the existing private, credential-resolved copy. Change only the run's exposed general tools.
        document = TypeAdapter(dict[str, JsonValue]).validate_python(yaml_util.safe_load(local_config.read_text(encoding="utf-8")))
        tool_settings = ToolCallConfig.model_validate(document["tool_call"])
        tool_settings = tool_settings.model_copy(update={"mcp_servers": [server]})  # pm-lint: allow PM005 -- scoped MCP configuration
        document["tool_call"] = tool_settings.model_dump(mode="json")  # pm-lint: allow PM007 -- private YAML output
        local_config.write_text(yaml_util.safe_dump(document), encoding="utf-8")
        home = fresh_spamuel_source(DEFAULT_RUNS / "seeds")
        world = LocalWorld(root, root / "world", (installed / installation.server_installation).resolve(),
                           (installed / installation.mcp_checkout).resolve(), installation_file, layout)
        world.validate()
        if not OperatingSystem.install_child_cleanup():
            raise RuntimeError("The simulation needs its Windows child-process cleanup job.")
        try:
            world.start()
            body = layout.bodies[0]
            prepare_body(body).check_identity()
            template.participants[0].minecraft_mcp_url = body.endpoint
            template.participants[0].home = str(home.root.resolve())
            engine = create_run(template, run_root, str(local_config), profile_capture=True)
            world.record_run_setup(run_root)
            engine.start()
            thread = engine.thread
            assert thread is not None
            try:
                while thread.is_alive():
                    thread.join(timeout=2)
                    world.check_processes()
            finally:
                if thread.is_alive():
                    engine.pause(stop=True)
                    thread.join()
            if engine.view()["status"] != "completed":
                raise RuntimeError(f"Inspect the run state at {run_root}.")
        finally:
            world.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("validate")
    start = commands.add_parser("start")
    start.add_argument("scenario", choices=SCENARIOS)
    start.add_argument("--run-id", required=True)
    start.add_argument("--config", type=Path, default=REPO_ROOT / "config.yaml")
    start.add_argument("--installation", type=Path, default=REPO_ROOT / "config_simulation.yaml")
    start.add_argument("--tools-url", default="http://127.0.0.1:9881/mcp")
    args = parser.parse_args()
    if args.command == "validate":
        for name in SCENARIOS:
            template = load_scenario(name)
            assert template.plan is not None
            print(f"{name}: {len(template.plan.steps)} scheduled Jesse messages")
        return
    start_scenario(args.scenario, args.run_id, args.config, args.installation, args.tools_url)


if __name__ == "__main__":
    main()
