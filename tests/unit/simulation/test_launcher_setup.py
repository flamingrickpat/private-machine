"""Check local configuration repair and template rendering without starting any services."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from pm.paths import REPO_ROOT
from pm.llm.config import load_config, LlmPreset
from simulation.agents import Agents, SimulationAgentSettings
from simulation.baseline_minecraft import MinecraftSetup
from simulation.local_world import LocalWorld, SetupError, seed_file
from simulation.simulation_launcher import launch
from simulation.source import SimulationConfigOverrides, copy_simulation_config
from simulation.templates import SimulationTemplate


class LauncherSetupTests(unittest.TestCase):
    def test_week_keeps_the_solo_cast_and_opening_scenes(self) -> None:
        suite = REPO_ROOT / "test_data/simulation"
        name = "jesse-spamuel-minecraft.json"
        short = SimulationTemplate.model_validate_json((suite / "baseline-v1" / name).read_bytes())
        week = SimulationTemplate.model_validate_json((suite / "week-v1" / name).read_bytes())
        assert short.plan is not None and week.plan is not None
        self.assertEqual(week.participants, short.participants)
        self.assertEqual(week.director.actor_guidance, short.director.actor_guidance)
        self.assertEqual(week.plan.director, week.director)
        self.assertEqual(week.plan.brief, week.brief)
        self.assertEqual(week.plan.steps[:6], short.plan.steps)
        self.assertEqual(week.plan.facts[:6], short.plan.facts)
        self.assertEqual((7, 14, 5), (week.director.duration_days, len(week.plan.steps), week.time_multiplier))
        self.assertFalse(week.analysis.automatic)

    def test_fresh_minecraft_worlds_use_the_same_village_patch(self) -> None:
        suite = REPO_ROOT / "test_data/simulation/baseline-v1"
        worlds = MinecraftSetup.load(suite / "minecraft.json").worlds
        self.assertEqual([1, 2], sorted(len(world.bodies) for world in worlds))
        for world in worlds:
            self.assertEqual(8860404904505513277, world.seed)
            assert world.spawn is not None
            self.assertEqual((-5, 68, 9), (world.spawn.x, world.spawn.y, world.spawn.z))

    def test_frozen_config_keeps_model_and_participants_own_their_slots(self) -> None:
        with TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "operator.yaml"
            chat = ("    base_url: https://openrouter.ai/api/v1\n"
                    "    model: qwen/qwen3.8-flash\n    max_concurrent_requests: 1\n"
                    "    require_reasoning: false\n    override_context: 86000\n")
            source.write_text(
                f"chat:\n  Default:\n{chat}  UnitTestEvaluator:\n{chat}"
                "embedding:\n  base_url: https://openrouter.ai/api/v1\n  model: encoder\n  dimensions: 1024\n",
                encoding="utf-8")
            launch_config = root / "launch" / "model.yaml"
            frozen = root / "attempt" / "model.yaml"
            copy_simulation_config(source, launch_config, SimulationConfigOverrides(overnight=True))
            copy_simulation_config(launch_config, frozen)
            settings = load_config(frozen)
            for preset in LlmPreset:
                connection = settings.chat[preset].resolve()
                self.assertEqual(connection.model, "qwen/qwen3.8-flash")
                self.assertEqual(connection.override_context, 86000)
                self.assertEqual(connection.max_concurrent_requests, 1)
                self.assertFalse(connection.require_reasoning)
                self.assertIsNone(connection.io.single_slot_lock)
            for participant in ("spamuel-1", "spamuel-alpha"):
                runtime = root / participant / "runtime"
                config = runtime / "model-config.yaml"
                copy_simulation_config(frozen, config, SimulationConfigOverrides(participant_runtime=runtime))
                for connection_config in load_config(config).chat.values():
                    connection = connection_config.resolve()
                    self.assertEqual(connection.max_concurrent_requests, 1)
                    self.assertEqual(connection.io.single_slot_lock, runtime / "chat.lock")
            for preset in LlmPreset:
                agents = Agents(str(frozen), root / "review", settings=SimulationAgentSettings(preset=preset))
                self.assertEqual(agents.model.connection.max_concurrent_requests, 0)
                self.assertIsNone(agents.model.connection.io.single_slot_lock)
            # Existing campaigns may supply an explicit process lock in the operator config.
            with source.open("a", encoding="utf-8") as config_file:
                config_file.write("inference_io:\n  single_slot_lock: old-campaign.lock\n")
            copy_simulation_config(source, frozen)
            self.assertEqual(load_config(frozen).inference_io.single_slot_lock, root / "old-campaign.lock")
            runtime = root / "replacement" / "runtime"
            personal = runtime / "model-config.yaml"
            copy_simulation_config(frozen, personal, SimulationConfigOverrides(participant_runtime=runtime))
            self.assertEqual(load_config(personal).inference_io.single_slot_lock, runtime / "chat.lock")
            self.assertIsNone(Agents(str(frozen), root / "review").model.connection.io.single_slot_lock)

    def test_missing_installation_config_names_the_example(self) -> None:
        with TemporaryDirectory() as folder:
            path = Path(folder) / "config_simulation.yaml"
            with self.assertRaisesRegex(SetupError, "Copy config_simulation.yaml.example"):
                launch(path, Path("unused"), "probe", True, False, resume=False)
            self.assertFalse(path.exists())

    def test_rerun_preserves_user_template_and_rejects_a_shared_world(self) -> None:
        with TemporaryDirectory() as folder:
            root = Path(folder)
            suite = REPO_ROOT / "test_data/simulation/baseline-v1"
            layout = MinecraftSetup.load(suite / "minecraft.json").worlds[0]
            world = LocalWorld(root, root / "launch", root / "fabric", root / "mcp", root / "install.yaml", layout)
            template = root / "server.properties"
            seed_file("server.properties.example", template)
            rendered = world.properties(31001, 31002, "example")
            self.assertIn("server-port=31001\n", rendered)
            self.assertIn("rcon.port=31002\n", rendered)
            self.assertIn("level-name=simulation-world\n", rendered)
            self.assertIn(f"level-seed={layout.seed}\n", rendered)
            template.write_text(template.read_text().replace("simulation-world", "../existing-world"), encoding="utf-8")
            seed_file("server.properties.example", template)
            with self.assertRaisesRegex(SetupError, "Restore the level-name setting"):
                world.properties(31001, 31002, "example")
