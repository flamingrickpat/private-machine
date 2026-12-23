"""Exercise the actual PM checkpoint and in-process PolyCog planner through the CLI."""
from contextlib import closing, redirect_stdout
from io import StringIO
from pathlib import Path
import tempfile
import unittest

from dev.tools.polycog.__main__ import main
from dev.tools.polycog.contracts import Scenario
from dev.tools.polycog.ghost import write_demo
from pm.memory.store import MemoryStore
from pm.records.cycle_state import PersonaConfig
from pm.records.world_records import WorldPlaceRecord


class ExperimentTests(unittest.TestCase):
    """Use one real synthetic database and verify the source is unchanged."""

    def setUp(self) -> None:
        self.folder = tempfile.TemporaryDirectory()
        self.home = Path(self.folder.name)
        self.database = self.home / "ghost.db"
        self.scenario_path = Path(__file__).with_name("cottage.json")

    def tearDown(self) -> None:
        self.folder.cleanup()

    def plan(self, options: list[str], expected_status: int = 0) -> str:
        """Check the real terminal command, including its exit status."""
        before = self.database.read_bytes()
        arguments = ["--ghost", str(self.home), "--scenario", str(self.scenario_path)] + options
        output = StringIO()
        with redirect_stdout(output):
            status = main(arguments)
        self.assertEqual(self.database.read_bytes(), before)
        self.assertEqual(status, expected_status, output.getvalue())
        return output.getvalue()

    def test_invitation(self) -> None:
        """Spamuel may ask, defer or acknowledge, but cannot select Jesse's answer."""
        self.scenario_path = Path(__file__).with_name("door.json")
        write_demo(self.database, Scenario.model_validate_json(self.scenario_path.read_bytes()))
        options = self.plan(["--compare"])
        self.assertIn("Cost 2 | reply with a choice", options)
        self.assertIn("Cost 3 | prepare screenshot -> invite with picture", options)
        self.assertIn("Cost 4 | share progress -> ask a follow-up", options)
        self.assertIn("1. save question for later", self.plan(["--assume", "busy"]))
        self.assertIn("No route", self.plan(["--goal", "acknowledged"], 2))
        after = self.plan(["--goal", "acknowledged", "--assume", "invited", "--assume", "picked_birch"])
        self.assertIn("1. acknowledge birch", after)

    def test_choice_and_budget(self) -> None:
        """A longer goal makes the cheap first move a costly detour."""
        scenario = Scenario.model_validate_json(Path(__file__).with_name("cottage.json").read_bytes())
        write_demo(self.database, scenario)
        building = self.plan(["--trace"])
        self.assertIn("Plan cost 12 (6 actions)", building)
        self.assertIn("1. cut birch", building)
        self.assertIn("Explore [at_meadow, birch, cache]", building)
        wall = self.plan(["--goal", "wall"])
        self.assertIn("Plan cost 5", wall)
        self.assertIn("1. walk to site", wall)
        self.assertIn("Plan cost 8", self.plan(["--goal", "wall", "--without", "open cache"]))
        self.assertIn("No route", self.plan(["--omit", "cache"], 2))
        self.assertIn("Undecided", self.plan(["--limit", "1"], 3))
        self.assertIn("Plan cost 0", self.plan(["--goal", "at_meadow"]))

    def test_ground_place_without_graph_edges(self) -> None:
        """Explicit interpretations can use a place even on a ghost with no edges."""
        store = MemoryStore(PersonaConfig(user_name="Jesse", companion_name="Spamuel"), checkpoint=self.database)
        anchor = store.embedding_index.anchor
        if anchor is None:
            raise RuntimeError("A fresh synthetic store requires an in-memory vector index")
        with closing(anchor):
            batch = store.begin_batch("synthetic-place", embed=False)
            place = batch.create(WorldPlaceRecord(content="Meadow", body_id="player", place_key="meadow"))
            batch.preserve_on_recovery()
            store.commit(batch)
            store.save()
        self.assertIn("player place meadow", self.plan(["--list"]))
        mapping = ["--interpret", f"at_meadow={place.id}"]
        result = self.plan(mapping + ["--assume", "cache", "--goal", "wall"])
        self.assertIn(f"Interpreted at_meadow <- #{place.id}", result)
        self.assertIn("Plan cost 5", result)
        self.assertNotIn("player place meadow", self.plan(["--list", "--reality", "23"]))
