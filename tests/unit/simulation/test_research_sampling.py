"""Chronological personal decisions and whole-scene research share one archive."""

from datetime import datetime, timedelta, timezone
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest

from pm.context_render.compiler_deployment import BundleService, DeploymentScope
from simulation.ghost_optimization import GhostOptimization
from simulation.studies.contracts import Delivery, SceneTimeline, StudyCase, StudySource
from simulation.studies.sampling import Split, sample
from simulation.studies.settings import OptimizationSettings
from simulation.studies.targets import StudyAgent
from simulation.study_archive import ControllerHistory, SceneWindow
from workflows.dialogue_story.schemas import StoryRequest


START = datetime(2026, 12, 12, 7, tzinfo=timezone.utc)
RESEARCH = OptimizationSettings(mode="research", history_days=0, holdout_fraction=0.4)
PERSONAL = OptimizationSettings(history_days=0)


class ResearchSamplingTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        home = Path(temporary.name)
        self.source = StudySource(home / "ghost.db", home / "optimization-inputs/dialogue_story")
        self.source.packets.mkdir(parents=True)
        sqlite3.connect(self.source.database).close()
        self.history = ControllerHistory()
        self.history.start_attempt(home, 1, START)
        for stage in range(5):
            self.history.enter("run", f"scene-{stage}", START + timedelta(minutes=10 * stage))
            for offset in (0, 3, 7):
                self.capture(10 * stage + offset)
            self.history.complete_scene("run", f"scene-{stage}")
        self.history.close_scene(START + timedelta(minutes=50))
        self.archive()
        self.cases = StudyAgent.Story.target().cases(self.source)

    def capture(self, minute: int) -> None:
        path = self.source.packets / f"story-{minute}.json"
        request = StoryRequest(companion_name="A", partner_name="B", character_card_story="Two hikers.",
                               current_user_message=f"We walked {minute} minutes.")
        path.write_text(request.model_dump_json(), encoding="utf-8")  # pm-lint: allow PM007 -- archived Story request
        stamp = START + timedelta(minutes=minute)
        path.with_suffix(".utc").write_text(stamp.isoformat(), encoding="utf-8")

    def archive(self) -> None:
        timeline = SceneTimeline(id="run", timeline=[], scene_windows=tuple(self.history.scene_windows))
        state = self.source.database.with_name("state.json")
        state.write_text(timeline.model_dump_json(), encoding="utf-8")  # pm-lint: allow PM007 -- persist scene history

    def study(self, settings: OptimizationSettings = RESEARCH) -> Split:
        return sample(self.source, StudyAgent.Story, self.cases, settings)

    def test_same_history_has_different_confirmation_units(self) -> None:
        personal = self.study(PERSONAL)
        self.assertEqual(personal.confirmation_windows, 3)
        self.assertEqual(personal.confirmation_groups, 3)
        self.assertEqual(personal.confirmation_scenes, 1)
        research = self.study()
        self.assertEqual(research.source_run_id, "run")
        self.assertEqual(research.reserved_scenes, ("scene-3", "scene-4"))
        self.assertEqual(research.confirmation_groups, 2)
        self.assertEqual(research.confirmation_scenes, 2)
        self.assertEqual(research.confirmation_windows, 6)
        self.assertEqual(research.development_groups, 3)
        self.assertTrue(all(row.group == row.case.scene for row in research.confirmation))
        self.assertTrue(all(row.case.scene not in research.reserved_scenes for row in research.development))
        self.assertEqual(Split.model_validate_json(research.model_dump_json()), research)  # pm-lint: allow PM007 -- round trip

    def test_plan_uses_the_archive_without_starting_a_worker(self) -> None:
        home = self.source.database.parent
        optimizer = GhostOptimization(home, None)
        job, = optimizer.plan([StudyAgent.Story], RESEARCH, home / "unused.yaml")
        self.assertEqual(job.inputs.split, self.study())
        self.assertIsNone(optimizer.batch)
        self.assertFalse((home / "optimizations").exists())

    def test_single_scene_can_still_tune_the_personal_recipe(self) -> None:
        self.history.scene_windows = self.history.scene_windows[:1]
        self.history.scene_windows[0].end_utc = START + timedelta(minutes=50)
        self.archive()
        self.assertEqual(self.study(PERSONAL).confirmation_groups, 3)
        research = self.study()
        self.assertEqual(research.development_groups, 1)
        self.assertEqual(research.confirmation_groups, 0)
        self.assertIn("Development only", research.warning)

    def test_compiler_release_removes_all_siblings_in_the_reserved_scene(self) -> None:
        candidate = self.study().confirmation[0]
        scope = DeploymentScope(prompt_id=StudyAgent.Story.value, profile_id="profile", ghost_id="home", base_hash="one")
        service = BundleService(self.source.database)
        service.reserve_release(scope, ["input:" + candidate.identity], "release")
        self.assertEqual(self.study().confirmation_groups, 1)
        self.assertTrue(all(case.scene != candidate.case.scene for case in self.study().cases))

    def test_legacy_exposure_uses_whole_window_when_intervals_arrive(self) -> None:
        earlier = sample(self.source, StudyAgent.Story, self.cases, PERSONAL, SceneTimeline())
        self.assertFalse(earlier.source_run_id)
        earlier.record(self.source.database, StudyAgent.Story, "before-scenes", confirmation=True)
        self.assertEqual({row.case.scene for row in self.study().confirmation}, {"scene-3"})

    def test_sparse_role_cannot_train_on_any_reserved_scene(self) -> None:
        dense = self.study()
        sparse = [row.case for row in dense.development] + [dense.confirmation[0].case]
        split = sample(self.source, StudyAgent.Story, sparse, RESEARCH)
        self.assertEqual(split.reserved_scenes, dense.reserved_scenes)
        self.assertEqual(split.confirmation_groups, 1)
        self.assertEqual(split.development_groups, dense.development_groups)
        only_held = [row.case for row in dense.confirmation]
        without_train = sample(self.source, StudyAgent.Story, only_held, RESEARCH)
        self.assertFalse(without_train.cases)
        self.assertIn("sealed", without_train.warning)

    def test_confirmations_stay_closed_after_new_scenes_arrive(self) -> None:
        initial = self.study()
        initial.record(self.source.database, StudyAgent.Story, "first", confirmation=False)
        self.assertEqual(self.study().confirmation_groups, 2)
        initial.record(self.source.database, StudyAgent.Story, "first", confirmation=True)
        self.assertFalse(self.study().confirmation)
        for stage in range(5, 9):
            self.history.enter("run", f"scene-{stage}", START + timedelta(minutes=10 * stage))
            self.capture(stage * 10)
            self.history.complete_scene("run", f"scene-{stage}")
        self.history.close_scene(START + timedelta(minutes=90))
        self.archive()
        self.cases = StudyAgent.Story.target().cases(self.source)
        later = self.study()
        self.assertEqual(later.confirmation_groups, 4)
        self.assertFalse({row.case.scene for row in later.development} & set(initial.reserved_scenes))
        self.assertFalse({row.case.scene for row in later.confirmation} & set(initial.reserved_scenes))

    def test_previous_use_in_another_role_removes_entire_scene(self) -> None:
        first = self.study(PERSONAL)
        first.record(self.source.database, StudyAgent.Actor, "other-role", confirmation=True)
        remaining = self.study()
        self.assertEqual({row.case.scene for row in remaining.confirmation}, {"scene-3"})
        self.assertEqual(remaining.confirmation_groups, 1)

    def test_partial_and_restarted_scenes_never_create_extra_groups(self) -> None:
        # A barrier closed the clock while scene 4 still awaited its second turn.
        self.history.scene_windows[-1].completed = False
        self.archive()
        self.assertTrue(all(case.scene != "scene-4" for case in self.study().cases))
        self.history.start_attempt(self.source.database.parent, 2, START + timedelta(minutes=51))
        self.history.enter("run", "scene-4", START + timedelta(minutes=52))
        self.archive()
        partial = self.study()
        self.assertTrue(all(case.scene != "scene-4" for case in partial.cases))
        self.history.complete_scene("run", "scene-4")
        self.history.close_scene(START + timedelta(minutes=56))
        self.archive()
        self.capture(53)
        self.cases = StudyAgent.Story.target().cases(self.source)
        resumed = self.study()
        self.assertEqual(resumed.confirmation_groups, 2)
        self.assertEqual(resumed.confirmation_windows, 7)

    def test_undated_and_outside_cases_cannot_enter_either_side(self) -> None:
        self.capture(50)
        self.capture(-1)
        self.capture(54)
        (self.source.packets / "story-54.utc").unlink()
        self.cases = StudyAgent.Story.target().cases(self.source)
        research = self.study()
        self.assertEqual(research.excluded, 3)
        self.assertEqual(len(research.cases), 15)
        self.assertEqual(len(self.study(PERSONAL).cases), 18)

    def test_prior_delivery_by_itself_cannot_identify_a_research_scene(self) -> None:
        row = Delivery(delivery_id="run:stage:first:turn:0", wall_at=START)
        timeline = SceneTimeline(id="run", timeline=[row])
        split = sample(self.source, StudyAgent.Story, self.cases, RESEARCH, timeline)
        self.assertFalse(split.confirmation)
        self.assertEqual(len(split.development), 15)
        self.assertIn("Development only", split.warning)
        self.assertEqual(timeline.scene(START), "first")

    def test_reject_contradictory_stage_boundaries(self) -> None:
        for bad in (SceneWindow(run_id="another", scene_id="later", attempt=1, start_utc=START + timedelta(days=1)),
                    SceneWindow(run_id="run", scene_id="overlap", attempt=1, start_utc=START)):
            timeline = SceneTimeline(id="run", timeline=[], scene_windows=(*self.history.scene_windows, bad))
            with self.assertRaises(ValueError):
                sample(self.source, StudyAgent.Story, self.cases, RESEARCH, timeline)

    def test_cross_stage_invocation_never_votes_twice(self) -> None:
        cases: list[StudyCase] = []
        for case in self.cases:
            if case.packet is None:
                self.fail("Story discovery should return a frozen packet.")
            same = case.packet.stem in ("story-27", "story-30")
            cases.append(StudyCase(key=case.key, packet=case.packet, group="shared" if same else case.key))
        split = sample(self.source, StudyAgent.Terminal, cases, RESEARCH)
        self.assertEqual(split.excluded, 2)
        self.assertTrue(all(case.group != "shared" for case in split.cases))
