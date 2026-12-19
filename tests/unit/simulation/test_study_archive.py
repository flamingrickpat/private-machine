"""Archive round trips use real controller receipts, SQLite backups and workflow contracts."""
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest

from pydantic import SecretStr

from pm.context_render.compiler_trace import TraceStore
from pm.llm.config import ConnectionConfig, EmbeddingConfig, LlmPreset, ModelConfig
from pm.memory.store import MemoryStore
from pm.paths import REPO_ROOT
from pm.records.cycle_state import PersonaConfig
from pm.records.enums import FeatureType
from pm.records.global_workspace import GwtTurnRecord
from pm.records.memory_records import Feature
from simulation.actor_writer import ActorWriterRecipe, DEFAULT_ACTOR_RECIPE
from simulation.actors import identity, load_profile
from simulation.agents import ActorContext, ActorWritingCase, DraftRequest
from simulation.baseline_bundle import unpack_bundle, write_bundle
from simulation.engine import ParticipantSelection, RunEngine
from simulation.personas import write_home
from simulation.plans import ScenarioPlan, SceneCompletion, Step
from simulation.studies.contracts import SceneTimeline, StudySource
from simulation.studies.story import StoryStudy
from simulation.study_archive import ControllerHistory, ControllerSnapshot, StudyArchive, StudyProfile
from workflows.dialogue_story.schemas import StoryRequest


class StudyArchiveTests(unittest.TestCase):
    def test_controller_follows_restored_attempt_instead_of_newest_directory(self) -> None:
        with TemporaryDirectory() as folder:
            root = Path(folder)
            start = datetime.now(timezone.utc)
            history = ControllerHistory()
            history.start_attempt(root, 1, start)
            first = root / "attempts/1/simulation.db"
            first.parent.mkdir(parents=True)
            TraceStore(first)
            with closing(sqlite3.connect(first)) as db:
                db.execute("PRAGMA user_version=11")
            self.assertTrue(history.enter("run", "morning", start))
            self.assertFalse(history.enter("run", "morning", start + timedelta(seconds=1)))
            history.barrier(start + timedelta(seconds=2))
            barrier = history.model_copy(deep=True)

            history.start_attempt(root, 2, start + timedelta(seconds=3))
            with closing(sqlite3.connect(root / "attempts/2/simulation.db")) as db:
                db.execute("PRAGMA user_version=22")
            history.enter("run", "abandoned", start + timedelta(seconds=4))
            orphan = root / "abandoned.json"
            orphan.with_suffix(".utc").write_text((start + timedelta(seconds=4)).isoformat(), encoding="utf-8")
            self.assertTrue(history.includes_packet(orphan))

            barrier.start_attempt(root, 3, start + timedelta(seconds=5))
            self.assertFalse(barrier.includes_packet(orphan))
            with closing(sqlite3.connect(root / "attempts/3/simulation.db")) as db:
                self.assertEqual(db.execute("PRAGMA user_version").fetchone()[0], 11)
            self.assertEqual([row.number for row in barrier.study_attempts], [1, 3])
            self.assertEqual([window.scene_id for window in barrier.scene_windows], ["morning"])

    def test_rejected_drafts_and_resumed_scenes_have_unambiguous_boundaries(self) -> None:
        with TemporaryDirectory() as directory:
            start = datetime.now(timezone.utc)
            history = ControllerHistory()
            history.start_attempt(Path(directory), 1, start)
            history.enter("run", "first", start)
            resume = start + timedelta(seconds=10)
            history.start_attempt(Path(directory), 2, resume)
            history.enter("run", "second", resume + timedelta(seconds=1))
            history.barrier(resume + timedelta(seconds=3))
            timeline = SceneTimeline(id="run", scene_windows=tuple(history.scene_windows))
            self.assertFalse(timeline.timeline)
            self.assertEqual(timeline.recorded_scene(start.timestamp() + 1), "first")
            self.assertEqual(timeline.recorded_scene(resume.timestamp()), "")
            self.assertEqual(timeline.recorded_scene(resume.timestamp() + 1), "second")
            self.assertEqual(timeline.recorded_scene(resume.timestamp() + 3), "")

    def test_resumed_scene_is_completed_only_after_its_own_stage_transition(self) -> None:
        with TemporaryDirectory() as folder:
            root = Path(folder)
            start = datetime.now(timezone.utc)
            history = ControllerHistory()
            history.start_attempt(root, 1, start)
            history.enter("run", "morning", start)
            history.barrier(start + timedelta(seconds=1))
            self.assertFalse(history.scene_windows[0].completed)
            history.start_attempt(root, 2, start + timedelta(seconds=3))
            history.enter("run", "morning", start + timedelta(seconds=4))
            history.complete_scene("run", "morning")
            history.enter("run", "evening", start + timedelta(seconds=5))
            history.barrier(start + timedelta(seconds=6))
            self.assertEqual([window.completed for window in history.scene_windows], [True, True, False])

    def test_participant_archive_is_portable_and_carries_only_public_model_settings(self) -> None:
        with TemporaryDirectory() as folder:
            root = Path(folder)
            store = MemoryStore(PersonaConfig(user_name="Jesse", companion_name="Spamuel"))
            batch = store.begin_batch("seed", new_tick=True)
            feature = batch.create(Feature(content="Rain today.", feature_type=FeatureType.Thought))
            batch.set_gwt(GwtTurnRecord(tick_id=batch.tick_id, knoxel_ids=[feature.id]))
            store.commit(batch)
            home = write_home(store, root / "character")
            profile = load_profile(home.root)
            start = profile.continuity_at + timedelta(minutes=5)
            step = Step(id="visit", at=start, instruction="Discuss the rain.", actor_intent="Arrange a visit.",
                        completion="One turn.", completion_mode=SceneCompletion.MessageCount)
            plan = ScenarioPlan(title="Visit", brief="Rain", start_time=start, steps=[step], facts=[])
            participant = ParticipantSelection(id="primary", home=str(home.root))
            engine = RunEngine.create(root / "run", plan, [participant], [], str(root / "private-config.yaml"))
            attempt = engine.root / "attempts/1"
            attempt.mkdir(parents=True)
            TraceStore(attempt / "simulation.db")
            history = ControllerHistory()
            now = datetime.now(timezone.utc)
            history.start_attempt(engine.root, 1, now)
            history.enter("run", step.id, now)
            live = engine.root / "participants/primary"
            packet = live / "runtime/kernel/visit/story-request.json"
            packet.parent.mkdir(parents=True)
            request = StoryRequest(companion_name="Spamuel", partner_name="Jesse", character_card_story="Rain",
                                   current_user_message="Still raining?")
            packet.write_text(request.model_dump_json(), encoding="utf-8")  # pm-lint: allow PM007 -- packet file
            packet.with_suffix(".utc").write_text(now.isoformat(), encoding="utf-8")
            context = ActorContext(identity=identity(profile), at=start, scene=step.instruction, intent=step.actor_intent,
                                   current_facts=[], conversation=[])
            draft = ActorWritingCase(request=DraftRequest(context=context), future_facts=[])
            actor = attempt / "actor-cases/draft/case.json"
            actor.parent.mkdir(parents=True)
            actor.write_text(draft.model_dump_json(), encoding="utf-8")  # pm-lint: allow PM007 -- packet file
            actor.with_suffix(".utc").write_text(now.isoformat(), encoding="utf-8")
            (actor.parent / "writer-request.txt").write_text("Still raining?", encoding="utf-8")

            secret = "unpublished-test-key"
            (live / "runtime/model-config.yaml").write_text(secret, encoding="utf-8")
            endpoint = ConnectionConfig(base_url="https://example.invalid/private-path", model="chat",
                                        api_key=SecretStr(secret), startup_script=root / "private-script")
            embedding = EmbeddingConfig(base_url=endpoint.base_url, model="vectors", dimensions=4,
                                        api_key=SecretStr(secret))
            routes = {preset: endpoint for preset in LlmPreset}
            config = ModelConfig(chat=routes, embedding=embedding)  # pm-lint: allow PM005 -- model routes by preset
            recipe = ActorWriterRecipe.load(DEFAULT_ACTOR_RECIPE)
            StudyProfile.capture("test", config, recipe).save(attempt, REPO_ROOT)
            history.barrier(now + timedelta(seconds=1))
            engine.state.update(history.model_dump(mode="json"))  # pm-lint: allow PM007 -- controller receipt
            engine.state["attempt"] = 1
            engine.state["status"] = "paused"
            engine.save()
            engine._report(attempt)  # pyright: ignore[reportPrivateUsage] -- inspect the real end-of-attempt capture
            self.assertFalse(engine.state["failures"])
            evidence = attempt / "evidence/primary"
            archive = root / "archive.zip"
            write_bundle([evidence], archive)
            unpack_bundle(archive, root / "unpacked")
            restored = root / "unpacked/primary"
            for name in ("simulation.db", "ghost.db", "personality.json", "character.yaml", "plan.json",
                         "study-profiles/1/story.yaml", "optimization-inputs/participant_actor/1/draft/case.utc",
                         "optimization-inputs/participant_actor/1/draft/writer-request.txt"):
                self.assertTrue((restored / name).is_file(), name)
            self.assertFalse((evidence / "runtime/model-config.yaml").exists())
            self.assertEqual((restored / "plan.json").read_bytes(), (engine.files.parameters / "plan.json").read_bytes())
            self.assertEqual(load_profile(restored).companion_name, "Spamuel")
            manifest = StudyArchive.model_validate_json((restored / "study-archive.json").read_bytes())
            self.assertEqual((manifest.story_packets, manifest.actor_packets), (1, 1))
            self.assertTrue(manifest.controller_database)
            state = ControllerSnapshot.model_validate_json((restored / "state.json").read_bytes())
            self.assertEqual(state.scene_windows, history.scene_windows)
            self.assertNotIn(str(root), (restored / "state.json").read_text(encoding="utf-8"))
            document = (restored / "study-profiles/1/models.json").read_text(encoding="utf-8")
            self.assertEqual(StudyProfile.model_validate_json(document).actor_writer, recipe)
            for excluded in (secret, "private-script", "private-path", "api_key"):
                self.assertNotIn(excluded, document)
            source = StudySource(restored / "ghost.db", restored / "optimization-inputs/dialogue_story")
            case, = StoryStudy().cases(source)
            self.assertEqual(case.packet, restored / packet.relative_to(live))
            self.assertEqual((restored / packet.relative_to(live)).with_suffix(".utc").read_text(), now.isoformat())
