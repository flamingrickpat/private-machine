"""Real memory batches and real checkpoint failures. No model or worker thread."""
import tempfile
import json
import sqlite3
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import unittest
from pathlib import Path
from threading import Event

from pm.context_render.compiler_trace import TraceStore
from pm.memory.store import MemoryStore
from pm.memory.membership import RecordMembership
from pm.memory.checkpoint import JSON_SERIALIZER, read_checkpoint
from pm.memory.store import GhostConflict, GhostCancelled
from pm.records.cycle_state import PersonaConfig, CycleState
from pm.records.global_workspace import GwtTurnRecord
from pm.records.memory_records import Feature
from pm.records.enums import FeatureType
from pm.records.codelet_records import Structure
from pm.memory.yaml_codec import ghost_state_from_dict
from tests.support import load_seed_state


def small_ghost(checkpoint=None):
    return MemoryStore(PersonaConfig(user_name="Jesse", companion_name="Spamuel"), checkpoint=checkpoint)


class GhostCommitTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "ghost.db"
        self.ghost = small_ghost(self.path)

    def test_lazy_read_recovers_interrupted_writer_without_permitting_edits(self) -> None:
        batch = self.ghost.begin_batch("before-interruption", new_tick=True, embed=False)
        feature = batch.create(Feature(feature_type=FeatureType.Dialogue, content="committed"))
        batch.preserve_on_recovery()
        self.ghost.commit(batch)
        reopened = MemoryStore.from_checkpoint(self.path)
        records = reopened.all_knoxels
        assert isinstance(records, RecordMembership)
        self.assertIsNone(records.members[feature.id].cached)
        # Spill dirty pages, then exit without SQLite cleanup in a separate process.
        writer = """
import os, sqlite3, sys
db = sqlite3.connect(sys.argv[1])
db.execute('PRAGMA journal_mode=DELETE')
db.execute('PRAGMA cache_size=1')
db.execute('UPDATE knoxels SET payload=zeroblob(1048576) WHERE id=?', (int(sys.argv[2]),))
os._exit(0)
"""
        subprocess.run([sys.executable, "-c", writer, str(self.path), str(feature.id)], check=True)
        journal = self.path.with_name("ghost.db-journal")
        self.assertTrue(journal.is_file())
        self.assertEqual(records[feature.id].content, "committed")
        self.assertFalse(journal.exists())
        with closing(records.open_reader()) as reader:
            with self.assertRaises(sqlite3.OperationalError) as error:
                reader.execute("DELETE FROM knoxels")
            self.assertEqual(error.exception.sqlite_errorcode, sqlite3.SQLITE_READONLY)

    def test_proposals_stay_private_until_complete_commit(self):
        batch = self.ghost.begin_batch("turn", new_tick=True)
        feature = batch.create(Feature(feature_type=FeatureType.Dialogue, content="a memory"))
        structure = batch.create(Structure(content="focus", internal_knoxel_ids=[feature.id]))
        self.assertIsNone(self.ghost.get_knoxel_by_id(feature.id))
        self.assertEqual(batch.view().get(feature.id).content, "a memory")
        batch.set_gwt(GwtTurnRecord(tick_id=batch.tick_id, stimulus_ids=[feature.id],
                                    knoxel_ids=[feature.id, structure.id]),
                      CycleState(tick_id=batch.tick_id, structure_ids=[structure.id]))
        receipt = self.ghost.commit(batch)
        reopened = MemoryStore.from_checkpoint(self.path)
        self.assertEqual(reopened.get_knoxel_by_id(feature.id).content, "a memory")
        self.assertEqual(reopened.gwt_turns[batch.tick_id].stimulus_ids, [feature.id])
        self.assertEqual(reopened.states[-1].structure_ids, [structure.id])
        self.assertEqual(reopened.revisions[feature.id], 1)
        self.assertEqual(self.ghost.commit(batch), receipt)
        self.assertEqual(reopened.commit(reopened.begin_batch("turn")), receipt)

    def test_incoming_message_survives_a_slow_compiler_writer_once(self) -> None:
        self.ghost.store_knoxel(Feature(feature_type=FeatureType.Dialogue, content="prior"))
        trace = TraceStore(self.path)
        batch = self.ghost.begin_batch("incoming-under-contention", new_tick=True)
        message = batch.create(Feature(feature_type=FeatureType.Dialogue, content="Did you get the wheat?"))
        batch.set_gwt(GwtTurnRecord(tick_id=batch.tick_id, stimulus_ids=[message.id], knoxel_ids=[message.id]),
                      CycleState(tick_id=batch.tick_id))
        with ThreadPoolExecutor(max_workers=1) as worker:
            with closing(trace.connect()) as db, db:
                trace.write_blob(db, "Compiler is still recording a build")
                pending = worker.submit(self.ghost.commit, batch)
                # Hold the real writer past sqlite3's default five-second busy timeout.
                with self.assertRaises(TimeoutError):
                    pending.result(timeout=6)
            receipt = pending.result(timeout=10)
        self.assertEqual(self.ghost.commit(batch), receipt)
        reopened = MemoryStore.from_checkpoint(self.path)
        saved = reopened.get_knoxel_by_id(message.id)
        assert saved is not None
        self.assertEqual(saved.content, message.content)
        self.assertEqual(receipt.added_ids, (message.id,))
        with closing(trace.connect()) as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM knoxels").fetchone(), (2,))
            self.assertEqual(db.execute("SELECT COUNT(*) FROM commits WHERE id=?", (receipt.commit_id,)).fetchone(), (1,))

    def test_snapshot_shares_records_and_explicit_edit_keeps_old_membership(self):
        first = self.ghost.store_knoxel(Feature(feature_type=FeatureType.Dialogue, content="visible"))
        hidden = self.ghost.store_knoxel(Feature(feature_type=FeatureType.Dialogue, content="hidden"))
        view = self.ghost.snapshot([first.id])
        self.assertIs(view.get(first.id), first)
        self.assertIs(first._owner, self.ghost)
        batch = self.ghost.begin_batch("update")
        replacement = batch.view().get(first.id).copy_for_edit()
        replacement.content = "new accepted text"
        batch.replace(replacement)
        self.ghost.commit(batch)
        self.assertEqual(view.get(first.id).content, "visible")
        with self.assertRaises(KeyError):
            view.get(hidden.id)
        self.assertEqual(self.ghost.get_knoxel_by_id(first.id).content, "visible")
        self.assertEqual(self.ghost.get_knoxel_by_id(replacement.id).content, "new accepted text")

    def test_unrelated_append_does_not_conflict_but_stale_update_does(self):
        original = self.ghost.store_knoxel(Feature(feature_type=FeatureType.Dialogue, content="original"))
        first = self.ghost.begin_batch("first")
        stale = self.ghost.begin_batch("stale")
        for batch, text in ((first, "winner"), (stale, "loser")):
            replacement = batch.view().get(original.id).copy_for_edit()
            replacement.content = text
            batch.replace(replacement)
        self.ghost.store_knoxel(Feature(feature_type=FeatureType.Dialogue, content="unrelated"))
        self.ghost.commit(first)
        proposed = stale.create(Feature(feature_type=FeatureType.Dialogue, content="must not leak"))
        before = self.path.read_bytes()
        with self.assertRaises(GhostConflict):
            self.ghost.commit(stale)
        self.assertEqual(self.path.read_bytes(), before)
        self.assertIsNone(self.ghost.get_knoxel_by_id(proposed.id))
        self.assertEqual(self.ghost.get_knoxel_by_id(original.id).content, "original")
        self.assertEqual(next(item.content for item in self.ghost.all_knoxels.values()
                              if item.supersedes_id == original.id), "winner")

    def test_reserved_ids_are_unique_and_gaps_survive_restart(self):
        abandoned = self.ghost.begin_batch("abandoned")
        first = abandoned.create(Feature(feature_type=FeatureType.Dialogue, content="discarded"))
        next_batch = self.ghost.begin_batch("next")
        second = next_batch.create(Feature(feature_type=FeatureType.Dialogue, content="accepted"))
        abandoned.discard()
        self.ghost.commit(next_batch)
        reopened = MemoryStore.from_checkpoint(self.path, raw=True)
        third = reopened.store_knoxel(Feature(feature_type=FeatureType.Dialogue, content="after restart"))
        self.assertGreater(second.id, first.id)
        self.assertGreater(third.id, second.id)
        self.assertIsNone(reopened.get_knoxel_by_id(first.id))

    def test_invalid_reference_rejects_the_whole_batch(self):
        batch = self.ghost.begin_batch("bad-reference")
        feature = batch.create(Feature(feature_type=FeatureType.Dialogue, content="unpublished"))
        batch.create(Structure(content="bad structure", internal_knoxel_ids=[999999]))
        with self.assertRaises(ValueError):
            self.ghost.commit(batch)
        self.assertIsNone(self.ghost.get_knoxel_by_id(feature.id))
        self.assertFalse(self.path.exists())

    def test_cancelled_batch_cannot_publish(self):
        cancel = Event()
        batch = self.ghost.begin_batch("cancelled", cancel=cancel)
        feature = batch.create(Feature(feature_type=FeatureType.Dialogue, content="discarded"))
        cancel.set()
        with self.assertRaises(GhostCancelled):
            self.ghost.commit(batch)
        self.assertIsNone(self.ghost.get_knoxel_by_id(feature.id))
        self.assertFalse(self.path.exists())

    def test_real_replace_failure_preserves_checkpoint_and_memory(self):
        accepted = self.ghost.store_knoxel(Feature(feature_type=FeatureType.Dialogue, content="accepted"))
        before = self.path.read_bytes()
        # A nonempty directory is a real invalid replacement target on every platform.
        blocked = Path(self.directory.name) / "blocked"
        blocked.mkdir()
        (blocked / "keep.txt").write_text("keep", encoding="utf-8")
        self.ghost.checkpoint = blocked
        batch = self.ghost.begin_batch("failed-save")
        feature = batch.create(Feature(feature_type=FeatureType.Dialogue, content="not accepted"))
        with self.assertRaises(sqlite3.OperationalError):
            self.ghost.commit(batch)
        self.assertEqual(self.path.read_bytes(), before)
        self.assertIsNone(self.ghost.get_knoxel_by_id(feature.id))
        self.assertEqual(self.ghost.get_knoxel_by_id(accepted.id).content, "accepted")
        self.assertNotIn("failed-save", self.ghost.applied_commits)
        self.assertEqual(list(blocked.parent.glob("*.tmp")), [])

    def test_raw_inspection_preserves_unfinished_run_status(self):
        batch = self.ghost.begin_batch("receipts")
        batch.set_run_receipt("running-job", {"state": "running", "workflow": "local"})
        batch.set_run_receipt("done-job", {"state": "completed", "workflow": "local"})
        self.ghost.commit(batch)
        reopened = MemoryStore.from_checkpoint(self.path, raw=True)
        self.assertEqual(reopened.managed_runs["running-job"]["state"], "running")
        self.assertEqual(reopened.managed_runs["done-job"]["state"], "completed")

    def test_receipt_commit_preserves_records_and_checkpoint_failure_is_atomic(self):
        record = self.ghost.store_knoxel(Feature(feature_type=FeatureType.Dialogue, content="retained"))
        before = self.ghost.state_dict()
        batch = self.ghost.begin_batch("run-only")
        batch.set_run_receipt("job", {"state": "completed", "workflow": "local"})
        self.ghost.commit(batch)
        reopened = MemoryStore.from_checkpoint(self.path, raw=True)
        self.assertEqual(reopened.state_dict(), before)
        self.assertEqual(reopened.managed_runs["job"]["state"], "completed")
        self.assertEqual(self.ghost.get_knoxel_by_id(record.id).content, "retained")
        blocked = Path(self.directory.name) / "blocked-receipt"
        blocked.mkdir()
        (blocked / "keep").write_text("keep", encoding="utf-8")
        self.ghost.checkpoint = blocked
        batch = self.ghost.begin_batch("failed-run-only")
        batch.set_run_receipt("job", {"state": "failed", "workflow": "local"})
        with self.assertRaises(sqlite3.OperationalError):
            self.ghost.commit(batch)
        self.assertEqual(self.ghost.managed_runs["job"]["state"], "completed")
        self.assertNotIn("failed-run-only", self.ghost.applied_commits)

    def test_narrow_batch_view_hides_revisions_and_turn_records(self):
        batch = self.ghost.begin_batch("turn", new_tick=True)
        hidden = batch.create(Feature(feature_type=FeatureType.Dialogue, content="hidden"))
        batch.set_gwt(GwtTurnRecord(tick_id=batch.tick_id, knoxel_ids=[hidden.id]))
        self.ghost.commit(batch)
        self.assertEqual(self.ghost.snapshot([]).serialize_gwt(), {})
        narrowed = self.ghost.begin_batch("read").view([])
        self.assertEqual(dict(narrowed.revisions), {})
        self.assertEqual(narrowed.serialize_gwt(), {})

    def test_rebuild_does_not_reuse_reserved_ids(self):
        self.ghost.store_knoxel(Feature(feature_type=FeatureType.Dialogue, content="accepted"))
        pending = self.ghost.begin_batch("pending")
        reserved = pending.create(Feature(feature_type=FeatureType.Dialogue, content="pending"))
        self.ghost.rebuild_knoxel_indexes()
        accepted = self.ghost.store_knoxel(Feature(feature_type=FeatureType.Dialogue, content="another"))
        self.assertGreater(accepted.id, reserved.id)
        self.ghost.commit(pending)
        self.assertEqual(self.ghost.get_knoxel_by_id(reserved.id).content, "pending")

    def test_new_records_require_the_batch_tick(self):
        batch = self.ghost.begin_batch("wrong-tick", new_tick=True)
        with self.assertRaises(ValueError):
            batch.create(Feature(feature_type=FeatureType.Dialogue, content="bad tick", tick_id=batch.tick_id + 10))

    def test_replacement_cannot_change_type_scope_or_tick(self):
        accepted = self.ghost.store_knoxel(Feature(feature_type=FeatureType.Dialogue, content="accepted"))
        batch = self.ghost.begin_batch("bad-replacement")
        with self.assertRaises(ValueError):
            batch.replace(Structure(id=accepted.id, tick_id=accepted.tick_id, content="different type"))
        replacement = batch.view().get(accepted.id).copy_for_edit()
        replacement.tick_id += 1
        with self.assertRaises(ValueError):
            batch.replace(replacement)
        replacement = batch.view().get(accepted.id).copy_for_edit()
        replacement.scope = replacement.scope.model_copy(update={"reality_id": 123})
        with self.assertRaises(ValueError):
            batch.replace(replacement)

    def test_old_mutation_helpers_cannot_bypass_commit(self):
        record = Feature(feature_type=FeatureType.Dialogue, content="uncommitted")
        with self.assertRaises(NotImplementedError):
            self.ghost.add_knoxel(record)
        with self.assertRaises(NotImplementedError):
            self.ghost.replace_knoxel(record)
        self.assertEqual(self.ghost.all_knoxels, {})

    def test_invalid_checkpoint_metadata_is_rejected(self):
        batch = self.ghost.begin_batch("turn", new_tick=True)
        batch.create(Feature(feature_type=FeatureType.Dialogue, content="accepted"))
        batch.set_gwt(GwtTurnRecord(tick_id=batch.tick_id))
        self.ghost.commit(batch)
        corruptions = (
            "update character_position set current_knoxel_id=0",
            "update character_position set current_tick_id=0",
            "update character_position set reserved_tick_id=0",
            "update knoxels set revision=0",
            "update character set state=json_set(state,'$.schema_id','unknown')",
            "update workspace set tick=22",
            "update commits set id='wrong-key'",
        )
        original = self.path.read_bytes()
        for statement in corruptions:
            with self.subTest(statement=statement):
                self.path.write_bytes(original)
                with closing(sqlite3.connect(self.path)) as db, db:
                    db.execute(statement)
                with self.assertRaises(ValueError):
                    MemoryStore.from_checkpoint(self.path)


class FullSeedCheckpointTests(unittest.TestCase):
    def test_full_spamuel_round_trip_preserves_models_and_state(self):
        seed = load_seed_state()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ghost.db"
            ghost = MemoryStore.from_state(ghost_state_from_dict(seed), checkpoint=path)
            ghost.commit(ghost.begin_batch("checkpoint-seed", visible_ids=[]))
            reopened = MemoryStore.from_checkpoint(path)
            self.assertEqual(reopened.state_dict(), seed)
            self.assertEqual(len(reopened.all_knoxels), 11202)
            self.assertEqual(reopened.get_entity_id("Jesse"), ghost.get_entity_id("Jesse"))
            self.assertEqual(reopened.current_knoxel_id, ghost.current_knoxel_id)
