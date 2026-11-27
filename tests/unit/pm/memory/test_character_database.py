"""Verify database-only restart and lazy snapshot membership using real SQLite files."""
from __future__ import annotations

from contextlib import closing
import gc
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from weakref import ref

from pm.memory.store import MemoryStore
from pm.records.cycle_state import PersonaConfig
from pm.records.enums import FeatureType
from pm.records.memory_records import Feature


class CharacterDatabaseTests(unittest.TestCase):
    def test_captured_membership_keeps_old_status_and_releases_record_objects(self) -> None:
        with TemporaryDirectory() as directory:
            database = Path(directory) / "ghost.db"
            store = MemoryStore(PersonaConfig(user_name="Jesse", companion_name="Spamuel"), checkpoint=database)
            batch = store.begin_batch("initial", thread_name="inner_thought", embed=False)
            record = batch.create(Feature(content="thought", feature_type=FeatureType.Thought, embedding=[1, 0]))
            batch.preserve_on_recovery()
            store.commit(batch)
            store = MemoryStore.from_checkpoint(database)
            view = store.snapshot()
            groups = store.all_features
            key = record.id
            self.assertEqual(len(groups), 1)
            before = view.get(key)
            held = ref(before)
            del before
            gc.collect()
            self.assertIsNone(held())
            change = store.begin_batch("change", embed=False)
            change.set_lifecycle(key, execution_status="completed")
            store.commit(change)
            self.assertNotIn("execution_status", view.get(key).metadata)
            self.assertEqual(store.snapshot().get(key).metadata["execution_status"], "completed")
            with closing(sqlite3.connect(database)) as db:
                self.assertEqual(db.execute("select thread_id,length(embedding) from knoxels where id=?", (key,)).fetchone(), (2, 4))

    def test_unanswered_input_stays_absent_after_restarting_and_saving_again(self) -> None:
        with TemporaryDirectory() as directory:
            database = Path(directory) / "ghost.db"
            store = MemoryStore(PersonaConfig(user_name="Jesse", companion_name="Spamuel"), checkpoint=database)
            batch = store.begin_batch("question", embed=False)
            batch.depend_on([], manifest={"kind": "stimulus_delivery"})
            batch.preserve_on_recovery()
            question = batch.create(Feature(content="first draft", feature_type=FeatureType.Dialogue))
            store.commit(batch)
            selection = store.begin_batch("interaction", embed=False)
            selection.depend_on([question.id])
            selection.preserve_on_recovery()
            chosen = selection.create(Feature(content="respond to draft", feature_type=FeatureType.Thought))
            store.commit(selection)
            reopened = MemoryStore.from_checkpoint(database)
            self.assertNotIn(chosen.id, reopened.all_knoxels)
            reopened.save()
            self.assertNotIn(question.id, MemoryStore.from_checkpoint(database).all_knoxels)
            self.assertIn(question.id, MemoryStore.from_checkpoint(database, raw=True).all_knoxels)
