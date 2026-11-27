"""Verify database-only restart and lazy snapshot membership using real SQLite files."""
from __future__ import annotations

from contextlib import closing
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest

from pm.memory.membership import RecordMembership
from pm.memory.store import MemoryStore
from pm.records.cycle_state import PersonaConfig
from pm.records.enums import FeatureType
from pm.records.memory_records import Feature


class CharacterDatabaseTests(unittest.TestCase):
    def test_captured_membership_keeps_old_status_and_pins_record_bodies(self) -> None:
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
            # A loaded body stays resident: the store hands out one central
            # instance, and a second read must not read the row again.
            loads_after_first_read = store.all_knoxels.db_loads
            self.assertIs(store.all_knoxels[key], before)
            self.assertEqual(store.all_knoxels.db_loads, loads_after_first_read)
            change = store.begin_batch("change", embed=False)
            change.set_lifecycle(key, execution_status="completed")
            store.commit(change)
            self.assertNotIn("execution_status", view.get(key).metadata)
            self.assertEqual(store.snapshot().get(key).metadata["execution_status"], "completed")
            with closing(sqlite3.connect(database)) as db:
                self.assertEqual(db.execute("select thread_id,length(embedding) from knoxels where id=?", (key,)).fetchone(), (2, 4))

    def test_resident_bodies_evict_the_least_recently_used_past_the_limit(self) -> None:
        with TemporaryDirectory() as directory:
            database = Path(directory) / "ghost.db"
            store = MemoryStore(PersonaConfig(user_name="Jesse", companion_name="Spamuel"), checkpoint=database)
            keys: list[int] = []
            for index in range(3):
                batch = store.begin_batch(f"thought-{index}", thread_name="inner_thought", embed=False)
                keys.append(batch.create(Feature(content=f"thought {index}", feature_type=FeatureType.Thought)).id)
                batch.preserve_on_recovery()
                store.commit(batch)
            reopened = MemoryStore.from_checkpoint(database)
            # One view with a pin limit of one body, sharing the stored records of
            # the store's own view, so eviction is observable through both.
            resident = RecordMembership(reopened, database,
                                        {key: reopened.all_knoxels.members[key] for key in keys}, pin_limit=1)
            first = resident[keys[0]]
            self.assertEqual(resident.db_loads, 1)
            self.assertIs(resident[keys[0]], first)
            self.assertEqual(resident.db_loads, 1)
            second = resident[keys[1]]
            self.assertEqual(resident.db_loads, 2)
            self.assertIsNone(reopened.all_knoxels.members[keys[0]].cached)
            reloaded = resident[keys[0]]
            self.assertEqual(resident.db_loads, 3)
            self.assertIsNot(reloaded, first)
            self.assertEqual(reloaded.content, "thought 0")
            self.assertEqual(second.content, "thought 1")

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
