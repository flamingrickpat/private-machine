"""Check vector extension initialization while the character database has an active writer."""
import sqlite3
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event

import numpy as np

from pm.memory.vector_index import VectorIndex


class VectorSearchTests(unittest.TestCase):
    def test_search_waits_for_concurrent_write(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "ghost.db"
            index = VectorIndex(path)
            started = Event()

            def search() -> list[tuple[int, float]]:
                started.set()
                return index.search([1.0, 0.0], [1])

            with ThreadPoolExecutor(max_workers=1) as workers:
                db = sqlite3.connect(path)
                try:
                    db.execute("create table knoxels(id integer primary key, embedding blob)")
                    db.execute("begin immediate")
                    db.execute("insert into knoxels values(1, ?)", (np.array([1, 0], dtype="<f2").tobytes(),))
                    pending = workers.submit(search)
                    self.assertTrue(started.wait(2))
                    with self.assertRaises(TimeoutError):
                        pending.result(timeout=0.15)
                    db.commit()
                    self.assertEqual(pending.result(timeout=5), [(1, 1.0)])
                finally:
                    db.close()
