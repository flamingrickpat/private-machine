"""Exercise portable operator review storage and interruption detection in real SQLite."""
from contextlib import closing
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from uuid import uuid4

from pm.host.durable_files import ProcessLock
from pm.llm.config import resolve_connection
from simulation.ghost_reviews import GhostReviews
from simulation.reality_evidence import CallDetail, RealityEvidence, RealityTarget


class GhostReviewTests(unittest.TestCase):
    def test_scoped_history_survives_reopen_and_pending_turn_tracks_lock(self) -> None:
        with TemporaryDirectory() as directory:
            database = Path(directory) / "ghost.db"
            with closing(sqlite3.connect(database)):
                pass
            target = RealityTarget(kind="call", key="recorded")
            store = GhostReviews(database)
            store.transcripts = Path(directory) / "operator"
            self.assertEqual(store.history(target).reviews, [])
            with closing(store.connect()) as db:
                self.assertEqual(db.execute("SELECT count(*) FROM sqlite_master").fetchone()[0], 0)
            call = CallDetail.model_validate_json('{"request":{"messages":[{"role":"user","content":"What happened?"}]},"completion":"Done"}')
            evidence = RealityEvidence.open(database, target, call)
            self.assertIn("Message 1 [user]", evidence.read("prompt"))
            with self.assertRaisesRegex(ValueError, "Unknown evidence section"):
                evidence.read("another-call")
            model = resolve_connection(base_url="http://127.0.0.1:8080/v1", model="recorded-model", api_key="")
            thread = store.start(evidence, model)
            self.assertFalse(store.history().reviews)
            with closing(store.connect(write=True)) as db, db:
                db.execute("""INSERT INTO inspector_review_turns(session_id,request_id,question,status,model,started_utc)
                              VALUES(?,?,?,'pending',?,?)""",
                           (thread.session_id.hex, uuid4().hex, "Explain the timing", model.model, "2026-06-02T18:00:00Z"))
            reopened = GhostReviews(database)
            reopened.transcripts = store.transcripts
            with ProcessLock(store.transcripts / "locks" / (thread.session_id.hex + ".lock")):
                self.assertEqual(reopened.thread(thread.session_id).turns[0].status, "pending")
            self.assertEqual(reopened.thread(thread.session_id).turns[0].status, "interrupted")
            self.assertEqual(reopened.history(target).reviews[0].title, "Explain the timing")
            self.assertEqual(reopened.history().reviews[0].target, target)
            self.assertFalse(reopened.history(RealityTarget(kind="study", key=target.key)).reviews)

    def test_text_review_redacts_transport_and_media_before_paging(self) -> None:
        with TemporaryDirectory() as directory:
            database = Path(directory) / "ghost.db"
            with closing(sqlite3.connect(database)):
                pass
            target = RealityTarget(kind="call", key="recorded")
            call = CallDetail.model_validate_json('''{"request":{"messages":[{"role":"user","content":[
                {"type":"text","text":"One sentence before the attachment"},
                {"type":"image_url","image_url":{"url":"data:image/png;base64,PRIVATEMEDIA"}}]}],
                "transport":{"headers":{"X-Key":"PRIVATEHEADER"},"apiKey":"PRIVATEKEY"},
                "diagnostic":"Authorization: Bearer PRIVATETOKEN"},
                "completion":{"audio":{"data":"PRIVATEAUDIO","transcript":"Observed words"}}}''')
            evidence = RealityEvidence.open(database, target, call)
            prompt = evidence.read("prompt")
            for value in ("PRIVATEMEDIA", "PRIVATEHEADER", "PRIVATEKEY", "PRIVATETOKEN"):
                self.assertNotIn(value, prompt)
            self.assertIn("One sentence", prompt)
            self.assertIn("attachment omitted", prompt)
            output = evidence.read("output")
            self.assertIn("Observed words", output)
            self.assertNotIn("PRIVATEAUDIO", output)
            call = CallDetail(completion="A" * 7990 + " api_key=SECRETACROSSBOUNDARY " + "Z" * 24)
            evidence = RealityEvidence.open(database, target, call)
            self.assertIn("Next offset 8000", evidence.read("output"))
            self.assertNotIn("SECRET", evidence.read("output") + evidence.read("output", 8000))
            self.assertIn("End of section", evidence.read("output", 8000))
            with self.assertRaisesRegex(ValueError, "next offset"):
                evidence.read("output", 9999)
