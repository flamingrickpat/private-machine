"""Request identity and durable replay against the configured chat endpoint."""
import asyncio
from contextlib import closing
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest

from pm.llm import cache
from pm.llm.config import load_config, resolve_connection
from pm.llm.http_client import JsonClient


class CacheTests(unittest.TestCase):
    def payload(self, text: str) -> dict:
        return {"model": "example/model", "messages": [{"role": "user", "content": text}]}

    def test_metadata_times_normalize_and_conversation_times_remain(self):
        a = '(2026-10-20 12:00) Jesse says: "Meet at 2026-10-22 13:00."'
        b = '(2026-10-21 09:00) Jesse says: "Meet at 2026-10-22 13:00."'
        self.assertEqual(cache.normalize_timestamps(a), cache.normalize_timestamps(b))
        self.assertNotEqual(cache.normalize_timestamps(a), cache.normalize_timestamps(b.replace("13:00", "14:00")))
        scene = '[1] Tuesday, 20 October 2026, 12:00 Jesse says: "Meet at 13:00."'
        self.assertIn('Jesse says: "Meet at 13:00."', cache.normalize_timestamps(scene))

    def test_structured_timestamps_keep_text_dates_and_table_fields(self):
        value = {"timestamp": "2026-10-20T12:00:00Z", "text": "Meet at 2026-10-21 13:00.",
                 "evidence": {"table_fields": ["text", "timestamp"],
                              "table_rows": [["Tomorrow", "2026-10-20T12:00:00"]]}}
        normalized = json.loads(cache.normalize_timestamps(json.dumps(value)))
        self.assertEqual(normalized["timestamp"], "<timestamp>")
        self.assertEqual(normalized["text"], value["text"])
        self.assertEqual(normalized["evidence"]["table_rows"], [["Tomorrow", "<timestamp>"]])

    def test_unframed_json_and_rejected_assistant_answers_keep_dates(self):
        text = '{"timestamp":"2026-10-20T12:00:00Z","message":"An appointment"}'
        self.assertEqual(cache.normalize_timestamps(text), text)
        a = self.payload("task")
        a["messages"].append({"role": "assistant", "content": '(2026-10-20 12:00) rejected answer'})
        b = self.payload("task")
        b["messages"].append({"role": "assistant", "content": '(2026-10-21 12:00) rejected answer'})
        first = cache.completion_hash("local", a)
        second = cache.completion_hash("local", b)
        self.assertNotEqual(first, second)


    def test_consecutive_regeneration_and_reopen(self) -> None:
        connection = resolve_connection(load_config("config.yaml"))
        with TemporaryDirectory() as root:
            database = Path(root) / "character.db"
            client = JsonClient(connection, transient_retries=0)
            client.database = database
            requests = [{"model": connection.model, "messages": [{"role": "user", "content": "Reply with just " + letter}]}
                        for letter in "AB"]
            for index in [0, 0, 1, 0]:
                response = asyncio.run(client.request("POST", "chat/completions", payload=requests[index]))
            self.assertEqual((client.request_count, client.cache_hits), (3, 1))
            reopened = JsonClient(connection, transient_retries=0)
            reopened.database = database
            self.assertEqual(asyncio.run(reopened.request("POST", "chat/completions", payload=requests[0])), response)
            self.assertEqual(reopened.request_count, 0)
            with closing(sqlite3.connect(database)) as db:
                self.assertEqual(db.execute("select count(*), count(completion) from prompts").fetchone(), (2, 2))
            self.assertEqual(list(Path(root).iterdir()), [database])
