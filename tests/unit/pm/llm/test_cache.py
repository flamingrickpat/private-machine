"""Request identity and durable replay against the configured chat endpoint."""
import asyncio
import json
import sqlite3
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event

from pydantic import JsonValue

from pm.llm import cache
from pm.llm.call_receipt import CallReceipt
from pm.llm.config import load_config, resolve_connection
from pm.llm.http_client import JsonClient, prepare_prompt, save_completion


class PromptStorageTests(unittest.IsolatedAsyncioTestCase):
    """Hold real rollback-journal locks across asynchronous local storage attempts."""

    def setUp(self) -> None:
        folder = self.enterContext(TemporaryDirectory())
        self.path = Path(folder) / "ghost.db"
        self.owner = self.enterContext(closing(sqlite3.connect(self.path, timeout=0)))

    async def test_completion_survives_busy_update_and_busy_commit(self) -> None:
        for lock in ("BEGIN IMMEDIATE", "BEGIN"):
            with self.subTest(lock=lock):
                await prepare_prompt(self.path, lock, "local test", None)
                self.owner.execute(lock)
                self.owner.execute("SELECT completion FROM prompts").fetchall()
                # A reader permits the UPDATE but prevents COMMIT. A writer blocks the UPDATE.
                with self.assertLogs("pm.llm.call_receipt", level="WARNING") as logs:
                    saving = asyncio.create_task(save_completion(self.path, lock, b"finished", None))
                    await asyncio.sleep(0)
                    self.assertFalse(saving.done())
                    self.owner.rollback()
                    await asyncio.wait_for(saving, 2)
                self.assertIn("saving completion", logs.output[0])
                row = self.owner.execute("SELECT completion FROM prompts WHERE hash=?", (lock,)).fetchone()
                self.assertEqual(row, (b"finished",))

    async def test_duplicate_preparation_keeps_one_prompt_and_one_media_row(self) -> None:
        self.owner.execute("BEGIN IMMEDIATE")
        image = "data:image/png;base64,iVBORw0KGgo="
        with self.assertLogs("pm.llm.call_receipt", level="WARNING"):
            first = asyncio.create_task(prepare_prompt(self.path, "same", image, None))
            second = asyncio.create_task(prepare_prompt(self.path, "same", image, None))
            await asyncio.sleep(0)
            self.assertFalse(first.done() or second.done())
            self.owner.rollback()
            self.assertEqual(await asyncio.wait_for(asyncio.gather(first, second), 2), [None, None])
        self.assertEqual(self.owner.execute("SELECT COUNT(*) FROM prompts").fetchone(), (1,))
        self.assertEqual(self.owner.execute("SELECT COUNT(*) FROM media").fetchone(), (1,))
        await save_completion(self.path, "same", b"saved", None)
        self.assertEqual(await prepare_prompt(self.path, "same", image, None), b"saved")

    async def test_cached_call_retries_receipt_start_without_posting(self) -> None:
        connection = resolve_connection(base_url="http://127.0.0.1:1/v1", model="storage", api_key="")
        client = JsonClient(connection, transient_retries=0)
        client.database = self.path
        wire_payload: dict[str, JsonValue] = {"messages": []}  # pm-lint: allow PM004 -- exact wire request
        key = cache.completion_hash(connection.base_url, wire_payload)  # pm-lint: allow PM005 -- wire request identity
        await prepare_prompt(self.path, key, wire_payload, None)  # pm-lint: allow PM005 -- SQLite wire request
        await save_completion(self.path, key, b'{"saved":true}', None)
        self.owner.execute("BEGIN IMMEDIATE")
        with self.assertLogs("pm.llm.call_receipt", level="WARNING"):
            task = asyncio.create_task(client.request("POST", "chat/completions", payload=wire_payload))  # pm-lint: allow PM005 -- exact wire request
            await asyncio.sleep(0)
            self.assertFalse(task.done())
            self.owner.rollback()
            saved = await asyncio.wait_for(task, 15)
            self.assertIs(saved["saved"], True)
        self.assertEqual((client.request_count, client.cache_hits), (0, 1))
        rows = self.owner.execute("SELECT status, request_hash, response FROM model_call_instances").fetchall()
        self.assertEqual(rows, [("cached", key, b'{"saved":true}')])

    async def test_receipt_commit_retries_without_repeating_the_call(self) -> None:
        receipt = CallReceipt(self.path, "storage")
        await receipt.__aenter__()
        receipt.request_hash = "sample"
        receipt.response = b"original"
        self.owner.execute("BEGIN")
        self.owner.execute("SELECT * FROM model_call_instances").fetchall()
        with self.assertLogs("pm.llm.call_receipt", level="WARNING"):
            finish = asyncio.create_task(receipt.__aexit__(None, None, None))
            await asyncio.sleep(0)
            self.assertFalse(finish.done())
            self.owner.rollback()
            await asyncio.wait_for(finish, 2)
        rows = self.owner.execute("SELECT id, status, response FROM model_call_instances").fetchall()
        self.assertEqual(rows, [(receipt.id, "completed", b"original")])

    async def test_cancelled_write_releases_locks_and_keeps_cancellation_primary(self) -> None:
        cancel = Event()
        await prepare_prompt(self.path, "sample", "prompt", None)
        async with asyncio.timeout(2):
            with (self.assertLogs("pm.llm.call_receipt", level="WARNING"),
                  self.assertRaises(asyncio.CancelledError) as caught):
                async with CallReceipt(self.path, "storage", cancel=cancel):
                    self.owner.execute("BEGIN IMMEDIATE")
                    task = asyncio.create_task(save_completion(self.path, "sample", b"saved", cancel))
                    await asyncio.sleep(0)
                    self.assertFalse(task.done())
                    cancel.set()
                    await task
        self.assertIn("Could not finish model receipt", caught.exception.__notes__[0])
        self.owner.rollback()
        self.assertIsNone(await prepare_prompt(self.path, "sample", "prompt", None))

    async def test_storage_errors_other_than_busy_propagate(self) -> None:
        with self.assertRaisesRegex(sqlite3.OperationalError, "no such table"):
            await asyncio.wait_for(save_completion(self.path, "missing", b"result", None), 2)
        await prepare_prompt(self.path, "sample", "prompt", None)
        with self.assertRaisesRegex(RuntimeError, "Missing prompt"):
            await save_completion(self.path, "missing", b"result", None)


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
