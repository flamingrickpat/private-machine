"""Exercise a rejected cached operation and a fresh correction through the local Qwen child kernel."""
from contextlib import closing
from datetime import datetime
from pathlib import Path
import sqlite3
from uuid import uuid4
from threading import Event, Timer
import unittest

from pm.llm.activation import ModelActivation
from pm.llm.config import load_config, resolve_connection
from pm.llm.stage_model import LazyStageModel
from pm.records.base import RecordScope
from workflows.inner_thought.graph_execution import GraphThoughtRequest
from workflows.inner_thought.pipeline import ModelProposalError
from workflows.inner_thought.schemas import InnerRequest, InquiryGrant, InquiryOrigin, InquiryState
from workflows.inner_thought.stage_runner import PrivateStageRunner


class LocalInquiryRepairTests(unittest.TestCase):
    def test_rejected_cached_operation_always_gets_a_new_model_sample(self) -> None:
        grant = InquiryGrant(observer_entity_id=1, scope=RecordScope(), sources=(), critical_epoch=0)
        state = InquiryState(episode_id="synthetic-label", origin_record_id=1, grant=grant, node_ids=(),
            frontier_ids=(), pending_generation_ids=(), root_source_ids=(), inspected_root_ids=(),
            sequence=0, status="active", stop_reason="", started_at_utc=datetime(2026, 1, 1),
            active_elapsed_seconds=0, stalled_steps=0, next_operation="episodic_recall",
            resume_after_utc=None, resume_source_ids=())
        origin = InquiryOrigin(record_id=1, kind="deliberate_action", text="Look for a record of the label color.",
            question="What color was the label? There is no recorded observation of its color.",
            evidence_ids=(), judgments=None, suggested_operation="")
        request = GraphThoughtRequest(request=InnerRequest(companion_name="Scale", user_name="Synthetic Tester"),
            state=state, grant=grant, origin=origin, nodes=(), original_source_ids=())
        connection = resolve_connection(load_config(Path.cwd() / "config.yaml"))
        stop = Event()
        deadline = Timer(300, stop.set)
        self.addCleanup(deadline.cancel)
        deadline.start()
        folder = Path(__file__).resolve().parents[2] / ".runtime" / "private-inquiry-repair" / uuid4().hex
        folder.mkdir(parents=True)
        print(f"Synthetic inquiry evidence: {folder}", flush=True)
        database = folder / "synthetic-prompts.db"
        model = LazyStageModel(connection, ModelActivation(database), live_test=True)
        sample = PrivateStageRunner(model, folder / "original", stop, Event()).inquiry(request)

        # Reproduce a previously cached invalid proposal. Only the temporary cache is edited.
        malformed = sample.step.model_copy(update={  # pm-lint: allow PM005 -- reproduce invalid fields in a cached provider answer
            "outcome": "continue", "next_operation": "memory_search — recall the label",
        })
        content = malformed.model_dump_json()  # pm-lint: allow PM007 -- serialized answer in the temporary provider cache
        with closing(sqlite3.connect(database)) as db, db:
            db.execute("""update prompts set completion=cast(json_set(cast(completion as text),
                '$.choices[0].message.content', ?) as blob)
                where rowid=(select min(rowid) from prompts)""", (content,))

        # The second run also has the first run's successful correction available for replay.
        for index in (1, 2):
            opportunity = 0
            while not stop.is_set():
                opportunity += 1
                evidence = folder / f"repair-{index}-{opportunity}"
                model = LazyStageModel(connection, ModelActivation(database))
                try:
                    corrected = PrivateStageRunner(model, evidence, stop, Event()).inquiry(request)
                except ModelProposalError:
                    # A second invalid sample must yield with both answers recorded. Exercise the next opportunity.
                    self.assertEqual(len(list(evidence.rglob("inquiry-rejected-002.txt"))), 1)
                    accepted = False
                else:
                    self.assertEqual(corrected.step.operation, state.next_operation)
                    self.assertTrue(corrected.original_text.strip())
                    self.assertTrue(corrected.step.thought.strip())
                    self.assertEqual(len(corrected.original_alternatives), len(corrected.step.alternatives))
                    accepted = True
                transport = model.ensure_client().client
                self.assertEqual(transport.cache_hits, 1)
                # A rejected draft has no compact pass. An accepted repair gets one follow-up.
                self.assertEqual(transport.request_count, 2 if accepted else 1)
                receipts = list(evidence.rglob("inquiry-rejected-001.txt"))
                self.assertEqual(len(receipts), 1)
                self.assertIn("exact catalogue name", receipts[0].read_text(encoding="utf-8"))
                if accepted:
                    break
            else:
                self.fail("Local Qwen did not produce an accepted correction within five minutes.")
