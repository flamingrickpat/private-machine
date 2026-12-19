"""Use real disposable PM checkpoints to verify study guest membership and read paths."""
from __future__ import annotations

from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import time
import unittest

from fastmcp import Client
import httpx

from pm.context_render.compiler import (
    BuildSnapshot, Candidate, ExecutionBinding, PromptCompiler, PromptInputs, ResolvedSpec, TaskContract,
)
from pm.context_render.compiler.records import CommittedRecordKey, GrantedRecord, ReadGrant, RecordEnvelope
from pm.context_render.compiler_trace import SavedBuild, TraceStore, encode_built, request_identity
from pm.context_render.prompt import RenderSettings
from pm.context_render.turns import Role, Turn
from pm.llm.compiler_exchange import StudyMoneyLimit, StudyPostBudget
from pm.llm.generation import GenerationSettings
from pm.memory.bash_view import MemoryBashEnvironment
from pm.memory.dependencies import source_fingerprint
from pm.memory.store import MemoryStore
from pm.records.base import Provenance, RecordScope
from pm.records.cycle_state import PersonaConfig
from pm.records.enums import FeatureType, InterlocusType, SourceKind
from pm.records.global_workspace import GwtTurnRecord
from pm.records.graph_records import GraphEdge, GraphNode
from pm.records.memory_records import Feature
from simulation.studies.contracts import StudyCase
from simulation.studies.evaluation.guest import HistoricalView, Meter
from simulation.studies.evaluation.guest_tools import GuestReads, build_guest_mcp
from simulation.studies.evaluation.guest_view import visible_turn
from simulation.studies.targets import StudyAgent
from workflows.input_triage.compiler import TRIAGE_SPEC
from workflows.input_triage.projection import TRIAGE_CONTRACT
from workflows.public_speech.claim_review import CLAIM_SPEC, CLAIM_TASK, ClaimRequest


def save_build(archive: TraceStore, contract: TaskContract, recipe: Path, snapshot: BuildSnapshot) -> StudyCase:
    """Compile and persist a request without requesting model output."""
    binding = ExecutionBinding(endpoint_id="local", model_profile="unit", bundle_id="unit", model_id="offline",
        render_settings=RenderSettings(context_window=32000, reserved_output_tokens=4096, input_fraction=.8),
        generation=GenerationSettings())
    plan = PromptCompiler().compile(contract, ResolvedSpec.load(recipe), binding)
    prepared = PromptInputs().capture(plan, snapshot)
    built = plan.build(snapshot, prepared)
    wire = encode_built(built)
    archive.save(SavedBuild(plan=plan, snapshot=snapshot, prepared=prepared, built=built, wire=wire,
                            request_hash=request_identity(binding.model_profile, wire)))
    return StudyCase(key=built.build_id)


class EvaluationGuestTests(unittest.TestCase):
    def test_triage_respects_the_original_grant_and_excludes_sibling_outputs(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "ghost.db"
            store = MemoryStore(PersonaConfig(user_name="Jesse", companion_name="Spamuel"), checkpoint=path)
            batch = store.begin_batch("sources", embed=False)
            source = batch.create(Feature(feature_type=FeatureType.Dialogue, content="What happened?"))
            private = batch.create(Feature(feature_type=FeatureType.Dialogue, content="Outside this grant"))
            store.commit(batch)
            archive = TraceStore(path)
            identity = GrantedRecord(key=CommittedRecordKey(ghost_id="Spamuel", record_id=source.id),
                revision=1, fingerprint=source_fingerprint(source), scope=source.scope)
            grant = ReadGrant(ghost_id="Spamuel", invocation_id="triage", records=(identity,))
            envelope = RecordEnvelope.capture(source, identity, event_time_known=True)
            snapshot = BuildSnapshot(invocation_id="triage", phase="classify", scope="Spamuel", state_revision=1,
                records=(envelope,), grant=grant, candidates=(
                    Candidate(key="identity", source="identity", turn=Turn(Role.User, "Spamuel"), required=True),
                    Candidate(key="input", source="stimuli", turn=Turn(Role.User, source.content), required=True,
                              record_id=source.id, revision=identity.fingerprint),
                    Candidate(key="response", source="response", turn=Turn(Role.User, "Classify."), required=True)))
            case = save_build(archive, TRIAGE_CONTRACT, TRIAGE_SPEC, snapshot)
            before = datetime.fromisoformat(archive.builds()[0].created_utc)
            batch = store.begin_batch("triage", embed=False)
            sibling = batch.create(Feature(feature_type=FeatureType.StateUpdate, content="Entity update",
                                           timestamp_creation=before + timedelta(seconds=90)))
            output = Feature(feature_type=FeatureType.StateUpdate, content="Significant",
                             timestamp_creation=before + timedelta(seconds=90, microseconds=508))
            output.metadata["control_kind"] = "input_triage"
            output.metadata["assessment"] = {"compilation": {"build_id": case.key}}
            batch.create(output)
            store.commit(batch)
            store.accept_import()
            view = HistoricalView.open(path, case, StudyAgent.Triage)
            self.assertEqual(view.cutoff.before, before)
            self.assertEqual(set(view.snapshot.all_knoxels), {source.id})
            self.assertFalse(view.visible(private.id))
            self.assertFalse(HistoricalView.open(path, case, StudyAgent.Claim).snapshot.all_knoxels)
            empty = ReadGrant(ghost_id="Spamuel", invocation_id="empty", records=())
            empty_snapshot = BuildSnapshot(invocation_id="empty", phase="classify", scope="Spamuel", state_revision=1,
                records=(), grant=empty, candidates=(
                    Candidate(key="identity", source="identity", turn=Turn(Role.User, "Spamuel"), required=True),
                    Candidate(key="input", source="stimuli", turn=Turn(Role.User, "No partner input"), required=True),
                    Candidate(key="response", source="response", turn=Turn(Role.User, "Classify."), required=True)))
            no_sources = save_build(archive, TRIAGE_CONTRACT, TRIAGE_SPEC, empty_snapshot)
            self.assertFalse(HistoricalView.open(path, no_sources, StudyAgent.Triage).snapshot.all_knoxels)
            self.assertIn("unavailable", GuestReads(view.environment()).ghost_get(sibling.id))
            with self.assertRaises(FileNotFoundError):
                view.environment().read_text(f"ghost/knoxels/{sibling.id}.yaml")
            # A matching record ID with altered source text is insufficient.
            with closing(sqlite3.connect(path)) as db, db:
                db.execute("UPDATE knoxels SET payload=json_set(payload,'$.data.content','changed') WHERE id=?", (source.id,))
            self.assertFalse(HistoricalView.open(path, case, StudyAgent.Triage).visible(source.id))

    def test_claim_without_grant_stops_at_build_even_when_its_reply_is_identifiable(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "ghost.db"
            store = MemoryStore(PersonaConfig(user_name="Jesse", companion_name="Spamuel"), checkpoint=path)
            batch = store.begin_batch("question", embed=False)
            source = batch.create(Feature(feature_type=FeatureType.Dialogue, content="Did you see it?"))
            store.commit(batch)
            request = ClaimRequest(invocation_id="review", character="Spamuel", question=source.content,
                                   draft="I did.", facts=())
            archive = TraceStore(path)
            case = save_build(archive, CLAIM_TASK, CLAIM_SPEC, request.snapshot())
            archive.record_input(case.key, request)
            before = datetime.fromisoformat(archive.builds()[0].created_utc)
            batch = store.begin_batch("response", embed=False)
            batch.create(Feature(feature_type=FeatureType.StateUpdate, content="Tied", timestamp_creation=before))
            batch.create(Feature(feature_type=FeatureType.StateUpdate, content="Late evidence",
                                 timestamp_creation=before + timedelta(seconds=2)))
            reply = Feature(feature_type=FeatureType.Dialogue, content=request.draft, override_source=request.character,
                            interlocus=InterlocusType.Public, causal=True, provenance=Provenance(source_kind=SourceKind.Self),
                            timestamp_creation=before + timedelta(seconds=3))
            reply.metadata["responding_to_ids"] = [source.id]
            batch.create(reply)
            store.commit(batch)
            store.accept_import()
            view = HistoricalView.open(path, case, StudyAgent.Claim)
            self.assertIsNone(view.cutoff.grant)
            self.assertEqual(view.cutoff.before, before)
            self.assertEqual(set(view.snapshot.all_knoxels), {source.id})

    def test_strict_cutoff_on_the_same_mcp_and_virtual_file_projection(self) -> None:
        before = datetime(2026, 6, 1)
        earlier = before - timedelta(seconds=1)
        later = before + timedelta(seconds=1)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "ghost.db"
            store = MemoryStore(PersonaConfig(user_name="Jesse", companion_name="Spamuel"), checkpoint=path)
            batch = store.begin_batch("import", embed=False)
            old = batch.create(Feature(feature_type=FeatureType.Dialogue, content="old answer", timestamp_creation=earlier))
            replaced = batch.create(Feature(feature_type=FeatureType.Dialogue, content="superseded", timestamp_creation=earlier))
            store.commit(batch)
            batch = store.begin_batch("more-imports", embed=False)
            current = batch.create(Feature(feature_type=FeatureType.Dialogue, content="current", timestamp_creation=earlier,
                                           supersedes_id=replaced.id))
            hidden = batch.create(Feature(feature_type=FeatureType.Dialogue, content="hidden future",
                                          timestamp_creation=later, supersedes_id=old.id))
            summary = batch.create(GraphNode(name="First summary", content="hidden future quoted by summary",
                labels=[], source_memory_id=hidden.id, concept_id=0, timestamp_creation=earlier))
            batch.create(GraphNode(name="Second summary", content="hidden future quoted indirectly",
                labels=[], source_memory_id=summary.id, concept_id=0, timestamp_creation=earlier))
            question = batch.create(Feature(feature_type=FeatureType.Dialogue, content="cutoff", timestamp_creation=before))
            batch.create(Feature(feature_type=FeatureType.Dialogue, content="hidden tie",
                                 timestamp_creation=before.replace(tzinfo=timezone.utc)))
            batch.create(Feature(feature_type=FeatureType.Dialogue, content="hidden reality",
                                 timestamp_creation=earlier, scope=RecordScope(reality_id=old.id)))
            undated = batch.create(Feature(feature_type=FeatureType.Dialogue, content="hidden undated"))
            revised = batch.create(Feature(feature_type=FeatureType.Dialogue, content="hidden revision", timestamp_creation=earlier))
            store.commit(batch)
            store.accept_import()
            with closing(sqlite3.connect(path)) as db, db:
                db.execute("UPDATE knoxels SET revision=revision+1 WHERE id=?", (revised.id,))
                db.execute("UPDATE knoxels SET payload=json_remove(payload,'$.data.timestamp_creation') WHERE id=?",
                           (undated.id,))
            view = HistoricalView.open(path, StudyCase(key=str(question.id)), StudyAgent.History)
            self.assertEqual(set(view.snapshot.all_knoxels), {old.id, current.id})
            self.assertFalse(view.visible(question.id))
            environment = view.environment()
            tools = GuestReads(environment)
            self.assertFalse(tools.ghost_search("hidden"))
            self.assertIn("old answer", tools.ghost_get(old.id))
            self.assertNotIn("hidden", environment.read_text("ghost/index.yaml"))
            self.assertIn("old answer", environment.read_text(f"ghost/knoxels/{old.id}.yaml"))
            with self.assertRaises(PermissionError):
                environment.write_text(f"ghost/knoxels/{old.id}.yaml", "overwritten")
            for key in (hidden.id, replaced.id, question.id, summary.id):
                self.assertIn("unavailable", tools.ghost_get(key))
                for directory_name in ("history", "knoxels"):
                    with self.assertRaises(FileNotFoundError):
                        environment.read_text(f"ghost/{directory_name}/{key}.yaml")
            # The session is detached. An unexplained change to the original
            # question invalidates a new cutoff without changing an open view.
            with closing(sqlite3.connect(path)) as db, db:
                db.execute("UPDATE knoxels SET revision=revision+1 WHERE id=?", (question.id,))
            changed = HistoricalView.open(path, StudyCase(key=str(question.id)), StudyAgent.History)
            self.assertIsNone(changed.cutoff.before)
            self.assertFalse(changed.snapshot.all_knoxels)
            self.assertNotEqual(view.digest, changed.digest)
            self.assertIn("old answer", tools.ghost_get(old.id))

    def test_broadcast_cannot_bypass_the_cutoff_or_hidden_reference(self) -> None:
        before = datetime(2026, 6, 1, tzinfo=timezone.utc)
        granted = {1}
        turn = GwtTurnRecord(tick_id=7, timestamp=before - timedelta(seconds=1), knoxel_ids=[1])
        self.assertTrue(visible_turn(turn, before, granted))
        turn.decision_id = 2
        self.assertFalse(visible_turn(turn, before, granted))
        turn.decision_id = None
        turn.timestamp = before
        self.assertFalse(visible_turn(turn, before, granted))
        self.assertFalse(visible_turn(GwtTurnRecord(tick_id=1, knoxel_ids=[1]), before, granted))

    def test_simulation_participants_never_open_character_memory(self) -> None:
        for agent in (StudyAgent.Actor, StudyAgent.Draft, StudyAgent.Stage):
            view = HistoricalView.open(Path("not-a-character.db"), StudyCase(key="test"), agent)
            self.assertFalse(view.visible(1))
            self.assertIsNone(view.cutoff.before)
            self.assertFalse(view.snapshot.gwt_turns)
            self.assertIn("Packet evidence only", view.summary)


class GuestServiceTests(unittest.IsolatedAsyncioTestCase):
    async def test_stream_is_left_for_the_sdk_and_unpriced_post_keeps_its_reservation(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "stream.db"
            budget = StudyPostBudget(path, "guest", 1, time.time() + 60,
                StudyMoneyLimit(maximum_usd=1, quoted_maximum_usd_per_post=0.1))
            meter = Meter(budget)
            request = httpx.Request("POST", "https://example.test/chat/completions", content=b'{"stream":true}')
            response = httpx.Response(200, request=request, stream=httpx.ByteStream(b"data: [DONE]\n\n"))
            response.headers["content-type"] = "text/event-stream; charset=utf-8"
            await meter.request(request)
            await meter.response(response)
            self.assertFalse(response.is_stream_consumed)
            self.assertEqual(await response.aread(), b"data: [DONE]\n\n")
            with closing(sqlite3.connect(path)) as db:
                status = db.execute("SELECT status FROM compiler_study_charges").fetchone()
            self.assertEqual(status, ("unknown",))
            with self.assertRaises(TimeoutError):
                await meter.request(request)

    async def test_unparseable_provider_response_is_retryable_and_charge_is_unknown(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "budget.db"
            budget = StudyPostBudget(path, "guest", 2, time.time() + 60,
                StudyMoneyLimit(maximum_usd=1, quoted_maximum_usd_per_post=0.1))
            meter = Meter(budget)
            request = httpx.Request("POST", "https://example.test/chat/completions", content=b"{}")
            await meter.request(request)
            with self.assertRaises(httpx.RemoteProtocolError):
                await meter.response(httpx.Response(200, request=request, content=b"\n\n truncated"))
            with closing(sqlite3.connect(path)) as db:
                status = db.execute("SELECT status FROM compiler_study_charges").fetchone()
            self.assertEqual(status, ("unknown",))

    async def test_traversal_stays_on_the_filtered_graph(self) -> None:
        first = GraphNode(id=1, name="A", content="A", labels=[], source_memory_id=2, concept_id=0)
        next_node = GraphNode(id=2, name="B", content="B", labels=[], source_memory_id=1, concept_id=0)
        edge = GraphEdge(id=3, content="AB", source_id=1, target_id=2, label="knows", fact_text="A knows B",
                         source_memory_id=12730)
        hidden_target = GraphEdge(id=4, content="AC", source_id=1, target_id=12730, label="knows",
                                  fact_text="inaccessible endpoint", source_memory_id=1)
        records = {row.id: row for row in (first, next_node, edge, hidden_target)}
        environment = MemoryBashEnvironment(records, {}, "read")  # pm-lint: allow PM005 -- isolated knoxel ID index with no workspace turns
        reads = GuestReads(environment)
        sources = reads.ghost_sources(3)
        self.assertIn("Source 2", sources)
        self.assertNotIn("12730", sources)
        neighbors = reads.ghost_neighbors(1)
        self.assertIn("A knows B", neighbors)
        self.assertNotIn("inaccessible endpoint", neighbors)
        self.assertNotIn("A knows B", reads.ghost_neighbors(1, "incoming"))
        async with Client(build_guest_mcp(environment)) as client:
            names = {tool.name for tool in await client.list_tools()}
            self.assertEqual(names, {"ghost_get", "ghost_sources", "ghost_neighbors", "ghost_gwt", "ghost_search"})
            for name in ("ghost_get", "ghost_sources", "ghost_neighbors", "ghost_gwt"):
                key = "tick_id" if name == "ghost_gwt" else "knoxel_id"
                result = await client.call_tool(name, {key: 12730})  # pm-lint: allow PM005 -- FastMCP named request parameters
                self.assertFalse(result.is_error)
                self.assertIn("unavailable", str(result.content))

    async def test_shared_budget_charges_each_post_and_rejects_retry_after_exhaustion(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "budget.db"
            budget = StudyPostBudget(path, "guest", 1, time.time() + 60,
                    StudyMoneyLimit(maximum_usd=1, quoted_maximum_usd_per_post=0.1))
            meter = Meter(budget)
            request = httpx.Request("POST", "https://example.test/chat/completions", content=b"{}")
            await meter.request(request)
            body = b'{"usage":{"cost":0.001, "total_tokens":13}}'
            await meter.response(httpx.Response(200, request=request, content=body))
            self.assertEqual(meter.posts[0].tokens, 13)
            with self.assertRaises(TimeoutError):
                await meter.request(request)
            self.assertEqual(len(meter.posts), 1)
            with closing(sqlite3.connect(path)) as db:
                row = db.execute("SELECT status,reported_usd FROM compiler_study_charges").fetchone()
            self.assertEqual(row, ("settled", 0.001))
