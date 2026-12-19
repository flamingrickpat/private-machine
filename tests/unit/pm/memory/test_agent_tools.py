"""Exercise actual read grants, MCP transport, caches, and revision guards."""
import asyncio
from dataclasses import replace
from datetime import datetime
import gc
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Event, Timer
import unittest
import weakref

from fastmcp import Client

from pm.utils.operating_system import OperatingSystem
from pm.host.mcp_listeners import serve_services
from pm.llm.config import EmbeddingConfig
from pm.memory.agent_tools import MemoryReadSession, MemoryRefreshScope, MemoryToolConfig, MemoryView
from pm.memory.embeddings import EmbeddingService
from pm.memory.snapshot import GhostCancelled, GhostConflict
from pm.memory.store import MemoryStore
from pm.memory.store_tools import build_mcp
from pm.memory.bash_view import MemoryBashEnvironment
from pm.records.base import RecordScope
from pm.records.cycle_state import PersonaConfig
from pm.records.enums import ClusterType, FeatureType, FrameEnum
from pm.records.graph_records import ConceptNode, GraphEdge, GraphNode
from pm.records.memory_records import Feature, MemoryClusterRecord, new_feature


class MemoryAgentToolTests(unittest.TestCase):
    def setUp(self):
        self.store = MemoryStore(PersonaConfig(user_name="Jesse", companion_name="Spamuel"))
        self.cancel = Event()

    def say(self, text):
        return new_feature(self.store, text, FeatureType.Dialogue, source="Jesse")

    def config(self, **kwargs):
        view = MemoryView(frozenset(self.store.revisions), frozenset({(-1, "in_world")}))
        return MemoryToolConfig(self.store, view, cancel=self.cancel, **kwargs)

    def test_record_pages_use_central_rendering_without_mutating_stored_metadata(self) -> None:
        source = new_feature(self.store, "The original observation remains readable.", FeatureType.Dialogue,
                             source="Jesse", metadata={"generation_source_revisions": {str(key): 1 for key in range(1000)}})
        with MemoryReadSession(self.config()) as memory:
            page = memory.get(source.id)
        self.assertIn(source.content, page)
        self.assertIn(f"Source {source.id} |", page)
        self.assertNotIn("generation_source_revisions", page)
        self.assertEqual(len(self.store.get_knoxel_by_id(source.id).metadata["generation_source_revisions"]), 1000)

    def graph(self):
        source = self.say("Jesse accepts any available timber for the small shelter.")
        concept = self.store.store_knoxel(ConceptNode(content="", description="Construction material"))
        nodes = [self.store.store_knoxel(GraphNode(content="", name=name, labels=["Material"],
                                                  source_memory_id=source.id, concept_id=concept.id))
                 for name in ("timber", "shelter")]
        edge = self.store.store_knoxel(GraphEdge(content="", source_id=nodes[0].id, target_id=nodes[1].id,
            label="acceptable_for", fact_text="Any timber is acceptable for the shelter.", source_memory_id=source.id,
            invalid_at=datetime(2026, 10, 13)))
        return source, concept, nodes, edge

    def test_shared_factory_disabled_and_enabled_over_real_mcp(self):
        source = self.say("A copper lantern marks the return route.")
        environment = MemoryBashEnvironment(self.store.snapshot().all_knoxels, {}, "read")
        names = {tool.name for tool in asyncio.run(build_mcp(environment).list_tools())}
        self.assertEqual(names, {"ghost_get", "ghost_search", "ghost_gwt"})
        with MemoryReadSession(self.config()) as memory:
            before = self.store.state_dict()
            async def exercise(descriptors):
                async with Client(descriptors["scoped"]["url"]) as client:
                    names = {tool.name for tool in await client.list_tools()}
                    self.assertIn("memory_search", names)
                    self.assertNotIn("memory_neighbors", names)
                    result = await client.call_tool("memory_search", {"query": "copper lantern"})
                    self.assertIn(f"Source {source.id} |", result.data)
                    page = await client.call_tool("memory_get", {"record_id": source.id})
                    self.assertIn(source.content, json.dumps(page.data))
            with serve_services({"scoped": build_mcp(environment, memory=memory)}) as descriptors:
                asyncio.run(exercise(descriptors))
            self.assertEqual(self.store.state_dict(), before)

    def test_graph_fields_sources_direction_and_pages(self):
        source, concept, nodes, edge = self.graph()
        with MemoryReadSession(self.config(lexical=False, graph=True)) as memory:
            result = asyncio.run(memory.search("timber", limit=4))
            self.assertIn(f"Source {edge.id} |", result)
            self.assertIn(f"Source {nodes[0].id} |", result)
            self.assertNotIn(f"Source {source.id} |", result)
            outgoing = memory.neighbors(nodes[0].id, "outgoing")
            self.assertIn(f"Source {edge.id}: {nodes[0].id} --{edge.label}--> {nodes[1].id}", outgoing)
            self.assertIn(edge.fact_text, outgoing)
            self.assertNotIn(edge.label, memory.neighbors(nodes[0].id, "incoming"))
            self.assertIn(f"Source {source.id} (", memory.sources(edge.id))
            self.assertIn("offset=1", memory.sources(edge.id, limit=1))
            self.assertIn("offset=30", memory.get(source.id, length=30))
            # TODO: Check how the model learns that a returned relation expired before it acted.

    def test_hidden_source_and_endpoint_cannot_leak_through_any_tool(self):
        source, concept, nodes, edge = self.graph()
        nested = self.store.store_knoxel(MemoryClusterRecord(content="Secret timber summary", level=2,
            cluster_type=ClusterType.Topical, included_event_ids=str(source.id)))
        outer = self.store.store_knoxel(MemoryClusterRecord(content="Secret nested timber", level=3,
            cluster_type=ClusterType.Topical, included_cluster_ids=str(nested.id)))
        config = self.config(graph=True)
        config = replace(config, view=replace(config.view, record_ids=config.view.record_ids - {source.id}))
        with MemoryReadSession(config) as memory:
            self.assertNotIn(edge.id, memory.records)
            self.assertNotIn(nodes[0].id, memory.records)
            self.assertNotIn(nested.id, memory.records)
            self.assertNotIn(outer.id, memory.records)
            for key in (source.id, edge.id, outer.id, 999999):
                with self.assertRaisesRegex(ValueError, "unavailable"):
                    memory.get(key)
            self.assertIn("No matching sources.", asyncio.run(memory.search("Secret")))
        config = self.config(graph=True)
        config = replace(config, view=replace(config.view, record_ids=config.view.record_ids - {nodes[1].id}))
        with MemoryReadSession(config) as memory:
            self.assertNotIn(edge.label, memory.neighbors(nodes[0].id))
            self.assertNotIn("acceptable_for", json.dumps(memory.view()))

    def test_scope_frontier_categories_entities_and_time_apply_before_reads(self):
        visible = self.say("The allowed timber report.")
        self.store.store_knoxel(Feature(content="Hidden meta report", feature_type=FeatureType.Dialogue,
                                      scope=RecordScope(frame=FrameEnum.Meta)))
        config = self.config()
        config = replace(config, view=replace(config.view, frontier=(visible.tick_id, visible.sub_tick_id),
            categories=frozenset({"utterance"}), entity_ids=frozenset({visible.entity_id}),
            start=visible.timestamp_world_begin))
        with MemoryReadSession(config) as memory:
            self.assertEqual(set(memory.records), {visible.id})

    def test_graph_required_ids_do_not_use_optional_zero_sentinel(self):
        source, concept, nodes, edge = self.graph()
        invalid = self.store.store_knoxel(GraphEdge(content="Hidden endpoint claim", source_id=0,
            target_id=nodes[1].id, source_memory_id=source.id, label="missing", fact_text="An undefined endpoint claim."))
        with MemoryReadSession(self.config(graph=True)) as memory:
            self.assertNotIn(invalid.id, memory.records)
            self.assertIn("No matching sources.", asyncio.run(memory.search("undefined")))

    def test_direct_lexical_search_retains_short_specific_names(self):
        oak = self.say("Use oak for the shelter.")
        tea = self.say("I prefer mint tea.")
        with MemoryReadSession(self.config()) as memory:
            oak_results = asyncio.run(memory.search("oak"))
            self.assertIn(f"Source {oak.id} |", oak_results)
            self.assertNotIn(f"Source {tea.id} |", oak_results)
            tea_results = asyncio.run(memory.search("tea"))
            self.assertIn(f"Source {tea.id} |", tea_results)
            self.assertNotIn(f"Source {oak.id} |", tea_results)

    def test_snapshot_refresh_and_guard_only_inspected_dependencies(self):
        source = self.say("Any wood is acceptable.")
        config = self.config()
        config = replace(config, refresh_scope=MemoryRefreshScope.AcceptedInWorld)
        with MemoryReadSession(config) as memory:
            identity = memory.snapshot_id
            memory.get(source.id)
            self.say("An unrelated new record.")
            with memory.guard():
                pass
            batch = self.store.begin_batch("correction")
            record = batch.view().get(source.id).copy_for_edit()
            record.content = "Use oak for this task."
            successor = batch.replace(record)
            self.store.commit(batch)
            self.assertIn("Any wood", json.dumps(memory.get(source.id)))
            with self.assertRaises(GhostConflict):
                with memory.guard():
                    self.fail("A stale source reached the commit.")
            memory.refresh()
            self.assertNotEqual(identity, memory.snapshot_id)
            self.assertEqual(memory.accessed, {})
            self.assertIn("Use oak", json.dumps(memory.get(successor.id)))
            with memory.guard():
                pass

    def test_reading_a_summary_guards_its_original_source(self):
        source = self.say("Any timber is fine.")
        summary = self.store.store_knoxel(MemoryClusterRecord(content="Timber preference", level=2,
            cluster_type=ClusterType.Topical, included_event_ids=str(source.id)))
        with MemoryReadSession(self.config()) as memory:
            memory.get(summary.id)
            self.assertIn(source.id, memory.accessed)

    def test_cancel_and_close_revoke_all_tools_and_guards(self):
        source = self.say("Any wood is acceptable.")
        memory = MemoryReadSession(self.config(graph=True))
        self.cancel.set()
        for fn in (memory.view, lambda: memory.get(source.id), lambda: memory.sources(source.id),
                   lambda: memory.neighbors(source.id), lambda: asyncio.run(memory.search("wood"))):
            with self.assertRaises(GhostCancelled):
                fn()
        self.cancel.clear()
        memory.close()
        with self.assertRaises(GhostCancelled):
            memory.view()

    def test_registered_tools_do_not_keep_closed_sessions_or_their_store_alive(self):
        def register():
            store = MemoryStore(PersonaConfig(user_name="Jesse", companion_name="Spamuel"))
            source = new_feature(store, "A copper lantern marks the route.", FeatureType.Dialogue, source="Jesse")
            view = MemoryView(frozenset(store.revisions), frozenset({(-1, "in_world")}))
            with MemoryReadSession(MemoryToolConfig(store, view, graph=True)) as memory:
                server = memory.server()
                memory.get(source.id)
                references = [weakref.ref(value) for value in (memory, store, source, view)]
            return server, references

        server, references = register()
        gc.collect()
        self.assertTrue(all(reference() is None for reference in references))

        async def revoked():
            async with Client(server) as client:
                with self.assertRaisesRegex(Exception, "memory read session is closed"):
                    await client.call_tool("memory_view", {})
        asyncio.run(revoked())

    def test_retained_tools_revoke_reads_after_owner_cleanup(self):
        source = self.say("Any wood is acceptable.")
        config = replace(self.config(graph=True), refresh_scope=MemoryRefreshScope.AcceptedInWorld)
        memory = MemoryReadSession(config)
        server = memory.server()
        memory.close()
        memory.close()

        async def verify_revocation() -> None:
            async with Client(server) as client:
                for name, arguments in (("memory_view", {}), ("memory_get", {"record_id": source.id}),
                                        ("memory_sources", {"record_id": source.id}),
                                        ("memory_neighbors", {"record_id": source.id}),
                                        ("memory_refresh", {}), ("memory_search", {"query": "wood"})):
                    with self.subTest(tool=name), self.assertRaisesRegex(Exception, "memory read session is closed"):
                        await client.call_tool(name, arguments)

        asyncio.run(verify_revocation())

    def test_independent_grants_in_separate_client_process_and_listener_cleanup(self) -> None:
        first = self.say("Visible copper lantern.")
        hidden = self.say("Private granite marker.")
        config = self.config()
        config = replace(config, view=replace(config.view, record_ids=frozenset({first.id})))
        with MemoryReadSession(config) as memory:
            code = "import asyncio,json,sys; from fastmcp import Client\nasync def run():\n async with Client(sys.argv[1]) as c:\n  r=await c.call_tool('memory_search',{'query':'copper'}); print(json.dumps(r.data))\nasyncio.run(run())"
            with serve_services({"memory": memory.server()}) as descriptors:
                result = OperatingSystem.run_text(
                    [sys.executable, "-c", code, descriptors["memory"]["url"]],
                    capture_output=True,
                    check=True,
                    timeout_seconds=30
                )
                reply = json.loads(result.stdout)
                self.assertIn(f"Source {first.id} |", reply)
                self.assertNotIn(f"Source {hidden.id} |", reply)
                self.assertNotIn(hidden.id, memory.accessed)
            async def closed():
                async with Client(descriptors["memory"]["url"], timeout=1):
                    pass
            with self.assertRaises(Exception):
                asyncio.run(closed())

    def test_semantic_only_uses_stored_vectors_and_reports_missing_service(self):
        source = self.say("Any timber is acceptable.")
        with TemporaryDirectory() as directory:
            service = EmbeddingService(EmbeddingConfig(base_url="http://127.0.0.1:1/v1", model="cache-test",
                api_key="unused", dimensions=2, legacy_cache_dir=Path(directory) / "legacy",
                cache_dir=Path(directory) / "cache"), live_test=True)
            source.embedding = [1.0, 0.0]
            with MemoryReadSession(self.config(semantic=True, lexical=False, embeddings=service)) as memory:
                result = asyncio.run(memory.search(source.content))
                self.assertIn(f"Source {source.id} |", result)
                self.assertIn("Ranking: semantic.", result)
                self.assertEqual(service.client.request_count, 0)
            with MemoryReadSession(self.config(semantic=True, lexical=False)) as memory:
                result = asyncio.run(memory.search("timber"))
                self.assertIn("Ranking: lexical.", result)
                self.assertIn(f"Source {source.id} |", result)

    def test_view_limits_and_methods_reject_invalid_calls_without_side_effects(self):
        source = self.say("A timber report.")
        with MemoryReadSession(self.config()) as memory:
            for call in (lambda: memory.get(source.id, length=5000), lambda: memory.sources(source.id, limit=65),
                         lambda: asyncio.run(memory.search("timber", method="semantic")),
                         lambda: asyncio.run(memory.search("", limit=1)), memory.refresh):
                with self.assertRaises(ValueError):
                    call()

    def test_incomplete_semantic_coverage_keeps_every_record_visible(self):
        sources = [self.say(f"Archived material report {index}.") for index in range(80)]
        with TemporaryDirectory() as directory:
            service = EmbeddingService(EmbeddingConfig(base_url="http://127.0.0.1:1/v1", model="cache-test",
                api_key="unused", dimensions=2, legacy_cache_dir=Path(directory) / "legacy",
                cache_dir=Path(directory) / "cache"), live_test=True)
            for index, source in enumerate(sources):
                if index != 20:
                    source.embedding = [1.0, 0.0]
            with MemoryReadSession(self.config(semantic=True, embeddings=service)) as memory:
                result = asyncio.run(memory.search(sources[0].content))
                self.assertIn("Archived material", result)
                self.assertIn(sources[20].id, memory.records)
                self.assertIn("Archived material", json.dumps(memory.get(sources[20].id)))
                self.assertGreater(service.client.request_count, 0)

    def test_cancel_during_provider_retry_returns_no_search_result(self):
        self.say("A material report without a cached embedding.")
        with TemporaryDirectory() as directory:
            service = EmbeddingService(EmbeddingConfig(base_url="http://127.0.0.1:1/v1", model="cache-test",
                api_key="unused", dimensions=2, legacy_cache_dir=Path(directory) / "legacy",
                cache_dir=Path(directory) / "cache"))
            with MemoryReadSession(self.config(semantic=True, embeddings=service)) as memory:
                timer = Timer(0.3, self.cancel.set)
                timer.start()
                try:
                    with self.assertRaises(asyncio.CancelledError):
                        asyncio.run(memory.search("material"))
                    self.assertGreater(service.client.request_count, 0)
                    self.assertEqual(memory.accessed, {})
                finally:
                    timer.cancel()
                    timer.join()

    def test_actual_unavailable_provider_records_lexical_fallback(self):
        source = self.say("The timber report.")
        with TemporaryDirectory() as directory:
            service = EmbeddingService(EmbeddingConfig(base_url="http://127.0.0.1:1/v1", model="cache-test",
                api_key="unused", dimensions=2, legacy_cache_dir=Path(directory) / "legacy",
                cache_dir=Path(directory) / "cache"), live_test=True)
            with MemoryReadSession(self.config(semantic=True, embeddings=service)) as memory:
                result = asyncio.run(memory.search("timber"))
                self.assertIn(f"Source {source.id} |", result)
                self.assertGreater(service.client.request_count, 0)
                self.assertIn("Ranking: lexical.", result)

    def test_close_stops_pending_search_without_cancelling_its_parent(self):
        self.say("An uncached timber report.")
        with TemporaryDirectory() as directory:
            service = EmbeddingService(EmbeddingConfig(base_url="http://127.0.0.1:1/v1", model="cache-test",
                api_key="unused", dimensions=2, legacy_cache_dir=Path(directory) / "legacy",
                cache_dir=Path(directory) / "cache"))
            with MemoryReadSession(self.config(semantic=True, embeddings=service)) as memory:
                timer = Timer(0.3, memory.close)
                timer.start()
                try:
                    with self.assertRaises(GhostCancelled):
                        asyncio.run(memory.search("timber"))
                    self.assertFalse(self.cancel.is_set())
                    self.assertGreater(service.client.request_count, 0)
                finally:
                    timer.cancel()
                    timer.join()


if __name__ == "__main__":
    unittest.main()
