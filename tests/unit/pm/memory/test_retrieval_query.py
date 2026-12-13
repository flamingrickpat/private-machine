"""Memory search when the model finds no terms in a valid request."""
import unittest

from pm.llm.config import EmbeddingConfig
from pm.memory.embeddings import EmbeddingService
from pm.memory.retrieval import RetrievalQueryRewrite, retrieve
from pm.memory.store import MemoryStore
from pm.records.cycle_state import PersonaConfig
from pm.records.enums import FeatureType
from pm.records.memory_records import Feature


class RetrievalQueryTests(unittest.IsolatedAsyncioTestCase):
    def test_blank_rewrite_uses_the_input_without_changing_the_evidence_policy(self) -> None:
        original = "Start chopping wood for a little shelter."
        for empty in ("", " \n\t"):
            result = RetrievalQueryRewrite(query=empty, evidence_use="event").for_input(original)
            self.assertEqual((result.query, result.status, result.evidence_use), (original, "original", "event"))
        usable = RetrievalQueryRewrite(query="wood for shelter")
        self.assertIs(usable.for_input(original), usable)

    async def test_genuinely_empty_query_keeps_recent_context_without_an_embedding_call(self) -> None:
        store = MemoryStore(PersonaConfig(user_name="Jesse", companion_name="Spamuel"))
        recent = store.store_knoxel(Feature(content="Rain started.", feature_type=FeatureType.WorldEvent))
        config = EmbeddingConfig(base_url="http://127.0.0.1:1/v1", model="stored-vectors", dimensions=2)
        embeddings = EmbeddingService(config, live_test=True)
        context = await retrieve(store.snapshot(), " ", embeddings)
        self.assertIn(recent.id, context.trace.selected_ids)
        self.assertEqual("empty_query", context.trace.semantic.reason)
        direct = await retrieve(store.snapshot(), "", embeddings, reserve_context=False)
        self.assertFalse(direct.matches)
        self.assertEqual(0, embeddings.client.request_count)
