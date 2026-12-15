"""Structural checks on the shipped corpus and deterministic clustering geometry."""
from __future__ import annotations

import unittest

from pm.memory.echo_calibration import EchoCorpus, corpus_bytes
from pm.memory.semantic_clusters import semantic_clusters


class SimilarityCorpusTests(unittest.TestCase):
    def test_all_calibration_lines_participate_in_same_speaker_comparisons(self) -> None:
        corpus = EchoCorpus.model_validate_json(corpus_bytes())
        self.assertEqual(len(corpus.sources), len({source.run for source in corpus.sources}))
        unique: set[str] = set()
        for source in corpus.sources:
            with self.subTest(source=source.run):
                turns = {turn.id: turn for turn in source.turns}
                self.assertEqual(len(turns), len(source.turns))
                referenced: set[int] = set()
                seen: set[tuple[int, int]] = set()
                for pair in source.pairs:
                    earlier, current = turns[pair.earlier_id], turns[pair.current_id]
                    self.assertLess(earlier.id, current.id)
                    self.assertEqual(earlier.speaker, current.speaker)
                    self.assertNotIn((earlier.id, current.id), seen)
                    seen.add((earlier.id, current.id))
                    referenced.update((earlier.id, current.id))
                self.assertEqual(referenced, set(turns))
                for turn in source.turns:
                    self.assertTrue(turn.text.strip())
                    self.assertNotIn(turn.text, unique)
                    unique.add(turn.text)
        self.assertGreaterEqual(len(unique), 4000)
        self.assertEqual({pair.echo for source in corpus.sources for pair in source.pairs}, {True, False})

    def test_group_order_is_retrieval_order_even_when_input_norms_differ(self) -> None:
        self.assertEqual(semantic_clusters({}), [])
        self.assertEqual(semantic_clusters({10: [1.0], 11: [1.0]}), [[10, 11]])
        self.assertEqual(semantic_clusters({10: [1.0, 0.0], 11: [0.0, 1.0]}), [[10], [11]])
        groups = semantic_clusters({103: [0.0, 2.0], 97: [1.0, 0.0], 45: [0.0, 1.0], 5: [1.0, 0.01]})
        self.assertEqual(groups, [[103, 45], [97, 5]])

    def test_distinct_top_matches_do_not_disappear_behind_one_outlier(self) -> None:
        groups = semantic_clusters({
            "current": [1.0, 0.0], "match": [0.7, 0.7], "nearby": [1.0, 0.02],
            "similar": [0.71, 0.69], "another": [0.71, 0.71], "outlier": [-1.0, 0.0],
        }, compare_leaders=True)
        self.assertEqual(groups[0][0], "current")
        self.assertEqual(groups[1][0], "match")
