"""Event recall shares direct links only inside one filtered memory view."""
import unittest

from pm.memory.retrieval import RecallPolicy, RecallSources, candidate, evidence_sources, scoped_records
from pm.memory.snapshot import Snapshot
from pm.records.base import RecordBase
from pm.records.enums import FeatureType
from pm.records.lineage import RecordLineage
from pm.records.memory_records import DeclarativeFactRecord, Feature, SemanticRecord


def summary(key: int, parents: list[int]) -> Feature:
    return Feature(id=key, content="A summary of the harvest.", feature_type=FeatureType.WorldEvent,
        lineage=RecordLineage(episode_id="harvest", operation="summary", parent_record_ids=parents))


def harvest_view(source: int) -> Snapshot:
    original = Feature(id=1, content="Harvested wheat.", feature_type=FeatureType.WorldEvent)
    original.metadata["memory_kind"] = "executed_event"
    echo = Feature(id=2, content="I harvested wheat.", feature_type=FeatureType.Dialogue)
    records: dict[int, RecordBase] = {  # pm-lint: allow PM004 -- visible records by knoxel ID
        1: original, 2: echo, 3: summary(3, [4, source]), 4: summary(4, [3]), 5: summary(5, [3, 4]),
    }
    return Snapshot(records, {}, {key: 1 for key in records})  # pm-lint: allow PM005 -- snapshot records, turns and revisions keyed by ID


class EventSourceTests(unittest.TestCase):
    def test_shared_cycle_preserves_source_ids_for_each_root(self) -> None:
        view = harvest_view(1)
        scoped = scoped_records(view)
        RecallSources().filter(view, scoped, RecallPolicy(frozenset(), observer_entity_id=None, event_evidence=True))
        for root, expected in ((3, {1, 4}), (4, {1, 3}), (5, {1, 3, 4})):
            self.assertEqual(evidence_sources(view, scoped.records[root]), expected)
            self.assertEqual(candidate(view, root, scoped.records[root]).source_ids, sorted(expected))

    def test_event_filter_uses_only_current_grant_and_current_evidence(self) -> None:
        no_events: frozenset[int] = frozenset()
        no_records: set[int] = set()
        for source, current, expected in ((1, no_events, {1, 3, 4, 5}), (2, no_events, {1}), (1, frozenset({1}), no_records)):
            with self.subTest(source=source, current=current):
                view = harvest_view(source)
                scoped = scoped_records(view)
                recall = RecallSources()
                recall.filter(view, scoped, RecallPolicy(current, observer_entity_id=None, event_evidence=True))
                self.assertEqual(set(scoped.records), expected)
                self.assertEqual(recall.speech_only, {1, 2, 3, 4, 5} - expected - current)
                if current:
                    self.assertEqual(scoped.rejected[1], "current_event")

    def test_fact_citations_stop_before_the_whole_cluster_or_semantic_backpointer(self) -> None:
        view = harvest_view(1)
        # A summary linked to an observed event cannot validate a specific
        # occurrence whose only cited evidence is a companion utterance.
        fact = DeclarativeFactRecord(id=6, content="The harvest succeeded.", reason="A report.",
            category=["harvest"], importance=0.5, time_dependent=0.0, source_cluster_id=5,
            semantic_record_id=7, lineage=RecordLineage(episode_id="harvest", operation="claim", source_event_ids=[2]))
        claim = SemanticRecord(id=7, content="Wheat was harvested.", source_knoxel_ids=[6], supports_record_ids=[1])
        records = dict(view.all_knoxels)
        records[7] = claim
        history = Snapshot(records, {}, {key: 1 for key in range(1, 8)}, historical_records={6: fact})  # pm-lint: allow PM005 -- snapshot maps by record or turn ID
        scoped = scoped_records(history)
        RecallSources().filter(history, scoped, RecallPolicy(frozenset(), observer_entity_id=None, event_evidence=True))
        self.assertIn(5, scoped.records)
        self.assertEqual(scoped.rejected[7], "speech_only")
        self.assertEqual(candidate(history, 7, claim).source_ids, [2, 6])
