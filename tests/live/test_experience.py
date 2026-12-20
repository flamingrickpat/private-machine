"""Verify the experience phase with real model calls and independent private groups."""
import unittest

from pm import dummy_data
from pm.context_render.compiler_trace import TraceStore
from pm.records.cycle_records import StimulusGroup
from pm.records.enums import FeatureType
from pm.records.workspace import SELF_SHARD, ShardKey
from workflows.main_cognition import dummy_data as cognition_data
from workflows.main_cognition.phases.experience import EXPERIENCE_TASK, ExperienceInput, run
from workflows.main_cognition.schemas import Stimulus


class ExperienceTests(unittest.TestCase):
    def test_only_compact_answers_enter_the_correct_shards(self) -> None:
        context = dummy_data.context("experience")
        work = cognition_data.work()
        jesse = work.state.stimulus_groups[0].key
        other = ShardKey(kind="entity", ref="7")
        work.request.entity_names[7] = "Mara"
        message = dummy_data.feature(8, "Mara", FeatureType.Dialogue, "privateMara")
        work.records[8] = work.request.records[8] = message
        work.request.stimuli.append(Stimulus(knoxel_id=8, source="user_input", text=message.content, entity_id=7))
        work.state.stimulus_groups.append(StimulusGroup(key=other, stimulus_ids=[8]))
        work.state.workspace.ensure_shard(other)

        result = run(context, work)
        store = TraceStore(context.kernel_data / "trace.sqlite", read_only=True)
        print(f"Experience evidence at {store.path}", flush=True)
        groups: set[ShardKey] = set()
        for listing in store.builds(EXPERIENCE_TASK.prompt_id):
            root = store.load(listing.build_id)
            if root.continuation is not None:
                continue
            request = ExperienceInput.model_validate_json(store.read_input(listing.build_id))
            groups.add(request.group)
            rendered = "\n".join(turn.content.text for turn in request.turns)
            if request.group == jesse:
                self.assertNotIn(message.content, rendered)
            if request.group == other:
                self.assertNotIn(work.records[6].content, rendered)
            attempts = store.chain_attempts(listing.build_id)
            original, compact = [attempt for attempt in attempts if attempt.status == "accepted"]
            self.assertIsNotNone(original.response)
            assert compact.response is not None
            accepted = result.experience
            if request.group != SELF_SHARD:
                accepted = next(item for item in result.experience.groups if item.key == request.group)
            self.assertEqual(accepted.original_text, original.response)
            self.assertEqual(accepted.text, compact.response.strip())
            self.assertEqual(result.records[accepted.record_id].content, accepted.text)
            self.assertIn(accepted.record_id, result.state.workspace.self_shard.tail_ids)
        self.assertEqual(groups, {SELF_SHARD, jesse, other})
        latest = cognition_data.latest_experience(store.path)
        self.assertEqual(latest.group, SELF_SHARD)
        self.assertEqual(latest.invocation_id, context.run_id)
