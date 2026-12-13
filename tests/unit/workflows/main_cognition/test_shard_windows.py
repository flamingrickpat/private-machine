"""Workspace ownership across accepted main, inner and live action boundaries."""
import unittest

from pm.memory.store import MemoryStore
from pm.records.cycle_state import CycleState, PersonaConfig
from pm.records.global_workspace import GwtTurnRecord
from pm.records.workspace import GlobalWorkspace, SELF_SHARD, ShardKey
from workflows.main_cognition.action_request import prepare_request_workspace, request_shards


class ShardBoundaryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.store = MemoryStore(PersonaConfig(user_name="Jesse", companion_name="Spamuel"))

    def commit_cycle(self, *, inner: bool = False) -> int:
        batch = self.store.begin_batch(f"cycle-{len(self.store.states)}", new_tick=True, embed=False)
        turn = GwtTurnRecord(tick_id=batch.tick_id, slot_id="inner" if inner else "main")
        batch.set_gwt(turn, CycleState(tick_id=batch.tick_id))
        self.store.commit(batch)
        return turn.tick_id

    def test_lookup_obeys_the_grant_and_ignores_inner_cycles(self) -> None:
        first = self.commit_cycle(inner=True)
        self.assertIsNone(self.store.latest_main_state(self.store.snapshot()))
        accepted = self.commit_cycle()
        self.commit_cycle(inner=True)
        old = self.store.snapshot()
        latest = self.commit_cycle()
        now = self.store.snapshot()
        previous = self.store.latest_main_state(old)
        newest = self.store.latest_main_state(now)
        assert previous is not None and newest is not None
        self.assertEqual(accepted, previous.tick_id)
        self.assertEqual(latest, newest.tick_id)
        self.assertEqual(accepted, self.store.main_state_at(now, accepted).tick_id)
        for invisible in (first, latest):
            with self.assertRaisesRegex(ValueError, "visible main turn"):
                self.store.main_state_at(old, invisible)

    def test_missing_projection_does_not_fall_back_to_an_older_main(self) -> None:
        self.commit_cycle()
        missing = self.commit_cycle()
        view = self.store.snapshot()
        self.assertEqual(missing, self.store.states.pop().tick_id)
        with self.assertRaisesRegex(RuntimeError, f"tick {missing}.*no projected"):
            self.store.latest_main_state(view)

    def test_only_a_producer_opens_a_new_partner_or_workflow(self) -> None:
        workspace = GlobalWorkspace()
        partner = ShardKey(kind="entity", ref="3")
        body = ShardKey(kind="workflow", ref="minecraft")
        labels = {SELF_SHARD: "self", partner: "Jesse", body: "minecraft"}
        with self.assertRaisesRegex(KeyError, "missing workspace shard.*entity"):
            request_shards(workspace, body, partner, labels)  # pm-lint: allow PM005 -- labels keyed by ShardKey
        prepared = prepare_request_workspace(workspace, body, partner)
        self.assertFalse(workspace.has_shard(partner))
        self.assertFalse(workspace.has_shard(body))
        prepared.shard(partner).tail_ids = [22, 23]
        action = request_shards(prepared, body, partner, labels, hidden=[22])  # pm-lint: allow PM005 -- labels keyed by ShardKey
        self.assertEqual(["self", "Jesse", "minecraft"], [entry.name for entry in action])
        self.assertEqual([22, 23], prepared.shard(partner).tail_ids)
        prepared.shard(partner).tail_ids.clear()
        self.assertEqual([23], action[1].shard.tail_ids)
