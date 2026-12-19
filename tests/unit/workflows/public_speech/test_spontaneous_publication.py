"""Exercise the final publication lock with independently selected main replies."""

import unittest

from pm.memory.store import MemoryStore
from pm.records.base import Provenance
from pm.records.cycle_state import PersonaConfig
from pm.records.enums import ActionType, EntityClass, FeatureType, InterlocusType, SourceKind
from pm.records.memory_records import ActionSchemaRecord, Entity, Feature
from workflows.public_speech.public_context import PublicContext
from workflows.public_speech.publication import acknowledge_reply, commit_public_reply


LINE = "My feet are wet. That's all I'll say about that."


class SpontaneousPublicationTests(unittest.TestCase):
    """Keep distinct turns while resolving duplicate speech across stimulus groups."""

    def setUp(self) -> None:
        self.store = MemoryStore(PersonaConfig(user_name="Jesse", companion_name="Spamuel"))
        self.jesse = self.store.store_knoxel(Entity(content="Jesse", aliases=[], entity_class=EntityClass.Human)).id
        self.frank = self.store.store_knoxel(Entity(content="Frank", aliases=[], entity_class=EntityClass.Human)).id
        self.store.accept_import()
        self.context = PublicContext(companion_name="Spamuel", user_name="Jesse", state_tick=1)
        self.actions = self.select_actions("selection")

    def select_actions(self, name: str) -> list[int]:
        """Store two pending replies before either one is drafted."""
        batch = self.store.begin_batch(name, new_tick=True, embed=False)
        ids: list[int] = []
        for purpose in ("Acknowledge the walk.", "Say what the shoreline feels like."):
            record = batch.create(ActionSchemaRecord(
                content=purpose, action_type=ActionType.Reply,
                metadata={"dispatch_status": "pending", "self_origin": True},  # pm-lint: allow PM005 -- persisted action metadata
            ))
            ids.append(record.id)
        self.store.commit(batch)
        return ids

    def speak(self, action_id: int, recipient: int, text: str = LINE) -> int | None:
        """Publish directly through the real store and utterance transaction."""
        return commit_public_reply(self.store, text, "", commit_id=f"reply-{action_id}",
                                   action_id=action_id, addressee_entity_id=recipient, context=self.context)

    def test_same_cycle_retires_second_action_even_before_acknowledgement(self) -> None:
        first, second = self.actions
        original = self.speak(first, self.jesse)
        self.assertIsNotNone(original)
        self.context.state_tick = 2
        self.assertIsNone(self.speak(second, self.jesse, LINE.replace("wet. ", "wet.\n")))
        cancelled = self.store.snapshot().get(second)
        self.assertEqual(cancelled.metadata["dispatch_status"], "cancelled")
        self.assertEqual(cancelled.metadata["recovery_outcome"], "already_answered")
        self.assertIsNone(self.speak(second, self.jesse))
        self.assertEqual([line.id for line in self.store.all_features], [original])

    def test_already_acknowledged_line_still_counts(self) -> None:
        first, second = self.actions
        original = self.speak(first, self.jesse)
        assert original is not None
        acknowledge_reply(self.store, original)
        self.assertIsNone(self.speak(second, self.jesse))

    def test_a_different_partner_or_later_cycle_can_hear_the_same_line(self) -> None:
        first, second = self.actions
        self.assertIsNotNone(self.speak(first, self.jesse))
        self.assertIsNotNone(self.speak(second, self.frank))
        later = self.select_actions("another-cycle")
        self.assertIsNotNone(self.speak(later[0], self.jesse))
        self.assertIsNotNone(self.speak(later[1], self.jesse, "The tide is coming in."))

    def test_a_new_partner_turn_allows_repetition_even_with_a_stale_frontier(self) -> None:
        first, second = self.actions
        self.assertIsNotNone(self.speak(first, self.jesse))
        self.store.store_knoxel(Feature(content="Say that again?", feature_type=FeatureType.Dialogue,
            interlocus=InterlocusType.Public, entity_id=self.jesse, causal=True,
            provenance=Provenance(source_kind=SourceKind.User, source_ref="Jesse")))
        self.assertIsNotNone(self.speak(second, self.jesse))

    def test_task_reply_has_its_own_authority(self) -> None:
        first, second = self.actions
        self.assertIsNotNone(self.speak(first, self.jesse))
        self.context.action_origin = "task_reply"
        self.assertIsNotNone(self.speak(second, self.jesse))

    def test_prior_task_reply_does_not_consume_a_volunteered_line(self) -> None:
        first, second = self.actions
        self.context.action_origin = "task_reply"
        self.assertIsNotNone(self.speak(first, self.jesse))
        self.context.action_origin = "main"
        self.assertIsNotNone(self.speak(second, self.jesse))

    def test_recovery_is_not_a_volunteered_line(self) -> None:
        first, second = self.actions
        recovered = commit_public_reply(self.store, LINE, "", commit_id="recovery", recovery="replayed",
                                        action_id=first, addressee_entity_id=self.jesse, context=self.context)
        self.assertIsNotNone(recovered)
        self.assertIsNotNone(self.speak(second, self.jesse))

    def test_new_frontier_keeps_both_replies(self) -> None:
        first, second = self.actions
        # A partner spoke after the first draft was frozen but before delivery.
        arrived = self.store.store_knoxel(Feature(content="Please repeat that.", feature_type=FeatureType.Dialogue,
            interlocus=InterlocusType.Public, entity_id=self.jesse, causal=True,
            provenance=Provenance(source_kind=SourceKind.User, source_ref="Jesse")))
        self.assertIsNotNone(self.speak(first, self.jesse))
        self.context.user_frontier = arrived.id
        self.assertIsNotNone(self.speak(second, self.jesse))
