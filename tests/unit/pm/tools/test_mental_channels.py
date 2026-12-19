"""Historical snapshots can omit fields introduced after the snapshot was saved."""

import unittest

from pm.tools.inspector.mental_channels import RecordedState, mental_channels


class RecordedMentalChannelsTest(unittest.TestCase):
    def test_persisted_zero_and_missing_channels_remain_distinct(self) -> None:
        channels = mental_channels()
        state = RecordedState.model_validate_json('{"state_core":{"valence":0}}')
        readings = state.values(channels)
        valence = next(i for i, channel in enumerate(channels) if channel.position == 150)
        self.assertEqual(readings[valence], 0)
        self.assertEqual(sum(reading is not None for reading in readings), 1)

    def test_relationship_identifier_is_metadata_for_its_recorded_value(self) -> None:
        channels = mental_channels()
        state = RecordedState.model_validate_json('{"state_relationship":{"entity_id":42,"trust":-0.25}}')
        trust = next(i for i, channel in enumerate(channels) if channel.position == 602)
        self.assertEqual(state.relationship_entity(), 42)
        self.assertEqual(state.values(channels)[trust], -.25)
        self.assertFalse(any(channel.axis == "entity_id" for channel in channels))
