"""Exercise binder rendering and transport encoding on frozen cycle inputs."""

import unittest

from pm.context_render.story import RecordView
from pm.context_render.turns import Media
from pm.llm.multimodal import encode_messages
from pm.records.cycle_records import BroadcastRef
from pm.records.media import image_from_bytes
from pm.records.situational_model import SituationalItem
from tests.unit.pm.llm.test_multimodal import png
from workflows.main_cognition.cycle_work import CycleRequest, CycleWork
from workflows.main_cognition.phases.structure_binder import BinderInput
from workflows.main_cognition.schemas import Stimulus


class BinderMediaTests(unittest.TestCase):
    def test_body_episode_images_survive_independent_member_selection_and_replay(self) -> None:
        images = tuple(image_from_bytes(png(index)) for index in range(4))
        episode = "Arrived near water. " + " ".join(image.tag for image in images[:3])
        work = CycleWork(request=CycleRequest(run_id="binder-member", images=images))
        for key, text in ((7, images[0].tag), (8, episode)):
            work.records[key] = RecordView(record_id=key, kind="BodyEpisodeKnoxel", content=text)
            work.state.csm.items[key] = SituationalItem(record_id=key, activation=0.8)

        request = BinderInput.from_cycle(work, [7, 8])
        replay = BinderInput.model_validate_json(request.model_dump_json())
        self.assertEqual(replay.images, images[:3])
        # Fitting can omit M1, even when it references the first picture in M2.
        member = next(row for row in replay.snapshot().candidates if row.key == "M2")
        encode_messages([member.turn])
        attached = [part.name for part in member.turn.content.parts if isinstance(part, Media)]
        self.assertEqual(attached, [image.id for image in images[:3]])

    def test_frame_stimulus_and_broadcast_do_not_send_unresolved_tags(self) -> None:
        image = image_from_bytes(png(5), alt_text="Shallow water")
        work = CycleWork(request=CycleRequest(run_id="binder-context", character_card=image.tag,
            stimuli=[Stimulus(knoxel_id=7)], images=(image,)))
        work.records[7] = RecordView(record_id=7, kind="Feature", content=image.tag)
        work.state.broadcasts.append(BroadcastRef(summary="Earlier [image:uncaptured]"))
        snapshot = BinderInput.from_cycle(work, []).snapshot()
        turns = [candidate.turn for candidate in snapshot.candidates]
        encode_messages(turns)
        self.assertIn("[image: Shallow water]", turns[0].content.text)
        self.assertIn("[image: unavailable]", turns[-1].content.text)
        self.assertTrue(any(isinstance(part, Media) for part in turns[2].content.parts))
