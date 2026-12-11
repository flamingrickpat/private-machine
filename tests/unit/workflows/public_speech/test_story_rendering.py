"""Direct checks for the Story writer's chronological transcript contract."""
from datetime import datetime
import unittest

from pm.context_render.turns import Role
from workflows.public_speech.public_context import DialogueTurn
from workflows.public_speech.story_rendering import ArtifactLine, dialogue_lines, render_interleaved_story


class InterleavedRenderingTests(unittest.TestCase):
    def test_features_and_speech_switch_roles_only_at_their_place_in_time(self) -> None:
        dialogue = dialogue_lines([
            DialogueTurn(speaker="Jesse", text="my sink is judging me", timestamp="2026-05-21T20:01:00", knoxel_id=2),
            DialogueTurn(speaker="Spamuel", text="then you owe it a dish", timestamp="2026-05-21T20:02:00", knoxel_id=3),
            DialogueTurn(speaker="Alex", text="whose turn?", timestamp="2026-05-22T09:00:00", knoxel_id=5),
        ])
        artifacts = [ArtifactLine(datetime(2026, 5, 21, 20, 0), 1, "history", "The match started."),
                     ArtifactLine(datetime(2026, 5, 21, 20, 3), 4, "main_guidance", "Spamuel feels pleased.")]
        turns = render_interleaved_story(system_text="You are a story writer.", opening_text="Stable card.",
            dialogue=dialogue, artifacts=artifacts, directive_text="Speak as Spamuel.")
        self.assertEqual([(t.role, t.content.text) for t in turns], [
            (Role.System, "You are a story writer."), (Role.User, "Stable card."),
            (Role.User, "*(21 May 2026)*\nThe match started."),
            (Role.Assistant, 'Jesse says: "my sink is judging me"\nSpamuel says: "then you owe it a dish"'),
            (Role.User, "Spamuel feels pleased.\n*(22 May 2026)*"), (Role.Assistant, 'Alex says: "whose turn?"'),
            (Role.User, "Speak as Spamuel.")])

    def test_thoughts_cannot_enter_transcript_even_when_attributed(self) -> None:
        with self.assertRaisesRegex(ValueError, 'actual speech'):
            dialogue_lines([DialogueTurn(speaker="Spamuel", text="I like cats", kind="thought")])

    def test_private_only_scene_and_required_final_user_direction(self) -> None:
        turns = render_interleaved_story(system_text="Writer", opening_text="Character", dialogue=[],
            artifacts=[ArtifactLine(None, 1, "inner", "Peaceful.")], directive_text="Speak.")
        self.assertEqual([(t.role, t.content.text) for t in turns], [(Role.System, "Writer"), (Role.User, "Character"),
                         (Role.User, "Peaceful.\nSpeak.")])
        with self.assertRaisesRegex(ValueError, 'direction'):
            render_interleaved_story(system_text="Writer", opening_text="Character", dialogue=[], artifacts=[], directive_text=" ")
