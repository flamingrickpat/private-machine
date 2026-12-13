"""Task reply context through the real store, Assistant host and prompt renderer.

These checks inspect conversation and source guards without executing a task
or asking a model to judge the result.
"""

from __future__ import annotations

import unittest
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

from pm.bus.bus import BusSystem
from pm.bus.envelopes import new_envelope
from pm.context_render.prompt import RenderSettings
from pm.host.application import Application
from pm.memory.bash_view import MemoryBashTarget
from pm.memory.snapshot import GhostConflict
from pm.paths import REPO_ROOT
from pm.records.base import RecordScope
from pm.records.enums import InterlocusType
from pm.records.memory_records import RealityRecord
from pm.records.workspace import ShardKey, WorkspaceItem, WorkspaceShard
from tests.unit.workflows.public_speech.test_situational_guidance import (
    NOW,
    make_store,
    say,
)
from workflows.dialogue_assistant.host import AssistantDialogue
from workflows.dialogue_assistant.rendering import (
    AssistantRenderInput,
    render_assistant_prompt,
)
from workflows.dialogue_assistant.schemas import AssistantRequest
from workflows.dialogue_assistant.steps import (
    load_prompts,
    review_conversation,
    tool_schemas,
)
from workflows.main_cognition.schemas import ActionRequest, RequestShard, Stimulus
from workflows.public_speech.public_context import build_public_context
from workflows.public_speech.publication import validate_public_context
from workflows.public_speech.task_receipts import TaskReceipt


class TaskHistoryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.store = make_store()
        self.host = AssistantDialogue(
            "speech_recovery",
            Application(BusSystem(), []),
            None,
            working_target=MemoryBashTarget(self.store, "read"),
            workflow=REPO_ROOT
            / "workflows/dialogue_assistant/dialogue_assistant.workflow.md",
            runtime_root=Path(self.enterContext(TemporaryDirectory())),
            ghost=self.store,
            tools_factory=None,
        )
        self.action = ActionRequest(
            action_origin="task_reply",
            partner_name="Jesse",
            partner_entity_id=self.store.get_entity_id("Jesse"),
            task_receipt=TaskReceipt(
                workflow_name="minecraft", state="running", admission_only=True
            ),
        )

    def prepare(self, current: int) -> AssistantRequest:
        self.action.stimuli = [Stimulus(knoxel_id=current)]
        envelope = new_envelope(
            "reply_recovery",
            "data",
            "action.request",
            "exchange",
            self.action.payload(),
            target="dialogue_assistant",
        )
        return AssistantRequest.model_validate(self.host.prepare_input([envelope]))

    def render(self, request: AssistantRequest) -> list[str]:
        settings = RenderSettings(
            context_window=32000, reserved_output_tokens=4096, input_fraction=0.8
        )
        prompt = render_assistant_prompt(
            AssistantRenderInput(request, load_prompts(), tool_schemas(request)),
            settings,
        )
        return [turn.content.text for turn in prompt.turns]

    def test_admission_with_empty_shards_recalls_the_object_and_guards_its_source(
        self,
    ) -> None:
        say(self.store, "Jesse", "What's beside you?")
        previous = say(self.store, "Spamuel", "A dead bush.\n\nSix blocks up.")
        current = say(self.store, "Jesse", "Go look at that thing.")
        self.action.shards = [
            RequestShard(
                name="Jesse",
                shard=WorkspaceShard(
                    key=ShardKey(kind="entity", ref=str(self.action.partner_entity_id))
                ),
            )
        ]
        request = self.prepare(current)
        wire = self.render(request)
        self.assertEqual(
            wire[1:3], ["What's beside you?", "A dead bush.\n\nSix blocks up."]
        )
        self.assertEqual(wire[-1], "Go look at that thing.")
        self.assertNotIn("first conversation", request.time)
        self.assertNotIn("(nothing yet)", wire[-2])
        self.assertEqual(
            [turn.text for turn in review_conversation(request)], [*wire[1:3], wire[-1]]
        )
        public = request.public_context
        assert public is not None
        self.assertEqual(public.stimulus_user_ids, [current])
        self.assertIn(previous, public.source_fingerprints)
        update = self.store.begin_batch("correct-utterance")
        changed = update.view().get(previous).copy_for_edit()
        changed.content = "I saw a cactus."
        update.replace(changed)
        self.store.commit(update)
        with self.assertRaises(GhostConflict):
            validate_public_context(self.store, public)

    def test_direct_status_keeps_distinct_repeated_words_in_world_order(self) -> None:
        say(self.store, "Jesse", "Where are you?")
        say(self.store, "Spamuel", "By the hill.", timestamp=NOW - timedelta(minutes=1))
        current = say(self.store, "Jesse", "Where are you?")
        self.action.arguments.minecraft_read = "state"
        self.action.task_receipt = TaskReceipt(
            workflow_name="minecraft", state="idle", status_source_id=current
        )
        request = self.prepare(current)
        self.assertEqual(
            [turn.text for turn in review_conversation(request)],
            ["By the hill.", "Where are you?", "Where are you?"],
        )
        self.assertEqual(request.tool_grant, ["minecraft_observe"])

    def test_terminal_history_ends_before_request_and_excludes_other_speakers_and_realities(
        self,
    ) -> None:
        other = self.store.store_knoxel(RealityRecord(content="Other world"))
        mara = self.store.get_entity_id("Mara")
        assert mara is not None
        say(self.store, "Mara", "Unrelated question.")
        say(self.store, "Spamuel", "Mara's reply.", addressee=mara)
        say(
            self.store,
            "Jesse",
            "Other reality.",
            scope=RecordScope(reality_id=other.id),
        )
        private = say(
            self.store, "Jesse", "Private.", visibility=InterlocusType.PrivateInternal
        )
        say(self.store, "Jesse", "Imagined.", causal=False)
        previous = say(self.store, "Spamuel", "I see a hill.")
        current = say(self.store, "Jesse", "Climb it.")
        acknowledgement = say(self.store, "Spamuel", "Starting now.")
        later = say(self.store, "Jesse", "Go somewhere else.")
        self.action.task_receipt = TaskReceipt(
            workflow_name="minecraft", state="completed"
        )
        self.action.shards = [
            RequestShard(
                name="Jesse",
                shard=WorkspaceShard(
                    key=ShardKey(kind="entity", ref=str(self.action.partner_entity_id)),
                    tail_ids=[previous, current, acknowledgement, private],
                    items=[WorkspaceItem(record_id=later)],
                ),
            )
        ]
        request = self.prepare(current)
        self.assertEqual(
            [turn.text for turn in review_conversation(request)],
            ["I see a hill.", "Climb it."],
        )
        self.assertFalse(request.tools)
        wire = self.render(request)
        self.assertEqual(wire.count("I see a hill."), 1)
        self.assertEqual(wire[-1], "Climb it.")
        for excluded in (
            "Starting now.",
            "Private.",
            "Go somewhere else.",
            "Other reality.",
            "Mara's reply.",
        ):
            self.assertNotIn(excluded, "\n".join(wire))

    def test_delayed_receipt_keeps_the_last_eight_turns_before_the_request(self) -> None:
        prior = [
            say(self.store, "Jesse" if i % 2 == 0 else "Spamuel", f"Before {i}")
            for i in range(8)
        ]
        say(self.store, "Jesse", "Older.", timestamp=NOW - timedelta(minutes=5))
        current = say(self.store, "Jesse", "Check that.")
        later = [say(self.store, "Spamuel", f"After {i}") for i in range(8)]
        self.action.task_receipt = TaskReceipt(
            workflow_name="minecraft", state="completed"
        )
        request = self.prepare(current)
        expected = [f"Before {i}" for i in range(8)]
        wire = self.render(request)
        self.assertEqual(wire[-4:-2], expected[-2:])
        self.assertNotIn("After ", "\n".join(wire))
        self.assertEqual(
            [turn.text for turn in review_conversation(request)],
            [*expected, "Check that."],
        )
        public = request.public_context
        assert public is not None
        self.assertTrue({*prior, current}.issubset(public.source_fingerprints))

        ordinary = build_public_context(self.store).situational_guidance
        assert ordinary is not None and ordinary.partner is not None
        self.assertEqual(
            [source.record_id for source in ordinary.partner.recent_dialogue], later
        )

    def test_first_request_has_no_manufactured_history(self) -> None:
        request = self.prepare(say(self.store, "Jesse", "What's there?"))
        self.assertEqual(request.prior_dialogue, [])
        self.assertIn("first conversation", request.time)

    def test_unresolved_partner_cannot_read_the_default_users_exchange(self) -> None:
        say(self.store, "Spamuel", "Jesse's answer.")
        self.action.partner_name = "Visiting agent"
        self.action.partner_entity_id = None
        request = self.prepare(say(self.store, "Visiting agent", "What did you see?"))
        self.assertEqual(request.prior_dialogue, [])
