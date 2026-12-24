"""Task reply context through the real store, Assistant host and prompt renderer.

These checks inspect conversation and source guards without executing a task
or asking a model to judge the result.
"""

from __future__ import annotations

import asyncio
import json
import unittest
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

from pm.bus.bus import BusSystem
from pm.bus.envelopes import new_envelope
from pm.context_render.prompt import RenderSettings
from pm.host.application import Application
from pm.memory.bash_view import MemoryBashTarget
from pm.memory.evidence import EvidenceItem
from pm.memory.snapshot import GhostConflict
from pm.paths import REPO_ROOT
from pm.records.base import Provenance, RecordScope
from pm.records.enums import FeatureType, InterlocusType, SourceKind
from pm.records.memory_records import Feature, RealityRecord
from pm.records.workspace import SELF_SHARD, ShardKey, WorkspaceItem, WorkspaceShard
from pm.runs.supervisor import ManagedRunSupervisor
from tests.unit.workflows.public_speech.test_situational_guidance import (
    NOW,
    make_store,
    say,
)
from workflows.dialogue_assistant.host import AssistantDialogue, AssistantMcpServices
from workflows.dialogue_assistant.rendering import (
    AssistantRenderInput,
    render_assistant_prompt, select_assistant_prompt,
)
from workflows.dialogue_assistant.schemas import AssistantRequest
from workflows.dialogue_assistant.steps import (
    load_prompts,
    review_conversation,
    tool_schemas,
)
from workflows.main_cognition.schemas import ActionRequest, RequestShard, Stimulus
from workflows.minecraft_body.mcp_client import MinecraftTransport, MinecraftTransportSettings
from workflows.minecraft_body.observation import MinecraftObservation
from workflows.public_speech.public_context import build_public_context
from workflows.public_speech.claim_review import capture_claim_request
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
        if not self.action.shards and self.action.partner_entity_id is not None:
            partner = ShardKey(kind="entity", ref=str(self.action.partner_entity_id))
            self.action.shards.append(RequestShard(name="Jesse", shard=WorkspaceShard(key=partner)))
        self.action.shards.insert(0, RequestShard(name="self", shard=WorkspaceShard(key=SELF_SHARD)))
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
        self.assertEqual(prompt.turns[-2].tool_calls[0].name, "get_gwt_content")
        self.assertEqual(prompt.turns[-1].tool_call_id, "context_get_gwt_content")
        # Inspect the spoken exchange and final direction separately from the synthetic calls.
        return [turn.content.text for turn in prompt.turns if not turn.tool_calls
                and turn.tool_call_id != "context_get_history"]

    def test_admission_with_empty_shards_recalls_the_object_and_guards_its_source(
        self,
    ) -> None:
        say(self.store, "Jesse", "What's beside you?")
        previous = say(self.store, "Spamuel", "A dead bush.\n\nSix blocks up.")
        current = say(self.store, "Jesse", "Go look at that thing.")
        self.action.task_receipt = TaskReceipt(workflow_name="minecraft", state="running",
            admission_only=True, instructions="Go look at that thing.")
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
        self.assertEqual(wire[-2], "Go look at that thing.")
        self.assertEqual("\n".join(wire).count("Go look at that thing."), 1)
        self.assertIn("before this task begins", wire[-1])
        self.assertEqual(review_conversation(request)[-1].knoxel_id, current)
        self.assertNotIn("first conversation", request.time)
        self.assertNotIn("(nothing yet)", wire[-3])
        self.assertEqual(
            [turn.text for turn in review_conversation(request)], [*wire[1:3], wire[-2]]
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
        supervisor = ManagedRunSupervisor(self.store, runtime_root=self.host.runtime_root, workflows={}, clock=monotonic)
        observer = MinecraftObservation(MinecraftTransport(MinecraftTransportSettings(), None))
        self.host.mcp_services = AssistantMcpServices(supervisor, observation=observer)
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
        read = request.initial_observation
        assert read is not None
        self.assertEqual(read.function.name, "minecraft_observe")
        self.assertEqual(json.loads(read.function.arguments), {"include_image": True, "include_ground": True})

    def test_current_position_and_earlier_sleep_have_distinct_evidence(self) -> None:
        question = say(self.store, "Jesse", "Did you get in the bed while I was away?")
        self.action.task_receipt = TaskReceipt(workflow_name="minecraft", state="idle", status_source_id=question)
        request = self.prepare(question)
        context = request.public_context
        assert context is not None
        context.capabilities.minecraft.status = "connected"
        context.capabilities.minecraft.observation_summary = "Currently beside the fence."
        context.recent_outcomes = (EvidenceItem(knoxel_id=123, timestamp=NOW.isoformat(),
            text="The server returned slept=true. Suggested speech: I'm still in bed."),)
        wire = "\n".join(self.render(request))
        self.assertIn(f"{request.companion_name} got into the bed and slept", wire)
        self.assertIn("Currently beside the fence.", wire)
        self.assertNotIn("slept=true", wire)
        self.assertNotIn("I'm still in bed.", wire)
        context.recent_outcomes = ()
        unknown = "\n".join(self.render(request))
        self.assertIn("Leave past outcomes open", unknown)
        self.assertNotIn("got into the bed and slept", unknown)

    def test_idle_status_has_no_tool_or_forced_read_without_a_body(self) -> None:
        current = say(self.store, "Jesse", "What do you see?")
        self.action.arguments.minecraft_read = "state"
        self.action.task_receipt = TaskReceipt(workflow_name="minecraft", state="idle", status_source_id=current)
        request = self.prepare(current)
        self.assertFalse(request.tools)
        self.assertFalse(request.tool_grant)
        self.assertIsNone(request.initial_observation)

    def test_scoped_service_and_automatic_read_share_the_offer(self) -> None:
        supervisor = ManagedRunSupervisor(self.store, runtime_root=self.host.runtime_root, workflows={}, clock=monotonic)
        environment = MemoryBashTarget(self.store).open("test-observation")
        self.assertNotIn("observation", AssistantMcpServices(supervisor).services(environment))
        provider = MinecraftObservation(MinecraftTransport(MinecraftTransportSettings(), None))
        services = AssistantMcpServices(supervisor, observation=provider)
        self.host.mcp_services = services
        server = services.services(environment)["observation"]
        offered = asyncio.run(server.list_tools())
        self.assertEqual([tool.name for tool in offered], [provider.descriptor().name])
        self.assertEqual(offered[0].parameters["properties"], provider.descriptor().parameters["properties"])
        current = say(self.store, "Jesse", "How many logs are you carrying?")
        self.action.arguments.minecraft_read = "inventory"
        self.action.task_receipt = TaskReceipt(workflow_name="minecraft", state="idle", status_source_id=current)
        request = self.prepare(current)
        read = request.initial_observation
        assert read is not None
        self.assertEqual(request.tool_grant, [read.function.name])
        self.assertFalse(json.loads(read.function.arguments)["include_image"])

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
        self.assertEqual(wire[-2], "Climb it.")
        for excluded in (
            "Starting now.",
            "Private.",
            "Go somewhere else.",
            "Other reality.",
            "Mara's reply.",
        ):
            self.assertNotIn(excluded, "\n".join(wire))

    def test_delayed_receipt_keeps_older_turns_within_the_token_budget(self) -> None:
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
            ["Older.", *expected, "Check that."],
        )
        public = request.public_context
        assert public is not None
        self.assertTrue({*prior, current}.issubset(public.source_fingerprints))

        ordinary = build_public_context(self.store).situational_guidance
        assert ordinary is not None and ordinary.partner is not None
        self.assertEqual(
            [source.record_id for source in ordinary.partner.recent_dialogue], later
        )

    def test_terminal_result_keeps_only_its_linked_acknowledgment_after_the_question(self) -> None:
        prior = say(self.store, "Spamuel", "There's a dead bush.")
        current = say(self.store, "Jesse", "Take it out.")
        published = self.store.store_knoxel(Feature(content="On it.", feature_type=FeatureType.Dialogue,
            causal=True, override_source="Spamuel", interlocus=InterlocusType.Public,
            timestamp_world_begin=NOW, timestamp_world_end=NOW,
            metadata={"responding_to_ids": [current], "publication_status": "published"},
            provenance=Provenance(source_kind=SourceKind.Self, source_ref="task"))).id
        say(self.store, "Jesse", "Look at the roof.")
        self.action.task_receipt = TaskReceipt(workflow_name="minecraft", state="completed")
        request = self.prepare(current)
        self.assertTrue(request.acknowledged_task)
        self.assertEqual([turn.knoxel_id for turn in request.prior_dialogue], [prior, current, published])
        wire = self.render(request)
        self.assertEqual(wire[1:4], ["There's a dead bush.", "Take it out.", "On it."])
        self.assertIn("already responded", wire[-1])
        assert request.public_context is not None
        review = capture_claim_request("The bush came out.", request.public_context, review_conversation(request), (), None)
        assert review is not None
        self.assertEqual(review.question, "Take it out.")
        self.assertEqual([turn.knoxel_id for turn in review.conversation], [prior, published])
        self.assertNotIn("Look at the roof.", "\n".join(wire))
        self.assertEqual([turn.text for turn in review_conversation(request)], wire[1:4])

    def test_withheld_thought_never_reaches_speech_or_becomes_a_claim_fact(self) -> None:
        thought = self.store.store_knoxel(Feature(content="I may have misplaced the little red map.",
            feature_type=FeatureType.InnerMonologue, causal=False, override_source="Spamuel",
            interlocus=InterlocusType.PrivateInternal, timestamp_world_begin=NOW, timestamp_world_end=NOW,
            metadata={"loop": "inquiry", "disclosure": {"mode": "withhold", "reason": "for my eyes only"}},
            provenance=Provenance(source_kind=SourceKind.Self, source_ref="private")))
        current = say(self.store, "Jesse", "What are you thinking?")
        self.action.shards = [RequestShard(name="Jesse", shard=WorkspaceShard(
            key=ShardKey(kind="entity", ref=str(self.action.partner_entity_id)),
            items=[WorkspaceItem(record_id=thought.id)], tail_ids=[thought.id]))]
        request = self.prepare(current)
        wire = self.render(request)
        self.assertNotIn(thought.content, "\n".join(wire))
        self.assertIn("Keep the thought private", "\n".join(wire))
        self.assertNotIn("for my eyes only", "\n".join(wire))
        context = request.public_context
        assert context is not None
        self.assertIn(thought.id, context.revisions)
        claim = capture_claim_request("I'd rather keep it to myself.", context, review_conversation(request), (), None)
        assert claim is not None
        self.assertNotIn(thought.content, claim.model_dump_json())
        # A newly accepted thought alone is not a reason to interrupt this reply.
        self.store.store_knoxel(Feature(content="Change of subject.", feature_type=FeatureType.InnerMonologue,
            causal=False, override_source="Spamuel", metadata={"loop": "inner"},
            provenance=Provenance(source_kind=SourceKind.Self, source_ref="private")))
        validate_public_context(self.store, context)
        self.assertEqual(self.render(request), wire)

    def test_tight_fit_keeps_a_contiguous_suffix_and_reviewer_sees_exactly_that(self) -> None:
        prior = [say(self.store, "Jesse" if i % 2 == 0 else "Spamuel",
                     f"Turn {i}. " + "A long story. " * 60) for i in range(18)]
        current = say(self.store, "Jesse", "What about the bolt?")
        request = self.prepare(current)
        settings = RenderSettings(context_window=32000, reserved_output_tokens=4096, input_fraction=0.15)
        fitted = select_assistant_prompt(AssistantRenderInput(request, load_prompts(), tool_schemas(request)), settings)
        selected = [message.knoxel_id for message in fitted.request.prior_dialogue]
        self.assertTrue(0 < len(selected) < len(prior))
        self.assertEqual(selected, prior[-len(selected):])
        self.assertTrue(set(selected).issubset(fitted.rendered.visible_source_ids))
        self.assertNotIn(prior[0], fitted.rendered.visible_source_ids)
        wire = [turn.content.text for turn in fitted.rendered.turns if not turn.tool_calls
                and turn.tool_call_id != "context_get_history"]
        self.assertIn("before this task begins", wire[-1])
        self.assertEqual([turn.text for turn in review_conversation(fitted.request)], wire[1:-1])

    def test_large_shards_stay_private_while_the_character_card_survives(self) -> None:
        old = self.store.store_knoxel(Feature(content="Old weather recall. " * 4800,
            feature_type=FeatureType.WorldEvent, causal=True, override_source="weather"))
        recent = self.store.store_knoxel(Feature(content="A tiny red sapling appeared near the gate.",
            feature_type=FeatureType.WorldEvent, causal=True, override_source="garden"))
        impression = self.store.store_knoxel(Feature(content="I'm absorbed in the garden.",
            feature_type=FeatureType.SubjectiveExperience, causal=True, override_source="Spamuel"))
        self.action.workspace = "Describe my garden."
        self.action.shards = [RequestShard(name="Jesse", shard=WorkspaceShard(
            key=ShardKey(kind="entity", ref=str(self.action.partner_entity_id)),
            items=[WorkspaceItem(record_id=old.id), WorkspaceItem(record_id=recent.id)],
            tail_ids=[impression.id]))]
        current = say(self.store, "Jesse", "How is the garden?")
        request = self.prepare(current)
        request.character_card = "I say everything with a theatrical flourish."
        settings = RenderSettings(context_window=32000, reserved_output_tokens=4096, input_fraction=0.15)
        fitted = select_assistant_prompt(AssistantRenderInput(request, load_prompts(), tool_schemas(request)), settings)
        self.assertIn("selected speech purpose", fitted.rendered.selected_groups)
        self.assertIn(request.character_card, fitted.rendered.raw_text)
        self.assertNotIn(self.action.workspace, fitted.rendered.raw_text)
        self.assertNotIn("Old weather recall.", fitted.rendered.raw_text)
        self.assertNotIn(old.id, fitted.rendered.visible_source_ids)
        for record in (impression, recent):
            self.assertNotIn(record.id, fitted.rendered.visible_source_ids)
            self.assertNotIn(record.content, fitted.rendered.raw_text)

    def test_live_request_missing_a_required_shard_fails_at_the_speech_boundary(self) -> None:
        current = say(self.store, "Jesse", "What are you doing?")
        self.action.stimuli = [Stimulus(knoxel_id=current)]
        self.action.shards = [RequestShard(name="self", shard=WorkspaceShard(key=SELF_SHARD))]
        with self.assertRaisesRegex(KeyError, "speech at main tick .* requires missing shard .*entity"):
            self.host.prepare_reply(self.action)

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
