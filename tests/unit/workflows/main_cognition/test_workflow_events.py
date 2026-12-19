"""Managed receipts through real cognition intake and a reopened SQLite ghost.

Stop before inference. A retry or a second bus delivery can reconsider an
observation, but the original managed task only experienced that event once.
"""
from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from pm.bus.bus import BusSystem
from pm.bus.envelopes import Envelope, new_envelope, new_id
from pm.host.application import Application
from pm.llm.activation import ModelActivation
from pm.llm.config import Connection
from pm.llm.stage_model import LazyStageModel
from pm.memory.bash_view import MemoryBashTarget
from pm.memory.read_scope import ReadScope
from pm.memory.store import MemoryStore
from pm.records.cycle_state import PersonaConfig
from pm.records.enums import (
    EntityClass,
    FeatureType,
    InterlocusType,
    NarrativeTypes,
    SourceKind,
)
from pm.records.memory_records import Entity, Feature, Narrative, new_feature
from pm.runs.workflow_module import PROJECT_ROOT
from workflows.main_cognition.cycle_work import CycleRequest, CycleWork
from workflows.main_cognition.host import (
    MainCogLoop,
    MainCognitionOptions,
    WorkflowEventPayload,
)
from workflows.main_cognition.phases.selection_input import CycleDecisionInput
from workflows.memory_consolidation.artifact_consolidation import Consolidator


def telemetry(event: WorkflowEventPayload, source: str, topic: str) -> Envelope:
    """Deliver the populated fields of one event through the bus wire contract."""
    payload = event.model_dump(mode="json", exclude_unset=True)  # pm-lint: allow PM007 -- serialize to bus payload
    return new_envelope(source, "telemetry", topic, "request", payload)


class WorkflowEventTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.checkpoint = self.root / "ghost.db"
        self.ghost = MemoryStore(PersonaConfig(user_name="Jesse", companion_name="Spamuel"), checkpoint=self.checkpoint)
        self.draft = self.ghost.store_knoxel(Feature(content="An unrelated private draft", feature_type=FeatureType.Thought))

    def prepare(self, ghost: MemoryStore, messages: list[Envelope]) -> CycleRequest:
        """Use a fresh host and working view for each batch, without starting inference."""
        target = MemoryBashTarget(ghost)
        model = Connection(base_url="https://openrouter.ai/api/v1", model="qwen/qwen4-35b-a3b")
        loop = MainCogLoop(
            "main_cog", Application(BusSystem(), []), None, ghost=ghost, working_target=target,
            workflow=PROJECT_ROOT / "workflows/main_cognition/main_cognition.workflow.md",
            runtime_root=self.root, stage_model=LazyStageModel(model, ModelActivation()),
            options=MainCognitionOptions(), consolidator=Consolidator(ghost),
        )
        with ReadScope():
            loop.invocation_id = new_id()
            loop.last_environment = target.open(loop.invocation_id)
            return CycleRequest.model_validate(loop.prepare_input(messages))

    def test_only_a_workflow_or_user_group_receives_the_users_relationship_without_prior_speech(self) -> None:
        batch = self.ghost.begin_batch("people", embed=False)
        companion = batch.create(Entity(content="Spamuel", aliases=[], entity_class=EntityClass.Self))
        jesse = batch.create(Entity(content="Jesse", aliases=[], entity_class=EntityClass.Human))
        frank = batch.create(Entity(content="Frank", aliases=[], entity_class=EntityClass.Agent))
        relationship = batch.create(Narrative(entity_id=companion.id, narrative_type=NarrativeTypes.Relations,
                                               content="Jesse and I play chess."))
        self.ghost.commit(batch)
        event = WorkflowEventPayload(event="gameplay_progress", run_id="walk", event_id="walk:1:2",
                                     workflow_name="minecraft", detail="Reached the door")
        request = self.prepare(self.ghost, [telemetry(event, "minecraft", "workflow.event")])
        assert request.identity is not None
        self.assertEqual([person.entity_id for person in request.identity.participants], [jesse.id])
        self.assertIn(relationship.id, request.narrative_ids)
        line = new_feature(self.ghost, "Hello!", FeatureType.Dialogue, source="Frank",
                           source_kind=SourceKind.Agent, interlocus=InterlocusType.Public, entity_id=frank.id)
        incoming = new_envelope("user_input", "data", "user.input", "frank",
                                {"knoxel_id": line.id})  # pm-lint: allow PM005 -- actual bus payload
        request = self.prepare(self.ghost, [incoming])
        assert request.identity is not None
        self.assertEqual([person.entity_id for person in request.identity.participants], [frank.id])
        self.assertNotIn(relationship.id, request.narrative_ids)
        self.assertNotIn(jesse.id, request.identity.source_ids())
        selection = CycleDecisionInput.from_cycle(CycleWork(request=request, records=request.records),
            recall=True, shown_events={line.id: line.content}, history_ids=set())  # pm-lint: allow PM005 -- actual event by knoxel ID
        self.assertSetEqual(set(selection.entities), {companion.id, frank.id})

    def test_interruption_replay_and_recovery_share_one_observation(self) -> None:
        first_time = "2026-06-08T07:31:26.250000"
        event = WorkflowEventPayload(event="gameplay_progress", run_id="walk", event_id="walk:1:2",
                                     workflow_name="minecraft", detail="Reached the door", executed_at=first_time)
        progress = telemetry(event, "managed_run", "workflow.event")
        first, = self.prepare(self.ghost, [progress]).stimuli
        queued, = self.prepare(self.ghost, [progress]).stimuli
        self.assertEqual(queued, first)

        restored = MemoryStore.from_checkpoint(self.checkpoint)
        self.assertIsNone(restored.get_knoxel_by_id(self.draft.id))
        self.assertEqual(restored.snapshot().get(first.knoxel_id).metadata["executed_at"], first_time)
        replay = Envelope.from_json(progress.to_json())
        replay.id = new_id()
        replay.payload["executed_at"] = "2026-06-08T08:18:10"
        later = Envelope.from_json(replay.to_json())
        later.id = new_id()
        later.payload["event_id"] = "walk:2:1"
        repeated, next_epoch = self.prepare(restored, [progress, replay, later]).stimuli
        self.assertEqual(repeated, first)
        self.assertNotEqual(next_epoch.knoxel_id, first.knoxel_id)
        self.assertEqual(len(restored.all_features), 2)
        self.assertEqual(restored.snapshot().get(first.knoxel_id).metadata["executed_at"], first_time)

    def test_questions_preserve_the_original_text_and_refuse_identity_collisions(self) -> None:
        event = WorkflowEventPayload(event="waiting_for_input", run_id="walk", event_id="walk:1:3",
                                     question="Which door?")
        question = telemetry(event, "managed_run", "workflow.question")
        original, = self.prepare(self.ghost, [question]).stimuli
        self.assertEqual(original.text, "Which door?")
        question.id = new_id()
        again, = self.prepare(self.ghost, [question]).stimuli
        self.assertEqual(again.knoxel_id, original.knoxel_id)
        question.payload["question"] = "Which house?"
        with self.assertRaisesRegex(ValueError, "conflicts with its original observation"):
            self.prepare(self.ghost, [question])

    def test_status_checks_with_equal_text_remain_distinct_deliveries(self) -> None:
        event = WorkflowEventPayload(run_id="walk", event="status", detail="Still walking")
        first = telemetry(event, "self_management", "workflow.event")
        second = Envelope.from_json(first.to_json())
        second.id = new_id()
        one, two = self.prepare(self.ghost, [first, second]).stimuli
        self.assertNotEqual(one.knoxel_id, two.knoxel_id)
        repeated, = self.prepare(self.ghost, [first]).stimuli
        self.assertEqual(repeated.knoxel_id, one.knoxel_id)
