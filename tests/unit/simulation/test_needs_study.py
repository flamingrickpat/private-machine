"""Exercise the needs compiler, repair validation, grants, inspector and optimizer without inference."""

from __future__ import annotations

import unittest
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from pydantic import ValidationError

from pm.context_render.budget import RequiredContextTooLarge
from pm.context_render.compiler import BuiltPrompt, ExecutionBinding
from pm.context_render.compiler.records import CommittedRecordKey, GrantedRecord
from pm.context_render.compiler_trace import TraceStore
from pm.context_render.prompt import RenderSettings
from pm.llm.activation import ModelActivation
from pm.llm.config import load_config, resolve_connection
from pm.llm.prompt_compiler import CompilerRuntime, schema_digest
from pm.llm.session import ModelSession
from pm.llm.stage_model import LazyStageModel
from pm.records.base import RecordScope
from pm.records.mental_state import StateNeeds
from pm.tools.inspector.activity import GhostActivity
from pm.tools.timeline.studio import StudioQuery
from simulation.prompt_debugger import EditorRecipe, Playground
from simulation.studies.contracts import Recipe, StudyCase, StudySource
from simulation.studies.deployment import WorkflowRole
from simulation.studies.evaluation.rubrics import RUBRICS
from simulation.studies.targets import StudyAgent
from workflows.main_cognition.needs_agent import (
    NEEDS_GENERATION,
    NEEDS_TASK,
    GroundedNeedsAnswer,
    assess_needs,
    fit_needs_history,
    needs_snapshot,
)
from workflows.main_cognition.needs_contract import NeedAxis, NeedEvent, NeedsPacket

CONFIG = Path(__file__).resolve().parents[3] / "config.yaml.example"
NOW = datetime(2026, 11, 6, 9)


class NeedsStudyTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.database = Path(directory.name) / "ghost.db"
        connection = resolve_connection(load_config(CONFIG))
        stage = LazyStageModel(connection, ModelActivation(self.database))
        self.runtime = CompilerRuntime(ModelSession(stage), self.database)
        self.binding = ExecutionBinding(
            endpoint_id=connection.base_url, model_profile="offline", bundle_id="unresolved",
            prompt_id=NEEDS_TASK.prompt_id, generation=NEEDS_GENERATION,
            render_settings=RenderSettings(context_window=32768, input_fraction=0.8, reserved_output_tokens=4096),
            response_schema_hash=schema_digest(GroundedNeedsAnswer),
        )
        event = NeedEvent(record_id=42, revision=2, time=NOW, kind="speech", speaker="Jesse", listener="Spamuel",
                          text="I meant the concert was on Friday.", roots=[42], axes=[NeedAxis.LEARNING_GROWTH])
        self.packet = NeedsPacket(
            invocation_id="conversation", ghost_id="2", tick=5, companion="Spamuel", cycle_time=NOW,
            prior=StateNeeds(), events=[event], situations=[], recent=[], gaps=[], omitted=0, contact=[],
            granted=[GrantedRecord(key=CommittedRecordKey(ghost_id="2", record_id=42), revision=2,
                                   fingerprint="concert", scope=RecordScope())],
        )

    def compile_recipe(self, recipe: Recipe) -> BuiltPrompt:
        plan = self.runtime.candidate_plan(NEEDS_TASK, recipe.spec(), self.binding)
        built = self.runtime.build(plan, needs_snapshot(self.packet))
        self.runtime.record_input(built, self.packet)
        return built

    def test_only_optional_history_can_be_removed_before_a_needs_call(self) -> None:
        original = StudyAgent.Needs.target().recipes()[0]
        plan = self.runtime.candidate_plan(NEEDS_TASK, original.spec(), self.binding)
        old = NeedEvent(record_id=41, revision=3, time=NOW, kind="speech", speaker="Jesse",
                        text="An older uncredited topic. " * 4000, roots=[], axes=[])
        latest = NeedEvent(record_id=43, revision=1, time=NOW, kind="speech", speaker="Spamuel",
                           text="Which show was that?", roots=[], axes=[])
        self.packet.events.extend((old, latest))
        for event in (old, latest):
            self.packet.granted.append(GrantedRecord(
                key=CommittedRecordKey(ghost_id="2", record_id=event.record_id), revision=event.revision,
                fingerprint=str(event.record_id), scope=RecordScope()))
        fitted = fit_needs_history(plan, self.packet)
        self.assertEqual(len(self.packet.events), 3)
        self.assertEqual(fitted.omitted, 1)
        self.assertEqual(fitted.events, [self.packet.events[0], latest])
        self.assertEqual([g.key.record_id for g in fitted.granted], [42, 43])
        self.assertEqual(fitted.eligible_ids, self.packet.eligible_ids)
        built = self.runtime.build(plan, needs_snapshot(fitted))
        self.runtime.record_input(built, fitted)
        frozen = TraceStore(self.database, read_only=True).load(built.build_id).snapshot
        self.assertEqual(needs_snapshot(fitted, captured=frozen), frozen)
        self.assertIn("1 older context entries omitted", frozen.candidates[0].turn.content.text)
        with self.assertRaises(ValidationError):
            GroundedNeedsAnswer.model_validate_json(
                '{"changes":[{"axis":"learning_growth","pressure":"eases","strength":"small",'
                '"evidence_ids":[41],"reason":"A correction clarified the concert date."}]}',
                context=fitted, strict=True)

        # A larger NEW event still surfaces a real overflow, without a quiet omission.
        self.packet.events[0] = NeedEvent(record_id=42, revision=2, time=NOW, kind="speech", speaker="Jesse",
                                          text=old.text, roots=[42], axes=[NeedAxis.LEARNING_GROWTH])
        oversized = fit_needs_history(plan, self.packet)
        self.assertEqual(oversized.events, self.packet.events[:1])
        with self.assertRaises(RequiredContextTooLarge):
            self.runtime.build(plan, needs_snapshot(oversized))

    def test_instruction_edits_keep_the_entire_timeline_and_contract(self) -> None:
        target = StudyAgent.Needs.target()
        original, alternative = target.recipes()
        first = self.compile_recipe(original)
        second = self.compile_recipe(alternative)
        self.assertIn(StudyAgent.Needs, RUBRICS)
        self.assertNotEqual(first.rendered.turns[0], second.rendered.turns[0])
        self.assertEqual(first.rendered.turns[1:], second.rendered.turns[1:])
        self.assertEqual(first.snapshot_id, second.snapshot_id)
        self.assertEqual(set(first.presentation.displayed_keys), set(NEEDS_TASK.required_sources))
        self.assertIn("concert", str(first.rendered.turns[1]))
        self.assertIn("#42", str(first.rendered.turns[1]))
        case = StudyCase(key=first.build_id)
        role = WorkflowRole.from_case(StudyAgent.Needs, self.database, case)
        self.assertEqual(role.contract, NEEDS_TASK)
        self.assertEqual(role.response, GroundedNeedsAnswer)
        self.assertEqual(role.ghost_id, self.packet.ghost_id)
        self.assertEqual(role.generation, NEEDS_GENERATION)

    def test_inspector_opens_the_recipe_and_excludes_comparisons_from_the_causal_inventory(self) -> None:
        target = StudyAgent.Needs.target()
        built = self.compile_recipe(target.recipes()[0])
        calls = GhostActivity(self.database).calls(StudyAgent.Needs)
        self.assertEqual([call.build for call in calls if call.optimization], [built.build_id])
        editor = Playground(self.database, None)
        recipe = EditorRecipe.model_validate(editor.read(StudioQuery(op="recipe", build=built.build_id)))
        self.assertEqual(recipe.schema_name, GroundedNeedsAnswer.__name__)
        self.assertEqual(recipe.recipe.spec.prompt_id, StudyAgent.Needs)
        self.assertEqual(target.cases(StudySource(self.database, self.database.parent)), [])

    def test_preflight_separates_empty_grant_from_deliberate_quiet(self) -> None:
        self.packet.events.clear()
        self.packet.granted.clear()
        self.assertIsNone(assess_needs(self.runtime, self.packet))
        with self.assertRaises(ValidationError):
            GroundedNeedsAnswer.model_validate_json("{}", context=self.packet)
        answer = GroundedNeedsAnswer.model_validate_json('{"changes":[]}', context=self.packet)
        self.assertEqual(answer.changes, [])

    def test_unavailable_evidence_fails_during_structured_repair_validation(self) -> None:
        answer = ('{"changes":[{"axis":"learning_growth","pressure":"eases","strength":"small",'
                  '"evidence_ids":[42],"reason":"A correction clarified the concert date."}]}')
        GroundedNeedsAnswer.model_validate_json(answer, context=self.packet, strict=True)
        for unsupported in (answer.replace("42", "41"), answer.replace("learning_growth", "connection")):
            with self.assertRaises(ValidationError):
                GroundedNeedsAnswer.model_validate_json(unsupported, context=self.packet, strict=True)

    def test_replay_preserves_the_original_timeline_and_rejects_an_edited_packet(self) -> None:
        built = self.compile_recipe(StudyAgent.Needs.target().recipes()[0])
        frozen = TraceStore(self.database, read_only=True).load(built.build_id).snapshot
        self.assertEqual(needs_snapshot(self.packet, captured=frozen), frozen)
        self.packet.contact.append("Later report about an unrelated conversation")
        with self.assertRaisesRegex(ValueError, "evidence"):
            needs_snapshot(self.packet, captured=frozen)

    def test_source_revision_and_ghost_cannot_change(self) -> None:
        self.packet.ghost_id = "3"
        with self.assertRaisesRegex(ValueError, "another companion"):
            needs_snapshot(self.packet)
        self.packet.ghost_id = "2"
        self.packet.granted[0] = GrantedRecord(key=CommittedRecordKey(ghost_id="2", record_id=42),
                                               revision=3, fingerprint="updated", scope=RecordScope())
        with self.assertRaisesRegex(ValueError, "revision"):
            needs_snapshot(self.packet)
