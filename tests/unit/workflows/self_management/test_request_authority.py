"""Exercise the real management request adapter with a correlated task result."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from pm.bus.bus import BusSystem
from pm.bus.envelopes import new_envelope
from pm.host.application import Application
from pm.memory.bash_view import MemoryBashTarget
from pm.memory.store import MemoryStore
from pm.records.base import Provenance
from pm.records.cycle_state import PersonaConfig
from pm.records.enums import ActionType, FeatureType, SourceKind
from pm.records.memory_records import ActionSchemaRecord, Feature
from pm.runs.workflow_runner import PROJECT_ROOT
from workflows.main_cognition.schemas import ActionArguments, ActionRequest, Stimulus
from workflows.minecraft.schemas import render_goal
from workflows.public_speech.public_context import ActionOrigin
from workflows.self_management.host import SelfManagement
from workflows.self_management.schemas import SelfManagementRequest


class RequestAuthorityTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        ghost = MemoryStore(PersonaConfig(user_name="Jesse", companion_name="Spamuel"))
        changes = ghost.begin_batch("bell", embed=False)
        self.user = changes.create(Feature(content="Ring the bell.", feature_type=FeatureType.Dialogue,
            provenance=Provenance(source_kind=SourceKind.User),
            metadata={"exchange_correlation": "bell"}))  # pm-lint: allow PM005 -- saved dialogue metadata
        outcome = changes.create(Feature(content="The bell refused.", feature_type=FeatureType.WorldEvent))
        self.action = changes.create(ActionSchemaRecord(action_type=ActionType.ToolCallAndReply,
            content="Check whether the carrots are mature."))
        ghost.commit(changes)
        self.event = Stimulus(knoxel_id=outcome.id, kind="workflow.event", source="minecraft", correlation_id="bell")
        self.module = SelfManagement("self_management", Application(BusSystem(), []), None,
            working_target=MemoryBashTarget(ghost),
            workflow=PROJECT_ROOT / "workflows/self_management/self_management.workflow.md",
            tools_factory=None, runtime_root=Path(temporary.name), ghost=ghost)
        self.module.managed_workflows = frozenset({"minecraft", "note_task"})

    def prepare(self, stimuli: list[Stimulus], operation: str = "", run_id: str = "", *,
                origin: ActionOrigin = "main", related_run_id: str = "",
                workflow: str = "minecraft") -> SelfManagementRequest:
        action = ActionRequest(knoxel_id=self.action.id, action_id="inspect", workflow_name=workflow,
            content=self.action.content, stimuli=stimuli, action_origin=origin,
            arguments=ActionArguments(operation=operation, run_id=run_id, related_run_id=related_run_id))
        message = new_envelope("main_cog", "data", "action.request", "bell", action.payload(), target=workflow)
        return SelfManagementRequest.model_validate(self.module.prepare_input([message]))

    def test_follow_on_retains_correlation_but_not_the_previous_order(self) -> None:
        request = self.prepare([self.event])
        self.assertEqual(request.operation, "start")
        self.assertEqual(request.parent_correlation, "bell")
        self.assertEqual(request.instructions, self.action.content)
        self.assertEqual(request.arguments["_public_action_schema_id"], self.action.id)
        self.assertIs(request.arguments["_public_reply_requested"], True)
        self.assertEqual(request.arguments["_public_original_request"], "")
        self.assertIsNone(request.arguments["_public_original_request_id"])
        rendered = render_goal(request.instructions, 0, "")
        self.assertIn(request.instructions, rendered)
        self.assertNotIn("player", rendered.lower())
        self.assertIn("player request", render_goal(self.user.content, 0, self.user.content))

    def test_direct_and_mixed_causes_preserve_the_original_request(self) -> None:
        user = Stimulus(knoxel_id=self.user.id, source="user_input", kind="user.input", correlation_id="bell")
        elsewhere = self.event.model_copy(update={"source": "other_workflow"})  # pm-lint: allow PM005 -- change one event field
        unrelated = self.event.model_copy(update={"correlation_id": "elsewhere"})  # pm-lint: allow PM005 -- change one event field
        for stimuli in ([user], [self.event, user], [elsewhere], [unrelated], []):
            with self.subTest(stimuli=stimuli):
                request = self.prepare(stimuli)
                self.assertEqual(request.arguments["_public_original_request"], self.user.content)
                self.assertEqual(request.arguments["_public_original_request_id"], self.user.id)

    def test_self_management_start_uses_the_same_goal_authority_as_direct_minecraft(self) -> None:
        user = Stimulus(knoxel_id=self.user.id, source="user_input", kind="user.input", correlation_id="bell")
        worker = ActionArguments(constraints=["Do not harvest"])
        start = ActionArguments.model_validate({  # pm-lint: allow PM005 -- routed start payload with nested worker arguments
            "operation": "start", "workflow_name": "minecraft",
            "instructions": self.action.content, "arguments": worker.payload(),
        })
        for stimuli in ([self.event], [user], [self.event, user]):
            with self.subTest(stimuli=stimuli):
                direct = self.prepare(stimuli)
                action = ActionRequest(knoxel_id=self.action.id, action_id="inspect", workflow_name="self_management",
                                       arguments=start, stimuli=stimuli, action_origin="main")
                message = new_envelope("main_cog", "data", "action.request", "bell", action.payload(),
                                       target="self_management")
                alias = SelfManagementRequest.model_validate(self.module.prepare_input([message]))
                self.assertEqual(alias.operation, "start")
                self.assertEqual(alias.workflow_name, "minecraft")
                self.assertEqual(alias.instructions, self.action.content)
                self.assertEqual(alias.parent_correlation, "bell")
                self.assertEqual(alias.arguments["constraints"], worker.constraints)
                for key in ("_public_original_request", "_public_original_request_id",
                            "_public_action_schema_id", "_public_reply_requested"):
                    self.assertEqual(alias.arguments[key], direct.arguments[key])

    def test_triage_and_linked_starts_keep_their_user_goal(self) -> None:
        triage = self.prepare([self.event], origin="input_triage")
        linked = self.prepare([self.event], related_run_id="running")
        for request in (triage, linked):
            self.assertEqual(request.operation, "start")
            self.assertEqual(request.arguments["_public_original_request_id"], self.user.id)

    def test_note_extraction_still_receives_the_original_wording(self) -> None:
        event = self.event.model_copy(update={"source": "note_task"})  # pm-lint: allow PM005 -- change one event field
        request = self.prepare([event], workflow="note_task")
        self.assertEqual(request.arguments["_public_original_request"], self.user.content)
        self.assertEqual(request.arguments["_public_original_request_id"], self.user.id)

    def test_existing_run_operations_keep_the_bound_exchange(self) -> None:
        for operation in ("", "update", "resume", "status", "terminate"):
            with self.subTest(operation=operation):
                request = self.prepare([self.event], operation, "running")
                self.assertEqual(request.operation, operation or "update")
                self.assertEqual(request.run_id, "running")
                self.assertEqual(request.arguments["_public_original_request_id"], self.user.id)
