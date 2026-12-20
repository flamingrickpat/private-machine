"""Check durable reasons and the fixed vector positions of game-choice affect."""
from tempfile import TemporaryDirectory
from pathlib import Path
import unittest

from pm.constants import AFFECT_DIRECT_DELTA_GAIN
from pm.memory.store import MemoryStore
from pm.records.cognitive_records import Intention
from pm.records.cycle_state import CycleState
from pm.records.global_workspace import GwtTurnRecord
from pm.records.mental_state import FullMentalState
from tests.unit.test_design_contracts import small_ghost
from workflows.main_cognition.affect import appraise_state
from workflows.main_cognition.schemas import AppraisalResult, GoalChange
from workflows.main_cognition.cycle_commits import apply_goal_changes


class GameChoiceTests(unittest.TestCase):
    def test_route_accepts_redundant_background_and_keeps_sleep_explicit(self) -> None:
        from pydantic import ValidationError
        from pm.llm.structured import parse_response
        from workflows.main_cognition.schemas import RouteAnswer, RouteCheck

        check = RouteCheck(workflow_names=["assistant", "memory_reconsolidation"])
        for arguments in ('{}', '{"reconsolidation_mode":"background"}'):
            raw = '{"action_type":"ToolCall","workflow_name":"assistant","arguments":' + arguments + '}'
            route = parse_response(raw, RouteAnswer, validation_context=check)
            self.assertNotIn("reconsolidation_mode", route.arguments.payload())
        sleep = '{"action_type":"ToolCall","workflow_name":"memory_reconsolidation","arguments":{"reconsolidation_mode":"sleep"}}'
        route = parse_response(sleep, RouteAnswer, validation_context=check)
        self.assertEqual(route.arguments.payload()["reconsolidation_mode"], "sleep")
        with self.assertRaises(ValidationError):
            parse_response(sleep.replace("memory_reconsolidation", "assistant"), RouteAnswer, validation_context=check)

    def test_real_quiet_choice_is_accepted_without_starting_a_workflow(self) -> None:
        from workflows.main_cognition.phases.route import action_dispatches
        from workflows.main_cognition.schemas import RouteAnswer, RouteCheck, RouteChoice, RoutedDecision
        # Quiet route from game-quiet-choice.json at 24092646^.
        answer = RouteAnswer.model_validate({"action_type": "Ignore", "workflow_name": "", "arguments": {},
            "presentation": {"mode": "candid", "purpose": "", "known_fact_ids": [], "shareable_summary": ""}},
            context=RouteCheck(workflow_names=["minecraft"]))
        decision = ("The managed run for mining coal and iron is already active and running. "
                    "No new user request or world change requires action; continue monitoring the existing task.")
        routed = RoutedDecision(decision=decision, route=RouteChoice.model_validate(answer.model_dump()))
        self.assertEqual(action_dispatches([routed], decision_tick=1), [])
        self.assertEqual(routed.decision, decision)

    def test_negative_affect_round_trips_without_changing_vector_size(self):
        baseline = FullMentalState()
        appraisal = AppraisalResult(feeling="I want different work.", emotion_delta={
            "anger": 0.3, "resentment": 0.4, "jealousy": 0.5, "boredom": 0.6})
        state, delta = appraise_state(baseline, appraisal, entity_id=None)
        accepted = FullMentalState.init_from_list(state.to_list())
        self.assertEqual(len(accepted.to_list()), len(baseline.to_list()))
        self.assertEqual(len(delta), len(baseline.to_list()))
        expected = [amount * AFFECT_DIRECT_DELTA_GAIN for amount in (0.4, 0.5, 0.6)]
        emotions = accepted.state_emotions
        self.assertEqual([emotions.resentment, emotions.jealousy, emotions.boredom], expected)
        self.assertEqual(accepted.to_list()[406:409], expected)

    def test_compact_intention_keeps_its_draft_and_can_be_closed_by_displayed_text(self) -> None:
        ghost = small_ghost()
        draft = "I want to build a house for Jesse by the water."
        text = "Spamuel plans a waterfront house for Jesse."
        key = draft.lower()
        first = ghost.begin_batch("new-intention")
        change = GoalChange(change="add", goal=text, goal_key=key)
        added, = apply_goal_changes(first, first.view(), [change], drafts={key: draft})  # pm-lint: allow PM005 -- goal identities
        first.preserve_on_recovery()
        ghost.commit(first)
        record, = (item for item in ghost.all_knoxels.values() if isinstance(item, Intention))
        self.assertEqual(record.content, text)
        self.assertEqual(record.metadata["original_text"], draft)
        second = ghost.begin_batch("close-intention")
        closed, = apply_goal_changes(second, second.view(), [GoalChange(change="complete", goal=text)])
        self.assertEqual(closed["result"], "completed")
        self.assertEqual(record.id, added["intention_id"])
        self.assertEqual(closed["key"], key)
        closed_id = closed["intention_id"]
        assert closed_id is not None
        completed = second.view().get(closed_id)
        self.assertEqual(completed.metadata["original_text"], draft)
        self.assertEqual(completed.content, text)

    def test_refusal_replaces_current_reason_and_retains_the_original_choice(self):
        ghost = small_ghost()
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "checkpoint.pickle"
        ghost.checkpoint = path
        first = ghost.begin_batch("choose-house")
        added = apply_goal_changes(first, first.view(), [GoalChange(change="add", goal="build house",
                    reason="shared project", priority=0.8)], evidence_ids=[], appraisal_id=10)
        first.preserve_on_recovery()
        ghost.commit(first)
        second = ghost.begin_batch("refuse-house", new_tick=True)
        apply_goal_changes(second, second.view(), [GoalChange(change="refuse", goal="build house",
                    reason="resentment about dismissed work", priority=0.8)], evidence_ids=[], appraisal_id=11)
        second.set_gwt(GwtTurnRecord(tick_id=second.tick_id, slot_id="main", summary="Refused the house project."),
                       CycleState(tick_id=second.tick_id, mental_state=FullMentalState()))
        ghost.commit(second)
        reopened = MemoryStore.from_checkpoint(path)
        retained, = (record for record in reopened.all_knoxels.values() if isinstance(record, Intention))
        self.assertNotEqual(retained.id, added[0]["intention_id"])
        self.assertEqual(retained.status, "refused")
        self.assertFalse(retained.active)
        self.assertEqual(retained.metadata["appraisal_id"], 11)
        self.assertEqual(retained.metadata["reason"], "resentment about dismissed work")
        self.assertEqual([choice["appraisal_id"] for choice in retained.metadata["choice_history"]], [10, 11])
