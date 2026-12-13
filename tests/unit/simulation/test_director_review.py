"""Exercise the host decisions between a reviewer, its writer and the delivery ledger."""
from datetime import datetime, timezone
import unittest

from pydantic import ValidationError

from pm.context_render.prompt import RenderSettings
from pm.context_render.turns import Role
from pm.runs.review import FindingSeverity
from simulation import rendering
from simulation.actor_writer import ActorWriterRecipe, DEFAULT_ACTOR_RECIPE
from simulation.actors import ActorIdentity
from simulation.agents import ActorContext, DraftRequest, RejectedDraft
from simulation.director_review import FactDeliveries, Issue, ReviewAnswer, ReviewCase, ReviewFinding, ReviewTask, StageAnswer
from simulation.plans import ActorTurn


class DirectorReviewTests(unittest.TestCase):
    def test_writer_gets_only_host_direction_even_for_an_archived_rejection(self) -> None:
        now = datetime(2026, 6, 12, 12, tzinfo=timezone.utc)
        context = ActorContext(identity=ActorIdentity(speaker_name="Blue", companion_name="Green",
            continuity_at=now, source_checkpoint_sha256="local"), at=now, scene="A walk at the edge of the woods.",
            intent="Share a location.", current_facts=[], conversation=[])
        answer = ReviewAnswer(findings=(
            ReviewFinding(severity=FindingSeverity.Critical, kind=Issue.Imprecision, quote="forest"),
            ReviewFinding(severity=FindingSeverity.Error, kind=Issue.Event, quote="built a castle", direction_id=1)))
        case = ReviewCase(task=ReviewTask.Actor, subject="forest; built a castle", required="",
                          optional=(), directions=("The path passes the meadow.",))
        self.assertEqual(answer.notes(case), case.directions)
        recipe = ActorWriterRecipe.load(DEFAULT_ACTOR_RECIPE)
        original = DraftRequest(context=context)
        retry = DraftRequest(context=context, director_notes=answer.notes(case),
            rejected_drafts=[RejectedDraft(draft=ActorTurn(content="Rejected draft"), reason="Audit rationale")])
        settings = RenderSettings(context_window=32000, input_fraction=.8, reserved_output_tokens=1024)
        before = rendering.render_simulation_prompt(rendering.actor_writer_input(original, recipe), settings)
        after = rendering.render_simulation_prompt(rendering.actor_writer_input(retry, recipe), settings)
        self.assertEqual(tuple(turn.role for turn in after.turns), (Role.System, Role.User))
        self.assertEqual(after.raw_text, before.raw_text + "\n\nDirector notes:\nThe path passes the meadow.")

    def test_only_eligible_deliveries_count_and_unreported_facts_stay_pending(self) -> None:
        case = ReviewCase(task=ReviewTask.Stage, required="actor delivery", subject="want to go?", optional=(),
                          allowed_evidence=(FactDeliveries(fact_id="invitation", delivery_ids=("delivered",)),))
        pending = StageAnswer.model_validate_json('{"step_complete":true,"findings":[],"supported":[]}', context=case)
        self.assertFalse(pending.step_complete)
        with self.assertRaises(ValidationError):
            StageAnswer.model_validate_json('{"step_complete":true,"findings":[],'
                '"supported":[{"fact_id":"invitation","delivery_ids":["other-recipient"]}]}', context=case)

    def test_stage_director_sees_exact_time_restriction_before_citing_later_turns(self) -> None:
        case = ReviewCase(task=ReviewTask.Stage, required="turn:8 I am drawing. turn:9 Who wrote it?",
            subject="Who wrote it?", optional=(), allowed_evidence=(
                FactDeliveries(fact_id="note", delivery_ids=("turn:8",)),
                FactDeliveries(fact_id="author", delivery_ids=("earlier:2", "turn:8", "turn:9"))),
            earlier_source_by_delivery={"earlier:2": "delivery:2"})
        contract = next(row for row in case.snapshot("review").candidates if row.key == "rules")
        self.assertIn("Only eligible delivery IDs for note: turn:8", contract.turn.content.text.splitlines())
        self.assertNotIn("earlier:2", contract.turn.content.text)
        with self.assertRaisesRegex(ValidationError, "Eligible delivery IDs for note: turn:8"):
            StageAnswer.model_validate_json('{"step_complete":true,"findings":[],'
                '"supported":[{"fact_id":"note","delivery_ids":["turn:9"]}]}', context=case)
