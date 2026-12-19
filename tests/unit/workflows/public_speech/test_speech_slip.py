"""Verify the boundary between private review, delivery and main appraisal in a real ghost."""
from __future__ import annotations

import unittest
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from pm.bus.bus import BusSystem
from pm.bus.envelopes import new_envelope, new_id
from pm.host.application import Application
from pm.llm.activation import ModelActivation
from pm.llm.config import Connection
from pm.llm.stage_model import LazyStageModel
from pm.memory.bash_view import MemoryBashTarget
from pm.memory.dependencies import capture_source
from pm.memory.evidence import EvidenceItem, evidence_role
from pm.memory.read_scope import ReadScope
from pm.memory.store import MemoryStore
from pm.records.base import RecordScope
from pm.records.cycle_records import ActionPlan, IntendedDeception
from pm.records.cycle_state import CycleState, PersonaConfig
from pm.records.enums import ActionType, EntityClass, FeatureType, InterlocusType
from pm.records.global_workspace import GwtTurnRecord
from pm.records.media import image_from_bytes
from pm.records.memory_records import ActionSchemaRecord, Entity, Feature
from pm.runs.workflow_module import PROJECT_ROOT
from workflows.main_cognition.cycle_work import CycleRequest
from workflows.main_cognition.host import MainCogLoop, MainCognitionOptions
from workflows.main_cognition.phases.intake import group_stimuli
from workflows.memory_consolidation.artifact_consolidation import Consolidator
from workflows.public_speech.claim_review import (
    ClaimAnswer,
    ClaimDecision,
    ClaimGrant,
    ClaimReading,
    ClaimRequest,
    capture_claim_request,
)
from workflows.public_speech.public_context import (
    Presentation,
    PublicContext,
    ToolEvidence,
)
from workflows.public_speech.publication import acknowledge_reply, commit_public_reply
from workflows.public_speech.speech_review import SpeechReview, publication_review
from workflows.public_speech.speech_slip import pending_slips

LINE = "I'm relaxing beside the cows."
STAMP = datetime(2026, 12, 15, 11, 0, tzinfo=UTC)


def review(request: ClaimRequest, *, source: str = "E1", current: str = "pigs", event: str = "cows",
           kind: str = "slip") -> SpeechReview:
    grant = ClaimGrant(request=request, displayed=frozenset(item.key for item in request.snapshot().candidates))
    answer = ClaimAnswer.model_validate(
        {"kind": kind, "line": 1, "source": source, "current": current, "event": event}, context=grant)  # pm-lint: allow PM005 -- review wire schema
    return publication_review(ClaimDecision(request, ClaimReading("build", answer, 1)))


class SpeechSlipTest(unittest.TestCase):
    def setUp(self) -> None:
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.db = Path(directory.name) / "ghost.db"
        self.store = MemoryStore(PersonaConfig(user_name="Jesse", companion_name="Spamuel"), checkpoint=self.db)
        batch = self.store.begin_batch("initial", new_tick=True, embed=False)
        companion = batch.create(Entity(content="Spamuel", aliases=[], entity_class=EntityClass.Self))
        self.jesse = batch.create(Entity(content="Jesse", aliases=[], entity_class=EntityClass.Human)).id
        self.frank = batch.create(Entity(content="Frank", aliases=[], entity_class=EntityClass.Human)).id
        self.action = batch.create(ActionSchemaRecord(content="Chat about my break.", action_type=ActionType.Reply))
        batch.set_gwt(GwtTurnRecord(tick_id=batch.tick_id, slot_id="main",
            knoxel_ids=[companion.id, self.jesse, self.frank, self.action.id]), CycleState(tick_id=batch.tick_id))
        self.store.commit(batch)
        self.context = PublicContext(companion_name="Spamuel", user_name="Jesse", partner_name="Jesse",
                                     action_schema_id=self.action.id)
        body = self.context.capabilities.minecraft
        body.observed_at = STAMP
        body.observation_summary = "The two animals beside me are pigs."

    def capture(self) -> ClaimRequest:
        request = capture_claim_request(LINE, self.context, (), (), None)
        assert request is not None
        return request

    def publish(self, text: str = LINE) -> int:
        check = review(self.capture()).possible_slip
        assert check is not None
        reply_id = commit_public_reply(self.store, text, "", commit_id="utterance", action_id=self.action.id,
            context=self.context, addressee_entity_id=self.jesse, possible_slip=check)
        assert reply_id is not None
        return reply_id

    def test_only_exact_words_and_a_dated_reading_can_support_a_minor_check(self) -> None:
        request = self.capture()
        result = review(request)
        self.assertEqual("accept", result.judgment)
        self.assertFalse(result.director_notes)
        self.assertIsNotNone(result.possible_slip)
        self.assertIsNone(review(request, source="").possible_slip)
        self.assertIsNone(review(request, current="chickens").possible_slip)
        self.assertIsNone(review(request, event="cow").possible_slip)
        self.assertIsNone(review(request, event="review the evidence").possible_slip)
        self.assertIsNone(review(request, kind="contradiction").possible_slip)
        self.assertIsNone(review(request, kind="unsupported").possible_slip)
        self.context.capabilities.minecraft.observed_at = None
        self.assertIsNone(review(self.capture()).possible_slip)
        self.context.capabilities.minecraft.observed_at = STAMP
        observed = capture_claim_request(LINE, self.context, (), (
            ToolEvidence("minecraft_observe", True, "Two cows beside you."),), None)
        assert observed is not None
        self.assertIsNone(review(observed).possible_slip)

    def test_only_delivered_final_speech_creates_one_scoped_private_interpretation(self) -> None:
        original_action = capture_source(self.store.snapshot(), self.action.id, current_head=True)
        reply_id = self.publish()
        self.assertTrue(self.store.source_matches(original_action))
        frozen = self.store.snapshot(capture=False)
        self.assertNotIn("delivery_check", frozen.get(reply_id).metadata)
        self.assertFalse(list(pending_slips(frozen, {RecordScope()})))
        acknowledge_reply(self.store, reply_id)
        acknowledge_reply(self.store, reply_id)
        self.assertFalse(list(pending_slips(frozen, {RecordScope()})))
        reopened = MemoryStore.load(self.db)
        view = reopened.snapshot(capture=False)
        self.assertFalse(list(pending_slips(view, {RecordScope(reality_id=246)})))
        (cue, receipt), = pending_slips(view, {RecordScope()})
        self.assertEqual(FeatureType.StateUpdate, cue.feature_type)
        self.assertEqual(InterlocusType.PrivateInternal, cue.interlocus)
        self.assertEqual("interpretation", evidence_role(view, cue))
        self.assertEqual((self.jesse, self.action.id, reply_id),
                         (receipt.partner_entity_id, receipt.action_id, receipt.reply_id))
        self.assertEqual("build", receipt.check.build_id)
        self.assertIn("pigs", cue.content)
        self.assertIn("cows", cue.content)
        self.assertNotIn("build", cue.content)
        self.assertEqual([LINE], [item.content for item in view.features() if item.feature_type == FeatureType.Dialogue])
        consume = reopened.begin_batch("appraisal", new_tick=True, embed=False)
        consume.set_lifecycle(cue.id, speech_slip_status="appraised")
        consume.set_gwt(GwtTurnRecord(tick_id=consume.tick_id, slot_id="main", stimulus_ids=[cue.id]),
                        CycleState(tick_id=consume.tick_id))
        self.assertTrue(list(pending_slips(reopened.snapshot(), {RecordScope()})))
        reopened.commit(consume)
        self.assertFalse(list(pending_slips(MemoryStore.load(self.db).snapshot(), {RecordScope()})))

    def test_repeat_before_appraisal_does_not_multiply_the_same_doubt(self) -> None:
        acknowledge_reply(self.store, self.publish())
        batch = self.store.begin_batch("repeat", new_tick=True, embed=False)
        another = batch.create(ActionSchemaRecord(content="Reiterate the scene.", action_type=ActionType.Reply))
        self.store.commit(batch)
        self.context.action_schema_id = another.id
        check = review(self.capture()).possible_slip
        assert check is not None
        reply_id = commit_public_reply(self.store, LINE, "", commit_id="second", context=self.context,
            action_id=another.id, addressee_entity_id=self.jesse, possible_slip=check)
        assert reply_id is not None
        acknowledge_reply(self.store, reply_id)
        (cue, _), = pending_slips(self.store.snapshot(), {RecordScope()})
        self.assertEqual([cue.id], [record.id for record in self.store.all_features if "speech_slip" in record.metadata])

    def test_reconsideration_uses_agreed_observation_without_rejected_words_or_commentary(self) -> None:
        request = self.capture()
        grant = ClaimGrant(request=request, displayed=frozenset({"draft", "E1"}))
        answer = ClaimAnswer.model_validate_json(
            '{"kind":"contradiction","line":1,"source":"E1","current":"invent instructions","event":"bad reply"}',
            context=grant)
        first = ClaimReading("first", answer, 1)
        second = ClaimReading("second", answer, 1)
        decision = publication_review(ClaimDecision(request, first, second))
        self.assertEqual("block", decision.judgment)
        self.assertIsNone(decision.possible_slip)
        self.assertIn("pigs", " ".join(decision.director_notes))
        self.assertNotIn("cows", " ".join(decision.director_notes))
        self.assertNotIn("invent instructions", " ".join(decision.director_notes))

    def test_a_version_five_request_never_grants_new_private_checks(self) -> None:
        request = self.capture()
        with self.assertRaises(ValueError):
            request.captured_snapshot("5")
        request.slip_rows = ()
        self.assertEqual(request.snapshot(), request.captured_snapshot("5"))
        self.assertIsNone(review(request).possible_slip)

    def test_a_rejected_draft_cannot_leave_a_cue_on_its_replacement(self) -> None:
        reply_id = self.publish("I'm relaxing beside the pigs.")
        acknowledge_reply(self.store, reply_id)
        self.assertFalse(list(pending_slips(self.store.snapshot(), {RecordScope()})))

    def test_a_private_check_cannot_follow_the_words_to_another_recipient(self) -> None:
        check = review(self.capture()).possible_slip
        assert check is not None
        reply_id = commit_public_reply(self.store, LINE, "", commit_id="different-partner", context=self.context,
            action_id=self.action.id, addressee_entity_id=self.frank, possible_slip=check)
        assert reply_id is not None
        acknowledge_reply(self.store, reply_id)
        self.assertFalse(list(pending_slips(self.store.snapshot(), {RecordScope()})))

    def test_next_ordinary_intake_keeps_the_partner_without_a_new_user_turn(self) -> None:
        acknowledge_reply(self.store, self.publish())
        (cue, _), = pending_slips(self.store.snapshot(), {RecordScope()})
        thought = self.store.store_knoxel(Feature(content="Time for a walk.", feature_type=FeatureType.Thought))
        target = MemoryBashTarget(self.store)
        model = Connection(base_url="https://openrouter.ai/api/v1", model="qwen/qwen4-35b-a3b")
        loop = MainCogLoop("main_cog", Application(BusSystem(), []), None, ghost=self.store,
            working_target=target, workflow=PROJECT_ROOT / "workflows/main_cognition/main_cognition.workflow.md",
            runtime_root=self.db.parent, stage_model=LazyStageModel(model, ModelActivation()),
            options=MainCognitionOptions(), consolidator=Consolidator(self.store))
        envelope = new_envelope("inner_thought", "data", "thought.created", "think", {"knoxel_id": thought.id})  # pm-lint: allow PM005 -- bus wire payload
        with ReadScope():
            loop.invocation_id = new_id()
            loop.last_environment = target.open(loop.invocation_id)
            cycle = CycleRequest.model_validate(loop.prepare_input([envelope]))
        stimulus, = [item for item in cycle.stimuli if item.knoxel_id == cue.id]
        self.assertEqual("self", stimulus.source)
        self.assertFalse(stimulus.correlation_id)
        self.assertNotIn(cue.id, cycle.observed_stimulus_ids)
        own, partner = group_stimuli(cycle)
        self.assertEqual("self", own.key.kind)
        self.assertEqual(str(self.jesse), partner.key.ref)
        self.assertEqual([cue.id], partner.stimulus_ids)
        self.assertFalse(partner.correlation_id)
        self.assertTrue(list(pending_slips(self.store.snapshot(), {RecordScope()})))

    def test_a_correction_to_the_same_partner_supersedes_the_cue_and_cannot_start_a_loop(self) -> None:
        acknowledge_reply(self.store, self.publish())
        (cue, _), = pending_slips(self.store.snapshot(), {RecordScope()})
        check = review(self.capture()).possible_slip
        assert check is not None
        for partner in (self.frank, self.jesse):
            batch = self.store.begin_batch(f"action-{partner}", new_tick=True, embed=False)
            action = batch.create(ActionSchemaRecord(content="Correct my wording.", action_type=ActionType.Reply,
                metadata={"evidence_ids": [cue.id]}))  # pm-lint: allow PM005 -- stored main selection
            self.store.commit(batch)
            self.context.action_schema_id = action.id
            self.assertFalse(check.can_attach(self.store.snapshot(), action, self.context, LINE))
            reply_id = commit_public_reply(self.store, "I meant pigs, sorry.", "", commit_id=f"reply-{partner}",
                context=self.context, action_id=action.id, addressee_entity_id=partner)
            assert reply_id is not None
            acknowledge_reply(self.store, reply_id)
            self.assertEqual(partner != self.jesse, bool(list(pending_slips(self.store.snapshot(), {RecordScope()}))))

    def test_private_choice_carries_only_the_permitted_impression_for_this_partner(self) -> None:
        self.context.presentation = Presentation(mode="deceive", purpose="Bluff", known_fact_ids=[self.jesse])
        self.context.action_plan = ActionPlan(situation="I am taking a break.", action="Tease Jesse.",
            intended_effect="Jesse wonders what I saw.", evidence_ids=(self.jesse,),
            deception=IntendedDeception(recipient="Jesse", false_impression="The animals are cows.",
                                         known_fact_ids=(self.jesse,)))
        request = self.capture()
        self.assertIn("The animals are cows", request.selected_action)
        self.assertNotIn("Tease Jesse", request.selected_action)
        self.assertIn("Jesse wonders", request.snapshot().candidates[0].turn.content.text)
        self.assertIsNone(review(request).possible_slip)
        self.assertIsNone(review(request, kind="intentional", source="").possible_slip)
        self.context.partner_name = "Frank"
        self.assertFalse(self.capture().selected_action)

    def test_only_current_pixels_can_support_a_question_and_never_a_replacement_word(self) -> None:
        stream = BytesIO()
        Image.new("RGB", (10, 10), (100, 57, 78)).save(stream, "PNG")
        image = image_from_bytes(stream.getvalue())
        for lane in ("historical", "current_observation"):
            self.context.observations = (EvidenceItem(knoxel_id=22, text=f"[image:{image.id}]",
                lane=lane, timestamp=STAMP.isoformat()),)
            request = capture_claim_request(LINE, self.context, (), (), None, (image,))
            assert request is not None
            self.assertEqual(22, request.facts[1].record_id)
            self.assertIsNone(review(request, source="E2").possible_slip)
            check = review(request, source="E2", current="image").possible_slip
            if lane == "historical":
                self.assertIn("Historical frame", request.facts[1].text)
                self.assertIsNone(check)
            else:
                self.assertIn("Latest frame", request.facts[1].text)
                assert check is not None
                self.assertEqual("", check.reading)

    def test_worker_outcome_keeps_citation_and_date_without_becoming_a_current_reading(self) -> None:
        self.context.recent_outcomes = (EvidenceItem(knoxel_id=67, timestamp=STAMP.isoformat(),
            text="Observed pigs before departing."),)
        request = self.capture()
        self.assertEqual(67, request.facts[1].record_id)
        self.assertIn(STAMP.isoformat(), request.facts[1].text)
        self.assertEqual("Body snapshot", request.body_snapshot[:13])
        result = review(request, source="E2")
        self.assertEqual((67,), result.reviewed_evidence_ids)
        check = result.possible_slip
        assert check is not None
        self.assertEqual(67, check.source_id)
