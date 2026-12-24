"""Use real intake, prompt grants, accepted receipts and SQLite with explicit model decisions."""
from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from pydantic import ValidationError

from pm import vclock
from pm.bus.bus import BusSystem
from pm.bus.envelopes import Envelope, new_envelope
from pm.context_render.compiler import (
    ExecutionBinding,
    PromptCompiler,
    PromptInputs,
    ResolvedSpec,
)
from pm.context_render.prompt import RenderSettings
from pm.context_render.window import ShardContextRequest
from pm.host.application import Application
from pm.llm.generation import GenerationSettings
from pm.memory.bash_view import MemoryBashTarget
from pm.memory.conversation import conversation_context
from pm.memory.snapshot import Snapshot
from pm.memory.store import MemoryStore
from pm.paths import REPO_ROOT
from pm.records.base import Provenance, RecordScope
from pm.records.conversation import ConversationAction, ConversationContext
from pm.records.cycle_state import PersonaConfig
from pm.records.enums import EntityClass, FeatureType, InterlocusType, SourceKind
from pm.records.memory_records import Entity, Feature
from workflows.cognitive_control.host import CognitiveControl
from workflows.input_triage.compiler import TRIAGE_SPEC, TriageTarget
from workflows.input_triage.host import InputTriage
from workflows.input_triage.projection import capture_triage
from workflows.input_triage.references import TriageReferences
from workflows.input_triage.schemas import (
    ConversationDraft,
    EarlyTriageAssessment,
    InputClassification,
    InputTriageRequest,
)
from workflows.main_cognition.schemas import TriageItem
from workflows.public_speech.publication import acknowledge_reply, exchange_record
from workflows.public_speech.user_input import UserInputProxy


class ConversationCase(unittest.TestCase):
    """Capture genuine partner messages, compile the prompt and accept decisions in memory."""

    def setUp(self) -> None:
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.store = MemoryStore(PersonaConfig(user_name="Jesse", companion_name="Spamuel"))
        self.jesse = self.store.store_knoxel(Entity(content="Jesse", aliases=[], entity_class=EntityClass.Human))
        self.frank = self.store.store_knoxel(Entity(content="Frank", aliases=[], entity_class=EntityClass.Human))
        self.store.store_knoxel(Entity(content="Spamuel", aliases=[], entity_class=EntityClass.Self))
        self.store.accept_import()
        application = Application(BusSystem(), [])
        self.control = CognitiveControl("control", application, None, ghost=self.store)
        self.control.enable_input_triage()
        self.proxy = UserInputProxy("user_input", application, self.store, print)
        self.proxy.cognitive_control = self.control
        self.target = MemoryBashTarget(self.store, "read", recovery_only=True)
        self.triage = InputTriage("input_triage", application, None, ghost=self.store,
            working_target=self.target, runtime_root=self.root,
            workflow=REPO_ROOT / "workflows/input_triage/input_triage.workflow.md", tools_factory=None)
        self.triage.cognitive_control = self.control

    def context(self, view: Snapshot, *, partner: int | None = None) -> ConversationContext:
        partner_id = partner if partner is not None else self.jesse.id
        audience = ShardContextRequest(companion_name="Spamuel", user_name="Jesse", as_of_utc=vclock.utcnow(),
            main_tick=None, partner_entity_id=partner_id)
        return conversation_context(view, partner_entity_id=partner_id, scope=RecordScope(), audience=audience)

    def incoming(self, text: str, *, speaker: str = "Jesse") -> Envelope:
        correlation = self.proxy.submit(text, speaker=speaker)
        record = exchange_record(self.store, correlation)
        assert isinstance(record, Feature)
        return new_envelope("user_input", "data", "user.input", correlation,
                            {"knoxel_id": record.id})  # pm-lint: allow PM005 -- input envelope serialization

    def prepare(self, batch: list[Envelope]) -> InputTriageRequest:
        invocation = "triage-" + batch[0].correlation_id
        self.triage.invocation_id = invocation
        self.triage.last_environment = self.target.open(invocation)
        return InputTriageRequest.model_validate(self.triage.prepare_input(batch))

    def references(self, request: InputTriageRequest) -> TriageReferences:
        spec = ResolvedSpec.load(TRIAGE_SPEC)
        snapshot = capture_triage(request, spec.projection)
        binding = ExecutionBinding(endpoint_id="deterministic", model_profile="test", bundle_id="local",
            render_settings=RenderSettings(context_window=32000, reserved_output_tokens=4096, input_fraction=.8),
            generation=GenerationSettings())
        plan = PromptCompiler().compile(TriageTarget.for_request(request).contract, spec, binding)
        prompt = plan.build(snapshot, PromptInputs().capture(plan, snapshot))
        self.assertIn("conversation_changes", prompt.rendered.raw_text)
        return TriageReferences.from_prompt(request, prompt)

    def classify(self, text: str, action: ConversationAction, *, topic: str | None = None, target: str | None = None,
                 category: str = "Significant") -> int:
        request = self.prepare([self.incoming(text)])
        references = self.references(request)
        check = references.validation(request)
        alias, = check.stimulus_ids
        draft = ConversationDraft(knoxel_id=alias, action=action, topic=topic, target=target)
        item = TriageItem(knoxel_id=alias, category=category, relevance=.8)
        wire = InputClassification(items=[item], conversation_changes=[draft]).model_dump_json()  # pm-lint: allow PM007 -- model response boundary
        validated = InputClassification.model_validate_json(wire, context=check)
        changes = references.resolve_conversation(validated, check, request)
        result = references.resolve_items(validated)
        source_id = result.items[0].knoxel_id
        self.control.accept_triage(EarlyTriageAssessment(source_ids=[source_id], result=result,
            guidance_tick=request.guidance_tick, source_fingerprints=request.source_fingerprints,
            evidence=request.evidence, conversation_changes=changes))
        return source_id


class ConversationTests(ConversationCase):
    def test_followup_correction_and_postponement_survive_checkpoint(self) -> None:
        first = self.classify("Who wrote it?", "open", topic="Who wrote the note?")
        revised = self.classify("Correction. My sister wrote it.", "revise",
            target="Q1", topic="Say back who wrote the note, corrected to my sister.", category="Critical")
        wait = self.classify("The question stays open but it can wait.", "defer", target="Q1")
        frozen = self.store.snapshot()
        matter = self.context(frozen).matters[first]
        self.assertEqual(matter.state, "deferred")
        self.assertEqual(matter.evidence_ids, (first, revised, wait))
        self.assertIn("sister", matter.topic)
        self.assertIsNone(self.context(frozen).quiet_source_id)
        self.store.checkpoint = self.root / "questions.db"
        self.store.save()
        restored = MemoryStore.from_checkpoint(self.store.checkpoint)
        self.assertEqual(self.context(restored.snapshot()), self.context(frozen))
        self.classify("Forget I asked.", "withdraw", target="Q1")
        self.assertFalse(self.context(self.store.snapshot()).matters)
        self.assertIn(first, self.context(frozen).matters)

    def test_other_partner_and_omitted_root_cannot_recover_the_question(self) -> None:
        first = self.classify("Who wrote it?", "open", topic="Who wrote the note?")
        view = self.store.snapshot()
        restricted = self.store.snapshot(set(view.all_knoxels).difference({first}))
        self.assertFalse(self.context(restricted).matters)
        self.assertFalse(self.context(view, partner=self.frank.id).matters)
        other = RecordScope(reality_id=31)
        audience = ShardContextRequest(companion_name="Spamuel", user_name="Jesse", as_of_utc=vclock.utcnow(),
            main_tick=None, partner_entity_id=self.jesse.id, scopes=(other,))
        other_room = conversation_context(view, partner_entity_id=self.jesse.id, scope=other, audience=audience)
        self.assertFalse(other_room.matters)
        self.assertFalse(other_room.recent_dialogue_ids)
        request = self.prepare([self.incoming("Hello."), self.incoming("Forget it.", speaker="Frank")])
        check = self.references(request).validation(request)
        items = [TriageItem(knoxel_id=key, category="Moderate") for key in check.stimulus_ids]
        frank, = [key for key, context in check.conversations.items() if context.partner_entity_id == self.frank.id]
        draft = ConversationDraft(knoxel_id=frank, action="withdraw", target="Q1")
        wire = InputClassification(items=items, conversation_changes=[draft]).model_dump_json()  # pm-lint: allow PM007 -- model response boundary
        with self.assertRaisesRegex(ValidationError, "speaker and reality"):
            InputClassification.model_validate_json(wire, context=check)

    def test_receipt_created_after_historical_cutoff_cannot_leak_an_interpretation(self) -> None:
        first = self.classify("Who wrote it?", "open", topic="Who wrote the note?")
        view = self.store.snapshot()
        receipt, = [item for item in view.features() if item.metadata.get("control_kind") == "input_triage"]
        audience = ShardContextRequest(companion_name="Spamuel", user_name="Jesse", as_of_utc=vclock.utcnow(),
            main_tick=None, partner_entity_id=self.jesse.id, before_creation=receipt.timestamp_creation)
        original = conversation_context(view, partner_entity_id=self.jesse.id, scope=RecordScope(), audience=audience)
        self.assertIn(first, original.recent_dialogue_ids)
        self.assertFalse(original.matters)

    def test_explicit_quiet_is_independent_of_an_open_question(self) -> None:
        first = self.classify("What were you thinking?", "open", topic="What were you thinking?")
        quiet = self.classify("Please say nothing now.", "quiet", category="Critical")
        self.assertEqual(self.context(self.store.snapshot()).quiet_source_id, quiet)
        self.classify("You can talk again.", "resume")
        context = self.context(self.store.snapshot())
        self.assertIsNone(context.quiet_source_id)
        self.assertIn(first, context.matters)

    def test_new_invitation_releases_an_earlier_quiet_request(self) -> None:
        self.classify("Please say nothing now.", "quiet", category="Critical")
        first = self.classify("Can you tell me who wrote it?", "open", topic="Who wrote it?")
        context = self.context(self.store.snapshot())
        self.assertIsNone(context.quiet_source_id)
        self.assertIn(first, context.matters)

    def test_closed_matter_leaves_space_without_resurrecting_old_questions(self) -> None:
        active = self.classify("Where are we?", "open", topic="Where are we?")
        oldest = self.classify("Which direction?", "open", topic="Which direction?")
        for line in range(6):
            self.classify(f"Where is item {line}?", "open", topic=f"Where is item {line}?")
        self.classify("Our location can wait.", "defer", target="Q1")
        self.classify("Who else is here?", "open", topic="Who else is here?")
        context = self.context(self.store.snapshot())
        self.assertEqual(len(context.matters), 8)
        self.assertNotIn(oldest, context.matters)
        self.assertIn(active, context.matters)
        self.classify("Never mind the last question.", "withdraw", target="Q8")
        context = self.context(self.store.snapshot())
        self.assertEqual(len(context.matters), 7)
        self.assertNotIn(oldest, context.matters)

    def test_only_published_explicit_coverage_closes_the_target(self) -> None:
        first = self.classify("Who wrote it?", "open", topic="Who wrote the note?")
        second = self.classify("What now?", "open", topic="What should we do?")
        batch = self.store.begin_batch("reply", embed=False)
        reply = batch.create(Feature(content="Nothing is fine.", feature_type=FeatureType.Dialogue, causal=True,
            override_source="Spamuel", addressee_entity_id=self.jesse.id, interlocus=InterlocusType.Public,
            provenance=Provenance(source_kind=SourceKind.Self, source_ref="Spamuel"),
            metadata={"publication_status": "pending", "answered_matter_ids": [second],  # pm-lint: allow PM005 -- recorded publication fields
                      "responding_to_ids": [first, second]}))
        self.store.commit(batch)
        self.assertEqual(set(self.context(self.store.snapshot()).matters), {first, second})
        acknowledge_reply(self.store, reply.id)
        self.assertEqual(set(self.context(self.store.snapshot()).matters), {first})

    def test_recent_turns_are_scoped_and_do_not_evict_a_question(self) -> None:
        first = self.classify("Who wrote it?", "open", topic="Who wrote the note?")
        for line in range(17):
            self.incoming(f"Line {line}")
        self.incoming("Frank's private thread.", speaker="Frank")
        context = self.context(self.store.snapshot())
        self.assertEqual(len(context.recent_dialogue_ids), 16)
        self.assertNotIn(first, context.recent_dialogue_ids)
        self.assertIn(first, context.matters)
        self.assertEqual(self.store.snapshot().get(context.recent_dialogue_ids[-1]).content, "Line 16")
