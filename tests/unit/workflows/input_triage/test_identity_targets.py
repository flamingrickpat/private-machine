"""Run identity correction through accepted memory, early triage and the real offline compiler."""
from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from pm import vclock
from pm.bus.bus import BusSystem
from pm.bus.envelopes import Envelope, new_envelope
from pm.context_render.compiler import ExecutionBinding, PromptCompiler, PromptInputs
from pm.context_render.compiler.specification import (
    ParameterOverride,
    SpecificationLoader,
)
from pm.context_render.prompt import RenderSettings
from pm.host.application import Application
from pm.llm.generation import GenerationSettings
from pm.memory.bash_view import MemoryBashTarget
from pm.memory.dependencies import capture_source
from pm.memory.entity_history import (
    EntityClaimEvidence,
    EntityContextClaim,
    EntityContextKey,
    EntityContextProposal,
)
from pm.memory.store import MemoryStore
from pm.paths import REPO_ROOT
from pm.records.base import Provenance, RecordScope
from pm.records.cycle_state import PersonaConfig
from pm.records.enums import EntityClass, FeatureType, InterlocusType, SourceKind
from pm.records.memory_records import Entity, Feature, RealityRecord
from workflows.entity_context.owner import EntityContextOwner, claim_identity
from workflows.entity_context.projection import validate_entity_context
from workflows.entity_context.schemas import EntityContextView, EntityProjectionQuery
from workflows.input_triage.compiler import TRIAGE_SPEC, TriageTarget
from workflows.input_triage.entity_updates import capture_entity_extraction
from workflows.input_triage.host import InputTriage
from workflows.input_triage.projection import capture_triage
from workflows.input_triage.references import TriageReferences
from workflows.input_triage.schemas import InputTriageRequest


class IdentityTargetTests(unittest.TestCase):
    def setUp(self) -> None:
        self.store = MemoryStore(PersonaConfig(user_name="Alex", companion_name="Indigo"))
        batch = self.store.begin_batch("people", embed=False)
        self.observer = batch.create(Entity(content="Indigo", aliases=[], entity_class=EntityClass.Self))
        self.peer = batch.create(Entity(content="Remy", aliases=[], entity_class=EntityClass.Human))
        self.speaker = batch.create(Entity(content="Alex", aliases=[], entity_class=EntityClass.Human))
        self.other_room = batch.create(RealityRecord(content="Other room"))
        batch.preserve_on_recovery()
        self.store.commit(batch)
        self.owner = EntityContextOwner(self.store)
        self.target = MemoryBashTarget(self.store, "read", recovery_only=True)
        self.triage = InputTriage("input_triage", Application(BusSystem(), []), None, ghost=self.store,
            working_target=self.target, runtime_root=Path(self.enterContext(TemporaryDirectory())),
            workflow=REPO_ROOT / "workflows/input_triage/input_triage.workflow.md", tools_factory=None)
        self.triage.entity_context_owner = self.owner

    def say(self, speaker: Entity, text: str, scope: RecordScope | None = None) -> Feature:
        """Commit a public line in one reality."""
        batch = self.store.begin_batch(f"line-{len(self.store.all_features)}", embed=False)
        message = batch.create(Feature(content=text, feature_type=FeatureType.Dialogue, causal=True, scope=scope or RecordScope(),
            entity_id=speaker.id, addressee_entity_id=self.observer.id, interlocus=InterlocusType.Public,
            provenance=Provenance(source_kind=SourceKind.User)))
        batch.preserve_on_recovery()
        self.store.commit(batch)
        return message

    def remember(self, line: Feature, name: str) -> str:
        """Create a real accepted quotation and return the correction target."""
        view = self.store.snapshot(capture=False)
        key = EntityContextKey(subject_entity_id=line.entity_id, observer_entity_id=self.observer.id, scope=line.scope)
        evidence = EntityClaimEvidence(source=capture_source(view, line.id, current_head=True), exact_quote=line.content)
        claim = EntityContextClaim(layer="background", claim_key=name, statement=line.content, epistemic_kind="report",
            confidence=.7, evidence=[evidence], observed_at_utc=line.timestamp_world_begin,
            applicable_from_utc=line.timestamp_world_begin)
        identity = f"remember-{line.id}"
        proposal = EntityContextProposal(proposal_id=identity, key=key, producer="immediate", claims=[claim],
                                         parent_receipt_id=self.owner.current_head(view, key))
        batch = self.store.begin_batch(identity, embed=False)
        result = self.owner.stage_update(batch, proposal)
        self.assertEqual(result.disposition, "staged")
        batch.preserve_on_recovery()
        self.store.commit(batch)
        return claim_identity(identity, 0)

    def prepare(self, messages: list[Feature]) -> InputTriageRequest:
        """Use the host's normal memory snapshot and serialized request."""
        batch: list[Envelope] = []
        for message in messages:
            batch.append(new_envelope("user_input", "data", "user.input", f"input-{message.id}",
                                      {"knoxel_id": message.id}))  # pm-lint: allow PM005 -- input envelope serialization
        self.triage.invocation_id = "triage-identities"
        self.triage.last_environment = self.target.open("triage-identities")
        return InputTriageRequest.model_validate(self.triage.prepare_input(batch))

    def test_self_reports_remain_addressable_under_local_and_compiler_caps(self) -> None:
        first = self.remember(self.say(self.speaker, "Call me Al."), "identity.name")
        repeat = self.remember(self.say(self.speaker, "Call me Al."), "identity.name")
        other = self.remember(self.say(self.speaker, "I teach."), "employment")
        current = self.say(self.speaker, "Actually, please use Alex.")
        view = self.store.snapshot(capture=False)
        limited = capture_entity_extraction(self.owner, view, subject_ids=[self.speaker.id], incoming_speakers=True,
            observer_entity_id=self.observer.id, source_ids=[current.id], evidence_ids=[current.id],
            as_of_utc=vclock.utcnow(), token_budget=120)
        context = limited.families[0].context
        self.assertEqual({row.claim.claim_id for row in context.claims}, {first, repeat})
        self.assertEqual(context.omitted_claim_count, 1)
        wire = context.model_dump_json()  # pm-lint: allow PM007 -- replay the exact stored projection
        restored = EntityContextView.model_validate_json(wire)
        self.assertTrue(restored.query.require_identity)
        validate_entity_context(self.store, restored, as_of_utc=vclock.utcnow())
        ordinary = EntityProjectionQuery(key=context.key, token_budget=120)
        self.assertNotIn("require_identity", ordinary.model_dump_json())  # pm-lint: allow PM007 -- historical query fingerprint
        request = self.prepare([current])
        spec = SpecificationLoader(overrides=(ParameterOverride(name="candidate_cap", value=1),
            ParameterOverride(name="minimum_score", value=1.0))).load(TRIAGE_SPEC)
        snapshot = capture_triage(request, spec.projection)
        required = {row.claim_id for row in snapshot.candidates if row.required and row.claim_id}
        self.assertEqual(required, {first, repeat})
        binding = ExecutionBinding(endpoint_id="deterministic", model_profile="test", bundle_id="local",
            render_settings=RenderSettings(context_window=32000, reserved_output_tokens=4096, input_fraction=.8),
            generation=GenerationSettings())
        plan = PromptCompiler().compile(TriageTarget.for_request(request).contract, spec, binding)
        prompt = plan.build(snapshot, PromptInputs().capture(plan, snapshot))
        refs = TriageReferences.from_prompt(request, prompt)
        self.assertEqual(set(refs.correction_ids.values()), {first, repeat})
        self.assertEqual(set(refs.challenge_ids.values()), {first, repeat})
        self.assertNotIn(other, refs.correction_ids.values())

    def test_a_speaker_does_not_open_another_speakers_scope(self) -> None:
        room = RecordScope(reality_id=self.other_room.id)
        self.remember(self.say(self.speaker, "In this room I go by Red.", room), "identity.name")
        request = self.prepare([self.say(self.speaker, "Hello."), self.say(self.peer, "Hi.", room)])
        extraction = request.entity_extraction_input
        assert extraction is not None
        self.assertEqual([(item.key.subject_entity_id, item.key.scope) for item in extraction.families],
                         [(self.speaker.id, RecordScope()), (self.peer.id, room)])
        self.assertNotIn("I go by Red", capture_triage(request, "world-history-v3").model_dump_json())  # pm-lint: allow PM007 -- compiler input inspection
