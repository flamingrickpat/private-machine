"""Check quotation authorization with real records and a reduced compiler view."""
from __future__ import annotations

from pm.context_render.compiler import (BuildSnapshot, Candidate, Detail, ExecutionBinding, PreparedView, PromptCompiler,
                                        PromptInputs, ResolvedSpec, SourcePolicy, TaskContract)
from pm.context_render.prompt import RenderSettings
from pm.context_render.turns import Role, Turn
from pm.llm.generation import GenerationSettings
from pm.records.base import Provenance
from pm.records.enums import FeatureType, InterlocusType, SourceKind
from pm.records.memory_records import Feature
from tests.unit.workflows.entity_context.test_perspective_updates import PerspectiveUpdatesFixture
from workflows.entity_context.schemas import EntityClaimDraft, EntityExtractionDraft
from workflows.input_triage.entity_updates import capture_entity_extraction
from workflows.input_triage.compiler import accepted_entity_proposals
from workflows.input_triage.projection import CHALLENGE, CLAIM_SOURCE, CORRECTION, EVENT, EVIDENCE
from workflows.input_triage.references import TriageReferences
from workflows.input_triage.schemas import InputTriageRequest, TriageEvidence
from workflows.main_cognition.cycle_work import CycleRequest
from workflows.main_cognition.schemas import Stimulus


class DisplayedQuoteTests(PerspectiveUpdatesFixture):

    def test_only_the_fitted_extractive_view_can_authorize_a_report_quote(self) -> None:
        retained = "I am usually up around six"
        removed = "on workdays"
        old = self.message
        batch = self.store.begin_batch("new-input", embed=False)
        current = batch.create(Feature(content="Please remember my availability.", feature_type=FeatureType.Dialogue,
            causal=True, entity_id=self.partner.id, addressee_entity_id=self.observer.id, interlocus=InterlocusType.Public,
            timestamp_world_begin=self.now, timestamp_world_end=self.now, provenance=Provenance(source_kind=SourceKind.User)))
        self.store.commit(batch)
        view = self.store.snapshot(capture=False)
        extraction = capture_entity_extraction(self.owner, view, subject_ids=[self.partner.id],
            observer_entity_id=self.observer.id, source_ids=[current.id], evidence_ids=[current.id, old.id],
            as_of_utc=current.timestamp_world_begin, token_budget=3000)
        meanings = {item.dependency.record_id: item.dependency.fingerprint for item in extraction.sources}
        evidence = TriageEvidence(record_fingerprints=meanings, commit_ids=extraction.input_commit_ids,  # pm-lint: allow PM005 -- captured source meanings by record ID
                                  current_head_ids=[current.id, old.id])
        request = InputTriageRequest(entity_extraction_input=extraction, evidence=evidence, guidance_tick=None,
            source_fingerprints={current.id: evidence.record_fingerprints[current.id]},  # pm-lint: allow PM005 -- captured meaning by event ID
            cycle=CycleRequest(stimuli=[Stimulus(knoxel_id=current.id, text=current.content)]))
        contract = TaskContract(prompt_id="quote-check", contract_version="1", required_sources=("current",),
            optional_sources=("older",), citation_fields=(EVENT, EVIDENCE, CLAIM_SOURCE, CORRECTION, CHALLENGE), use_local_aliases=True)
        spec = ResolvedSpec(prompt_id=contract.prompt_id, contract_version="1", layout=("current", "older"),
            sources=(SourcePolicy(source="older", preferred_detail="brief", alternatives=()),))
        binding = ExecutionBinding(endpoint_id="deterministic", model_profile="test", bundle_id="local",
            render_settings=RenderSettings(context_window=32000, reserved_output_tokens=4096, input_fraction=.8),
            generation=GenerationSettings())
        brief = PreparedView(detail=Detail.Brief, turn=Turn(Role.User, retained), preserved_fields=("quote",),
            cite_fields=(CLAIM_SOURCE,), artifact_id="retained-sentence")
        candidates = (
            Candidate(key="current", source="current", required=True, record_id=current.id,
                      turn=Turn(Role.User, current.content), cite_fields=(EVENT, EVIDENCE, CLAIM_SOURCE)),
            Candidate(key="older", source="older", record_id=old.id, turn=Turn(Role.User, old.content),
                      views=(brief,), protected_fields=("quote",), cite_fields=(EVIDENCE, CLAIM_SOURCE)),
        )
        snapshot = BuildSnapshot(invocation_id="quote-check", phase="classify", scope="test", state_revision=1, candidates=candidates)
        plan = PromptCompiler().compile(contract, spec, binding)
        built = plan.build(snapshot, PromptInputs().capture(plan, snapshot))
        self.assertEqual(built.decisions[1].detail, Detail.Brief)
        self.assertIn(retained, built.rendered.raw_text)
        self.assertNotIn(removed, built.rendered.raw_text)
        refs = TriageReferences.from_prompt(request, built)
        self.assertNotIn(old.id, refs.evidence_ids.values())
        original = EntityClaimDraft(subject_entity_id=self.partner.id, source_ids=list(refs.claim_source_ids),
            exact_quote=retained, statement=retained, layer="situation", claim_key="retained", epistemic_kind="report", confidence=.9)
        hidden = original.model_copy()
        hidden.claim_key = "hidden-quote"
        hidden.exact_quote = removed
        omitted: list[str] = []
        proposals = accepted_entity_proposals(extraction, EntityExtractionDraft(claims=[original, hidden]), refs, omitted)
        self.assertEqual(len(proposals), 1)
        self.assertEqual([claim.statement for claim in proposals[0].claims], [retained])
        self.assertEqual(len(omitted), 1)
        self.assertTrue(omitted[0].startswith("hidden-quote: "))
        self.assertIn("The quote must occur in both the displayed source and its original.", omitted[0])
