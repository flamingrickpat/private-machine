"""Check private perspective evidence and revision rules against the entity store."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from typing import get_args
import unittest

from pm import vclock
from pm.memory.store import MemoryStore
from pm.records.base import Provenance, RecordScope
from pm.records.cycle_state import PersonaConfig
from pm.records.enums import ActionType, EntityClass, FeatureType, FrameEnum, InterlocusType, SourceKind
from pm.records.memory_records import ActionSchemaRecord, Entity, Feature
from workflows.cognitive_control.schemas import ControlConfig
from workflows.entity_context.owner import EntityContextOwner
from workflows.entity_context.schemas import (
    EntityClaimDraft,
    EntityClaimEvidence,
    EntityClaimLayer,
    EntityContextClaim,
    EntityContextKey,
    EntityContextProposal,
    EntityExtractionDraft,
)
from workflows.inner_thought.graph_execution import graph_thought_request
from workflows.inner_thought.graph_host import PrivateCommitOwner, PrivateInquiryOwner, accepted_source_ids
from workflows.inner_thought.inquiry import InquiryRecord
from workflows.inner_thought.nominations import capture_inquiry_grant
from workflows.inner_thought.perspective import (
    ExistingClaimRef, PerspectiveContext, PerspectiveRevisionRequest, capture_perspective_context,
    perspective_rule, render_perspective_context, revision_request, validate_perspective_revision,
)
from workflows.inner_thought.pipeline import IntegrationError, validate_integration
from workflows.inner_thought.schemas import DeliberateAdmission, InnerRequest, IntegrationResult
from pm.context_render.prompt import RenderSettings
from workflows.inner_thought.stages.integrate.rendering import IntegrationEnvelope, load_prompts, render_integration
from pm.memory.dependencies import capture_source


class PerspectiveFixture(unittest.TestCase):
    """A real store with one observer, one subject, staged claims, and the private owner."""

    def setUp(self) -> None:
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path: Path = Path(directory.name) / "perspective.pickle"
        self.store: MemoryStore = MemoryStore(PersonaConfig(user_name="Jesse", companion_name="Spamuel"),
                                              checkpoint=self.path)
        self.now: datetime = datetime(2026, 11, 14, 9, 0)
        previous_clock = vclock.active()
        self.addCleanup(vclock.install, previous_clock)
        vclock.install(vclock.VirtualClock(self.now))
        anchors = self.store.begin_batch("anchors", embed=False)
        self.observer: Entity = anchors.create(Entity(content="Spamuel", aliases=[], entity_class=EntityClass.Self))
        self.partner: Entity = anchors.create(Entity(content="Jesse", aliases=[], entity_class=EntityClass.Human))
        self.peer: Entity = anchors.create(Entity(content="Mara", aliases=[], entity_class=EntityClass.AI))
        anchors.preserve_on_recovery()
        self.store.commit(anchors)
        self.entity_owner: EntityContextOwner = EntityContextOwner(self.store)
        self.limits: ControlConfig = ControlConfig()
        self.owner: PrivateInquiryOwner = PrivateInquiryOwner(self.store,
            commit_owner=PrivateCommitOwner(self.store, None, 0), cancel=Event(), limits=self.limits)
        self.key: EntityContextKey = EntityContextKey(subject_entity_id=self.partner.id,
            observer_entity_id=self.observer.id, scope=RecordScope())
        #: Two original Jesse lines behind the accepted morning claims.
        self.workday_line = self.report("I am usually up around six on workdays.")
        self.weekend_line = self.report("Weekends do not count, and nothing before coffee.")

    def report(self, text: str, *, when: datetime | None = None,
               scope: RecordScope = RecordScope()) -> Feature:
        """Commit an attributed external utterance through the production store."""
        moment = when if when is not None else self.now
        batch = self.store.begin_batch(f"report-{len(self.store.all_features)}", embed=False)
        record = batch.create(Feature(content=text, feature_type=FeatureType.Dialogue, causal=True,
            entity_id=self.partner.id, addressee_entity_id=self.observer.id, interlocus=InterlocusType.Public,
            scope=scope, timestamp_world_begin=moment, timestamp_world_end=moment,
            provenance=Provenance(source_kind=SourceKind.User)))
        batch.preserve_on_recovery()
        self.store.commit(batch)
        return record

    def claim(self, source: Feature, proposal_id: str, *, claim_key: str, statement: str,
              key: EntityContextKey | None = None) -> EntityContextClaim:
        """Stage one accepted attributed claim through the real owner and store."""
        selected_key = key if key is not None else self.key
        view = self.store.snapshot(capture=False)
        evidence = EntityClaimEvidence(source=capture_source(view, source.id, current_head=True),
                                       exact_quote=source.content)
        claim = EntityContextClaim(layer="pattern", claim_key=claim_key, statement=statement,
            epistemic_kind="report", confidence=0.9, evidence=[evidence],
            observed_at_utc=source.timestamp_world_begin,
            applicable_from_utc=source.timestamp_world_begin)
        proposal = EntityContextProposal(proposal_id=proposal_id, key=selected_key,
            parent_receipt_id=self.entity_owner.current_head(view, selected_key), producer="immediate",
            input_commit_ids=sorted(view.commit_ids), claims=[claim])
        with self.store.lock:
            batch = self.store.begin_batch(f"accept-{proposal_id}", embed=False)
            result = self.entity_owner.stage_update(batch, proposal)
            if result.disposition != "staged":
                raise AssertionError(f"Fixture claim was not staged: {result}")
            batch.preserve_on_recovery()
            self.store.commit(batch)
        return claim

    def admit(self, instruction: str, *, subject_entity_id: int | None, action_id: str = "action-tom",
              correlation: str = "corr-tom") -> InquiryRecord:
        """Open one deliberate private episode through the real owner path."""
        batch = self.store.begin_batch("dispatch", embed=False)
        action = batch.create(ActionSchemaRecord(content="I want to think this through on my own.",
            action_type=ActionType.Loopback, provenance=Provenance(source_kind=SourceKind.Workflow),
            metadata={"action_id": action_id, "workflow_name": "theory_of_mind",
                      "dispatch_status": "pending", "dispatch_target": "theory_of_mind",
                      "dispatch_correlation": correlation, "evidence_ids": [self.workday_line.id]}))
        batch.preserve_on_recovery()
        self.store.commit(batch)
        view = self.store.snapshot(capture=False)
        grant = capture_inquiry_grant(view, observer_entity_id=self.observer.id, scope=RecordScope(),
            source_ids=[action.id, self.workday_line.id], critical_epoch=0)
        admission = DeliberateAdmission(action_record_id=action.id, instruction=instruction,
            evidence_ids=(self.workday_line.id,), operation="memory_search",
            reason="Main cognition selected this private mental work.",
            subject_entity_id=subject_entity_id)
        return self.owner.admit_deliberate_action(admission, grant=grant, now_utc=self.now)

    def perspective(self, subject: Entity) -> PerspectiveContext:
        view = self.store.snapshot(capture=False)
        grant = capture_inquiry_grant(view, observer_entity_id=self.observer.id, scope=RecordScope(),
            source_ids=[self.workday_line.id], critical_epoch=0)
        return capture_perspective_context(view, subject_entity_id=subject.id, grant=grant,
            accepted_ids=accepted_source_ids(self.store), as_of_utc=self.now)


class PerspectiveContextTests(PerspectiveFixture):
    """The accepted model of the subject and the sources behind it."""

    def test_subject_with_two_accepted_claims_supplies_both_lines_and_sources(self) -> None:
        self.claim(self.workday_line, "morning-workday", claim_key="routine.workday",
            statement="Jesse is usually up around six on workdays.")
        self.claim(self.weekend_line, "morning-weekend", claim_key="routine.weekend",
            statement="Weekends do not count and nothing happens before coffee.")
        perspective = self.perspective(self.partner)
        perspective_text = render_perspective_context(perspective)
        self.assertIn("Jesse is usually up around six on workdays.", perspective_text)
        self.assertIn("Weekends do not count and nothing happens before coffee.", perspective_text)
        self.assertIn("Subject Jesse (entity " + str(self.partner.id), perspective_text)
        self.assertEqual(set(perspective.evidence_source_ids), {self.workday_line.id, self.weekend_line.id})
        # TODO: Verify both original sources reach the private runner as citable candidates.

    def test_subject_without_any_accepted_claim_says_so_and_adds_no_sources(self) -> None:
        perspective = self.perspective(self.peer)
        self.assertIn("No accepted entry exists for this subject.", render_perspective_context(perspective))
        self.assertEqual(perspective.evidence_source_ids, ())

    def test_source_in_another_frame_is_not_evidence(self) -> None:
        foreign = self.report("On the table the meta line stands alone.", scope=RecordScope(frame=FrameEnum.Meta))
        self.claim(foreign, "meta-note", claim_key="meta.note", statement="A meta claim.",
                   key=EntityContextKey(subject_entity_id=self.partner.id, observer_entity_id=self.observer.id,
                                        scope=RecordScope(frame=FrameEnum.Meta)))
        view = self.store.snapshot(capture=False)
        grant = capture_inquiry_grant(view, observer_entity_id=self.observer.id, scope=RecordScope(),
            source_ids=[self.workday_line.id], critical_epoch=0)
        perspective = capture_perspective_context(view, subject_entity_id=self.partner.id, grant=grant,
            accepted_ids=accepted_source_ids(self.store), as_of_utc=self.now)
        self.assertNotIn(foreign.id, perspective.evidence_source_ids)
        self.assertNotIn(self.observer.id, perspective.evidence_source_ids)
        self.assertNotIn(self.partner.id, perspective.evidence_source_ids)

    def test_plain_deliberate_episode_has_no_perspective_evidence(self) -> None:
        head = self.admit("Work out why Jesse stopped describing the story.", subject_entity_id=None,
                          action_id="action-focus", correlation="corr-focus")
        view = self.store.snapshot(capture=False)
        execution_grant = self.owner.execution_grant(head)
        supplied = graph_thought_request(view, InnerRequest(run_id="focus-run", companion_name="Spamuel"),
                                         head, execution_grant)
        self.assertIsNone(supplied.perspective_evidence)


class PerspectiveTextTests(unittest.TestCase):
    """Pure text contracts; no store needed."""

    def test_perspective_rule_keeps_roles_and_contact_separate(self) -> None:
        text = perspective_rule("PEGGY: ...", companion_name="Spamuel", subject_name="Jesse")
        self.assertIn("This inquiry models Jesse as Spamuel understands them.", text)
        self.assertIn("A report is what was said.", text)
        self.assertIn("The companion's knowledge is not the subject's knowledge.", text)
        self.assertIn("This inquiry cannot contact the subject.", text)
        self.assertIn("PEGGY: ...", text)


class PerspectiveRevisionTests(PerspectiveFixture):
    """The nine validation rules of a proposed perspective revision, plus its request."""

    SUBJECT = 3
    CITED = (10, 11)

    def setUp(self) -> None:
        super().setUp()
        self.request = PerspectiveRevisionRequest(
            subject_entity_id=self.SUBJECT, subject_name="Jesse",
            citable_source_ids=self.CITED,
            existing_claims=(
                ExistingClaimRef(claim_id="c-workday", claim_key="routine.workday",
                    statement="Jesse is usually up around six on workdays.", source_ids=(10,)),
            ))
        self.source_texts: dict[int, str] = {
            10: "I am usually up around six on workdays.",
            11: "Nothing before coffee.",
        }
        self.owner_validator = validate_perspective_revision

    def draft(self, **overrides: object) -> EntityExtractionDraft:
        base: dict[str, object] = dict(
            subject_entity_id=self.SUBJECT, source_ids=[10], exact_quote=None, layer="pattern",
            claim_key="routine.new", statement="Jesse is usually reachable after seven.",
            epistemic_kind="inference", perspective_entity_id=None, confidence=0.6,
            applicable_from_utc=None, review_after_utc=None, applicable_until_utc=None,
            interaction=None, correction_target_ids=[], challenge_target_ids=[])
        base.update(overrides)
        return EntityExtractionDraft(claims=[EntityClaimDraft(**base)])

    def test_valid_draft_passes(self) -> None:
        self.owner_validator(self.draft(), self.request, self.source_texts)

    def test_revision_without_a_request_is_rejected(self) -> None:
        integration = IntegrationResult(perspective_revision=self.draft())
        with self.assertRaises(IntegrationError):
            validate_integration(integration, set(), InnerRequest(), perspective=None, source_texts=None)

    def test_claim_names_the_requested_subject(self) -> None:
        with self.assertRaises(IntegrationError):
            self.owner_validator(self.draft(subject_entity_id=999), self.request, self.source_texts)

    def test_thinking_is_not_observing(self) -> None:
        with self.assertRaises(IntegrationError):
            self.owner_validator(self.draft(epistemic_kind="observation"), self.request, self.source_texts)

    def test_no_interaction_or_situation_layer(self) -> None:
        from workflows.entity_context.schemas import InteractionClaim
        interaction = InteractionClaim(dimension="receive", ability="can")
        with self.assertRaises(IntegrationError):
            self.owner_validator(self.draft(interaction=interaction), self.request, self.source_texts)
        with self.assertRaises(IntegrationError):
            self.owner_validator(self.draft(layer="situation"), self.request, self.source_texts)

    def test_sources_must_be_citable(self) -> None:
        with self.assertRaises(IntegrationError):
            self.owner_validator(self.draft(source_ids=[99]), self.request, self.source_texts)

    def test_report_needs_its_exact_quote_in_a_cited_text(self) -> None:
        bad = self.draft(epistemic_kind="report", exact_quote="up at nine o'clock")
        with self.assertRaises(IntegrationError):
            self.owner_validator(bad, self.request, self.source_texts)
        good = self.draft(epistemic_kind="report", exact_quote="Nothing before coffee.", source_ids=[11])
        self.owner_validator(good, self.request, self.source_texts)

    def test_correction_and_challenge_must_name_existing_claims(self) -> None:
        with self.assertRaises(IntegrationError):
            self.owner_validator(self.draft(challenge_target_ids=["c-missing"]), self.request, self.source_texts)
        with self.assertRaises(IntegrationError):
            self.owner_validator(self.draft(correction_target_ids=["c-missing"]), self.request, self.source_texts)
        self.owner_validator(self.draft(challenge_target_ids=["c-workday"]), self.request, self.source_texts)

    def test_attributed_knowledge_belongs_to_the_subject(self) -> None:
        with self.assertRaises(IntegrationError):
            self.owner_validator(self.draft(perspective_entity_id=7), self.request, self.source_texts)
        self.owner_validator(self.draft(perspective_entity_id=self.SUBJECT), self.request, self.source_texts)

    def test_repeated_claim_needs_a_new_source(self) -> None:
        repeated = self.draft(claim_key="routine.workday",
            statement="Jesse is usually up around six on workdays.")
        with self.assertRaises(IntegrationError):
            self.owner_validator(repeated, self.request, self.source_texts)
        new_source = self.draft(claim_key="routine.workday", source_ids=[11],
            statement="Jesse is usually up around six on workdays.")
        self.owner_validator(new_source, self.request, self.source_texts)

    def test_revision_request_lists_only_outside_sources_and_accepted_claims(self) -> None:
        self.claim(self.workday_line, "morning-workday", claim_key="routine.workday",
            statement="Jesse is usually up around six on workdays.")
        self.claim(self.weekend_line, "morning-weekend", claim_key="routine.weekend",
            statement="Weekends do not count and nothing happens before coffee.")
        view = self.store.snapshot(capture=False)
        grant = capture_inquiry_grant(view, observer_entity_id=self.observer.id, scope=RecordScope(),
            source_ids=[self.workday_line.id, self.weekend_line.id], critical_epoch=0)
        context = capture_perspective_context(view, subject_entity_id=self.partner.id, grant=grant,
            accepted_ids=accepted_source_ids(self.store), as_of_utc=self.now)
        request = revision_request(view, context, grant)
        self.assertEqual(request.subject_entity_id, self.partner.id)
        self.assertEqual(set(request.citable_source_ids),
                         {self.workday_line.id, self.weekend_line.id})
        keys = {item.claim_key for item in request.existing_claims}
        self.assertEqual(keys, {"routine.workday", "routine.weekend"})
        sources = {item.source_ids for item in request.existing_claims}
        self.assertTrue(all(len(item) == 1 for item in sources))


class PerspectiveFindingTests(PerspectiveFixture):
    """The integration prompt offers a revision only when it was requested."""

    # TODO: Verify the private runner stores a validated revision and its source guards only on perspective findings.

    def test_integrate_template_appears_only_when_requested(self) -> None:
        settings = RenderSettings(context_window=65536, input_fraction=0.8, reserved_output_tokens=4096)
        prompts = load_prompts()
        plain = render_integration(IntegrationEnvelope(request=InnerRequest()), prompts, settings).turns
        plain_text = plain[1].content.text
        self.assertNotIn("perspective_revision", plain_text)
        revision = PerspectiveRevisionRequest(subject_entity_id=3, subject_name="Jesse",
            citable_source_ids=(10, 11), existing_claims=())
        envelope = IntegrationEnvelope(request=InnerRequest(), perspective_revision=revision)
        asked = render_integration(envelope, prompts, settings).turns
        asked_text = asked[1].content.text
        self.assertIn("perspective_revision", asked_text)
        self.assertIn("Repeating an accepted claim", asked_text)

    def test_integrate_template_names_every_layer_the_claim_schema_accepts(self) -> None:
        """The prompt and the schema must agree, or the repair loop rejects every proposed claim."""
        settings = RenderSettings(context_window=65536, input_fraction=0.8, reserved_output_tokens=4096)
        prompts = load_prompts()
        revision = PerspectiveRevisionRequest(subject_entity_id=3, subject_name="Jesse",
            citable_source_ids=(10, 11), existing_claims=())
        envelope = IntegrationEnvelope(request=InnerRequest(), perspective_revision=revision)
        asked = render_integration(envelope, prompts, settings).turns
        asked_text = asked[1].content.text
        # "situation" is a schema layer that a perspective revision may not use (validator rule 4).
        writable_layers = [layer for layer in get_args(EntityClaimLayer) if layer != "situation"]
        self.assertIn('"layer": "' + "|".join(writable_layers) + '"', asked_text)
        self.assertIn("Propose at most four claims.", asked_text)
        draft_limit = EntityExtractionDraft.model_json_schema()["properties"]["claims"]["maxItems"]
        self.assertEqual(draft_limit, 4)


if __name__ == "__main__":
    unittest.main()
