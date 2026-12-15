"""Exercise identity projection against the shipped canon and real accepted claim receipts."""
from __future__ import annotations

import unittest
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

from pm import vclock
from pm.memory.dependencies import capture_source
from pm.memory.entity_history import (
    EntityClaimEvidence,
    EntityContextClaim,
    EntityContextKey,
    EntityContextProposal,
)
from pm.memory.identity_facts import (
    IdentityEvidence,
    IdentityFact,
    IdentityMetadata,
    established_identity,
)
from pm.memory.read_scope import ReadScope
from pm.memory.store import MemoryStore
from pm.records.base import Provenance, RecordScope
from pm.records.cycle_state import PersonaConfig
from pm.records.enums import EntityClass, FeatureType, InterlocusType, SourceKind
from pm.records.memory_records import Entity, Feature
from simulation.personas import fresh_spamuel_source
from workflows.entity_context.owner import EntityContextOwner, claim_identity


class ImportedIdentityTests(unittest.TestCase):
    def test_fresh_canon_preserves_the_original_speakers_own_words(self) -> None:
        """Use the offline simulator import and reopen its actual SQLite checkpoint."""
        with TemporaryDirectory() as root:
            home = fresh_spamuel_source(Path(root))
            store = MemoryStore.from_checkpoint(home.ghost_db)
            view = store.snapshot(capture=False)
            self.assertEqual(len(view.all_knoxels), 11_202)
            when = datetime(2026, 6, 8)
            with ReadScope() as reads:
                facts = established_identity(view, subject_id=1, observer_id=2, scope=RecordScope(), as_of_utc=when)
            self.assertFalse(reads.views)
            self.assertEqual(len(facts), 1)
            self.assertEqual(facts[0].quote, "i’m a woman")
            self.assertEqual(facts[0].source_ids(), (1, 2, 51))
            self.assertIn(facts[0].quote, view.get(51).content)
            partial = store.snapshot([1, 2, 921], capture=False)
            self.assertEqual(established_identity(partial, subject_id=1, observer_id=2, scope=RecordScope(),
                                                  as_of_utc=when), ())
            before = view.get(51).timestamp_world_begin - timedelta(seconds=1)
            self.assertEqual(established_identity(view, subject_id=1, observer_id=2, scope=RecordScope(),
                                                  as_of_utc=before), ())
            self.assertEqual(established_identity(view, subject_id=1, observer_id=2, scope=RecordScope(reality_id=7),
                                                  as_of_utc=when), ())


class ReportedIdentityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.store = MemoryStore(PersonaConfig(user_name="Alex", companion_name="Indigo"))
        batch = self.store.begin_batch("people", embed=False)
        self.observer = batch.create(Entity(content="Indigo", aliases=[], entity_class=EntityClass.Self))
        self.peer = batch.create(Entity(content="Remy", aliases=[], entity_class=EntityClass.Human))
        self.partner = batch.create(Entity(content="Alex", aliases=[], entity_class=EntityClass.Human))
        seed = batch.create(Feature(content="Call me Alex.", feature_type=FeatureType.Dialogue, causal=True,
            entity_id=self.partner.id, addressee_entity_id=self.observer.id, interlocus=InterlocusType.Public,
            provenance=Provenance(source_kind=SourceKind.Migration)))
        pin = IdentityEvidence(observer_id=self.observer.id, record_id=seed.id, quote=seed.content,
                               claim_key="identity.name")
        metadata = IdentityMetadata(identity_evidence=(pin,))
        self.partner.metadata.update(metadata.model_dump(mode="json"))  # pm-lint: allow PM007 -- seed data serialization
        batch.preserve_on_recovery()
        self.store.commit(batch)
        self.key = EntityContextKey(subject_entity_id=self.partner.id, observer_entity_id=self.observer.id,
                                    scope=RecordScope())
        self.owner = EntityContextOwner(self.store)

    def reports(self) -> tuple[IdentityFact, ...]:
        """Read only accepted claims under the observer's current grant."""
        return established_identity(self.store.snapshot(capture=False), subject_id=self.partner.id,
                                    observer_id=self.observer.id, scope=self.key.scope, as_of_utc=vclock.utcnow())

    def accept(self, name: str, speaker: Entity, words: str, *, claim_key: str = "identity.name", replace: str | None = None,
               challenge: str | None = None, retract_only: bool = False) -> int:
        """Stage a genuine ledger receipt backed by an attributed dialogue knoxel."""
        batch = self.store.begin_batch("dialogue-" + name, embed=False)
        source = batch.create(Feature(content=words, feature_type=FeatureType.Dialogue, causal=True,
            entity_id=speaker.id, addressee_entity_id=self.observer.id, interlocus=InterlocusType.Public,
            provenance=Provenance(source_kind=SourceKind.User)))
        batch.preserve_on_recovery()
        self.store.commit(batch)
        view = self.store.snapshot(capture=False)
        evidence = EntityClaimEvidence(source=capture_source(view, source.id, current_head=True), exact_quote=words)
        claim = EntityContextClaim(layer="background", claim_key=claim_key, statement="A free paraphrase.",
            epistemic_kind="report", confidence=1, evidence=[evidence], observed_at_utc=source.timestamp_world_begin,
            applicable_from_utc=source.timestamp_world_begin)
        proposal = EntityContextProposal(proposal_id=name, key=self.key, producer="immediate",
            parent_receipt_id=self.owner.current_head(view, self.key), claims=[] if retract_only else [claim],
            retract_claim_ids=[claim_identity(replace, 0)] if replace else [],
            challenge_claim_ids=[claim_identity(challenge, 0)] if challenge else [],
            correction_evidence=[evidence] if replace or challenge else [])
        changes = self.store.begin_batch("report-" + name, embed=False)
        result = self.owner.stage_update(changes, proposal)
        self.assertEqual(result.disposition, "staged")
        changes.preserve_on_recovery()
        self.store.commit(changes)
        assert result.staged_receipt_id is not None
        return result.staged_receipt_id

    def test_self_report_supersedes_import_and_retraction_keeps_it_retired(self) -> None:
        self.assertEqual(self.reports()[0].quote, "Call me Alex.")
        self.accept("first", self.partner, "Call me Al.")
        receipt = self.accept("second", self.partner, "Please use Lex.", replace="first")
        fact, = self.reports()
        self.assertEqual(fact.quote, "Please use Lex.")
        self.assertEqual(fact.receipt_id, receipt)
        self.assertIn(receipt, fact.source_ids())
        self.accept("withdraw", self.partner, "Forget that.", replace="second", retract_only=True)
        self.assertEqual(self.reports(), ())

    def test_third_party_cannot_overwrite_a_self_report(self) -> None:
        self.accept("hearsay", self.peer, "Call them Red.")
        self.assertEqual(self.reports()[0].quote, "Call me Alex.")

    def test_unrecognized_generated_keys_stay_out_of_identity(self) -> None:
        self.accept("nickname", self.partner, "Call me Al.", claim_key="identity.unexpected.format")
        self.accept("job", self.partner, "I teach.", claim_key="employment")
        self.accept("pronouns", self.partner, "I use they/them.", claim_key="identity.pronouns")
        facts = self.reports()
        self.assertEqual([fact.quote for fact in facts], ["Call me Alex.", "I use they/them."])

    def test_self_description_is_scoped_to_its_listener(self) -> None:
        self.accept("first", self.partner, "Call me Al.")
        view = self.store.snapshot(capture=False)
        self.assertEqual(established_identity(view, subject_id=self.partner.id, observer_id=self.peer.id,
                                              scope=self.key.scope, as_of_utc=vclock.utcnow()), ())

    def test_a_later_retraction_does_not_change_the_earlier_view(self) -> None:
        self.accept("first", self.partner, "Call me Al.")
        then = vclock.utcnow()
        self.accept("second", self.partner, "Please use Lex.", replace="first")
        view = self.store.snapshot(capture=False)
        before, = established_identity(view, subject_id=self.partner.id, observer_id=self.observer.id,
                                       scope=self.key.scope, as_of_utc=then)
        self.assertEqual(before.quote, "Call me Al.")

    def test_opposing_reports_do_not_establish_a_current_name(self) -> None:
        self.accept("first", self.partner, "I go by Al.")
        self.accept("other", self.partner, "I go by Lex.")
        self.assertEqual(self.reports(), ())

    def test_explicit_challenge_does_not_restore_import(self) -> None:
        self.accept("first", self.partner, "I go by Al.")
        self.accept("challenge", self.partner, "That may change.", challenge="first", retract_only=True)
        self.assertEqual(self.reports(), ())

    def test_partial_read_cannot_revive_a_seed_or_replay_a_correction_without_ancestry(self) -> None:
        parent = self.accept("first", self.partner, "I go by Al.")
        self.accept("next", self.partner, "I go by Lex.", replace="first")
        latest, = self.reports()
        for missing in (parent, latest.record_id):
            included = set(self.store.all_knoxels) - {missing}
            partial = self.store.snapshot(included, capture=False)
            self.assertEqual(established_identity(partial, subject_id=self.partner.id, observer_id=self.observer.id,
                                                  scope=RecordScope(), as_of_utc=vclock.utcnow()), ())
