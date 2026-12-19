"""Verify capture and citation authority on real PM record types."""
import unittest

from pm.context_render.compiler import BuildSnapshot, Candidate, TaskContract
from pm.context_render.compiler.records import (
    CommittedRecordKey, EntityFields, GrantedRecord, PendingRecordKey, ReadGrant, RecordEnvelope,
)
from pm.context_render.turns import Role, Turn
from pm.memory.dependencies import source_fingerprint
from pm.records.enums import EntityClass
from pm.records.memory_records import Entity


class RecordGrantTests(unittest.TestCase):
    def setUp(self) -> None:
        self.record = Entity(id=-7, aliases=["Jess"], entity_class=EntityClass.Human, content="Jesse")
        self.identity = GrantedRecord(key=PendingRecordKey(invocation_id="i", record_id=-7),
            revision=1, fingerprint=source_fingerprint(self.record), scope=self.record.scope)
        self.envelope = RecordEnvelope.capture(self.record, self.identity, event_time_known=False)
        self.contract = TaskContract(prompt_id="case", contract_version="1", required_sources=("person",),
            optional_sources=(), citation_fields=("evidence",), pending_citation_fields=("evidence",))
        candidate = Candidate(key="speaker", source="person", required=True, record_id=-7,
            revision=self.identity.fingerprint, cite_fields=("evidence",), turn=Turn(Role.User, self.record.content))
        self.grant = ReadGrant(invocation_id="i", ghost_id="g", records=(self.identity,))
        self.snapshot = BuildSnapshot(invocation_id="i", phase="intake", state_revision=1, scope="g",
            candidates=(candidate,), records=(self.envelope,), grant=self.grant)

    def test_detached_identity_and_unknown_event_time(self) -> None:
        self.record.aliases.append("another name")
        assert isinstance(self.envelope.fields, EntityFields)
        self.assertEqual(self.envelope.fields.aliases, ("Jess",))
        self.assertIsNone(self.envelope.event_start)
        self.assertIsNone(self.envelope.event_end)
        self.snapshot.validate_read_grant(self.contract)
        with self.assertRaisesRegex(ValueError, "changed"):
            RecordEnvelope.capture(self.record, self.identity, event_time_known=False)

    def test_pending_requires_matching_invocation_and_field(self) -> None:
        other = self.grant.model_copy(update={"invocation_id": "j"})  # pm-lint: allow PM005 -- explicitly change one captured grant field
        different = self.snapshot.model_copy(update={"grant": other, "invocation_id": "j"})  # pm-lint: allow PM005 -- simulate another invocation with the same negative ID
        with self.assertRaisesRegex(ValueError, "different invocation"):
            different.validate_read_grant(self.contract)
        committed_only = self.contract.model_copy(update={"pending_citation_fields": ()})  # pm-lint: allow PM005 -- restrict the task grant
        with self.assertRaisesRegex(ValueError, "pending reference"):
            self.snapshot.validate_read_grant(committed_only)

    def test_positive_id_cannot_cross_character_and_revision(self) -> None:
        record = self.record.model_copy(update={"id": 8})  # pm-lint: allow PM005 -- committed version of the test record
        identity = GrantedRecord(key=CommittedRecordKey(ghost_id="other ghost", record_id=8),
            revision=2, fingerprint=source_fingerprint(record), scope=record.scope)
        captured = RecordEnvelope.capture(record, identity, event_time_known=True)
        grant = ReadGrant(invocation_id="i", ghost_id="g", records=(identity,))
        snapshot = BuildSnapshot(invocation_id="i", phase="intake", state_revision=1, scope="g",
            records=(captured,), grant=grant, candidates=())
        with self.assertRaisesRegex(ValueError, "different ghost"):
            snapshot.validate_read_grant(self.contract)
        stale = identity.model_copy(update={"revision": 1})  # pm-lint: allow PM005 -- simulate an old grant
        grant = ReadGrant(invocation_id="i", ghost_id="other ghost", records=(stale,))
        snapshot = snapshot.model_copy(update={"grant": grant})  # pm-lint: allow PM005 -- apply the stale grant
        with self.assertRaisesRegex(ValueError, "scope and revision"):
            snapshot.validate_read_grant(self.contract)
