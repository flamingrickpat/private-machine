"""Verify exact excerpt preservation and transactional artifact reuse on a real record."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from pm.context_render.compiler.briefs import BriefRejected, BriefSource, available_briefs
from pm.context_render.compiler.contracts import (
    BriefRecipe, BuildSnapshot, Candidate, PreparedInputs, ProtectedLiteral, ResolvedSpec, SourcePolicy, TaskContract,
)
from pm.context_render.compiler.records import CommittedRecordKey, GrantedRecord, ReadGrant, RecordEnvelope
from pm.context_render.compiler_briefs import BriefArtifact, BriefStore
from pm.context_render.turns import Role, Turn
from pm.memory.dependencies import source_fingerprint
from pm.records.enums import FeatureType
from pm.records.memory_records import Feature


class BriefTests(unittest.TestCase):
    def setUp(self) -> None:
        body = ('Ava did not move wheel 12438. Bob said “Keep the gate. Paint it blue.” '
                'Copper is the accepted finish. The view towards the glasshouse included a long straight path through a garden. '
                'Along the path many shrubs cast long shadows across the gravel in the gentle evening light.')
        self.record = Feature(id=7,content=body,feature_type=FeatureType.Dialogue)
        identity = GrantedRecord(key=CommittedRecordKey(ghost_id="g",record_id=7),revision=3,
                                 fingerprint=source_fingerprint(self.record),scope=self.record.scope)
        self.original = RecordEnvelope.capture(self.record,identity,event_time_known=False)
        self.candidate = Candidate(key="a",source="memory",record_id=7,revision=identity.fingerprint,
            turn=Turn(Role.User,"Reported by Ava, unverified.\n"+body),cite_fields=("evidence",),protected_fields=("finish",))
        current = Candidate(key="i",source="input",required=True,turn=Turn(Role.User,"What changed?"))
        self.snapshot = BuildSnapshot(invocation_id="i",scope="g",state_revision=1,phase="test",
            candidates=(current,self.candidate),records=(self.original,),grant=ReadGrant(invocation_id="i",ghost_id="g",records=(identity,)))
        self.recipe = BriefRecipe(max_selected=4,protect=(ProtectedLiteral(field="finish",text="Copper is the accepted finish."),))
        self.contract = TaskContract(prompt_id="case",contract_version="1",required_sources=("input",),
                                     optional_sources=("memory",),citation_fields=("evidence",))
        self.spec = ResolvedSpec(prompt_id="case",contract_version="1",layout=("input","memory"),
                                 sources=(SourcePolicy(source="memory",brief=self.recipe),))

    def test_preservation_states_scope_and_revision_invalidation(self) -> None:
        with TemporaryDirectory() as folder:
            path = Path(folder)/"views.sqlite"
            store = BriefStore(path)
            source = BriefSource.authorize(self.candidate,self.original,self.recipe,self.snapshot.grant)
            spans = source.sentences()
            needed = tuple(span.index for span in spans if span.protected)
            self.assertEqual(len(needed),4)
            self.assertEqual(store.capture(self.contract,self.spec,self.snapshot)[0].status,"missing")
            pending = store.begin(source,"source-build")
            self.assertEqual(store.capture(self.contract,self.spec,self.snapshot)[0].status,"pending")
            view = source.extract(spans,needed)
            self.assertIn('Bob said “Keep the gate. Paint it blue.”',view.turn.content.text)
            self.assertIn("Ava did not move wheel 12438.",view.turn.content.text)
            self.assertIn("Copper is the accepted finish.",view.turn.content.text)
            self.assertTrue(view.turn.content.text.startswith("Reported by Ava, unverified."))
            self.assertFalse(view.cite_fields)
            ready = BriefArtifact(identity=source.identity,status="ready",created_utc=pending.created_utc,
                finished_utc=datetime.now(timezone.utc),source_build_id="source-build",candidate_key="a",
                selected_indices=needed,required_indices=needed,view=view)
            store.finish(source,ready)
            reopened = BriefStore(path)
            self.assertEqual(reopened.lookup(source.identity),ready)
            capture = reopened.capture(self.contract,self.spec,self.snapshot)
            self.assertEqual(capture[0].status,"ready")
            prepared = PreparedInputs(snapshot_id=self.snapshot.snapshot_id,contract_hash=self.contract.fingerprint(),
                                      features=(),captured_sources=self.spec.layout,briefs=capture)
            self.assertEqual(available_briefs(self.snapshot,prepared,self.spec).candidates[1].views,(view,))
            with self.assertRaisesRegex(ValueError,"already published"):
                reopened.finish(source,ready)
            for identity in (
                self.original.identity.model_copy(update={"revision":4}),  # pm-lint: allow PM005 -- later record revision
                self.original.identity.model_copy(update={"key":CommittedRecordKey(ghost_id="elsewhere",record_id=7)}),  # pm-lint: allow PM005 -- independent ghost
            ):
                changed = source.identity.model_copy(update={"record":identity})  # pm-lint: allow PM005 -- integrity identity variant
                self.assertIsNone(reopened.lookup(changed))
            different = BriefRecipe(max_selected=1,protect=self.recipe.protect)
            tighter = BriefSource.authorize(self.candidate,self.original,different,self.snapshot.grant)
            self.assertIsNone(reopened.lookup(tighter.identity))
            failed = reopened.begin(tighter,"source-build")
            with self.assertRaisesRegex(BriefRejected,"exceed") as issue:
                tighter.sentences()
            rejected = failed.model_copy(update={"status":"rejected","diagnostic":str(issue.exception)})  # pm-lint: allow PM005 -- bounded refusal
            reopened.finish(tighter,rejected)
            self.assertEqual(reopened.lookup(tighter.identity),rejected)
            self.assertEqual(self.record.content,self.original.content)
