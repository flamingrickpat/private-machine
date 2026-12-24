"""Verify the intake grant, receipt and SQLite projection for explicit partner limits."""
from __future__ import annotations

from pydantic import ValidationError

from pm import vclock
from pm.context_render.window import ShardContextRequest
from pm.memory.conversation import conversation_context
from pm.memory.store import MemoryStore
from pm.records.base import RecordScope
from tests.unit.workflows.input_triage.test_conversation import ConversationCase
from workflows.input_triage.references import TriageReferences
from workflows.input_triage.schemas import (
    ActionLimitDraft, EarlyTriageAssessment, InputClassification, InputTriageRequest,
)
from workflows.main_cognition.schemas import TriageItem


class ActionLimitTests(ConversationCase):
    def accept(self, request: InputTriageRequest, references: TriageReferences,
               drafts: list[ActionLimitDraft]) -> EarlyTriageAssessment:
        """Validate explicit test decisions against the real prompt, then commit the receipt."""
        check = references.validation(request)
        items = [TriageItem(knoxel_id=key, category="Moderate") for key in check.stimulus_ids]
        decision = InputClassification(items=items, action_limits=drafts)
        decision = InputClassification.model_validate(decision, context=check)
        changes = references.resolve_action_limits(decision, check, request)
        result = references.resolve_items(decision)
        return self.control.accept_triage(EarlyTriageAssessment(
            source_ids=[item.knoxel_id for item in result.items], result=result, action_limits=changes,
            guidance_tick=request.guidance_tick, source_fingerprints=request.source_fingerprints,
            evidence=request.evidence))

    def test_scoped_refusal_persists_beyond_dialogue_and_checkpoint(self) -> None:
        line = self.prepare([self.incoming("The rack was like a load-bearing wall.")])
        first, = self.accept(line, self.references(line), []).source_ids
        clause = "keep it here, the file doesn't deserve it"
        refusal = self.prepare([self.incoming(f"{clause}. I'm back home now.")])
        refs = self.references(refusal)
        alias, = refs.event_ids
        protected, = [ref for ref, key in refs.evidence_ids.items() if key == first]
        source = refs.event_ids[alias]
        before = self.context(self.store.snapshot())
        self.assertEqual(before.unclassified_input_ids, (source,))
        self.assertNotIn(source, before.source_ids())
        draft = ActionLimitDraft(knoxel_id=alias, effect="notes", quote=clause,
                                 topic="the load-bearing wall line", evidence_ids=[protected])
        receipt = self.accept(refusal, refs, [draft])
        self.assertEqual(receipt.result.items[0].category, "Critical")
        self.assertGreater(receipt.reconsideration_epoch, 0)
        current = self.context(self.store.snapshot())
        self.assertFalse(current.unclassified_input_ids)
        self.assertEqual(current.action_limits, receipt.action_limits)
        self.assertEqual(current.action_limits[0].evidence_ids, (first,))
        self.assertEqual(set(current.source_ids()), {source, first})
        self.assertEqual(current.render(), "")
        self.classify("What did you build?", "open", topic="The new build")
        for index in range(18):
            self.incoming(f"Another line {index}")
        self.store.checkpoint = self.root / "limits.db"
        self.store.save()
        raw = MemoryStore.from_checkpoint(self.store.checkpoint, raw=True)
        self.assertEqual(len(self.context(raw.snapshot()).unclassified_input_ids), 18)
        restored = MemoryStore.from_checkpoint(self.store.checkpoint)
        durable = self.context(restored.snapshot())
        self.assertNotIn(source, durable.recent_dialogue_ids)
        self.assertEqual(durable.action_limits, receipt.action_limits)
        # A normal restart resolves abandoned inputs but keeps accepted limits.
        self.assertFalse(durable.unclassified_input_ids)
        self.assertNotIn("load-bearing", durable.render())
        self.assertNotIn(clause, durable.render())
        view = self.store.snapshot()
        restricted = self.store.snapshot(set(view.all_knoxels).difference({first}))
        self.assertFalse(self.context(restricted).action_limits)
        self.assertFalse(self.context(view, partner=self.frank.id).action_limits)
        other = RecordScope(reality_id=31)
        audience = ShardContextRequest(companion_name="Spamuel", user_name="Jesse", as_of_utc=vclock.utcnow(),
            main_tick=None, partner_entity_id=self.jesse.id, scopes=(other,))
        elsewhere = conversation_context(view, partner_entity_id=self.jesse.id, scope=other, audience=audience)
        self.assertFalse(elsewhere.action_limits)
        self.assertFalse(elsewhere.unclassified_input_ids)

    def test_permission_lifts_only_the_displayed_limit_for_this_partner(self) -> None:
        text = "Don't save either my recipes or my letters. Don't mine."
        request = self.prepare([self.incoming(text)])
        refs = self.references(request)
        event, = refs.event_ids
        changes = [
            ActionLimitDraft(knoxel_id=event, effect="notes", topic="recipes", quote=text),
            ActionLimitDraft(knoxel_id=event, effect="notes", topic="letters", quote=text),
            ActionLimitDraft(knoxel_id=event, effect="minecraft", topic="mining", quote="Don't mine."),
        ]
        receipt = self.accept(request, refs, changes)
        source, = receipt.source_ids
        frozen = self.store.snapshot()
        self.assertEqual(len(self.context(frozen).action_limits), 3)
        permission = "You can save the letters now."
        request = self.prepare([self.incoming(permission, speaker="Frank"), self.incoming(permission)])
        refs = self.references(request)
        check = refs.validation(request)
        frank, = [key for key, context in check.conversations.items() if context.partner_entity_id == self.frank.id]
        jesse, = [key for key, context in check.conversations.items() if context.partner_entity_id == self.jesse.id]
        draft = ActionLimitDraft(knoxel_id=frank, effect="notes", quote=permission, release="L2")
        with self.assertRaisesRegex(ValidationError, "speaker, effect and reality"):
            self.accept(request, refs, [draft])
        draft.knoxel_id = jesse
        draft.release = "L3"
        with self.assertRaisesRegex(ValidationError, "speaker, effect and reality"):
            self.accept(request, refs, [draft])
        draft.release = "L2"
        lifted, = self.accept(request, refs, [draft]).action_limits
        self.assertEqual(lifted.release_source_id, source)
        self.assertEqual(lifted.topic, "letters")
        current = self.context(self.store.snapshot())
        self.assertEqual([item.topic for item in current.action_limits], ["recipes", "mining"])
        self.assertEqual(len(self.context(frozen).action_limits), 3)

    def test_no_invented_quote_foreign_source_or_unchecked_missing_field(self) -> None:
        request = self.prepare([self.incoming("Don't save it."), self.incoming("Mine.", speaker="Frank")])
        refs = self.references(request)
        check = refs.validation(request)
        jesse, = [key for key, context in check.conversations.items() if context.partner_entity_id == self.jesse.id]
        frank, = [key for key, context in check.conversations.items() if context.partner_entity_id == self.frank.id]
        draft = ActionLimitDraft(knoxel_id=jesse, effect="notes", quote="Mine.")
        with self.assertRaisesRegex(ValidationError, "verbatim"):
            self.accept(request, refs, [draft])
        draft.quote = "Don't save it."
        draft.evidence_ids = [frank]
        with self.assertRaisesRegex(ValidationError, "earlier words"):
            self.accept(request, refs, [draft])
        missing = InputClassification(items=[TriageItem(knoxel_id=key, category="Moderate") for key in check.stimulus_ids])
        with self.assertRaisesRegex(ValidationError, "Supply action_limits"):
            InputClassification.model_validate(missing, context=check)
