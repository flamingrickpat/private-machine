"""Verify metadata preservation and measured fitting on the production compiler."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal
import unittest
from xml.etree import ElementTree

from pm.context_render.compiler import (
    BuildSnapshot, BuiltPrompt, Candidate, ExecutionBinding, MessageNode, PresentationStyle, PromptCompiler,
    PromptInputs, ResolvedSpec, SelectionParameters, SourcePolicy, TaskContract,
)
from pm.context_render.compiler.display_fields import (
    Attribution, DisplayFields, DisplayTime, FieldLayout, LiftField, NumberBand, TimeMode, TypedNumber, time_heading,
)
from pm.context_render.prompt import RenderSettings
from pm.context_render.turns import Role, ToolCall, Turn
from pm.llm.generation import GenerationSettings
from pm.records.base import RecordScope


class DisplayFieldTests(unittest.TestCase):
    def setUp(self) -> None:
        self.anchor = datetime(2026, 6, 10, 22, 30, tzinfo=timezone.utc)
        self.body = "  ## keep 2026 and x=12438.\n```\n<not> & literal.\n"
        self.scope = RecordScope(reality_id=14)
        self.speaker = Attribution(entity_id=1, name="Jesse")
        self.observer = Attribution(entity_id=2, name="Spamuel")
        self.rows: list[Candidate] = []
        for index in range(3):
            fields = DisplayFields(scope=self.scope, speaker=self.speaker, observer=self.observer, epistemic="report",
                qualifiers=("current", "unchallenged"), times=(DisplayTime(kind="event", precision="seconds",
                instant=self.anchor - timedelta(seconds=20-index)),), numbers=(TypedNumber(label="x",
                scale="coordinate", value=Decimal("12438.25"), places=2, units="blocks"),))
            self.rows.append(Candidate(key=f"event-{index}", source="events", required=True, record_id=100+index,
                display_fields=fields, cite_fields=("evidence",), turn=Turn(Role.User, self.body)))
        self.contract = TaskContract(prompt_id="fields",contract_version="1",required_sources=("events",),
                                    optional_sources=(),citation_fields=("evidence",),use_local_aliases=True)
        self.binding = ExecutionBinding(endpoint_id="local", model_profile="presentation-conformance", bundle_id="base",
            render_settings=RenderSettings(context_window=32000, reserved_output_tokens=1500, input_fraction=.8),
            generation=GenerationSettings())
        self.snapshot = BuildSnapshot(invocation_id="i", phase="conformance", scope="test", state_revision=1,
                                     candidates=tuple(self.rows),event_anchor=self.anchor)
        self.group = FieldLayout(group_items=True, speaker_runs=True, lift=tuple(LiftField),
                                 time=TimeMode.Grouped, utc_offset_minutes=120)

    def spec(self, layout: FieldLayout, style: PresentationStyle = PresentationStyle.Compact) -> ResolvedSpec:
        return ResolvedSpec(prompt_id="fields",contract_version="1",layout=("events",),
            params=SelectionParameters(presentation=style),sources=(SourcePolicy(source="events",field_layout=layout),))

    def build(self, resolved: ResolvedSpec, snapshot: BuildSnapshot) -> BuiltPrompt:
        plan = PromptCompiler().compile(self.contract,resolved,self.binding)
        return plan.build(snapshot,PromptInputs().capture(plan,snapshot))

    def test_group_recounts_actual_turns_preserving_quotes_aliases_and_semantics(self) -> None:
        baseline = self.build(self.spec(FieldLayout()),self.snapshot)
        grouped = self.build(self.spec(self.group),self.snapshot)
        self.assertEqual(len(grouped.presentation.messages),2)
        self.assertLess(grouped.budget.estimated_tokens,baseline.budget.estimated_tokens)
        self.assertEqual(grouped.citations,baseline.citations)
        self.assertEqual(grouped.aliases,baseline.aliases)
        receipt, = grouped.presentation.field_groups
        self.assertEqual(receipt.item_keys,("event-0","event-1","event-2"))
        self.assertEqual(receipt.lifted,tuple(LiftField))
        self.assertEqual(receipt.speaker_headers_at,("event-0",))
        self.assertEqual(receipt.day_headers,("2026-06-11",))
        printed = grouped.presentation.messages[0].content.text
        self.assertEqual(printed.count(self.body),3)
        self.assertEqual(printed.count("x: 12438.25 blocks"),3)
        self.assertIn("Event time: 00:29:40+02:00",printed)
        self.assertEqual(printed.count("Observer: Spamuel (entity 2)"),1)
        markdown = self.build(self.spec(self.group,PresentationStyle.Markdown),self.snapshot)
        self.assertEqual(markdown.presentation.messages[0].content.text.count("````\n"+self.body+"\n````"),3)
        xml = self.build(self.spec(self.group,PresentationStyle.Xml),self.snapshot)
        decoded = ElementTree.fromstring(xml.presentation.messages[0].content.text)
        self.assertEqual([body.text for body in decoded.findall("item/body")],[self.body]*3)

    def test_mixed_attribution_scope_and_protocol_boundaries(self) -> None:
        second = self.rows[1]
        assert second.display_fields is not None
        updated_fields = second.display_fields.model_copy(update={"speaker":self.observer,"epistemic":"inference"})  # pm-lint: allow PM005 -- change attribution on one record
        second = second.model_copy(update={"display_fields":updated_fields})  # pm-lint: allow PM005 -- immutable fixture variant
        third = self.rows[2]
        assert third.display_fields is not None
        other_scope = third.display_fields.model_copy(update={"scope":RecordScope(reality_id=15)})  # pm-lint: allow PM005 -- independent reality
        third = third.model_copy(update={"display_fields":other_scope})  # pm-lint: allow PM005 -- immutable fixture variant
        rows = (self.rows[0],second,third)
        snapshot = self.snapshot.model_copy(update={"candidates":rows})  # pm-lint: allow PM005 -- alternate scope and author
        printed = self.build(self.spec(self.group),snapshot)
        first,other = printed.presentation.field_groups
        self.assertEqual(first.speaker_headers_at,("event-0","event-1"))
        self.assertNotIn(LiftField.Epistemic,first.lifted)
        self.assertEqual(other.item_keys,("event-2",))
        self.assertFalse(other.lifted)
        tool = Turn(Role.Assistant,tool_calls=(ToolCall("call","inspect","{}"),))
        tool_row = self.rows[0].model_copy(update={"turn":tool})  # pm-lint: allow PM005 -- actual native protocol fragment
        with self.assertRaisesRegex(ValueError,"protocol"):
            self.build(self.spec(self.group),self.snapshot.model_copy(update={"candidates":(tool_row,)}))  # pm-lint: allow PM005 -- alternate protocol input

    def test_time_precision_anchors_omission_permissions_and_exact_numbers(self) -> None:
        event = DisplayTime(kind="event",precision="seconds",instant=self.anchor-timedelta(seconds=3))
        relative = FieldLayout(time=TimeMode.Relative)
        self.assertIn("0:00:03 before anchor",time_heading(event,relative,self.anchor,frozen=False))
        self.assertIn("anchor year 2026",time_heading(event,FieldLayout(time=TimeMode.YearRelative),self.anchor,frozen=False))
        self.assertEqual(time_heading(DisplayTime(kind="event"),FieldLayout(),self.anchor,frozen=False),"Event time: unknown")
        self.assertIn("Creation time:",time_heading(DisplayTime(kind="creation",instant=self.anchor),FieldLayout(),None,frozen=False))
        self.assertIn("Anchor time:",time_heading(DisplayTime(kind="anchor"),FieldLayout(),self.anchor,frozen=False))
        with self.assertRaisesRegex(ValueError,"precision"):
            time_heading(event,FieldLayout(time=TimeMode.Coarse),self.anchor,frozen=False)
        with self.assertRaisesRegex(ValueError,"required"):
            time_heading(event,FieldLayout(time=TimeMode.Omitted),self.anchor,frozen=False)
        permitted = DisplayTime(kind="observation",instant=self.anchor,allow_date_only=True,allow_omission=True)
        self.assertEqual(time_heading(permitted,FieldLayout(time=TimeMode.Coarse),self.anchor,frozen=False),
                         "Observation time: 2026-06-10 UTC")
        self.assertEqual(time_heading(permitted,FieldLayout(time=TimeMode.Omitted),self.anchor,frozen=False),"")
        plan = PromptCompiler().compile(self.contract,self.spec(relative),self.binding)
        parts = plan.build_parts(self.snapshot,PromptInputs().capture(plan,self.snapshot))
        with self.assertRaisesRegex(ValueError,"anchor-dependent"):
            parts.freeze_prefix((MessageNode(source="events"),),"fields",1000)
        intensity = TypedNumber(label="irritation",scale="intensity",value=Decimal(".750"),places=3,
            verbal_bands=(NumberBand(minimum=Decimal("0"),label="low"),NumberBand(minimum=Decimal(".7"),label="high")))
        self.assertEqual(intensity.display(True),"irritation: 0.750 (high)")
        with self.assertRaisesRegex(ValueError,"round"):
            TypedNumber(label="threshold",scale="threshold",value=Decimal("0.0015"),places=3)
        with self.assertRaisesRegex(ValueError,"intensity"):
            TypedNumber(label="queue",scale="count",value=Decimal("4"),verbal_bands=intensity.verbal_bands)
