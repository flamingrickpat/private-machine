from dataclasses import replace
import unittest

from pm.context_render.prompt import RenderSettings
from pm.llm.multimodal import encode_messages
from workflows.inner_thought.prompt_selection import (
    InquiryCitations, PrivateEvidenceBlock, PrivatePromptInput, select_private_evidence,
)
from workflows.inner_thought.schemas import GraphOutcomeRules


class PrivatePromptSelectionTests(unittest.TestCase):
    def test_inquiry_guide_separates_visible_sources_originals_nodes_and_inline_references(self) -> None:
        citations = InquiryCitations(granted=frozenset({21, 22, 23, 24, 25}),
            original=frozenset({21, 23, 25}), nodes=frozenset({22, 24}))
        blocks = (
            PrivateEvidenceBlock("Reflection record", "Outside report. Supporting sources: 23", 9, (21,)),
            PrivateEvidenceBlock("Accepted graph node 22", "Earlier thought with parents (24,)", 20, (22,)),
            PrivateEvidenceBlock("Reflection record", "oversize " * 9000, 9, (25,)),
        )
        prompt = PrivatePromptInput("inquiry", "system", "Frame [20]", blocks, frame_id=20, inquiry=citations)
        settings = RenderSettings(context_window=32000, input_fraction=0.25, reserved_output_tokens=1024)
        for correction in ("", "Please repair an unsupported citation."):
            rendered = select_private_evidence(replace(prompt, correction=correction), settings)
            self.assertEqual(rendered.visible_source_ids, (20, 21, 22))
            self.assertIn("evidence_ids: [21, 22]", rendered.raw_text)
            self.assertIn("progress.inspected_source_ids: [21]", rendered.raw_text)
            self.assertIn("excluded from progress.inspected_source_ids: [22]", rendered.raw_text)
            self.assertIn("progress.compared_node_ids: [22]", rendered.raw_text)
            self.assertLessEqual(rendered.estimated_tokens, rendered.input_ceiling)

    def test_pinned_excerpt_grants_its_source_but_no_hidden_middle_records(self) -> None:
        citations = InquiryCitations(granted=frozenset({5, 6, 7}), original=frozenset({5, 6, 7}), nodes=frozenset())
        text = "[source 5] " + "oversize " * 12000 + "[source 6] hidden" + "oversize " * 12000
        blocks = (
            PrivateEvidenceBlock("Reflection record", text, 9, (5,), True),
            PrivateEvidenceBlock("Episode 7", text, 8, (6, 7), True),
        )
        prompt = PrivatePromptInput("inquiry", "system", "frame", blocks, inquiry=citations)
        settings = RenderSettings(context_window=32000, input_fraction=0.25, reserved_output_tokens=1024)
        rendered = select_private_evidence(prompt, settings)
        self.assertEqual(rendered.visible_source_ids, (5,))
        self.assertIn("source characters omitted", rendered.raw_text)
        self.assertNotIn("hidden", rendered.raw_text)
        self.assertIn("evidence_ids: [5]", rendered.raw_text)
        self.assertEqual(rendered.evidence[0].reason, "source excerpt")

    def test_outcome_guide_lists_only_rendered_observations_and_intentions(self) -> None:
        rules = GraphOutcomeRules(observed_source_ids=(2, 4), intention_ids=(3, 5))
        prompt = PrivatePromptInput("integration", "system", "frame", (
            PrivateEvidenceBlock("observation", "Direct report", 9, (2,)),
            PrivateEvidenceBlock("goal", "Read the report", 8, (3,)),
        ), outcome=rules)
        settings = RenderSettings(context_window=32000, input_fraction=0.8, reserved_output_tokens=1024)
        rendered = select_private_evidence(prompt, settings)
        self.assertIn("expectation.observation_ids: [2]", rendered.raw_text)
        self.assertIn("expectation.goal_ids: [3]", rendered.raw_text)

    def test_required_image_reference_without_optional_evidence(self) -> None:
        prompt = PrivatePromptInput("private thought", "system", "Origin [image:img-origin]", ())
        settings = RenderSettings(context_window=32000, input_fraction=0.8, reserved_output_tokens=1024)
        rendered = select_private_evidence(prompt, settings)
        messages = encode_messages(rendered.turns)["messages"]
        self.assertEqual(messages[1]["content"], "Origin [image: unavailable]")

    def test_private_image_references_are_resolved_before_transport(self) -> None:
        recalled = PrivateEvidenceBlock("Recalled evidence", "Observation [image:img-recall]", 10, (42,))
        prompt = PrivatePromptInput("private inquiry operation", "system", "Origin [image:img-origin]", (recalled,))
        settings = RenderSettings(context_window=32000, input_fraction=0.8, reserved_output_tokens=1024)
        rendered = select_private_evidence(prompt, settings)
        messages = encode_messages(rendered.turns)["messages"]
        self.assertEqual(messages[1]["content"], "Origin [image: unavailable]\n\nRecalled evidence:\nObservation [image: unavailable]")
        self.assertEqual(rendered.evidence[0].record_id, 42)
        self.assertTrue(rendered.evidence[0].included)
