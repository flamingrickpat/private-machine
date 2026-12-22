"""Verify the debugger assistant against the named Spamuel recording and config.yaml.

The assertions identify evidence, not prose. The operator's replay capture
stays read-only. No fixture server, synthetic model replies or other character
homes participate in this gate.
"""
from __future__ import annotations

import asyncio
import unittest
from hashlib import file_digest
from pathlib import Path
from threading import Event
from uuid import uuid4

from simulation.ghost_inspector import GhostInspector
from simulation.inspector_assistant import (
    AssistantAnswer,
    AssistantRequest,
    InspectorContext,
)
from simulation.inspector_assistant_tools import InspectorTools

ROOT = Path(__file__).resolve().parents[2]
HOME = ROOT / ".runtime/simulation/runs/literal4-20261220-0504-jesse-spamuel/attempts/1/evidence/primary"


def ghost_digest() -> str:
    with (HOME / "ghost.db").open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


class InspectorAssistantTests(unittest.TestCase):
    def setUp(self) -> None:
        if not (HOME / "ghost.db").is_file():
            self.fail(f"NOT RUN — missing prerequisite: Spamuel capture {HOME}")
        self.before = ghost_digest()

    def tearDown(self) -> None:
        self.assertEqual(self.before, ghost_digest(), "The inspector changed the recording")

    def test_scoped_tools_and_navigation(self) -> None:
        tools = InspectorTools(HOME / "ghost.db", Event())
        try:
            grants = {item.name for item in asyncio.run(tools.mcp_server().list_tools())}
            self.assertEqual(grants, {
                "read_record", "search_records", "intention_graph", "triage_near", "phrase_history",
                "cycle_decisions", "trace_flow", "find_operations", "read_operation", "read_experiment", "show",
            })
            with self.assertRaises(ValueError):
                tools.show(1)
            triage = tools.triage_near("04:19", clock="utc")
            self.assertTrue(triage.splitlines()[1].startswith("Input #11522"))
            self.assertIn("Record #11524", triage)
            self.assertIn("Significant", triage)
            self.assertIn("Significant", tools.read_record(11524))
            self.assertIn("No triaged input", tools.triage_near("12:30", clock="utc"))
            self.assertIn("No matching intentions", tools.intention_graph("Minecraft house"))
            tools.intention_graph(open_graph=True)
            self.assertIsNone(tools.destination)
            goals = tools.intention_graph("unthrown bit", open_graph=True)
            self.assertIn("SUPERSEDED by [11467]", goals)
            self.assertEqual(tools.targets()[0].records, (11347, 11407, 11467))
            scan = tools.phrase_history("nothing dramatic")
            self.assertIn("Record #11401", scan)
            self.assertIn("f37f82d3", scan)
            self.assertTrue(any(target.call.startswith("f37f82d3") for target in tools.targets()))
            decision = tools.trace_flow(819, "w:819:decide")
            self.assertIn("DECISION_VARIANTS", decision)
            self.assertIn("11402", decision)
            self.assertIn("4890be93", tools.find_operations("Action selection", 819))
        finally:
            tools.activity.close_profile()

    def test_open_real_action_selection(self) -> None:
        config = ROOT / "config.yaml"
        if not config.is_file():
            self.fail(f"NOT RUN — missing prerequisite: model config {config}")
        inspector = GhostInspector(HOME, config)
        question = AssistantRequest(request_id=uuid4(), context=InspectorContext(tab="overview"),
                                    question="Go to the Action selection transformer in cycle 819. Open it in Cycle flow.")
        wire = question.model_dump_json().encode()  # pm-lint: allow PM007 -- HTTP request under test
        response = inspector.post("/api/assistant/ask", wire)
        self.assertEqual(response.status, 200)
        result = AssistantAnswer.model_validate_json(response.body)
        self.assertTrue(result.navigate, result.answer)
        self.assertIn("Search profiler operations", result.tools)
        target = result.targets[0]
        self.assertEqual(target.view, "flow")
        self.assertEqual(target.cycles, (819,))
        self.assertEqual(target.span, "call:4890be93a5ae438e9220d43e023acee3")
        self.assertEqual({link.view for link in result.targets if link.span == target.span},
                         {"flow", "profiler", "agents"})
        self.assertEqual(inspector.assistant.status(question.request_id).stage, "Idle")
