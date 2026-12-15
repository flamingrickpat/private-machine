"""Exercise mixed-source chronology with real PM records, clock provenance and citation scopes."""
from datetime import datetime, timezone
from pathlib import Path
import unittest

from pm.context_render.compiler import BuildSnapshot, Candidate, ExecutionBinding, PromptCompiler, PromptInputs, ResolvedSpec
from pm.context_render.compiler.records import CommittedRecordKey, GrantedRecord, ReadGrant, RecordEnvelope
from pm.context_render.prompt import RenderSettings
from pm.context_render.turns import Role, Turn
from pm.llm.generation import GenerationSettings
from pm.memory.dependencies import source_fingerprint
from pm.records.enums import FeatureType
from pm.records.memory_records import Feature
from workflows.input_triage.projection import EVIDENCE, TRIAGE_CONTRACT


class ChronologicalLayoutTests(unittest.TestCase):
    def test_world_end_beats_creation_and_capture_order(self) -> None:
        spec = ResolvedSpec.load(Path(__file__).resolve().parents[4] / "workflows/input_triage/compiler.yaml")
        binding = ExecutionBinding(endpoint_id="local", model_profile="unit", bundle_id="unit",
            render_settings=RenderSettings(context_window=32000, reserved_output_tokens=4096, input_fraction=.8),
            generation=GenerationSettings())
        plan = PromptCompiler().compile(TRIAGE_CONTRACT, spec, binding)
        projected = [Candidate(key=source, source=source, turn=Turn(Role.User, source), required=True)
                     for source in ("identity", "stimuli", "response")]
        records: list[RecordEnvelope] = []
        late = datetime(2026, 6, 3, 10)
        yesterday = datetime(2026, 6, 2, 19)
        for record_id, source, body, event_end, known, basis, step in (
            (11, "dialogue", "Jesse: Good morning", late, True, None, 1),
            (12, "workspace", "Memory of last evening", yesterday, True, None, 0),
            (13, "guidance", "Undated intention", late, False, None, 0),
            (14, "workspace", "Delayed thought", late, True, 10, 4),
            (15, "dialogue", "Spamuel: Morning", late, True, None, 2),
        ):
            feature = Feature(id=record_id, feature_type=FeatureType.Dialogue, content=body,
                              tick_id=11, basis_tick_id=basis, sub_tick_id=step,
                              timestamp_creation=late, timestamp_world_begin=yesterday, timestamp_world_end=event_end)
            identity = GrantedRecord(key=CommittedRecordKey(ghost_id="g", record_id=record_id), revision=1,
                                     scope=feature.scope, fingerprint=source_fingerprint(feature))
            records.append(RecordEnvelope.capture(feature, identity, event_time_known=known))
            projected.append(Candidate(key=str(record_id), source=source, record_id=record_id, salience=1,
                revision=identity.fingerprint, event_time=late.replace(tzinfo=timezone.utc), cite_fields=(EVIDENCE,),
                turn=Turn(Role.User, body)))
        snapshot = BuildSnapshot(invocation_id="i", phase="classify", scope="g", state_revision=1,
            candidates=tuple(projected), records=tuple(records),
            grant=ReadGrant(ghost_id="g", invocation_id="i", records=tuple(record.identity for record in records)))
        prompt = plan.build(snapshot, PromptInputs().capture(plan, snapshot))
        turns = prompt.rendered.turns
        history = turns[-3].content.text
        self.assertLess(history.index("Undated intention"), history.index("Memory of last evening"))
        self.assertLess(history.index("Memory of last evening"), history.index("Delayed thought"))
        self.assertLess(history.index("Delayed thought"), history.index("Jesse: Good morning"))
        self.assertLess(history.index("Jesse: Good morning"), history.index("Spamuel: Morning"))
        self.assertIn("2026-06-02 UTC", history)
        self.assertIn("Allowed references by output field", turns[-2].content.text)
        self.assertEqual(turns[-1].content.text, "stimuli")
        self.assertEqual({entry.record_id for entry in prompt.citations.targets(EVIDENCE)}, {11, 12, 13, 14, 15})
        for span in prompt.spans:
            if span.keys and span.rule == "print_view" and span.keys[0].isdigit():
                original = next(row for row in projected if row.key == span.keys[0])
                self.assertEqual(turns[span.message].content.text[span.start:span.end], original.turn.content.text)
