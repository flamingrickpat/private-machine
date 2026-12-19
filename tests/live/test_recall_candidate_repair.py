"""Use an archived wrong answer as a regression input and ask real Qwen to repair its memory labels."""
from __future__ import annotations

import asyncio
from contextlib import closing
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from threading import Event
import unittest
from uuid import uuid4

from tests.live.configuration import live_model_config
from pm.constants import Sampler
from pm.llm.activation import ModelActivation
from pm.llm.config import load_config, resolve_connection
from pm.llm.generation import GenerationSettings
from pm.llm.session import ModelSession
from pm.llm.stage_model import LazyStageModel
from pm.llm.structured import InitialResponse, complete_json
from pm.memory.evidence import EvidenceItem as MemoryCandidate
from pm.utils.operating_system import OperatingSystem
from pm.context_render.compiler import ResolvedSpec
from pm.llm.prompt_compiler import CompilerRuntime
from workflows.main_cognition.phases import memory_selection
from workflows.main_cognition.phases.memory_selection import RecallAnswer, RecallGrant
from workflows.main_cognition.phases.selection_input import CycleDecisionInput, CycleEvent, MEMORY_SELECTION

ROOT = Path(__file__).resolve().parents[2]

#: The id of Emmy's captured wrong answer. It is a dialogue record id of the
#: story, so the prompt shows it, and the retrieve phase never offered it.
UNOFFERED_STORY_ID = 15368


def _candidate(knoxel_id: int, text: str) -> MemoryCandidate:
    """One memory candidate in the shape the retrieve phase renders."""
    return MemoryCandidate(knoxel_id=knoxel_id, text=text, revision=1, memory_kind="Dialogue",
                           evidence_role="user_report", historical=False, score=1.0)


class LiveRecallCandidateRepairTests(unittest.TestCase):
    """Ask the real model to repair an id it copied out of the story."""

    @classmethod
    def setUpClass(cls) -> None:
        default = "config.local.yaml" if Path("config.local.yaml").is_file() else "config.yaml.example"
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-") + uuid4().hex[:8]
        cls.out = ROOT / ".runtime/recall-candidate-repair" / stamp
        cls.out.mkdir(parents=True)
        selected = Path(OperatingSystem.environment.get("PM_MODEL_CONFIG", default))
        cls.config_path = str(live_model_config(selected, cls.out, "llm-logs"))
        cls.connection = resolve_connection(load_config(cls.config_path))
        cls.receipts = cls.out / "repair.sqlite"
        cls.owner = ModelActivation(cls.receipts)
        asyncio.run(cls.owner.activate(cls.connection, live_test=True))

    def test_a_copied_story_id_is_rejected_and_repaired_into_the_candidates(self) -> None:
        # A candidate body cites the story id, exactly as a real attributed
        # record cites the dialogue it was derived from.
        candidates = [
            _candidate(15377, "[attributed_record; source=Feature; evidence=15377] Anchor the next reply in the "
                              "dandelions in the meadow, the proof that she survived the dark."),
            _candidate(15342, "Evidence:\n[15368] user_input: looks like you already found the minecraft body! "
                              "i told you i would give you a virtual body :3"),
        ]
        offered_ids = frozenset(candidate.knoxel_id for candidate in candidates)
        event = CycleEvent(record_id=15369, source="Rick", kind="user.input", reported=True, timestamp=None,
            original="What body did you find?", displayed="What body did you find?")
        request = CycleDecisionInput(invocation="recall-repair", ghost="Emmy", tick=1, frame="Companion: Emmy; partner: Rick.",
            background=(), goals=(), entities={}, claims=(), events=(event,), history=(), memories=tuple(candidates), images=())
        cancel = Event()
        model = LazyStageModel(self.connection, self.owner, live_test=True)
        session = ModelSession(model, cancel)
        runtime = CompilerRuntime(session, self.receipts)
        settings = GenerationSettings(temperature=Sampler.TempInstruct)
        binding = runtime.bind(MEMORY_SELECTION.prompt_id, RecallAnswer, settings)
        recipe = ResolvedSpec.load(memory_selection.SPEC)
        plan = runtime.candidate_plan(MEMORY_SELECTION, recipe, binding)
        built = runtime.build(plan, request.snapshot(MEMORY_SELECTION, memory_selection.RULES))
        grant = RecallGrant.from_display(request, set(built.presentation.displayed_keys))
        wrong_answer = '{"memory_labels":["M1","15368"],"goal_labels":[],"belief_updates":[]}'
        answer = complete_json(session, built.rendered.turns, RecallAnswer, validation_context=grant,
            initial=InitialResponse(wrong_answer), cancel=cancel, settings=settings)
        result = answer.resolve(grant)
        self.assertIn(15342, result.candidate_ids, "The original user report must be recalled for this question.")
        self.assertLessEqual(set(result.candidate_ids), offered_ids)

        # The rejected sample is replayed from the capture, so only the repair
        # answer reaches the endpoint. The logged repair call proves the model,
        # not the test, produced the accepted ids.
        with closing(sqlite3.connect(self.receipts)) as db:
            turns = db.execute("""
                SELECT json_extract(prompts.request, '$.messages[#-1].content')
                  FROM model_call_instances JOIN prompts ON request_hash = prompts.hash
                 WHERE model_call_instances.status = 'completed'
                   AND json_extract(prompts.request, '$.messages[#-1].role') = 'user'
                 ORDER BY model_call_instances.rowid
            """).fetchall()
        self.assertTrue(turns, "No completed repair call was recorded.")
        correction: str = turns[0][0]
        self.assertIn("Choose each displayed label at most once", correction)
        self.assertNotIn("errors.pydantic.dev", correction)

        evidence = {
            "config": self.config_path,
            "offered_ids": sorted(offered_ids),
            "rejected_answer": wrong_answer,
            "repaired_candidate_ids": result.candidate_ids,
            "repaired_active_goals": result.active_goals,
            "logged_calls": len(turns),
        }
        (self.out / "recall-repair.json").write_text(json.dumps(evidence, indent=2), encoding="utf-8")
        print(f"recall repair evidence: {self.out}")


if __name__ == "__main__":
    unittest.main()
