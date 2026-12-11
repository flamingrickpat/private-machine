"""W4 live acceptance for standalone Story dialogue.

Two checks:
  * one real accepted dialogue with the exact five message roles and prefix
  * ten independent quality trials from the same initial MemoryStore state, then a
    separate evaluator phase over the saved artifacts

Generation always finishes before the evaluator model is activated. Missing
endpoints fail the suite; nothing is skipped silently. No generation speed
target exists.
"""
from __future__ import annotations

import asyncio
import unittest
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4
from pydantic import BaseModel, JsonValue

from pm.utils.operating_system import OperatingSystem
from pm.app.operator_config import default_config_path
from pm.llm.prompt_compiler import CompilerRuntime
from pm.llm.session import ModelSession
from pm.llm.stage_model import LazyStageModel
from pm.memory.store import MemoryStore
from pm.llm.activation import ChatClient, ModelActivation
from pm.llm.config import LlmPreset, load_config, resolve_connection
from workflows.dialogue_story import standalone as engine
from workflows.dialogue_story.context import plan_story_request
from workflows.dialogue_story.schemas import OntologyVerdict, StoryReport, StoryRequest
from workflows.dialogue_story.quality import QUALITY_TASK, StoryGradeRequest, evaluate_candidate
from workflows.dialogue_story.run import TrialEvaluation, TrialSummary
from workflows.dialogue_story.steps import build_story_messages, load_prompts

SEED = engine.PROJECT_ROOT / "test_data" / "personas" / "spamuel" / "canon.yaml"
SITUATION = engine.PROJECT_ROOT / "test_data" / "situations" / "story_dialogue" / "situation.yaml"
EVIDENCE_ROOT = (
    Path(".runtime/w4/live")
    / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-") + uuid4().hex[:8])
)
REQUIRED_GOOD = 7


class AcceptedDialogueEvidence(BaseModel):
    run_id: str
    status: str
    message_roles: list[str]
    reply_prefix: str
    raw_completion: str
    candidate: str
    accepted: bool
    ontology: OntologyVerdict
    model: str
    generation_requests: int


def save(name: str, payload: JsonValue | BaseModel | tuple[BaseModel, ...]) -> Path:
    path = EVIDENCE_ROOT / name
    engine.save_json(path, payload)
    return path


class LiveStoryDialogueTests(unittest.TestCase):
    def setUp(self) -> None:
        default = default_config_path()
        self.config = load_config(OperatingSystem.environment.get("PM_MODEL_CONFIG", default))
        self.owner = ModelActivation()
        self.default = resolve_connection(self.config)
        self.client = ChatClient(self.default, self.owner, live_test=True)
        self.situation = engine.load_situation(SITUATION)
        self.prompts = load_prompts()

    def _plan(self, ghost: MemoryStore) -> StoryRequest:
        from pm.memory.embeddings import EmbeddingService
        embedding = EmbeddingService(self.config.embedding, live_test=True)
        return asyncio.run(plan_story_request(ghost, embedding, self.situation))

    def test_real_accepted_dialogue_preserves_roles_and_prefix(self):
        asyncio.run(self.owner.activate(self.default, live_test=True))
        ghost = MemoryStore.from_yaml(SEED)
        request = self._plan(ghost)
        result, report = engine.generate_story(
            ghost, engine.make_environment(ghost), self.client,
            request, EVIDENCE_ROOT / "runs", f"w4-live-{uuid4().hex[:6]}",
        )
        self.assertEqual(result.status.value, "completed")
        self.assertEqual(
            report.message_roles,
            [message.role.value for message in build_story_messages(request, self.prompts)],
        )
        self.assertEqual(report.reply_prefix, '')
        self.assertTrue(report.raw_completion.strip())
        self.assertTrue(report.candidate.strip())
        self.assertFalse(report.raw_completion.lstrip().casefold().startswith("jesse says:"))
        save("accepted-dialogue.json", AcceptedDialogueEvidence(run_id=result.run_id, status=result.status.value,
            message_roles=report.message_roles, reply_prefix=report.reply_prefix, raw_completion=report.raw_completion,
            candidate=report.candidate, accepted=report.accepted, ontology=report.ontology, model=self.default.model,
            generation_requests=self.client.client.request_count))
        self.assertTrue(report.accepted, report.ontology)

    def test_ten_independent_quality_trials_pass_the_gate(self):
        asyncio.run(self.owner.activate(self.default, live_test=True))
        ghost = MemoryStore.from_yaml(SEED)
        request = self._plan(ghost)
        environment = engine.make_environment(ghost)

        reports: list[StoryReport] = []
        for trial in range(10):
            run_id = f"w4-quality-{trial:02d}-{uuid4().hex[:6]}"
            _, report = engine.generate_story(
                ghost, environment, self.client, request,
                EVIDENCE_ROOT / "runs", run_id,
            )
            reports.append(report)
            save(f"trials/trial-{trial:02d}.json", {
                "trial": trial, "run_id": run_id, "accepted": report.accepted,
                "candidate": report.candidate, "ontology": report.ontology.model_dump(mode="json"),
            })

        # Generation is finished. Only now activate the evaluator.
        evaluator_connection = resolve_connection(self.config, preset=LlmPreset.UnitTestEvaluator)
        asyncio.run(self.owner.activate(evaluator_connection, live_test=True))
        model = ModelSession(LazyStageModel(evaluator_connection, self.owner, live_test=True))
        evaluations: list[TrialEvaluation] = []
        for trial, report in enumerate(reports):
            runtime = CompilerRuntime(model, EVIDENCE_ROOT / "quality.sqlite", embedding=self.config.embedding)
            result = evaluate_candidate(runtime, StoryGradeRequest.capture(request, report.candidate))
            entry = TrialEvaluation(trial=trial, accepted=report.accepted, score=result.score, build_id=result.build_id)
            evaluations.append(entry)
            save(f"evaluations/trial-{trial:02d}.json", entry)

        good = [entry for entry in evaluations if entry.score.scale == 1]
        summary = TrialSummary(trials=len(reports), accepted=sum(1 for report in reports if report.accepted),
            good=len(good), borderline=sum(entry.score.scale == 0 for entry in evaluations),
            poor=sum(entry.score.scale == -1 for entry in evaluations), required_good=REQUIRED_GOOD,
            passed=len(good) >= REQUIRED_GOOD, evaluator_model=evaluator_connection.model,
            evaluator_shares_backend=self.config.evaluator_shares_backend(), rubric_version=QUALITY_TASK.contract_version)
        save("quality-summary.json", summary)
        save("quality-evaluations.json", tuple(evaluations))
        self.assertGreaterEqual(len(good), REQUIRED_GOOD, summary)


if __name__ == "__main__":
    unittest.main()
