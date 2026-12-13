"""Exercise reply preparation and JSON repair against the local LLM.

Run this module explicitly. The default endpoint is port 8080 with alias qwen.
Missing services fail. Every completion bypasses the response cache.
Receipts and full prompts stay under a fresh ignored runtime directory.
"""
from __future__ import annotations

from tests.support import ManualClock

from pm.host.application import Application

import asyncio
from datetime import datetime, timezone
import json
from pathlib import Path
import unittest
from uuid import uuid4

from pm.utils.operating_system import OperatingSystem
from pm.bus.bus import BusSystem
from pm.bus.envelopes import new_envelope
from pm.context_render.turns import Role, Turn
from pm.llm.activation import ModelActivation
from pm.llm.config import Connection, InferenceIO
from pm.llm.stage_model import LazyStageModel
from pm.llm.structured import InitialResponse, complete_json_async
from pm.memory.bash_view import MemoryBashTarget
from pm.records.enums import FeatureType
from pm.records.base import RecordBase
from pm.records.memory_records import Feature, new_feature
from pm.records.workspace import SELF_SHARD, ShardKey, WorkspaceShard
from tests.support import Recorder, SEED_PATH
from pm.memory.store import MemoryStore
from pm.llm.generation import GenerationSettings
from workflows.dialogue_story.schemas import StoryReport, StoryRequest
from workflows.dialogue_story.steps import build_story_messages, load_prompts
from workflows.dialogue_story.host import StoryDialogue
from workflows.inner_thought.schemas import ThoughtResult
from workflows.main_cognition.schemas import ActionRequest, RequestShard, Stimulus
from workflows.public_speech.publication import exchange_record
from workflows.public_speech.speech_review import is_blocked, publication_review, select_spoken_text
from workflows.public_speech.claim_review import CLAIM_SPEC, ClaimFact, ClaimRequest, check_public_claims
from pm.app.operator_config import default_config_path
from pm.llm.config import load_config, resolve_connection
from pm.llm.session import ModelSession
from pm.context_render.compiler import ResolvedSpec
from pm.context_render.compiler_trace import TraceStore
from workflows.public_speech.user_input import UserInputProxy

ROOT = Path(__file__).resolve().parents[2]


class LiveRuntimeStabilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-") + uuid4().hex[:8]
        cls.out = Path(OperatingSystem.environment.get("PM_STABILITY_EVIDENCE", ROOT / ".runtime/stability" / stamp))
        cls.out.mkdir(parents=True, exist_ok=False)
        cls.connection = Connection(
            io=InferenceIO(completion_cache=False, prompt_log_directory=cls.out / "prompts"),
            base_url=OperatingSystem.environment.get("PM_STABILITY_LLM_URL", "http://127.0.0.1:8080/v1"),
            model=OperatingSystem.environment.get("PM_STABILITY_LLM_MODEL", "qwen"),
        )
        revision = OperatingSystem.output_text(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT
        ).strip()
        (cls.out / "run.json").write_text(json.dumps({
            "revision": revision, "base_url": cls.connection.base_url, "model": cls.connection.model,
            "completion_cache": False, "scope": "Engineering checks. No human quality rating.",
        }, indent=2), encoding="utf-8")
        (cls.out / "source.patch").write_bytes(OperatingSystem.output_bytes(
            ["git", "diff", "--binary", "HEAD"],
            cwd=ROOT
        ))
        (cls.out / "test_runtime_stability.py").write_bytes(Path(__file__).read_bytes())
        print(f"Runtime stability evidence: {cls.out}", flush=True)

    def setUp(self) -> None:
        self.case = self.out / self._testMethodName
        self.case.mkdir()
        self.model = LazyStageModel(self.connection, ModelActivation(self.case / "calls.sqlite"), live_test=True)
        self.addCleanup(self.record_transport)

    def record_transport(self) -> None:
        """Save transport counters for the actual model used by this test."""
        stats = {"requests": self.model.request_count,
                 "cache_hits": self.model.client.client.cache_hits if self.model.activated else 0}
        (self.case / "transport.json").write_text(json.dumps(stats), encoding="utf-8")

    def assert_real_inference(self, minimum: int = 1) -> None:
        self.assertGreaterEqual(self.model.request_count, minimum)
        self.assertEqual(self.model.client.client.cache_hits, 0)

    def test_async_schema_repair_keeps_the_original_evidence_ids(self) -> None:
        raw = '{"thought":"A quiet moment.","evidence_ids":"17, 23"}'
        messages = [Turn(Role.System, "Return one JSON object for a private thought. Preserve evidence IDs 17 and 23. "
                             + json.dumps(ThoughtResult.model_json_schema())), Turn(Role.User, raw)]
        result = asyncio.run(complete_json_async(ModelSession(self.model), messages, ThoughtResult,
            initial=InitialResponse(raw), settings=GenerationSettings(temperature=0, enable_thinking=False)))
        (self.case / "thought.json").write_text(result.model_dump_json(indent=2), encoding="utf-8")
        self.assertEqual(result.evidence_ids, [17, 23])
        self.assert_real_inference()

    def test_normal_story_commits_and_delivers_a_real_reply(self) -> None:
        self.run_story(empty_history=False)

    def test_empty_history_still_commits_and_delivers_a_real_reply(self) -> None:
        self.run_story(empty_history=True)

    def run_story(self, *, empty_history: bool) -> None:
        """Open the real Story host, verify writer role ownership, then check delivery and persistence."""
        ghost = MemoryStore.from_yaml(SEED_PATH)
        bus = BusSystem()
        delivered: list[str] = []
        proxy = UserInputProxy("user_input", Application(bus, [], clock=ManualClock(0)), ghost, delivered.append)
        correlation = proxy.submit("I drew a duck drinking cold brew from a World's Okayest Employee mug. What do you think?")
        current = exchange_record(ghost, correlation)
        assert current is not None
        partner_id = ghost.get_entity_id(ghost.get_user_name())
        self.assertIsNotNone(partner_id)
        partner = ShardKey(kind="entity", ref=str(partner_id))
        history = sorted((record for record in ghost.all_knoxels.values()
                          if isinstance(record, Feature) and record.feature_type == FeatureType.Dialogue
                          and record.source in {ghost.get_user_name(), ghost.get_companion_name()}
                          and record.id != current.id), key=lambda record: (record.timestamp_world_begin, record.id))[-6:]
        self.assertTrue(history)
        thought = new_feature(ghost, "Jesse wants a playful response to the duck drawing.",
                              FeatureType.Thought, source=ghost.get_companion_name())
        dialogue_ids = [record.id for record in history]
        thought_ids = [thought.id]
        blanks: list[RecordBase] = []
        if empty_history:
            for text, kind in (("", FeatureType.Dialogue), (" \t\n", FeatureType.Thought),
                               ("\u00a0\u2003", FeatureType.InnerMonologue)):
                record = new_feature(ghost, text, kind, source=ghost.get_companion_name())
                blanks.append(record)
                (dialogue_ids if kind == FeatureType.Dialogue else thought_ids).append(record.id)
        request = ActionRequest(content="Reply playfully to Jesse's duck drawing.", partner_name=ghost.get_user_name(),
            partner_entity_id=partner_id, group=partner,
            stimuli=[Stimulus(knoxel_id=current.id, text=current.content)],
            shards=[RequestShard(name="self", shard=WorkspaceShard(key=SELF_SHARD, tail_ids=thought_ids)),
                    RequestShard(name=ghost.get_user_name(), shard=WorkspaceShard(key=partner, tail_ids=dialogue_ids))])
        module = StoryDialogue("dialogue", Application(bus, [], clock=ManualClock(0)), None,
            working_target=MemoryBashTarget(ghost, "read"), stage_model=self.model,
            workflow=ROOT / "workflows/dialogue_story/dialogue_story.workflow.md",
            tools_factory=None, runtime_root=self.case / "runs", ghost=ghost)
        bus.subscribe(module.module_id, module.accepts, module.deliver)
        bus.subscribe(proxy.module_id, proxy.accepts, proxy.deliver)
        replies = Recorder(bus, "dialogue.reply")
        event = new_envelope("live_stability", "data", "action.request", correlation,
                             request.model_dump(mode="json"), target="dialogue")
        before = {record.id: record.model_dump_json() for record in blanks}
        bus.put(event)
        self.assertTrue(module.step(block=False))
        self.assertTrue(proxy.step(block=False))
        assert module.last_result is not None
        self.assertEqual(module.last_result.status.value, "completed")
        story = StoryReport.model_validate(module.last_result.report)
        (self.case / "report.json").write_text(story.model_dump_json(indent=2), encoding="utf-8")
        # Inspect the fitted material from this kernel run, with its own speaker and workspace data.
        captured, = (self.case / "runs").rglob("story-request.json")
        story_input = StoryRequest.model_validate_json(captured.read_bytes())
        turns = build_story_messages(story_input, load_prompts())
        speech = "\n".join(turn.content.text for turn in turns if turn.role == Role.Assistant)
        self.assertEqual(story.reply_prefix, "")
        self.assertEqual(turns[-1].role, Role.User)
        self.assertEqual(speech.count(current.content), 1)
        self.assertNotIn(thought.content, speech)
        self.assertFalse(any(current.content in turn.content.text for turn in turns if turn.role == Role.User))
        self.assertEqual(len(replies.events), 1)
        self.assertEqual(replies.events[0].correlation_id, correlation)
        self.assertEqual(delivered, [story.candidate])
        exchange = exchange_record(ghost, correlation)
        assert exchange is not None
        self.assertEqual(exchange.metadata["exchange_status"], "resolved")
        reply_id = exchange.metadata["public_reply_id"]
        assert isinstance(reply_id, int)
        self.assertEqual(ghost.snapshot({reply_id}).get(reply_id).content, story.candidate)
        self.assertEqual({key: ghost.snapshot({key}).get(key).model_dump_json() for key in before}, before)
        self.assert_real_inference()


class LiveReviewStabilityTests(unittest.TestCase):
    def test_truncated_real_review_cannot_veto_or_rewrite_the_candidate(self) -> None:
        """One output token genuinely exhausts Qwen's response before valid review JSON."""
        folder = ROOT / ".runtime" / "live" / "speech-review" / f"truncated-{uuid4().hex}"
        folder.mkdir(parents=True)
        database = folder / "trace.sqlite"
        config = load_config(OperatingSystem.environment.get("PM_MODEL_CONFIG", default_config_path()))
        connection = resolve_connection(config)
        session = ModelSession(LazyStageModel(connection, ModelActivation(database), live_test=True))
        request = ClaimRequest(invocation_id=uuid4().hex, character="Character", question="Where are you?",
                               draft="I'm at the trees.", facts=(ClaimFact(text="The meadow borders trees.", record_id=73),))
        recipe = ResolvedSpec.load(CLAIM_SPEC).model_copy(update={"output_cap": 1})
        decision = check_public_claims(session, database, request, recipe, seed=42, max_attempts=1)
        review = publication_review(decision)
        self.assertIsNone(decision.primary.answer)
        self.assertTrue(review.review_diagnostic)
        self.assertEqual(review.claim_build_id, decision.primary.build_id)
        self.assertFalse(is_blocked(review))
        self.assertFalse(review.director_notes)
        self.assertEqual(select_spoken_text(request.draft, review), request.draft)
        trace = TraceStore(database, read_only=True)
        build = trace.load(decision.primary.build_id)
        self.assertEqual(build.plan.spec.output_cap, 1)
        self.assertEqual(ClaimRequest.model_validate_json(trace.read_input(decision.primary.build_id)), request)
        attempts = trace.attempts(decision.primary.build_id)
        self.assertEqual([attempt.status for attempt in attempts], ["rejected"])
        self.assertTrue(attempts[0].diagnostic)
        self.assertEqual(len(trace.posts(attempts[0].attempt_id)), 1)
        (folder / "publication-review.json").write_text(review.model_dump_json(indent=2), encoding="utf-8")


if __name__ == "__main__":
    unittest.main()
