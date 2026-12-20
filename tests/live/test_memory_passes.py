"""Exercise both reconsolidation turns with the configured model and synthetic evidence."""
from pathlib import Path
import unittest
from uuid import uuid4

from pm.llm.activation import ModelActivation
from pm.llm.config import load_config, resolve_connection
from pm.llm.stage_model import LazyStageModel
from pm.memory.reconsolidation.model_calls import ModelCalls
from pm.memory.reconsolidation.rendering import (
    NarrativeEvidence, NarrativeRenderInput, RecordedStateInput, SceneSummaryInput, TemporalSummaryInput,
)
from pm.memory.reconsolidation.schemas import load_prompts
from tests.live.configuration import live_model_config


class LiveMemoryPasses(unittest.TestCase):
    def test_summary_state_period_and_profile(self) -> None:
        root = Path(__file__).resolve().parents[2]
        evidence = root / ".runtime" / "memory-passes" / uuid4().hex
        evidence.mkdir(parents=True)
        config = load_config(live_model_config(root / "config.yaml", evidence))
        model = LazyStageModel(resolve_connection(config), ModelActivation(), live_test=True,
                               capture_options=config.renderer_capture)
        prompts = load_prompts()
        calls = ModelCalls(model, prompts=prompts)
        system = prompts.system_prompt.format(companion_name="Spamuel", user_name="Jesse")
        intro = prompts.story_intro.format(companion_name="Spamuel", user_name="Jesse")
        story = ("10:15 Jesse: Did you finish the bridge?\n"
                 "10:16 Spamuel: No, I placed 12 blocks before sunset. I'll finish tomorrow.")
        topic = calls.summarize_scene(SceneSummaryInput(system, prompts.topic_summary, intro, story, "Spamuel", "Jesse"))
        self.assertIn("Spamuel", topic.compact.summary)
        self.assertIn("12", topic.compact.summary)
        state_scene = SceneSummaryInput(system, prompts.mental_state, intro, story, "Spamuel", "Jesse")
        state = calls.describe_recorded_state(RecordedStateInput(state_scene, "10:16: valence +0.45, arousal 0.6, joy 0.7"))
        self.assertTrue(state.compact.description.strip())
        period_scene = SceneSummaryInput(system, prompts.temporal_raw, intro, story, "Spamuel", "Jesse")
        period = calls.summarize_temporal(TemporalSummaryInput(period_scene, "10:15", "10:16"))
        self.assertIn("12", period.compact.summary)
        narrative = calls.refine_narrative(NarrativeRenderInput(
            system, prompts.narrative, intro, "", "goals", "Spamuel", prompts.no_previous_narrative,
            "Identify plans and unresolved tasks.", "Spamuel", "Jesse", (NarrativeEvidence(42, story),)))
        self.assertEqual(narrative.selected_ids, (42,))
        self.assertIn("bridge", narrative.answers.compact.narrative.lower())
        self.assertGreaterEqual(calls.calls, 8)
