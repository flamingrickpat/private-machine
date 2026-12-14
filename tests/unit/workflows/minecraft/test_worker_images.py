"""Verify the image channel and terminal report at the worker boundary."""

import base64
import unittest

from pm_workflows.protocol import AgentResult
from pydantic import ValidationError

from pm.context_render.compiler import (
    ExecutionBinding,
    PromptCompiler,
    PromptInputs,
    ResolvedSpec,
)
from pm.context_render.prompt import RenderSettings
from pm.context_render.turns import Media
from pm.llm.generation import GenerationSettings
from pm.llm.mcp_config import MinecraftConfig
from simulation.studies.handoff import review_evidence
from tests.unit.pm.llm.test_multimodal import png
from workflows.minecraft.goal_handoff import (
    HANDOFF_RECIPE,
    HANDOFF_TASK,
    BodyJournalResult,
    GoalHandoffRequest,
    parse_goal_report,
    terminal_reply,
)
from workflows.minecraft.host import build_minecraft_module_tools
from workflows.minecraft_body.gateway import WorkerFrame


class WorkerImages(unittest.TestCase):
    def test_worker_settings_reach_the_transport(self) -> None:
        endpoint = "http://127.0.0.1:6767/mcp"
        default = MinecraftConfig(mcp_url=endpoint)
        text = MinecraftConfig(mcp_url=endpoint, worker_images=False)
        self.assertTrue(build_minecraft_module_tools(configuration=default).transport.settings.worker_images)
        self.assertFalse(build_minecraft_module_tools(configuration=text).transport.settings.worker_images)

    def test_native_report_outranks_an_extracted_nested_position(self) -> None:
        raw = ('{"status":"complete","revision":1,"summary":"Inspected the view.","conditions":['
               '{"id":"stay","kind":"position","description":"Stay in place",'
               '"position":{"x":28,"y":62,"z":-131},"radius":0.1}]}')
        result = AgentResult(exit_code=0, stdout=raw, result_json={"x": 28, "y": 62, "z": -131})  # pm-lint: allow PM005 -- exact nested result from the deployed driver
        self.assertEqual(parse_goal_report(result).summary, "Inspected the view.")
        result.stdout = f"Found the opening.\n```json\n{raw}\n```"
        self.assertEqual(parse_goal_report(result).conditions[0].id, "stay")
        self.assertEqual(terminal_reply(result), result.stdout)
        result.stdout = '{"status":"complete","summary":"This detail must survive."}'
        with self.assertRaises(ValidationError):
            parse_goal_report(result)
        self.assertEqual(terminal_reply(result), result.stdout)

    def test_camera_evidence_survives_compiler_capture_and_stays_out_of_text(self) -> None:
        receipts = tuple(BodyJournalResult(seq=i, revision=1, session="current", tool="minecraft_screenshot",
            time=i, arguments=None, ok=True, result=None) for i in (12, 13, 14))
        frames = tuple(WorkerFrame(sequence=i, revision=1, media_type="image/png", data=png(i)) for i in (13, 14))
        for frame in frames:
            self.assertEqual(base64.b64decode(frame.image_block().data), frame.data)
        request = GoalHandoffRequest(owner="owner", character="Spamuel", revision=1, goal="Check the opening.",
            constraints=(), actor_reply="I saw a green patch.", diagnostic="", journal=receipts, frames=frames)
        frozen = GoalHandoffRequest.model_validate_json(request.model_dump_json())  # pm-lint: allow PM007 -- replay the archived handoff bytes
        self.assertEqual(frozen, request)
        capture = frozen.snapshot()
        binding = ExecutionBinding(endpoint_id="local", model_profile="v1", bundle_id="base",
            render_settings=RenderSettings(context_window=32000, reserved_output_tokens=4096, input_fraction=.8),
            generation=GenerationSettings())
        plan = PromptCompiler().compile(HANDOFF_TASK, ResolvedSpec.load(HANDOFF_RECIPE), binding)
        built = plan.build(capture, PromptInputs().capture(plan, capture))
        pixels = [part.data for turn in built.rendered.turns for part in turn.content.parts if isinstance(part, Media)]
        self.assertEqual(pixels, [frame.data for frame in frames])
        review = review_evidence(capture)
        self.assertEqual(review.count("Camera image omitted"), 2)
        self.assertNotIn("iVBOR", review)
        for wrong in (WorkerFrame(sequence=13, revision=0, media_type="image/png", data=png(13)),
                      WorkerFrame(sequence=15, revision=1, media_type="image/png", data=png(15))):
            with self.assertRaisesRegex(ValidationError, "journal result"):
                GoalHandoffRequest(owner="owner", character="Spamuel", revision=1, goal=request.goal,
                    constraints=(), actor_reply="", diagnostic="", journal=receipts, frames=(wrong,))
