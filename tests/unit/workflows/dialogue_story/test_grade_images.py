"""Regrade only the fitted writer's pixels, including after saving a trial."""
from __future__ import annotations

import unittest
from io import BytesIO

from PIL import Image

from pm.context_render.compiler import (
    ExecutionBinding,
    PromptCompiler,
    PromptInputs,
    ResolvedSpec,
)
from pm.context_render.images import (
    ImageCatalog,
    preview_image,
    rendered_image_ids,
    rendered_image_sizes,
    resolve_media,
)
from pm.context_render.prompt import RenderSettings
from pm.context_render.turns import Media, Role, Turn
from pm.llm.generation import GenerationSettings
from pm.records.media import RecordImage, image_from_bytes
from workflows.dialogue_story.quality import (
    QUALITY_SPEC,
    QUALITY_TASK,
    StoryGradeRequest,
)
from workflows.dialogue_story.schemas import (
    OntologyVerdict,
    StoryAttempt,
    StoryReport,
    StoryRequest,
)
from workflows.public_speech.public_context import DialogueTurn


def picture(color: str) -> RecordImage:
    stream = BytesIO()
    Image.new("RGB", (192, 96), color).save(stream, "PNG")
    return image_from_bytes(stream.getvalue())


def fitted_grade(request: StoryGradeRequest) -> tuple[Turn, ...]:
    settings = RenderSettings(context_window=32768, input_fraction=0.8, reserved_output_tokens=4096)
    binding = ExecutionBinding(endpoint_id="offline", model_profile="test", bundle_id="base",
                               render_settings=settings, generation=GenerationSettings())
    plan = PromptCompiler().compile(QUALITY_TASK, ResolvedSpec.load(QUALITY_SPEC), binding)
    snapshot = request.snapshot()
    built = plan.build(snapshot, PromptInputs().capture(plan, snapshot))
    return tuple(built.rendered.turns)


class StoryGradeImageTests(unittest.TestCase):
    def setUp(self) -> None:
        old, current, other = picture("red"), picture("blue"), picture("green")
        self.scene = StoryRequest(
            companion_name="Lin", partner_name="Rae", character_card_story="Lin is curious.",
            current_user_message=f"What changed? {current.tag} {other.tag}", images=(old, current, other),
            prior_dialogue=[DialogueTurn(speaker="Rae", text=f"Look {current.tag} {old.tag}")],
            memories=[f"Photo {current.tag} {old.tag}"],
        )
        catalog = ImageCatalog(self.scene.images, previews={current.id: preview_image(current, 48)})  # pm-lint: allow PM005 -- previews by original ID
        self.writer = resolve_media((Turn(Role.User, other.tag + current.tag),), catalog)
        first = StoryAttempt(raw_completion="Red.", candidate="Red.", blocked=True,
                             rendered_image_ids=(old.id,), rendered_image_sizes={old.id: 192})  # pm-lint: allow PM005 -- writer sizes by ID
        final = StoryAttempt(raw_completion="Blue.", candidate="Blue.",
                             rendered_image_ids=rendered_image_ids(self.writer),
                             rendered_image_sizes=rendered_image_sizes(self.writer))
        self.report = StoryReport(companion_name="Lin", reply_prefix="", message_roles=["user"],
                                  raw_completion="Blue.", candidate="Blue.", accepted=True,
                                  ontology=OntologyVerdict(version="test", accepted=True), attempts=[first, final])

    def test_only_final_writer_pixels_once_across_question_facts_and_dialogue(self) -> None:
        artifact = self.report.model_dump_json()  # pm-lint: allow PM007 -- saved trial report
        grade = StoryGradeRequest.from_report(self.scene, StoryReport.model_validate_json(artifact))
        saved = grade.model_dump_json()  # pm-lint: allow PM007 -- checkpoint input for regrading
        for request in (grade, StoryGradeRequest.model_validate_json(saved)):
            actual = fitted_grade(request)
            self.assertEqual(rendered_image_ids(actual), rendered_image_ids(self.writer))
            self.assertEqual(rendered_image_sizes(actual), rendered_image_sizes(self.writer))
            self.assertEqual([part.data for turn in actual for part in turn.content.parts if isinstance(part, Media)],
                             [part.data for turn in self.writer for part in turn.content.parts if isinstance(part, Media)])
            self.assertEqual(tuple(request.rendered_image_sizes.values()), (192, 48))

    def test_legacy_reports_and_old_grade_checkpoints_never_grant_pixels(self) -> None:
        self.report.attempts[-1] = StoryAttempt(raw_completion="Blue.", candidate="Blue.")
        old = StoryGradeRequest.from_report(self.scene, self.report)
        self.assertEqual(rendered_image_ids(fitted_grade(old)), ())
        old.images = self.scene.images
        saved = old.model_dump_json(exclude={"rendered_image_sizes"})  # pm-lint: allow PM007 -- legacy trace
        self.assertEqual(rendered_image_ids(fitted_grade(StoryGradeRequest.model_validate_json(saved))), ())

    def test_mismatched_final_attempt_cannot_lend_its_pixels(self) -> None:
        self.report.candidate = "Red."
        with self.assertRaisesRegex(ValueError, "final Story attempt"):
            StoryGradeRequest.from_report(self.scene, self.report)
