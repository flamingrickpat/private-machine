"""Verify that each study can vary a real source recipe without losing its host contract."""
from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from pm.context_render.compiler import ResolvedSpec
from pm.context_render.compiler.retrieval import EmbeddingProfile, ReviewedRetrieval
from pm.context_render.compiler_deployment import BundleService, ReviewedLayout
from simulation.actor_writer import DEFAULT_ACTOR_RECIPE, ActorWriterRecipe
from simulation.studies.actor import ActorStudy
from simulation.studies.binder import BinderStudy
from simulation.studies.claim import ClaimStudy
from simulation.studies.cycle import MemoryStudy
from simulation.studies.percept import PerceptStudy
from workflows.input_triage.compiler import TRIAGE_SPEC
from workflows.input_triage.inspection import hybrid_recipe, layout_recipe
from workflows.main_cognition.percept_conversion import PERCEPT_SPEC
from workflows.main_cognition.phases import memory_selection, structure_binder
from workflows.public_speech.claim_review import CLAIM_SPEC


class AgentDefaultsTests(unittest.TestCase):
    def test_instruction_comparisons_keep_the_live_fitting_policy(self) -> None:
        for path, recipes in ((structure_binder.SPEC, BinderStudy().recipes()),
                              (memory_selection.SPEC, MemoryStudy().recipes()),
                              (PERCEPT_SPEC, PerceptStudy().recipes()),
                              (CLAIM_SPEC, ClaimStudy().recipes())):
            with self.subTest(path=path):
                source = ResolvedSpec.load(path)
                self.assertEqual(source, recipes[0].spec())
                self.assertGreaterEqual(len(recipes), 2)
                self.assertEqual(len(recipes), len({candidate.spec().instructions for candidate in recipes}))
                for candidate in recipes[1:]:
                    restored = candidate.spec().model_copy(update={"instructions": source.instructions})
                    self.assertEqual(source, restored)
        self.assertEqual(3, len(BinderStudy().recipes()))

    def test_writer_changes_viewpoint_with_the_same_history_allowance(self) -> None:
        study = ActorStudy()
        baseline, follow_up = study.recipes()
        source = ActorWriterRecipe.load(DEFAULT_ACTOR_RECIPE)
        self.assertEqual(8, source.history_turns)
        self.assertEqual(source.instruction, study.instruction(baseline))
        self.assertNotEqual(source.instruction, study.instruction(follow_up))
        with TemporaryDirectory() as directory:
            old = Path(directory) / "comparison.yaml"
            old.write_text(follow_up.yaml_text, encoding="utf-8")
            self.assertEqual(source.history_turns, ActorWriterRecipe.load(old).history_turns)

    def test_both_world_layouts_accept_their_own_reviewed_retrieval_only(self) -> None:
        source = ResolvedSpec.load(TRIAGE_SPEC)
        self.assertEqual("world-history-v3", source.projection)
        self.assertFalse(source.oracles)
        repository = TRIAGE_SPEC.parents[2]
        profile = EmbeddingProfile(endpoint="https://openrouter.ai/api/v1", model="perplexity/pplx-embed-v1-0.6b",
                                   response_model=None, dimensions=1024, revision=None)
        with TemporaryDirectory() as directory:
            service = BundleService(Path(directory) / "ghost.db")
            initial = service.pin(source.prompt_id, "profile", "one", source)
            active = initial
            for other in ("world-history-v2", "world-history-v3"):
                base = active.spec
                reviewed = ReviewedRetrieval.from_repository(hybrid_recipe(base.projection), repository, profile, base)
                hybrid = reviewed.apply(base)
                self.assertTrue(hybrid.oracles)
                self.assertEqual(base.projection, hybrid.projection)
                service.propose_reviewed_retrieval(active.bundle_id, hybrid, "retrieval", reviewed)
                layout = ReviewedLayout.from_repository(layout_recipe(other), repository)
                alternate = layout.apply(base)
                self.assertEqual(other, alternate.projection)
                self.assertEqual(base.instructions, alternate.instructions)
                self.assertEqual(base.params, alternate.params)
                with self.assertRaises(ValueError):
                    reviewed.apply(alternate)
                bundle = service.propose_reviewed_layout(active.bundle_id, alternate, "layout", layout)
                active = service.adopt_on_ghost(active.bundle_id, active.generation, bundle, "layout")
                self.assertEqual(active, service.pin(source.prompt_id, "profile", "one", source))
            self.assertEqual(source, active.spec)
            self.assertEqual(source, service.load_bundle(initial.bundle_id).spec)
