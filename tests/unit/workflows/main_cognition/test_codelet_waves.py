"""Deterministic tests of pathway delivery using the codelet phase's real integration steps."""

import unittest

from pm.constants import PATHWAY_BOOST_SCALE
from workflows.main_cognition.codelet_registry import load_definitions, pathway_boosts
from workflows.main_cognition.csm_view import StoredVectors
from workflows.main_cognition.cycle_work import CycleWork
from workflows.main_cognition.phases.codelets import (
    CodeletJob,
    JobResult,
    apply_wave_boosts,
    integrate,
)
from workflows.main_cognition.schemas import CodeletVariant, VariantPercept


class CodeletWaveTests(unittest.TestCase):
    def test_registered_interests_and_shared_activity_get_one_direct_successor(self) -> None:
        names = set(load_definitions().by_name())
        links = {
            "BoredomThresholdCross": "ReturningInterest",
            "ReturningInterest": "ExperimentSketcher",
            "ExperimentSketcher": "SkillBeliefUpdater",
            "PersonalPreference": "SharedWorkRhythm",
        }
        for source, target in links.items():
            with self.subTest(source=source):
                self.assertIn(source, names)
                boosts = pathway_boosts(source, names)
                self.assertEqual([boost.target for boost in boosts], [target])
                self.assertEqual(boosts[0].skipped, [])
                self.assertGreater(boosts[0].strength, 0)
                self.assertLessEqual(boosts[0].strength, 1)

    def test_same_wave_preserves_unseen_evidence_in_both_orders(self) -> None:
        definitions = load_definitions().by_name()
        source = "TrustCalibration"
        target = "GratitudeFocusing"
        for order in [[source, target], [target, source]]:
            with self.subTest(order=order):
                work = CycleWork()
                registry = work.state.codelets
                recipient = registry.runtime(target)
                recipient.activation = 0.4
                recipient.precursor_ids = [42]
                vectors = {
                    "She came back.": [1.0, 0.0, 0.0, 0.0],
                    "Trust her.": [0.0, 1.0, 0.0, 0.0],
                    "She helped.": [0.0, 0.0, 1.0, 0.0],
                    "Thank her.": [0.0, 0.0, 0.0, 1.0],
                }
                stored = StoredVectors(work.records, vectors)  # pm-lint: allow PM005 -- exact text to vector index
                trust = CodeletVariant(recommendation="Trust her.", percepts=[VariantPercept(text="She came back.")])
                gratitude = CodeletVariant(recommendation="Thank her.", percepts=[VariantPercept(text="She helped.")])
                for name in order:
                    job = CodeletJob(codelet=name, wave=1)
                    result = JobResult(variants=[trust if name == source else gratitude])
                    integrate(work, stored, definitions[name], job, result, work.codelets)
                self.assertEqual(recipient.activation, 0.0)
                self.assertEqual(recipient.precursor_ids, [])
                apply_wave_boosts(registry, work.codelets, 1, set(definitions))
                self.assertEqual(len(work.codelets.pathway_boosts), 1)
                self.assertAlmostEqual(recipient.activation, PATHWAY_BOOST_SCALE * 0.8)
                self.assertEqual(recipient.precursor_ids, [trust.percepts[0].record_id, trust.recommendation_id])

    def test_later_quiet_recipient_spends_the_boost_without_passing_it_on(self) -> None:
        definitions = load_definitions().by_name()
        work = CycleWork()
        registry = work.state.codelets
        vectors = {"Another repeat.": [1.0, 0.0], "Change course.": [0.0, 1.0]}
        stored = StoredVectors(work.records, vectors)  # pm-lint: allow PM005 -- exact text to vector index
        source = CodeletJob(codelet="BoredomThresholdCross", wave=1)
        boredom = CodeletVariant(recommendation="Change course.", percepts=[VariantPercept(text="Another repeat.")])
        integrate(work, stored, definitions[source.codelet], source, JobResult(variants=[boredom]), work.codelets)
        apply_wave_boosts(registry, work.codelets, 1, set(definitions))
        interest = registry.runtime("ReturningInterest")
        self.assertGreater(interest.activation, 0.0)
        self.assertEqual(interest.precursor_ids, registry.runtime(source.codelet).last_percept_ids)
        target = CodeletJob(codelet=interest.name, wave=2, precursor_ids=interest.precursor_ids)
        integrate(work, stored, definitions[target.codelet], target, JobResult(quiet_variants=1), work.codelets)
        apply_wave_boosts(registry, work.codelets, 2, set(definitions))
        self.assertEqual(interest.activation, 0.0)
        self.assertEqual(interest.precursor_ids, [])
        self.assertEqual(registry.runtime("ExperimentSketcher").activation, 0.0)
        self.assertEqual(len(work.codelets.pathway_boosts), 1)
