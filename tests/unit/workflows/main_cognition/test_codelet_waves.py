"""Deterministic tests of pathway delivery using the codelet phase's real integration steps."""

import unittest

from pm.constants import PATHWAY_BOOST_SCALE
from pm.records.codelet_records import CodeletRegistryState
from pm.records.global_workspace import CycleTrace
from pm.records.mental_state import FullMentalState
from workflows.main_cognition.codelet_registry import (
    CodeletCompetition,
    CodeletDefinition,
    add_rating,
    decay_registry,
    load_definitions,
    mark_fired,
    pathway_boosts,
)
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
    def test_choice_is_replayable_after_reload_and_rescoring_does_not_change_the_averages(self) -> None:
        definitions = load_definitions().by_name()
        names = list(definitions)
        registry = CodeletRegistryState()
        for index, name in enumerate(names):
            add_rating(registry.runtime(name), index / len(names))
        mark_fired(registry.runtime(names[-1]), 123, [42])
        decay_registry(registry)
        before = registry.model_copy(deep=True)
        trace = CycleTrace(codelet_ranking_seed="cycle:rank")
        trace.codelet_similarities = {name: 0.3 for name in names}
        competition = CodeletCompetition.prepare(definitions, ["user.input"], FullMentalState(),
                                                  trace.codelet_similarities, trace.codelet_ranking_seed)
        scores = competition.rank(registry, names, 4)
        self.assertEqual(competition.rank(registry, names, 4), scores)
        self.assertEqual(registry, before)
        restored = CycleTrace.model_validate_json(trace.model_dump_json())  # pm-lint: allow PM007 -- turn trace round-trip
        rerun = CodeletCompetition.prepare(definitions, ["user.input"], FullMentalState(),
                                           restored.codelet_similarities, restored.codelet_ranking_seed)
        saved = before.model_dump_json()  # pm-lint: allow PM007 -- persisted registry round-trip
        self.assertEqual(rerun.rank(CodeletRegistryState.model_validate_json(saved), names, 4), scores)
        self.assertEqual(competition.cues, rerun.cues)
        self.assertTrue(any(item.noise for item in scores))
        remaining = names[1:]
        second = competition.rank(registry, remaining, 4)
        self.assertEqual({item.codelet for item in second}, set(remaining))
        self.assertEqual(registry, before)

    def test_equal_candidates_rotate_and_a_sustained_cue_can_stay_ahead(self) -> None:
        names = ["left", "right"]
        definitions = {name: CodeletDefinition(name=name) for name in names}
        similarities = {name: 0.0 for name in names}
        registry = CodeletRegistryState()
        choices: list[str] = []
        for cycle in range(32):
            decay_registry(registry)
            add_rating(registry.runtime("left"), 1.0)
            add_rating(registry.runtime("right"), float(cycle >= 8))
            competition = CodeletCompetition.prepare(
                definitions, [], FullMentalState(), similarities, str(cycle))  # pm-lint: allow PM005 -- catalogue and cosine by name
            winner = competition.rank(registry, names, 1)[0]
            mark_fired(registry.runtime(winner.codelet), cycle * 10, [])
            choices.append(winner.codelet)
        self.assertEqual(choices[:8], ["left"] * 8)
        self.assertEqual(set(choices[9:]), set(names))
        self.assertLess(abs(choices[16:].count("left") - choices[16:].count("right")), 4)

    def test_rejected_conversion_neither_spends_the_precursor_nor_counts_as_completed_use(self) -> None:
        work = CycleWork()
        name = "ReturningInterest"
        runtime = work.state.codelets.runtime(name)
        runtime.precursor_ids = [42]
        add_rating(runtime, 0.9)
        before = runtime.model_copy(deep=True)
        job = CodeletJob(codelet=name, wave=1, precursor_ids=[42])
        stored = StoredVectors(work.records, {})  # pm-lint: allow PM005 -- no excerpt vectors for rejected output
        integrate(work, stored, load_definitions().by_name()[name], job,
                  JobResult(validation_failure="invalid answer"), work.codelets)
        self.assertEqual(work.codelets.runs[0].status, "rejected")
        self.assertEqual(runtime, before)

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
                self.assertEqual(recipient.activation, 0.4)
                self.assertEqual(recipient.precursor_ids, [])
                apply_wave_boosts(registry, work.codelets, 1, set(definitions))
                self.assertEqual(len(work.codelets.pathway_boosts), 1)
                self.assertAlmostEqual(recipient.activation, 0.4 + PATHWAY_BOOST_SCALE * 0.8)
                self.assertEqual(recipient.precursor_ids, [trust.percepts[0].record_id, trust.recommendation_id])

    def test_later_quiet_recipient_keeps_interest_without_passing_it_on(self) -> None:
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
        self.assertEqual(interest.activation, PATHWAY_BOOST_SCALE)
        self.assertGreater(interest.recent_use, 0.0)
        self.assertEqual(interest.precursor_ids, [])
        self.assertEqual(registry.runtime("ExperimentSketcher").activation, 0.0)
        self.assertEqual(len(work.codelets.pathway_boosts), 1)
