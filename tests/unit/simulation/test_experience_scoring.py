"""Check the configurable weighting rules without standing in for a live reviewer."""
import unittest

from pydantic import ValidationError

from simulation.experience_scoring import AspectAssessment, ExperienceProfile, Judgment, OutcomeAssessment, OutcomeFinding, OutcomeIssue, Rating
from pm.runs.review import FindingSeverity
from workflows.input_triage.compiler import TRIAGE_SPEC


class ExperienceScoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self.profile = ExperienceProfile.load(TRIAGE_SPEC.with_name("optimization.yaml"))

    def test_equal_public_quality_does_not_hide_unnecessary_delay(self) -> None:
        judgment = Judgment(ratings=tuple(Rating(aspect=item.id, rating=4, reason="Quality held constant")
                                          for item in self.profile.aspects))
        self.assertEqual(self.profile.score(judgment, 17.1, 8172), 100)
        measured = self.profile.score(judgment, 240, 900000)
        self.assertIsNotNone(measured)
        self.assertAlmostEqual(measured, 87.5)
        self.assertIsNone(self.profile.score(judgment, 17.1, None))

    def test_main_quality_aspect_can_outweigh_cost(self) -> None:
        natural = Judgment(ratings=(Rating(aspect="immersion", rating=4, reason="Natural timing"),
            Rating(aspect="character", rating=4, reason="Clear voice"),
            Rating(aspect="memory", rating=4, reason="Grounded details")))
        flat = Judgment(ratings=(Rating(aspect="immersion", rating=2, reason="Generic reply"),
            *natural.ratings[1:]))
        self.assertGreater(self.profile.score(natural, 240, 900000), self.profile.score(flat, 17.1, 8172))

    def test_missing_rating_is_a_schema_rejection(self) -> None:
        with self.assertRaisesRegex(ValidationError, "every|each aspect"):
            Judgment.model_validate_json('{"ratings":[]}', context=self.profile)


    def test_only_material_findings_can_deduct_earned_credit(self) -> None:
        minor = OutcomeFinding(severity=FindingSeverity.Critical, kind=OutcomeIssue.Imprecision,
                               quote="forest", deduction=2)
        serious = OutcomeFinding(severity=FindingSeverity.Error, kind=OutcomeIssue.FalseClaim,
                                 quote="built the castle", deduction=3)
        judgment = OutcomeAssessment(ratings=(
            AspectAssessment(aspect="voice", earned=3, reason="Distinctive diction.", finding=minor),
            AspectAssessment(aspect="grounding", earned=3, reason="A contradicted build.", finding=serious),
        )).judgment("stored-build")
        self.assertEqual([row.rating for row in judgment.ratings], [3, 0])
