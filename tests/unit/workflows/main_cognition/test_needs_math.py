"""Verify the signed proposal, reversible EMA history and ordinary appraisal readout."""

from __future__ import annotations

import unittest
from datetime import datetime, timedelta

from pm.constants import AFFECT_DIRECT_DELTA_GAIN
from pm.records.cycle_state import CycleState
from pm.records.mental_state import (
    FullMentalState,
    MentalStateSample,
    StateNeeds,
    compute_mental_state,
    reference_half_life_seconds,
    sparse_delta,
)
from workflows.main_cognition.affect import describe_mental_state
from workflows.main_cognition.cycle_work import CycleRequest, CycleWork
from workflows.main_cognition.needs_contract import (
    NeedAxis,
    NeedChange,
    NeedsAnswer,
    Pressure,
    Strength,
)
from workflows.main_cognition.needs_math import (
    deviation_limit,
    limit_needs,
    needs_deviation,
    raw_needs,
)
from workflows.main_cognition.phases.appraise import update_affect
from workflows.main_cognition.schemas import AppraisalResult

START = datetime(2026, 12, 14)
SUPPLY = NeedAxis.LEARNING_GROWTH
DRIVE = NeedAxis.CLOSENESS_NEED
POSITIONS = StateNeeds.get_vector_positions()


def change(
    axis: NeedAxis, pressure: Pressure, event: int, strength: Strength = Strength.CLEAR
) -> NeedChange:
    """Make a controlled proposal without calling or substituting a model."""
    return NeedChange(
        axis=axis,
        pressure=pressure,
        strength=strength,
        evidence_ids=[event],
        reason="Check how an accepted change affects the history.",
    )


def single_sample(
    axis: NeedAxis, amount: float, when: datetime = START
) -> MentalStateSample:
    """Express one already-gained change using the sparse vector contract."""
    sample = MentalStateSample(timestamp=when)
    sample.delta[POSITIONS[axis]] = amount
    return sample


class NeedMathTests(unittest.TestCase):
    def test_signed_units_for_all_nine_axes(self) -> None:
        self.assertEqual(set(POSITIONS), set(NeedAxis))
        for strength, amount in (
            (Strength.SMALL, 0.1),
            (Strength.CLEAR, 0.2),
            (Strength.MAJOR, 0.5),
        ):
            for pressure in Pressure:
                answer = NeedsAnswer(
                    changes=[
                        change(axis, pressure, i, strength)
                        for i, axis in enumerate(NeedAxis, 1)
                    ]
                )
                proposals = raw_needs(answer)
                for axis in NeedAxis:
                    sign = 1 if pressure == Pressure.EASES else -1
                    if axis == DRIVE:
                        sign = -sign
                    self.assertEqual(proposals[axis], sign * amount)
        self.assertFalse(limit_needs(NeedsAnswer(changes=[]), [], START))
        repeated = [
            change(SUPPLY, Pressure.RISES, 1),
            change(SUPPLY, Pressure.EASES, 2),
        ]
        with self.assertRaisesRegex(ValueError, "one net proposal"):
            raw_needs(NeedsAnswer(changes=repeated))

    def test_clock_uses_world_time_and_preserves_input_order(self) -> None:
        day = timedelta(seconds=reference_half_life_seconds())
        history = [
            single_sample(SUPPLY, 0.15, START + day),
            single_sample(SUPPLY, -0.2),
            single_sample(SUPPLY, 0.05, START + day),
            MentalStateSample(timestamp=START + day / 2),
        ]
        copy = [s.model_copy(deep=True) for s in history]
        self.assertAlmostEqual(needs_deviation(history, START + 2 * day)[SUPPLY], 0.05)
        self.assertEqual(history, copy)
        self.assertEqual(needs_deviation(history, START)[DRIVE], 0.0)

    def test_drive_cannot_spend_more_than_accumulated(self) -> None:
        answer = NeedsAnswer(changes=[change(DRIVE, Pressure.EASES, 1)])
        self.assertEqual(limit_needs(answer, [], START)[DRIVE], 0)
        history = [single_sample(DRIVE, 0.02)]
        next_day = START + timedelta(days=1)
        proposed = limit_needs(answer, history, next_day)[DRIVE]
        self.assertAlmostEqual(proposed * AFFECT_DIRECT_DELTA_GAIN, -0.01)
        self.assertEqual(len(history), 1)

    def test_legacy_excess_can_decay_or_reverse_without_automatic_repair(self) -> None:
        for axis in (SUPPLY, DRIVE):
            toward = Pressure.EASES if axis == SUPPLY else Pressure.RISES
            away = Pressure.RISES if axis == SUPPLY else Pressure.EASES
            up = NeedsAnswer(changes=[change(axis, toward, 1)])
            down = NeedsAnswer(changes=[change(axis, away, 2)])
            for sign in (-1.0, 1.0):
                history = [single_sample(axis, 0.3 * sign) for _ in range(10)]
                same, opposite = (up, down) if sign > 0 else (down, up)
                self.assertEqual(limit_needs(same, history, START)[axis], 0.0)
                self.assertEqual(
                    limit_needs(opposite, history, START)[axis], -sign * 0.2
                )
                self.assertFalse(limit_needs(NeedsAnswer(changes=[]), history, START))
                self.assertAlmostEqual(
                    needs_deviation(history, START + timedelta(days=1))[axis],
                    sign * 1.5,
                )

    def test_repeated_fulfillment_then_reversal(self) -> None:
        history: list[MentalStateSample] = []
        for event in range(1, 321):
            now = START + timedelta(minutes=event * 5)
            answer = NeedsAnswer(
                changes=[
                    change(
                        SUPPLY,
                        Pressure.EASES if event <= 300 else Pressure.RISES,
                        event,
                    ),
                    change(
                        DRIVE, Pressure.RISES if event <= 300 else Pressure.EASES, event
                    ),
                ]
            )
            proposal = limit_needs(answer, history, now)
            sample = MentalStateSample(timestamp=now)
            for axis, value in proposal.items():
                sample.delta[POSITIONS[axis]] = AFFECT_DIRECT_DELTA_GAIN * value
            history.append(sample)
            if event not in (300, 320):
                continue
            dev = needs_deviation(history, now)
            self.assertLess(abs(dev[SUPPLY]), deviation_limit(SUPPLY))
            self.assertTrue(0 <= dev[DRIVE] <= deviation_limit(DRIVE))
            state = compute_mental_state(
                history,
                now=now,
                half_life_s=reference_half_life_seconds(),
                personality=CycleRequest().personality,
            )
            self.assertAlmostEqual(
                state.state_needs.learning_growth,
                0.846 if event == 300 else 0.418,
                delta=0.005,
            )
            self.assertAlmostEqual(
                state.state_needs.closeness_need,
                0.840 if event == 300 else 0.185,
                delta=0.005,
            )

    def test_appraisal_applies_gain_once_and_changes_the_displayed_need(self) -> None:
        previous: CycleState | None = None
        history: list[MentalStateSample] = []
        for event in range(1, 7):
            now = START + timedelta(minutes=event * 30)
            work = CycleWork(
                request=CycleRequest(
                    companion_name="Spamuel",
                    cycle_time=now,
                    state_history=history,
                    previous_state=previous,
                )
            )
            pressure = Pressure.RISES if event <= 5 else Pressure.EASES
            proposal = limit_needs(
                NeedsAnswer(changes=[change(SUPPLY, pressure, event)]), history, now
            )
            result = update_affect(work, AppraisalResult(need_delta=proposal))
            self.assertAlmostEqual(
                result.delta_vec[POSITIONS[SUPPLY]], -0.1 if event <= 5 else 0.1
            )
            self.assertEqual("something new to learn" in result.felt, event == 5)
            previous = work.state
            if event >= 5:
                expected = 0.381 if event == 5 else 0.406
                self.assertAlmostEqual(
                    previous.mental_state.state_needs.learning_growth,
                    expected,
                    delta=0.005,
                )
            history.append(
                MentalStateSample(timestamp=now, delta=sparse_delta(result.delta_vec))
            )

    def test_only_two_most_pressing_needs_are_named(self) -> None:
        # A drive of .20 represents the same pressure as supply of .40.
        needs = StateNeeds(learning_growth=0.40, closeness_need=0.20)
        state = FullMentalState(state_needs=needs)
        self.assertNotIn("longs for", describe_mental_state(state, name="Spamuel"))
        state.state_needs.closeness_need = 0.21
        self.assertIn(
            "longs for closeness", describe_mental_state(state, name="Spamuel")
        )
        state.state_needs.learning_growth = 0.38
        state.state_needs.connection = 0.32
        text = describe_mental_state(state, name="Spamuel")
        self.assertIn("longs for connection and something new to learn", text)
        self.assertNotIn("closeness", text)
        state.state_needs.closeness_need = 0.61
        text = describe_mental_state(state, name="Spamuel")
        self.assertIn("longs for closeness and something new to learn", text)
        self.assertNotIn("connection", text)
