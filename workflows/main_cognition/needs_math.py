"""Convert unmet needs into reversible changes in satisfaction.

See ``./host.py`` for the cycle and ``./phases/appraise.py`` for the single
appraisal sample. This module reads the same causal history as the ordinary
appraisal. Repeated evidence can move the latent level far from its baseline
even while adaptive scaling shows an unremarkable value. Tapering further
motion toward that extreme keeps contrary evidence effective.

Each result is a proposal before the gain in ``./affect.py``. The existing
gain, field bounds, sample clamp and state step all still apply. No extra
accumulator survives the call.
"""

from __future__ import annotations

from datetime import datetime
from math import atanh

from pm.constants import (
    AFFECT_DIRECT_DELTA_GAIN,
    MENTAL_STATE_SIGMA_FLOOR,
    MENTAL_STATE_TANH_GAIN,
)
from pm.records.mental_state import (
    MentalStateSample,
    StateNeeds,
    ema_deviations,
    reference_half_life_seconds,
)
from workflows.main_cognition.needs_contract import (
    NeedAxis,
    NeedsAnswer,
    Pressure,
    Strength,
)

PROPOSAL_SIZE = {
    Strength.SMALL: 0.10,
    Strength.CLEAR: 0.20,
    Strength.MAJOR: 0.50,
}
"""Magnitudes before PM's ordinary appraisal gain."""

type NeedValues = dict[str, float]  # pm-lint: allow PM004 -- axis name to value

PEAK_LEVEL = 0.85
"""Target ceiling at minimum scale. Supplies have a symmetric floor of 0.15."""


def deviation_limit(axis: NeedAxis) -> float:
    """Invert the normalizer at minimum scale to bound the unscaled deviation."""
    distance = PEAK_LEVEL
    if axis != NeedAxis.CLOSENESS_NEED:
        # A supply spans half a unit in either direction from its default.
        distance = (PEAK_LEVEL - 0.5) / 0.5
    return 2.0 * MENTAL_STATE_SIGMA_FLOOR * atanh(distance) / MENTAL_STATE_TANH_GAIN


def needs_deviation(history: list[MentalStateSample], now: datetime) -> NeedValues:
    """Recover level minus baseline from PM's accepted, already clamped samples.

    Project the nine sparse positions into a compact vector for the shared
    EMA clock. Retain every timestamp, including unrelated samples, so that
    rounding and catch-up at the frozen cycle time agree with the readout.
    """
    positions = StateNeeds.get_vector_positions()
    compact: list[tuple[datetime, list[float]]] = []
    for sample in history:
        values = [sample.delta.get(pos, 0.0) for pos in positions.values()]
        compact.append((sample.timestamp, values))
    trace = ema_deviations(
        compact,
        axes=list(range(len(positions))),
        start_level=[0.0] * len(positions),
        half_life_s=reference_half_life_seconds(),
        now=now,
    )
    by_name = zip(positions, trace.current, strict=True)
    return dict(by_name)  # pm-lint: allow PM005 -- raw deviation by need name


def raw_needs(answer: NeedsAnswer) -> NeedValues:
    """Translate a validated judgment once, without tapering, for matched comparisons."""
    proposals: NeedValues = {}
    for change in answer.changes:
        axis = change.axis.value
        if axis in proposals:
            raise ValueError(f"Only one net proposal is allowed for {axis}.")
        increase = change.pressure == Pressure.EASES
        if change.axis == NeedAxis.CLOSENESS_NEED:
            increase = change.pressure == Pressure.RISES
        size = PROPOSAL_SIZE[change.strength]
        proposals[axis] = size if increase else -size
    return proposals  # pm-lint: allow PM005 -- sparse vector for the ordinary appraisal


def limit_needs(
    answer: NeedsAnswer, history: list[MentalStateSample], now: datetime
) -> NeedValues:
    """Taper past halfway to the deviation limit and leave reversals unpenalized.

    Easing closeness pressure can consume only the remaining drive. For
    older histories outside an envelope, allow natural decay and opposing
    changes without imposing an automatic correction. A zero proposal keeps
    the judgment available for the evidence receipt.
    """
    proposals = raw_needs(answer)
    if not proposals:
        return proposals
    deviations = needs_deviation(history, now)
    for axis, proposal in proposals.items():
        deviation = deviations[axis]
        sign = 1.0 if proposal > 0 else -1.0
        if axis == NeedAxis.CLOSENESS_NEED and proposal < 0:
            room = max(0.0, deviation)
            taper = 1.0
        else:
            limit = deviation_limit(NeedAxis(axis))
            room = max(0.0, limit - sign * deviation)
            taper = min(1.0, 2.0 * room / limit)
        proposals[axis] = sign * min(
            abs(proposal) * taper, room / AFFECT_DIRECT_DELTA_GAIN
        )
    return proposals
