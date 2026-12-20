"""The codelet registry: definitions, activation, waves, and pathways.

Port of ``CodeletSignature``, ``CodeletRuntime``, ``ActivationFactors``, and
``CodeletRegistry`` from ``private-machine-head/pm/codelets/codelet.py``.

- The definitions are data in ``codelets_literal.yaml``. A definition holds the name,
  description, families, ``data_aquisation`` list, and prompt of one old
  codelet. Any other old definition can join without a code change.
- The runtime state of each codelet lives in ``CycleState.codelets``
  (:class:`~pm.records.codelet_records.CodeletRegistryState`). It survives
  from cycle to cycle.
- The functions here are pure. They make no model calls and do no I/O,
  except :func:`load_definitions`, which reads the definitions file.

At intake the stored support and recent use decay separately. The selector
adds one rating sample per candidate. Pathways can add unbounded support
between waves. A completed run adds one use sample. Scoring never spends
support, advances the averages, or rounds a candidate into a tie.
"""
from __future__ import annotations

import hashlib
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from pm.constants import (
    CODELET_BASE_FORGET,
    CODELET_BASE_LEARN_RATE,
    CODELET_RANK_TEMPERATURE,
    CODELET_SUPPORT_HALF_LIFE,
    CODELET_USE_HALF_LIFE,
    CODELET_W_BASE,
    CODELET_W_STATE,
    CODELET_W_STIMULUS,
    CODELET_W_VECTOR,
    PATHWAY_BOOST_SCALE,
    PATHWAY_SKIP_DECAY,
)
from pm.context_render.story import fill_story_names
from pm.records.codelet_records import CodeletRegistryState, CodeletRuntimeState
from pm.records.mental_state import FullMentalState, StateNeeds
from pm.utils import yaml_util

from workflows.main_cognition.codelet_pathways import CodeletActivation, get_codelet_pathways
from workflows.main_cognition.codelet_percepts import CodeletFamily
from workflows.main_cognition.needs_contract import SUPPLIES
from workflows.main_cognition.schemas import ActivationScore, PathwayBoost

#: The shipped definitions of the companion codelets.
DEFAULT_DEFINITIONS = Path(__file__).resolve().parent / "codelets_literal.yaml"


class CodeletDefinition(BaseModel):
    """One registered codelet, as data. Port of ``SimpleCodelet`` and ``CodeletSignature``.

    Texts can hold the placeholders ``{companion_name}`` and
    ``{entity_name}``. ``execution`` is ``chain``, ``agent``, ``vignette``, or empty. An
    empty value selects ``agent`` when ``MemoryAccessors`` is the first
    family, else ``chain``. ``stimulus_kinds`` lists the stimulus kinds that match the codelet. An
    empty list matches every stimulus.
    """

    model_config = ConfigDict(extra="forbid")

    name: str = ""
    description: str = ""
    families: list[CodeletFamily] = Field(default_factory=list[CodeletFamily])
    data_aquisation: list[str] = Field(default_factory=list)
    prompt: str = ""
    execution: Literal["", "chain", "agent", "vignette"] = ""
    stimulus_kinds: list[str] = Field(default_factory=list)

    def mode(self) -> str:
        """Return the configured mode or the family default."""
        if self.execution:
            return self.execution
        return "agent" if self.families[:1] == [CodeletFamily.MemoryAccessors] else "chain"

    def signature_text(self, companion_name: str, entity_name: str) -> str:
        """Return the text that the signature embedding encodes.

        Port of ``CodeletSignature.create_embedding_string``: name,
        description, prompt, and families.
        """
        text = f"{self.name}\n{self.description}\n{self.prompt}\n" + ",".join(self.families)
        return fill(text, companion_name, entity_name)


class CodeletDefinitions(BaseModel):
    """The definitions file: a version string and the registered codelets."""

    model_config = ConfigDict(extra="forbid")

    version: str = ""
    codelets: list[CodeletDefinition] = Field(default_factory=list[CodeletDefinition])


class LoadedDefinitions(BaseModel):
    """Validated definitions plus the SHA-256 digest of the file bytes."""

    definitions: CodeletDefinitions = Field(default_factory=CodeletDefinitions)
    digest: str = ""

    def by_name(self) -> dict[str, CodeletDefinition]:
        """Return the definitions by codelet name, in file order."""
        return {item.name: item for item in self.definitions.codelets}


def load_definitions(path: str | Path | None = None) -> LoadedDefinitions:
    """Read and validate a definitions file. ``None`` reads the shipped file.

    Raises ValueError when two definitions have the same name. A missing or
    invalid file raises too.
    """
    data = Path(path or DEFAULT_DEFINITIONS).read_bytes()
    definitions = CodeletDefinitions.model_validate(yaml_util.safe_load(data.decode("utf-8")))
    names = [item.name for item in definitions.codelets]
    if len(names) != len(set(names)):
        raise ValueError(f"Duplicate codelet names in {path or DEFAULT_DEFINITIONS}.")
    return LoadedDefinitions(definitions=definitions, digest=hashlib.sha256(data).hexdigest())


def fill(text: str, companion_name: str, entity_name: str) -> str:
    """Replace the two name placeholders. See ``pm.context_render.story.fill_story_names``."""
    return fill_story_names(text, companion_name, entity_name)


# ---- state match ----------------------------------------------------------

def _supply_pressure(state: FullMentalState) -> float:
    """Track overall unmet demand while preserving an urgent shortage.

    The mean lets each sensed supply move the family even when another stays
    neutral. Scale the lowest supply from neutral to empty on the same axis
    as loneliness. Closeness and boredom are already drives.
    """
    needs = state.state_needs
    positions = StateNeeds.get_vector_positions()
    levels = needs.to_vector()
    supplies = [levels[positions[axis]] for axis in SUPPLIES]
    demand = 1.0 - sum(supplies) / len(supplies)
    shortage = 1.0 - 2.0 * min(supplies)
    return max(demand, shortage, needs.closeness_need, state.state_emotions.boredom)


#: How strongly the mental state calls for each family, in [0, 1].
#: The old generation left this match as a placeholder. These readouts are an
#: engineering choice of A19F step 5. Tune them with replays.
def family_state_pressure(family: CodeletFamily, state: FullMentalState) -> float:
    match family:
        case CodeletFamily.Appraisals:
            values = state.state_emotions.model_dump()
            return max(value for name, value in values.items() if name != "propriety_inhibition")
        case CodeletFamily.MemoryAccessors:
            return (state.state_cognition.mental_aperture + 1.0) / 2.0
        case CodeletFamily.ImaginationSimulation:
            return max(state.state_emotions.curiosity, state.state_emotions.playfulness,
                       state.state_emotions.amusement, state.state_emotions.surprise)
        case CodeletFamily.ValuationTradeOffs:
            return 1.0 - state.appraisal_general.certainty
        case CodeletFamily.MetaMonitoringIdentity:
            return max(state.state_emotions.pride, state.state_emotions.shame,
                       state.state_emotions.guilt, state.appraisal_social.embarrassment)
        case CodeletFamily.RegulationCoping:
            return max(state.state_emotions.anger, state.state_emotions.fear, state.state_emotions.sadness,
                       state.state_emotions.disgust, state.state_emotions.resentment, state.state_emotions.jealousy)
        case CodeletFamily.DriversHomeostatis:
            return _supply_pressure(state)
        case CodeletFamily.Attention:
            return state.state_core.arousal
        case CodeletFamily.ActionTendencies:
            return max(state.state_expression_ext.model_dump().values())
        case CodeletFamily.Narratives:
            return state.state_cognition.ego_strength
    raise ValueError(f"Unsupported codelet family: {family}.")


def family_state_match(families: list[CodeletFamily], state: FullMentalState) -> float:
    """Return the mean of the family readouts of ``state``, clamped to [0, 1]."""
    if not families:
        return 0.0
    return max(0.0, min(1.0, math.fsum(family_state_pressure(family, state) for family in families) / len(families)))


# ---- activation -----------------------------------------------------------

SUPPORT_RETENTION = 2.0 ** (-1.0 / CODELET_SUPPORT_HALF_LIFE)
USE_RETENTION = 2.0 ** (-1.0 / CODELET_USE_HALF_LIFE)


@dataclass(frozen=True, slots=True)
class CodeletCue:
    """One cycle's contextual evidence and one independent draw shared by all waves."""

    stimulus: float
    state: float
    vector: float
    draw: float

    def support(self, runtime: CodeletRuntimeState) -> float:
        """Combine persistent interest with the current situation and learned baseline."""
        return (runtime.activation + CODELET_W_STIMULUS * self.stimulus + CODELET_W_STATE * self.state
                + CODELET_W_VECTOR * self.vector + CODELET_W_BASE * runtime.base_activation)


@dataclass(frozen=True, slots=True)
class CodeletCompetition:
    """Rank the eligible catalogue repeatedly without resampling or advancing either EMA."""

    cues: dict[str, CodeletCue]  # pm-lint: allow PM004 -- one frozen cue per eligible codelet name

    @classmethod
    def prepare(cls, definitions: dict[str, CodeletDefinition],  # pm-lint: allow PM004 -- loaded catalogue by stable name
                stimulus_kinds: list[str], state: FullMentalState,
                similarities: dict[str, float], seed: str) -> CodeletCompetition:  # pm-lint: allow PM004 -- signature cosine by eligible name
        """Freeze each eligible codelet's evidence, independent of job order and model sampling."""
        cues: dict[str, CodeletCue] = {}  # pm-lint: allow PM004 -- one entry per eligible name
        for name, similarity in similarities.items():
            definition = definitions[name]
            matches = any(not definition.stimulus_kinds or kind in definition.stimulus_kinds for kind in stimulus_kinds)
            # Sample a Gumbel quantile strictly inside (0, 1), including for an all-zero bit draw.
            rng = random.Random(f"{seed}:{name}")
            quantile = (rng.getrandbits(52) + 0.5) / (2 ** 52)
            cues[name] = CodeletCue(stimulus=float(matches), state=family_state_match(definition.families, state),
                                    vector=max(0.0, min(1.0, similarity)), draw=-math.log(-math.log(quantile)))
        return cls(cues)  # pm-lint: allow PM005 -- the catalogue name identifies each cue

    def rank(self, registry: CodeletRegistryState, waiting: list[str], budget: int) -> list[ActivationScore]:
        """Price recent use in units of the strongest support for this cycle's available slots.

        Recompute after each wave to include incoming pathway boosts. Keep the
        same draw for each contender. Only the spread of the current scores
        changes the noise scale. Equal scores can still compete in a flat field.
        """
        if not waiting:
            return []
        support = {name: self.cues[name].support(registry.runtime(name)) for name in waiting}
        strongest = sorted(support.values(), reverse=True)[:max(1, budget)]
        price = math.fsum(strongest) / len(strongest)
        scores: list[ActivationScore] = []
        for name, value in support.items():
            runtime = registry.runtime(name)
            cue = self.cues[name]
            fatigue = runtime.recent_use * price
            scores.append(ActivationScore(codelet=name, score=value - fatigue, stored=runtime.activation,
                                          stimulus=cue.stimulus, state=cue.state, vector=cue.vector,
                                          base=runtime.base_activation, recent_use=runtime.recent_use, fatigue=fatigue))
        spread = max(item.score for item in scores) - min(item.score for item in scores)
        for item in scores:
            item.noise = CODELET_RANK_TEMPERATURE * spread * self.cues[item.codelet].draw
            item.score += item.noise
        if spread == 0.0 and CODELET_RANK_TEMPERATURE > 0.0:
            return sorted(scores, key=lambda item: -self.cues[item.codelet].draw)  # pm-lint: allow PM003 -- flat-field sort key
        return sorted(scores, key=lambda item: -item.score)  # pm-lint: allow PM003 -- descending numerical sort key


def decay_registry(registry: CodeletRegistryState) -> None:
    """Advance the two moving averages and slow learning once, at main-cycle intake.

    An absent codelet still loses momentum and recovers from recent use.
    Ratings and executions supply the new samples later in this same cycle.
    """
    for runtime in registry.codelets.values():
        runtime.activation *= SUPPORT_RETENTION
        runtime.recent_use *= USE_RETENTION
        runtime.base_activation *= CODELET_BASE_FORGET


def add_rating(runtime: CodeletRuntimeState, rating: float) -> None:
    """Add the fresh selector sample once. Pathways may independently carry support above one."""
    runtime.activation += (1.0 - SUPPORT_RETENTION) * rating


def mark_fired(runtime: CodeletRuntimeState, tick: int, percept_ids: list[int]) -> None:
    """Count a completed run, even a quiet one. Spend the seen precursors and retain interest."""
    runtime.last_fired_tick = tick
    runtime.total_runs += 1
    runtime.recent_use += 1.0 - USE_RETENTION
    runtime.last_percept_ids = list(percept_ids)
    runtime.precursor_ids = []


def reinforce(runtime: CodeletRuntimeState) -> None:
    """Raise the base-level activation after a percept of the codelet won attention.

    The base moves ``CODELET_BASE_LEARN_RATE`` of its distance toward 1.0.
    """
    runtime.base_activation += CODELET_BASE_LEARN_RATE * (1.0 - runtime.base_activation)


def wave_sizes(budget: int, waves: int) -> list[int]:
    """Split the codelet budget of a cycle into waves.

    Each wave gets ``ceil(budget / waves)`` runs until the budget ends. For
    example, a budget of 4 in 2 waves gives ``[2, 2]``, and a budget of 1
    gives ``[1]``.
    """
    size = math.ceil(budget / waves)
    sizes: list[int] = []
    left = budget
    while left > 0 and len(sizes) < waves:
        sizes.append(min(size, left))
        left -= sizes[-1]
    return sizes


# ---- pathways -------------------------------------------------------------

Chain = list[str | CodeletActivation]


def pathway_boosts(source: str, registered: set[str], pathways: dict[str, list[Chain]] | None = None) -> list[PathwayBoost]:
    """Return the boosts that a run of ``source`` gives along every pathway chain.

    Port of the pathway part of ``ghost_codelets.cognitive_cycle``, with the
    A19F rule for unregistered codelets. In each chain that contains
    ``source``:

    1. The strength is the step strength right after ``source``.
    2. Walk downstream. Each unregistered codelet on the way multiplies the
       strength by ``PATHWAY_SKIP_DECAY``.
    3. The first registered codelet other than ``source`` gets the boost.

    A chain without a registered successor gives no boost. ``pathways``
    defaults to :func:`~workflows.main_cognition.codelet_pathways.get_codelet_pathways`.
    """
    boosts: list[PathwayBoost] = []
    for name, chains in (pathways if pathways is not None else get_codelet_pathways()).items():
        for chain in chains:
            if source not in chain:
                continue
            start = chain.index(source)
            following = chain[start + 1:]
            if not following:
                continue
            activation = following[0]
            assert isinstance(activation, CodeletActivation)
            strength = activation.strength
            skipped: list[str] = []
            for step in following[1:]:
                if isinstance(step, CodeletActivation):
                    continue
                if step in registered and step != source:
                    boosts.append(PathwayBoost(pathway=name, source=source, target=step,
                                               strength=round(strength * PATHWAY_SKIP_DECAY ** len(skipped), 6),
                                               skipped=skipped))
                    break
                skipped.append(step)
    return boosts


def apply_pathway_boost(registry: CodeletRegistryState, boost: PathwayBoost) -> None:
    """Add ``PATHWAY_BOOST_SCALE * strength`` to the target and record its precursors."""
    runtime = registry.runtime(boost.target)
    runtime.activation += PATHWAY_BOOST_SCALE * boost.strength
    runtime.precursor_ids = list(dict.fromkeys([*runtime.precursor_ids, *boost.precursor_ids]))


__all__ = [
    "CodeletCompetition",
    "CodeletDefinition",
    "CodeletDefinitions",
    "DEFAULT_DEFINITIONS",
    "family_state_pressure",
    "LoadedDefinitions",
    "add_rating",
    "apply_pathway_boost",
    "decay_registry",
    "family_state_match",
    "fill",
    "load_definitions",
    "mark_fired",
    "pathway_boosts",
    "reinforce",
    "wave_sizes",
]
