# Codelet pathways

## Summary

A pathway is a chain of codelets with a step strength between each pair.
When a codelet produces percepts, it boosts the next registered codelet downstream in each chain that contains it.
The boost raises the stored activation of that codelet, so it tends to run in the next wave or the next cycle.
The boosted codelet's view of the CSM favors the percepts of the codelet that boosted it.

Each eligible mechanism can compete directly. An incoming boost is optional.
All members of a parallel wave read the same starting state. Once their results have been
integrated, the wave publishes its boosts. If two linked mechanisms ran together, the
recipient keeps the new cue for its next opportunity because it could not see that cue
when it ran.

Parent: [codelets and attention competition](codelets.md).

## Data

`workflows/main_cognition/codelet_pathways.py` combines the earlier chains with direct links between active mechanisms.
[`get_codelet_pathways`][workflows.main_cognition.codelet_pathways.get_codelet_pathways] returns them by concept, for example `love`, `anxiety`, `curiosity`, or `wrath`.
A chain alternates codelet names and [`CodeletActivation`][workflows.main_cognition.codelet_pathways.CodeletActivation] steps.
The old file referenced codelet classes. The copy names each codelet as a string, because the registry holds codelets as data.

The active links depend on the names in the loaded catalog. Examples in the shipped catalog include:

- `BlockedGoalFrustration` boosts `DisrespectAttribution` (wrath).
- `AnalogousEpisodeRecall` boosts `ToMVignetteSimulator` (empathy).
- `AffiliationDeficitSpike` boosts `VulnerabilityCostAppraisal`. Missing someone can bring up what it would cost to tell them.
- `BoredomThresholdCross` can bring a `ReturningInterest` back into consideration. That interest can prompt `ExperimentSketcher`, which can cue `SkillBeliefUpdater`. A proposed experiment alone supplies no evidence of improved skill.
- `PersonalPreference` gives `SharedWorkRhythm` a small boost. A preference can suggest how to contribute when there is already shared work.

Other links cross unregistered names. `TrustCalibration` can reach `GratitudeFocusing` across one skipped codelet.
The boost lets gratitude compete after trust has come to mind. The current scene still needs a reason for gratitude.

## Rules

[`pathway_boosts`][workflows.main_cognition.codelet_registry.pathway_boosts] applies these rules for each chain that contains the codelet that ran:

1. The strength is the step strength right after that codelet.
2. Walk downstream. Each unregistered codelet on the way multiplies the strength by `PATHWAY_SKIP_DECAY` (0.5).
3. The first registered codelet gets the boost. A chain without a registered successor gives no boost.

[`apply_pathway_boost`][workflows.main_cognition.codelet_registry.apply_pathway_boost] adds `PATHWAY_BOOST_SCALE * strength` to the stored activation of the target. Several sources can contribute in one cycle.
It also adds the percepts of the run to the target's `precursor_ids` (port of `precursor_dict`).
`SituationalModel.snapshot_for` gives those records the bonus `CSM_PRECURSOR_BONUS`.

The old code multiplied the activation by the strength and boosted every codelet after the one that ran.
A multiplication has no effect on an activation of 0, and that was the usual value.
The additive boost of the next registered codelet keeps the chain order and has an effect from the first run.

## State

The boosts change `CycleState.codelets`, so they survive to the next cycle.
Each boost fades with [the interest it supports](codelets.md#registry-state-and-activation).
A run of the boosted codelet clears its precursor ids.
The frame metadata of each tick records the boosts under `pathway_boosts`.

## Limits

- A pathway raises activation only. It does not force a codelet to run or guarantee a reply style.
- The value of `PATHWAY_BOOST_SCALE` is an engineering choice. Tune it with replays.
