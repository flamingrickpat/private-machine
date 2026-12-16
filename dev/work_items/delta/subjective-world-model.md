# Delta · A persistent subjective world model

Queued for [Delta](delta.md) on 15 December 2026. The owner wants the companion to develop, test and revise its own understanding of the world across sessions. The immediate work on [grounding decisions](../gamma/grounding-and-deception.md) gives fast conversation access to the senses while slower cognition is still catching up. Keep that direct access throughout Delta.

## What should change over a week

Spamuel walks away from the window. He knows where his feet are. He remembers the villagers he saw earlier. He suspects they might stay there because they have done that before. He thinks Jesse still pictures him indoors. Tomorrow he may find the house empty and revise his theory about when villagers gather. If Jesse says she saw him leave, that changes his understanding of Jesse. It tells him nothing new about the villagers.

Delta should make those distinctions durable enough to influence the next decision. A plan to return can survive a restart, a missing observation can motivate a look, and a surprising result can change a future plan. A perfectly valid outcome is to leave the question open.

## What counts as evidence

Apply the owner's order of authority to a specific question, subject, reality, observer and time.

1. **System invariants** establish how PM works and its actual capabilities and limits.
2. **The active configuration** establishes the channel, participants, enabled tools and body. A text chat, a voice call, a game avatar and a physical robot expose different abilities.
3. **Direct observations** establish what a source could measure at the time. A trusted channel identifies who sent a message. The assertion in the message remains a report. A frame shows part of a scene. A measurement of the current inventory says little about an earlier placement on its own.
4. **Subjective beliefs** carry interpretations, expectations and uncertainty beyond direct observation. Recalling a statement or rehearsing it ten times adds no independent support.

The character can be mistaken. Keep a strong belief from overriding a current direct reading of the same property. When a body moves, the prior view remains valid history. Losing sight of someone leaves their present whereabouts unknown. A verified capability to see and the availability of a recent frame are separate facts.

## Proposed ownership

- Preserve original observations and attributed speech. Use [RecordScope](../../../pm/records/base.py), source IDs, visible revisions, observation times and commit order. Keep body and session identity with observations. Preserve what a decision could see even when later evidence changes the answer.
- Start with [BeliefRecord and BeliefShiftRecord](../../../pm/records/cognitive_records.py). Each revisable interpretation needs a subject and scope, supporting and contradicting sources, uncertainty and temporal applicability. Keep the previous version reachable. Distinguish stale, contradicted and unknown. Expiring a sighting does not prove its opposite.
- Examine [subjective_belief and revise_reflected_belief](../../../workflows/main_cognition/cycle_commits.py) before designing a new writer. Keep exact partner reports under [update_beliefs](../../../workflows/main_cognition/experience.py). Reuse the [observer-specific entity context](../../../workflows/entity_context/schemas.py) for beliefs about another person. A belief about what Jesse believes belongs to its observer.
- Let fast interaction and review read current authorized senses directly. Main cognition can subsequently integrate changes, revise beliefs and appraise discrepancies. Keep source records available to [private rehearsal](private-rehearsal.md), with imagined outcomes separate from experienced events.
- Connect the situation, chosen action and intended effect to independently recorded expectations and outcomes. Compare the resulting plan changes with [habits and self-control](enjoyment-habits-and-self-control.md). An unfulfilled wish or surprising outcome can motivate learning. A successful dispatch alone cannot.

## Speech, mistakes and later motives

In the [December 15 incident](../gamma/regression-1215.md), #11827 recorded leaving the house without checking the crowd. Action #11845 was candid. Speech #11849 nevertheless put Spamuel at the window. Later, #11990 recognized a stale answer and #11991 established a goal to sustain a lie. The two actions #12030 and #12031 then disagreed about what to do. The evidence establishes this sequence. It cannot establish an intention to deceive at #11845.

Preserve what happened, what Spamuel said, what he meant at the time, what he now thinks he meant and what he thinks Jesse understood as distinct claims. If a later decision deliberately conceals a mistake, retain that choice at its actual point in the history. The owner should decide how much retrospective self-deception to allow and how much uncertainty to expose to planning.

## How to establish that it helps

1. Reconstruct the window incident and the earlier accurate #15466 placement. Inspect the sources and actual prompts at each decision. No later record may justify an earlier conclusion. Use both as development examples.
2. Run matched trajectories with a changed viewpoint, continued visibility, missing data and a mistaken partner report followed by a correction. Repeat with two partners, a body change, text only and a restored checkpoint. Verify old facts remain answerable in the past tense and the next action respects the new state.
3. Give the companion an unfinished project over several sessions. Change a prerequisite while it is away. Can it resume, check a doubtful premise, change course or abandon the goal for a reason? Compare against direct sensory grounding alone using fresh situations and multiple characters.
4. Inspect the chain from original evidence through belief revision, prompt inclusion, chosen action, execution receipt and later behavior. Count unsupported present claims, useful checks, needless checks, accidental disclosures and repeated effects. Review whether belief changes improved actual behavior, including the cost in tokens and time.

Decide the persistence and forgetting rules after inspecting these traces. Keep irreversible effects owned by the executing workflow. A belief revision alone must never reissue a completed action.
