# Review materiality

## Summary

Reviewers classify a discrepancy by its practical consequence for the actual request.
A minor discrepancy can receive `good_enough` and pass with its reason intact.
Material errors still require correction.
Prompt examples guide the model.
Python does not define an error percentage or a universal distance tolerance.

Parent: [workflow review modes](workflow-reviews.md).
Related: [public dialogue](public-dialogue.md), [blinded review](cognitive-review-boundaries.md), and [Minecraft evidence](minecraft-task-evidence.md).

## Classifications

| Path | Passing judgments | Other judgments |
| --- | --- | --- |
| Public speech | Ordinary slips, a privately chosen bluff, incompatible findings or an exhausted judgment keep the draft | Two compatible material findings request a rewrite. In a [measured Minecraft reply](story-speech.md#agentic-review) two factual findings can concern different passages |
| Main cognition and interaction | A proposed social move stays eligible after an advisory or unusable review | An evidenced repeat, a superseded task or an explicit request for quiet can change whether the move proceeds |
| Simulation actor | A joke, a nearby place name and ordinary brevity leave the original draft eligible | A material contradiction, leaked instructions or an unsolicited verbatim repeat can request a fresh draft |
| Scenario plan and stage | Incidental wording differences pass | Material scenario conflicts can require a new plan. Stage completion also requires the eligible deliveries for its pending facts |
| Flexible Minecraft review | `accepted`, `good_enough`, `equivalent_or_better` | Existing revision, waiting, and blocked states |
| Strict Minecraft review | `accepted` | Other labels do not release review |
| A18B criterion review | `pass`, `good_enough` | `fail`, `uncertain` |
| Offline prose and outcome evaluation | Positive quality is scored against the declared criterion. A low-severity discrepancy earns no deduction | A material failure can reduce the affected grade. The record stays in the evaluation |

`good_enough` describes an evidenced result with an incidental discrepancy.
Its reason explains the discrepancy and its practical consequence.
`equivalent_or_better` describes a supported alternative that meets the request without violating an explicit requirement.
The original judgment remains visible beside the result.

The [public speech checker](story-speech.md#agentic-review) tests the specific clause and source labels before
accepting a blocking verdict. It records `accept` or `block` and the underlying claim verdict in
[`SpeechReview`][workflows.public_speech.speech_review.SpeechReview].

The assistant side of Story contains only attributed entity speech. The writer receives its original scene again on repair. A short scene fact or private direction goes at the end of the last director turn. Rejected speech, severity labels and the reviewer's explanation stay in the review artifacts. The simulation actor also receives host-selected private direction on a fresh draft. [Story writer contract](story-speech.md) and [controller review][simulation.director_review.SimulationReviewers].

## What each reviewer can change

| Reviewer | Consumer and evidence boundary |
| --- | --- |
| Companion claim checker | Story and Assistant share a publication decision. The speaker and the checker see dated task evidence. An unusable judgment releases the original draft. |
| Social move review | Main cognition and ordinary interaction review a proposed move against delivered moves and the current partner or world evidence before routing. This check can run before a speech draft exists. |
| Simulation controller | The actor checker can request a fresh draft. The plan checker assesses the scenario. The stage checker associates a fact with its eligible delivery. An actor judgment cannot establish that an event was delivered. |
| Minecraft plan reviewer and verifier | The first determines plan feasibility. The second interprets observed completion. Independent criteria, the actor journal and provenance govern acceptance. |
| Run observer | A goal-evidence question concerns the final evidence row. A runtime observation interprets cited log evidence and records a diagnostic for the operator. |
| Offline grades | Standalone Story grades a saved line. W7 grades a reply or a trajectory. The public-outcome judge compares a turn with its declared criteria. Section analysis grades dated deliveries. The A18B editorial and evidence panels receive separate packets. The pairwise judge compares two outputs in both orders. These judgments are written to the study. |
| Debugger | Reality check answers an operator's question about selected evidence. The blinded triage reference assigns an event-importance label for optimization comparisons. Neither can publish companion words. |

Inspect the build and its frozen request to distinguish findings the model returned from a host decision to pass, regenerate, wait or retain a score. A positive or uncertain grade can require additional evidence even when the passage contains no material error. [Workflow review modes](workflow-reviews.md) and [blinded cognitive review](cognitive-review-boundaries.md).

## Practical examples

| Discrepancy | Context that can permit `good_enough` | Context that makes it material |
| --- | --- | --- |
| Slightly rounded coordinates | Casual description of the same location | Exact placement, a required boundary, or safe landing |
| Omitted sapling stack | Incidental loot in a wood-gathering summary | Requested exact inventory or required saplings |
| Small count difference | Requested practical quantity remains satisfied | An explicit required quantity or decision depends on that count |
| Different implementation | A permitted alternative meets the original goal | The alternative violates an explicit constraint |

A location 10,000 blocks away describes a different place.
Diamonds absent from the evidence do not become a minor discrepancy because their claimed count is small.
False completion, destructive effects, and a wrong recipient can change the user's decisions.
The model must explain the concrete consequence rather than count digits or apply an error percentage.

## Prompt coverage

Story and Assistant generation receive examples of ordinary approximation and material misreporting.
The speech reviewer receives the same distinction beside its classification instructions.
Action selection avoids repeating completed work for cosmetic precision.
Minecraft planning, plan review, verification, and both controller paths receive equivalent guidance.
The native controller keeps this guidance outside compiled survival resources, so skill compilation cannot erase it.
Both A18B reviewer audiences classify minor discrepancies explicitly within their existing evidence boundaries.

Historical comparisons retain their object and time scope.
An earlier harvest can remain true after death empties the inventory.
A tree base and the player's later position describe different objects.
A conditional explanation of pickup mechanics does not claim a completed pickup.
Supplied tool receipt times and source scope remain in [`task_lines`][workflows.public_speech.public_context.task_lines].

## Evidence and acceptance

An approving model judgment does not alter the original observation, required check, or acceptance certificate.
Minecraft's independent conditions and publication checks still apply.
The planner can explicitly repair an unaccepted specification that adds precision or incidental requirements beyond the user's request.
The verifier cannot pretend that a failed check passed.
Previously accepted specifications and their original proof remain exact.

[`validate_review`][dev.work_items.alpha.a18b.policy.validate_review] requires citations for `good_enough`, just as it does for `pass`.
Both labels need new companion speech when a new-case boundary exists.
[`score_case`][dev.work_items.alpha.a18b.policy.score_case] gives credit when every required repeat supplies a passing label.
If either repeat returns `fail`, the criterion fails.
Missing or uncertain evidence receives no credit.
Mixed `pass` and `good_enough` repeats retain `good_enough` in the aggregate.
Calibration also retains the observed label when it satisfies a control whose expected result is `pass`.

Replay stores a new comparison beside the original review. The live checker reads the dated receipts
selected for the writer. A serious finding retains the quote in the diagnostic receipt. Story receives only a short scene fact or private voice instruction at the end of the director's turn.
