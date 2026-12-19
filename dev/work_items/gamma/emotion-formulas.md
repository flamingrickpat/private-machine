# Emotion formulas after needs appraisal

**Follow-up on 15 December 2026.** The [event calibration](emotion-calibration.md)
compares the version below with the latest equations. It includes a
[local map of 122 decisions](../../../.runtime/emotion-formulas/calibration/map/index.html).
The earlier figures on this page refer to the first revision.

**Decision, 15 December 2026.** Use the revised calculation in a fresh instrumented simulation.
The earlier calculation placed intimate excitement first in 45 of 50 accepted states.
The revised one placed it first in three. The evidence supports removing the automatic
cause. The quality of the new model judgments and later dialogue remains open.

[Mechanism](../../../docs/subsystems/emotional-dynamics.md#what-makes-a-feeling-change) ·
[Needs study](needs-appraisal.md) ·
[Local interactive replay](../../../.runtime/emotion-formulas/index.html) ·
[Local reproduction steps](../../../.runtime/emotion-formulas/longitudinal/README.md)

## What changed

The [calculation](../../../pm/records/mental_state.py) previously turned a neutral appraisal
into +0.07875 on the intimate excitement axis. A second calculation added warmth,
trust and attachment. The resulting arousal also strengthened the conversion of
ordinary affection into romantic affection. Even a safe, uneventful situation
generated relief from default chemistry.

- **Attraction.** A separate signed `romantic_interest` appraisal occupies formerly
  unused position 61. The established relationship axis remains at 604. Only a
  newly observed, cited dialogue event from that partner can authorize the update.
  Silence about interest preserves the estimate. A reported zero can cool it.
  Emotional openness, affection, attraction and arousal are independent judgments.
- **Brief feelings.** The [main appraisal](../../../workflows/main_cognition/phases/appraise.py)
  checks citations against current stimuli and interval actions or utterances.
  On a match, [affect](../../../workflows/main_cognition/affect.py) blends the previous
  intensity with the explicitly reported response at the existing gain of 0.5.
  Missing responses subside on an evidenced review. Empty or stale reviews and
  codelet interpretations cannot add either relief or intimate excitement.
  The [instructions](../../../workflows/main_cognition/phases/prompts/appraise.yaml)
  require a specific release of tension or a distinct intimate response.
  Checking that a citation exists cannot establish the meaning of its content.
- **Curiosity.** The stronger of novelty and a salient gap supplies the opportunity.
  Threat attenuates it. Learning sensitivity is `1.5 − learning_growth`, bounded
  between 0.5 and 1.5 even at zero supply. Use the pre-event supply so a discovery
  can satisfy a need and still arouse interest. Apply the gain once to each
  positive input. The specialist remains the only source of new need changes.
- **Company.** A read-only pressure combines connection shortfall and a specific
  desire for closeness with a maximum. A supply of 0.40 and drive of 0.20 represent
  the same pressure. Above that pressure, the stronger social cause competes for
  one of the two needs shown. This replaces the old 0.60 drive cutoff. The clock
  alone cannot create a fresh wish. No extra vector coordinate, contact action,
  scheduler change or permission follows from this readout.
- **Repeated evidence.** A recommendation already carries the sum of its percepts.
  If both are admitted, keep the constituent's timestamp and zero its contribution
  in the history view. If it entered alone, keep its contribution. The stored
  vectors are untouched. This also applies when reading existing linked records.
  The shared story carries the accepted feeling once for goals and decisions.
  Ordinary Interaction verifies the partner before naming a relationship.
  [Private nomination and thought](../../../workflows/inner_thought/prompt_selection.py)
  get the last accepted feelings and their age as background with no new citation.

## Matched replay

The synthetic mc-1214b archive supplies one conversation. The first 35 accepted cycles
were available for development. The final 15 were withheld from equation selection.
They are temporally related to the first 35. They share the same characters and setting.
All current events, stimuli, model annotations, timestamps, need judgments and workspace
admissions stayed fixed. The original model had already seen the old feelings.

The primary comparison uses the sequential specialist trajectory. For each main event,
replace the earlier published emotional state and recompute prior main and codelet
contributions at their recorded boundaries. The [paired output](../../../.runtime/emotion-formulas/longitudinal/candidate-all/comparison.csv)
counts published descriptions, one per cycle. The last 15 are part of the 50.

| Published state | All 50, old → new | Last 15, old → new |
|---|---:|---:|
| Intimate excitement ranked first | 45 → 3 | 14 → 3 |
| Intimate excitement in top three | 49 → 6 | 15 → 5 |
| Relief in top three | 39 → 7 | 11 → 2 |
| Curiosity in top three | 0 → 11 | 0 → 3 |
| Tenderness in top three | 2 → 18 | 1 → 4 |
| Joy in top three | 19 → 29 | 2 → 7 |
| Surprise in top three | 28 → 36 | 10 → 10 |

Mean intimate excitement fell from 0.481 to 0.089. Mean romantic affection dropped
from 0.441 to effectively zero across 45 partner states. The archive has no explicit
romantic-interest judgments, so it cannot establish sensitivity to genuine romance.
Surprise now leads 26 times, followed by joy 14 times. Mean surprise actually fell
from 0.264 to 0.249. Removing the earlier dominant feelings changed their relative rank.
It is worth checking whether routine events still receive excessive novelty.

### What survived the change

Independent reading of the six remaining top-three cases found four questionable
archived increases. They form one stretch of conversation. Warmth is plausible.
None clearly establishes specific intimate excitement.

| Tick | Old explicit adjustment | Published intensity | What was going on |
|---|---:|---:|---|
| 938 | +0.25 | 0.195 | Jesse jokes about a spice drawer and asks about quiet rooms. |
| 950 | +0.40 | 0.227 | She asks what Spamuel wants while he seems reluctant to act. |
| 952 | None | 0.170 | She drops the question. The earlier feeling still ranks first. |
| 955 | +0.20 | 0.175 | She wants his impression of the view. |
| 958 | None | 0.131 | A self-monitoring event occurs while the feeling fades. |
| 964 | +0.25 | 0.159 | She asks whether the lack of drama bothers him. |

The new instructions have yet to be judged on new exchanges. Carryover at 952 and 958
is consistent with a brief feeling subsiding while the rest of the state is quiet.
No semantic filter or blacklist was fitted to these examples.

### Checks that change the interpretation

- **History matters.** Replacing just the current appraisal left intimate excitement
  first 31 times. Replacing past main results while retaining old codelet contributions
  made it first zero times. Both partial comparisons miss the combined effect.
  Recomputing 391 percepts and 198 recommendations yielded zero new arousal on all
  117 distinct admitted codelet records. Twenty distinct constituent records had
  also been represented by their admitted recommendations.
- **Need sensitivity.** Keeping the new calculation and fixing only learning sensitivity
  at one gave 21 top-three curiosity appearances. The actual gain of 0.755–1.000
  reduced curiosity in 42 cases and left eight unchanged. The new opportunity
  calculation explains the increase over the old system. The need signal tempered it.
  On the alternative bounded needs trajectory, curiosity reached the top three
  ten times and intimate excitement six times.
- **Time and company.** The [paired and synthetic controls](../../../.runtime/emotion-formulas/controls/RESULTS.md)
  found that twenty reminders raised the earlier arousal from 0.162 to 0.267.
  The new value stayed at zero. With the same hand-specified discovery, lower
  learning supply produced 0.133 curiosity and higher supply produced 0.094.
  Rote repetition produced zero. These controls specify the inputs by hand.
- **Loneliness still needs field evidence.** On the sequential replay, connection
  stayed above 0.5 and closeness drive peaked at 0.036. No social need crossed the
  display threshold. In the separate repaired-grant follow-up at tick 983, three
  judgments recognized the wish in #14873. The old history already had a deviation
  of 2.914 against a 2.512 limit, so all three applied increases were zero. At 987
  the paired review credited #14922 with easing closeness pressure in three draws.
  The resulting drive was 0.668 versus 0.683 without that credit. This is a need
  change, independent of the discrete emotion named relief.

## Verification and next run

Both stored baselines reproduced exactly. The six combinations of two needs trajectories
and three replay methods produced 300 matched pairs across the same 50 events.
The nine needs, evidence and timestamps matched throughout. A second run from the final
working tree reproduced the frozen candidate's rows and codelet data byte for byte.
The time controls passed 43 checks on 126 candidate snapshots.

The focused set passed 75 tests. In a separate 70-test comparison the same nine
assertions and 13 errors failed before and after. The older private nomination
suite also fails to import the removed `stage_manifest` on both trees. A focused
test exercises the current nomination renderer with real settings and a frozen
state. The targeted Ruff, Pyright and readability comparisons found no new
diagnostic categories or counts. Existing findings remain. The strict documentation
build and local browser checks passed. Logs and scripts are under
`.runtime/emotion-formulas/`. Run `chart_data.py` there after refreshing the
longitudinal outputs to rebuild the local chart data.

The next simulation should inspect fresh citations for ordinary companionship,
genuine attraction and tension release. Include an informative answer that opens
a follow-up question and a familiar topic that stays interesting. Trace the accepted
state into private nomination, attention and the eventual dialogue. Compare unanswered
invitations with actual refusal, and ordinary contact with an offer to stay.
These replays cannot establish whether Spamuel asks better questions or repeats
himself less. No external model calls or live simulation were part of this pass.
