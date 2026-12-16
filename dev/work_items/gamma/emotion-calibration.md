# Do the feelings fit the event?

**15 December 2026.** Keep these changes for the next instrumented run. Surprise
stopped winning by default. On two untouched archives the top three feelings fit
the public events better, but only 6 of 36 leading feelings matched the majority
first choice. The case for better dialogue remains open.

[Interactive comparison](../../../.runtime/emotion-formulas/calibration/map/index.html) ·
[All 122 events](../../../.runtime/emotion-formulas/calibration/all-events.csv) ·
[Reproduction](../../../.runtime/emotion-formulas/calibration/README.md) ·
[Previous study](emotion-formulas.md) ·
[Current mechanism](../../../docs/subsystems/emotional-dynamics.md#surprise-danger-and-positive-feelings)

## What changed and why

The comparison starts from the [previous revision](emotion-formulas.md) with
needs, explicit intimate excitement and de-duplicated recommendations already
enabled. That version ranked surprise first on 26 of 50 decisions.

- [The equations](../../../pm/records/mental_state.py) distinguish a new detail
  from a broken expectation. Automatic surprise is
  `novelty² × (1 − pattern_fit)`. An omitted fit supplies zero, leaving novelty
  squared. Explicit surprise adjustments still count. The [instructions](../../../workflows/main_cognition/phases/prompts/appraise.yaml)
  distinguish novelty, predictability and a separate emotional reaction.
- A physical threat can trigger fear even when no one violated a social norm.
  Threat and lack of control damp playfulness. Joy reflects activation. Pride
  takes account of who caused the outcome. Tenderness averages the existing
  contentment signal and a response to warmth and openness.
- A [private interpretation](../../../workflows/main_cognition/affect.py) that
  omits novelty leaves surprise alone. An explicit zero can settle it.
  For feelings with zero as both minimum and default, each decrease stops at
  the moving baseline before it enters the scale estimate. Replaying a history
  can therefore change the readout without rewriting any stored deltas.
  Signed inhibition, core affect, relationships, needs, event caps, history
  ordering, rendering thresholds and the codelet scheduler retain their rules.

Minecraft II shows why that last change matters. Six private interpretations
at tick 820 each subtracted from the same 0.182 surprise. Four had no novelty
or fit rating. The [diagnostic trace](../../../.runtime/emotion-formulas/calibration/diagnose/trace.json)
shows a hidden deviation of −0.431 at tick 834. Spamuel had discovered that
he had died and lost his inventory. A proposed 0.720 reaction, capped at
+0.333 on entry, still produced zero. With the new history calculation and
missing-cue rule, the same event gives 0.199 surprise, second behind curiosity.
All three reviewers expected strong surprise. PM still calls it mild.

## How the evidence was collected

Three agents separately read each chronological series. They had Spamuel's
character description, selected public exchanges, actions and world observations.
Private narration, emotional values and candidate predictions were hidden.
Each listed up to three plausible feelings, a separate surprise judgment from
0 to 3, confidence and a reason. These are 366 judgments from the same model
family. The agents can share biases and cannot observe a private feeling.
All five synthetic archives use the same pair of characters and share some
opening material. Cycles within a run are correlated.

1. Use 35 of the 50 Minecraft I decisions for development. Compare 42 profiles
   including the baseline across two passes. Reducing surprise alone let joy
   dominate. A strong warmth rule could earn high aggregate agreement while
   returning tenderness on 33 of 35 events.
2. Freeze once, then inspect the remaining 15. The first choice put tenderness
   first 27 times across the 50 events. Revisit the blend on the development
   data. All 50 results below are descriptive after this choice.
3. Freeze the blend and check Minecraft II and Text I. Plausible leaders rose
   from 4 to 13 across 36 cases. The missed inventory-loss reaction motivated
   the history and missing-cue fixes, so the latest scores for these two runs
   also count as development evidence.
4. [Freeze the final code](../../../.runtime/emotion-formulas/calibration/confirmed-choice.json)
   before collecting fresh blind ratings on Minecraft III and Text II. Include
   all 25 and 11 accepted decisions. No later coefficient selection.

The replay recomputes earlier main and codelet affect in order. It retains
the same observations, judgments, need inputs, actions, timestamps and admissions.
The primary comparison uses the needs specialist's sequential trajectory on
Minecraft I. The other four archives use their recorded needs. The two needs
tracks and three feedback settings on Minecraft I give 300 matched state pairs,
still only 50 events. These replays cannot change a later action or utterance.

## Results

The arrows compare the previous revision with the current worktree. A
**plausible leader** appears anywhere on at least two lists. An **exact leader**
heads at least two lists. Rank agreement uses nDCG at three, weighting each
reviewer's first, second and third choices 3, 2 and 1, with logarithmic position
discount. A score of one matches the best order of the combined votes.

| Archive | Events | Surprise first | Plausible leader | Exact leader | Rank agreement |
|---|---:|---:|---:|---:|---:|
| Minecraft I | 50 | 26 → 1 | 2 → 19 | 1 → 8 | .159 → .342 |
| Minecraft II | 24 | 19 → 0 | 3 → 8 | 2 → 3 | .224 → .326 |
| Text I | 12 | 3 → 2 | 1 → 6 | 1 → 3 | .207 → .362 |
| Minecraft III, final check | 25 | 20 → 3 | 8 → 9 | 0 → 4 | .189 → .377 |
| Text II, final check | 11 | 10 → 3 | 3 → 4 | 1 → 2 | .216 → .394 |

On the final 36 events, rank agreement improved on 22, tied on five and fell
on nine. Twenty leading feelings appeared in **none** of the three lists, down
from 22. Among events where all or most reviewers rated surprise absent,
surprise led eight times before and zero times after. At the same time the
study detected only **6 of 11** clear surprises, down from nine.

The study bins surprise at 0.05, 0.15 and 0.40, corresponding to PM's hint,
mild and moderate thresholds. The four study levels are distinct from the words
in the prompt. Under these cutoffs, mean absolute error against the reviewers'
median fell from 1.31 to 0.75 levels on the final 36. If we instead use PM's
mild, moderate and strong cutoffs of 0.15, 0.40 and 0.70, error goes from
0.83 to 0.86. **The intensity claim depends on the scale.** No final-check
surprise reached PM's moderate threshold. The ranking counts use the actual
PM renderer ordering and are independent of this scoring choice.

## How much is specific to the moment?

Compare each top three with all the other events' ratings from the same
archive. The advantage for the matched event on Minecraft III rose from
0.039 to 0.146. On Text II it rose from 0.007 to 0.043. Always showing
tenderness, curiosity and relief gives zero advantage by construction, yet
scores 0.621 on Text II and 0.461 on Minecraft I, above PM on both. Aggregate
agreement can reward repeating plausible background feelings.

Separately, among pairs of events with different median surprise ratings,
how often did the higher-rated event have higher raw surprise? Ties count
half. Minecraft I fell from 63% to 51%. Minecraft III barely moved from
56% to 57%, and Text II rose from 46% to 76%. On Minecraft III the direct
appraisal proposed the right order 72% of the time before history and limits.
These comparisons reuse events many times. They are descriptive checks,
not independent trials.

## Examples and remaining weaknesses

- **Minecraft I, tick 817.** When oxygen fell, all reviewers chose fear.
  The old leader was playfulness. The new one is fear.
- **Minecraft I, tick 830.** All three picked tenderness, amusement, then
  surprise when Jesse let a vulnerable admission stand. The new lead is joy.
  The old leader, surprise, appeared on all three lists. Nobody listed joy.
  The overall rank score still rose because tenderness entered the visible three.
- **Minecraft III, tick 835.** Discovering existing tools and a crafting table
  contradicts what Spamuel thought. The saved appraisal supplied novelty 0.45,
  fit 0.80 and no additional surprise. The revised readout is only 0.103.
  The reviewers' median is strong. The formula has little evidence of a reversal.
- **Calm and humor.** A majority picked calm first on 14 of 50 Minecraft I
  cycles. PM never did. Tenderness leads 23 times and joy 16. The renderer
  only says calm if all feelings are below 0.05. Surprise still reaches a hint
  on 40 cycles, though only ten reach the visible three. Damping one feeling
  has not solved persistent background activation. The longest uninterrupted
  run of one leader grew from five to six cycles here. It fell from 12 to
  three on Minecraft III and from ten to four on Text II.
- **Simultaneous observations.** The history preserves the input order when
  timestamps tie. The new floor applies per record. From zero, a decrease and
  then an increase differ from the same two steps in reverse. The comparisons
  preserve archived ordering. They do not establish which ordering is best
  when several interpretations describe the same moment.

The most useful next comparison is to match each recorded expectation
to the observation that fulfilled or contradicted it. Check when the
appraisal used that evidence and when it had no relevant expectation.
Keep the proposed and published responses together, especially across quiet
intervals. This can separate missing evidence from carryover in the history
before another change to weights.

## Verification

The focused checks passed 84 tests plus 43 archived and temporal controls
over 126 snapshots. The joy regression test keeps the original threshold
for a neutral first cycle and independently calculates the expected result
for depleted chemistry. A separate 70-test selection still has the same
nine failures and 13 errors as the earlier worktree, matched by test name.
The four touched Python files have no additional Ruff, readability or Pyright
diagnostic categories or counts compared with the captured inputs. Existing
diagnostics remain. The local map passed offline Chromium checks for all
122 events at six widths. The strict documentation build passed. Offline
Chromium verified 45 local links and 39 API anchors on the emotional dynamics
page. No fresh simulation or live model call was made.
The edited prompt, future admissions, subsequent speech and player behavior
therefore remain untested.
