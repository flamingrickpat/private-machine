# Codelet momentum before the long simulation

The current scheduler carries an interest across executions. Repeated use
increases the strength needed to keep winning. A codelet can still run on
every cycle if the situation continues to justify it. The initial trigger was
SafetyWarmthAppraisal taking every other slot of a 21-appearance sequence
in the December 14 Minecraft run.

The production defaults in `pm/constants.py` are one main cycle for the
support half-life, three main cycles for recent use, and 0.08 for the
ranking temperature. Raw selector samples remain between zero and one.
Pathways can push stored support above one. The final score has no ceiling
and retains full precision. Only the execution budget limits the number
of selections. A single codelet can occupy at most one slot per cycle.
The partner vignette still requires new partner speech.

## What the archive comparison measured

Nine distinct synthetic Spamuel and Jesse runs with the same catalogue
provided 184 main cycles and 758 slots. Seven Minecraft runs contributed
670 slots and two text runs contributed 88. We excluded one duplicate
archive, an empty attempt and two older catalogues. We reconstructed the
11,390 eligible signature similarities using 246 distinct archived texts
and the configured OpenRouter embedding model, perplexity/pplx-embed-v1-0.6b.

Using original choices, the earlier registry reproduced 11,408 stored
state entries including 233 boosts and 461 base updates. Using the
original incoming state and rebuilt embeddings, its ranking reproduced
392 of 392 first-wave choices in order, 390 exact first-wave scores and
328 of 366 second-wave selections. The old second wave shared a random
stream with sampling percept types and memory views. The scheduler replay
omitted those draws. New traces save the effective similarities and a
separate seed. Each name gets a stable draw for the whole cycle.

For the forward comparison, both arms used the new links and end-of-wave
delivery from 7c5423f7. Each replay carried its own registry forward from
the start of each run, with the original ratings, stimuli, mental state
and budget. A changed winner was assumed productive unless the archive
recorded a quiet run. We held the original attention reinforcements fixed.
The 20 paired seeds vary selection randomness on the same histories.

| Measure, averaged across seeds | Previous scheduler | EMA |
|---|---:|---:|
| Current rating zero, out of 758 selections | 186.55 | 62.65 |
| Mean current selector rating of a pick | 0.488 | 0.618 |
| Ratings ≥0.8 selected, out of 237 | 102.30 | 164.05 |
| Newly strong ratings selected, out of 60 that rose from zero to ≥0.8 | 24.35 | 41.15 |
| Also ran in either of the preceding two cycles, out of 722 | 52.11% | 39.25% |
| Zero current rating among those repeats | 28.13% | 3.60% |
| Longest uninterrupted streak | 1 | 4.15 |
| Longest sequence on alternating cycles | 21 | 5.45 |
| Distinct names selected across the nine runs | 44.55 | 47.65 |
| Share of all selections taken by the four busiest names | 28.27% | 28.51% |

Twelve zero-rated selections were unavoidable given the saved budgets.
A zero can still have support from an upstream pathway or a previous turn.
The latest 50-cycle run alone went from 29.2 to 34.45 distinct names
and 44.45 to 16.6 selections with a zero rating. SafetyWarmthAppraisal
still ran often, rising from 22 to 23.4 of 50 cycles. ReturningInterest,
ExperimentSketcher and SkillBeliefUpdater together fell from 17.25 to
11.4 selections across the nine runs. A broader mix does not establish
stronger curiosity or better dialogue.

## Why these defaults

The first setting (1.5, 5, 0.03) improved agreement with the selector
but reduced the number of distinct names from 44.55 to 42.35. We tried
16 combinations on seeds 0 through 5. Shorter support memory helped new
events compete. We chose the higher tested temperature to allow a wider
range of contenders. At the same half-lives, 0.05 gave fewer zero-rated
picks but less breadth. Seeds 6 through 19 showed similar gains on the
same inputs. The examples influenced these settings and cannot serve as
an independent quality evaluation.

Four alternative assumptions about pathways and attention feedback kept
the direction of the changes in mean rating, zero picks and distinct names.
Reusing 50 archived cycles twelve times with persistent state exercised
600 cycles and 2,376 slots per seed. The longest consecutive streak in
four seeds was six. In a separate controlled check with identical ratings
for 320 cycles, the scheduler used all 62 names. One consistently strong
rating among zeroes won all 160 cycles and the replacement won the next
160. Sustained relevance can still occupy a slot indefinitely.

## Integration checks

- On 19 contiguous historical main cycles, the saved execution order and
  actual codelet integration reproduced all 1,178 expected EMA entries.
  We checked both JSON and SQLite readback at every cycle. At tick 975
  the memory store restored all 62 entries. The largest stored support
  was 1.3175. The check included 17 gaps in the global tick sequence.
- Isolated Qwen4 35B calls through OpenRouter exercised tick 925 with the
  initial settings and ticks 935 and 942 with the final defaults. At 935
  the two parallel waves ran three chains and the partner vignette. At
  942 the legacy checkpoint had no usage history, 61 eligible candidates,
  and one slot. HumorousRemarkPlanner ran. In each case the saved rank
  inputs reproduced every chosen name, score, pathway boost and final
  registry entry. These three phases had 21 completed model calls in total.
  They did not select a pm-coder memory agent or run a complete simulation.
- We revisited the original repetition incident at tick 882. The latest
  50-cycle archive had no positive selector rating for ReturningInterest
  or ExperimentSketcher. In 14 of the 20 forward replays, ReturningInterest
  nevertheless won a slot at 882. To check the actual handoff, we restored
  tick 874's long-term learning and rolled support, use and precursor lists
  over the preceding 15 recorded main cycles. We then let Qwen choose
  fresh ratings, generate percepts, bind structures and rate attention.
  This separate probe completed 13 calls with matching stored responses.
- Qwen gave BoredomThresholdCross 0.7 and ReturningInterest zero. The first
  fired in wave one and boosted the second into wave two. Of four supplied
  precursor IDs, the latter's bounded view showed the suggestion to move
  or change the subject. It still returned to the four logs. Two fresh
  boredom percepts about the repeating exchange and alternatives to it
  entered the self shard. The pool fell from 141 to 128 after attention.
  This draw shows a working route to attention. No subsequent speech was
  generated, and the original question about Jesse's feelings was not
  reproduced. See `slot_detail.log`, `case882.log` and the saved outputs in
  `ema-integration/live-882-233352/`.
- The parallel replay at 935 encountered SQLite contention on a completion
  write. The local retry from 9b162c3c succeeded. Nine distinct model
  receipts matched nine stored completions. A cancellation during a
  sustained lock can leave a receipt marked running. Cancellation takes
  precedence over another wait to finalize the receipt.
- The 106 focused tests passed. A wider comparison against f7cd4b3b had
  37 errors in the same tests on both revisions (190 and 194 tests).
  They include obsolete constructor arguments, missing shard captures
  and outdated embedding dependencies. Pyright, Ruff and the repository
  readability check still report existing findings across the 13 files
  checked. They added no new diagnostics in the comparison.

Local evidence is under `.runtime/cog1214/`. See `recompute.log`,
`ema/method.txt`, `ema/pinned-report.log`, `ema/accepted/metadata.json`,
`compare_pinned.log`, `ema-integration/final.log`, `ema-integration/final-readback.log`,
`ema-integration/final-live-935.log`, `ema-integration/final-live-942.log`,
`ema_sql.log`, `ema-tests.log` and `compare_ema.log`. The final comparison
reproduced the same 41 choice records and 492 metric records after parsing.

On fresh data, check whether a repeated codelet adds a new percept, whether
that percept wins attention, and whether subsequent speech or action changes.
Inspect the supply of strong ratings for rarely selected mechanisms before
raising the temperature. Needs appraisal and mental-state updates remain
separate work.
