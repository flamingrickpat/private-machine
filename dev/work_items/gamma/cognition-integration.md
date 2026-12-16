# Cognitive integration before the long simulation

The saved synthetic run mc-1214b-jesse-spamuel-minecraft has 50 committed
main cycles. The first pass preserves the existing agent catalogue, mental
state writer, selection formula and durable contracts. No live ghost changes.

1. In codelets.collect, integrate all concurrent results in a wave before
   applying its PathwayBoost records. A simultaneous recipient cannot
   consume evidence it has never seen. Link existing mechanisms for
   exploration and shared activity. Preserve independent eligibility.
2. The situational model discarded percept 12667 before structures could
   use its freshness bonus. Keep new candidates through the binder's bounded
   view, then enforce the existing capacity before carrying the state forward.
   Keep production and the immediate consumer replay on the same rules.
3. Reports 12240 and 12480 appear through overlapping claim views in
   story prefixes. Render each claim once while retaining attribution,
   exceptions and corrections. Teach triage when an empty extraction fits.
   Clarify the director's note carried by Interaction to Story. Preserve
   instructions, scope, intentional deception and the dialogue windows.

Verify wave order, the binder boundary, claim visibility under pressure and
specific reply constraints with focused tests. Check the original synthetic
inputs and use isolated Qwen requests for prompt behavior. Inspect actual
provider results separately from deterministic checks. No full simulation.
Keep live locks, credentials and run archives untouched. Save local evidence
under .runtime/cog1214/. Do not include an activation experiment, additional
needs writer or triage overflow policy in these runtime changes.

## What changed and what the replays showed

The following paths are relative to the ignored local directory
`.runtime/cog1214/`. The replays read the saved run and used separate
outputs. Qwen checks used synthetic development inputs. They test specific
examples used during drafting and cannot estimate general accuracy.

- A lull can now bring back an interest, suggest an experiment and prompt
  reflection on a skill. A preference can suggest a shared working rhythm.
  The new links use existing pathway units of 1.0, 0.6, 0.6 and 0.4,
  respectively. These are starting weights. Each recipient can run on its
  own. The fixed schedule replay reproduced the saved situational model
  after pruning in 45 of 50 cycles. Ticks 839, 858, 910, 978 and 1001 lacked
  retrieval vectors. At 925 and 935 both orderings now preserve a 0.20
  boost and the three or four source IDs. At 935 the old order lost that
  boost. See `pathways/verify.py` and `pathways/replay.log`.
- At tick 882 the thought about whether Jesse also tired of repetition
  survived into two candidate groups. The pool grew to 141 before returning
  to 128. The thought still missed the nine records shown to the Qwen4 35B
  binder (2,985 of 3,000 tokens) and missed the workspace on this draw.
  The replay restored all 15 drafts and even the eight group members later
  pruned. See `binder/probe-222646.log` and `binder/check_replay.log`.
- Each of the two archived prompts at 106 and 109 showed 104 mentions
  of 52 claims. Each now shows 52 and retains all seven contested claims.
  See `claim-rendering.json`. On the saved Interaction inputs, changing
  the instructions and removing the duplicated section together reduced
  references to logs from three of five usable directions (one invalid
  response) to zero of six. All three direct inventory controls still
  requested an answer about the count. We measured the directions sent
  to Story, without generating the final speech. See `final_probe.py`
  and `final-summary.json`.
- Input triage now distinguishes banter from evidence worth keeping.
  Across four casual examples repeated with seeds 7, 8 and 9, proposals
  for claims fell from 12 of 12 to two of 12. Neither remaining proposal
  concerned logs. Five controls with three draws each retained the relevant
  information in all 15, including corrections, contact availability and
  privacy boundaries. We checked schema, source IDs and exact quotes.
  The probe stopped before dispatch or durable storage. See `v6.yaml`,
  `verify_triage.py`, `control_triage.py` and `triage-comparison.json`.

## Selection experiment kept outside the runtime

`scaled.py` and `scaled.json` compare 100 seeds on the 50 saved rating
sets and actual per-cycle slot counts (198 slots in total). The offline
variants reuse ratings even when the previous winner changes. They omit
the other live activation inputs and cannot measure behavior. The live
row describes the original run for context. Repeats count selected slots
whose codelet also ran one or two cycles earlier, excluding cycles without
that much history. Zero counts are per run. One cycle had five slots and
no positive ratings.

| Selection | One cycle earlier | Two cycles earlier | Zero ratings |
|---|---:|---:|---:|
| Recorded run | 0.0% | 53.2% | 45 |
| Current rating alone | 45.4% | 43.6% | 5.0 |
| Moving average of ratings | 71.7% | 64.3% | 16.5 |
| Comparative RSI with recent use | 56.9% | 42.4% | 12.3 |
| Moving average less recent use | 46.9% | 37.1% | 5.3 |

The last row subtracts the moving average of actual selections multiplied
by the mean of the top ratings for the available slots. Half-lives were
1.5 cycles for ratings and five for use. Each codelet got one seeded
Gumbel draw scaled to 3% of the score range. The RSI comparison accumulated
discounted gains and losses against the best displaced competitor after
the same charge for use. Repetition can be useful. Assess whether the
idea advances in later thoughts before changing live selection.

## Checks and remaining questions

The focused suite passed all 80 tests. The broader comparison ran 178
tests at e8617c87 and 186 in the working tree. Both reported the same 37
test errors. See `focused.log`, `baseline.py`, `before.log` and `after.log`.
Strict type checking passed on 14 files. Ruff and the repository readability
check still report existing findings. See `static.py`. The strict MkDocs
build passed with `uv run --locked --with-requirements requirements-docs.txt mkdocs build --strict`.
We checked the six changed pages locally in a browser.

Learning satisfaction stayed at 0.5 for all 50 cycles. Compare a separate
needs estimate against existing appraisal output before changing who
writes the state. Keep the underlying experiences available to private
thought. Leave triage overflow and the separate intimacy investigation open.

In `sqlite_check.py` two threads with separate connections reproduced
SQLITE_BUSY on update behind a writer and on commit behind a reader.
Both local saves succeeded after release. See `sqlite.txt`. This does
not identify the lock holder in the original run. Retry persistence of
the completed response before considering another inference. No changes
to the HTTP client or database configuration in this pass.
