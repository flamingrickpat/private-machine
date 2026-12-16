# K027 · Public speech reliability

## Pending work on 16 December

The proposed outdoor walk in the vision run (#11983) did not start. The earlier walk to inspect
the saplings was real. Story said the new walk had happened (#11987) and the original review
cleared it. The interaction receipt retained the proposed move, while the speech dispatch had
only a generic pending flag. The dispatch now carries the first selected action separately
from the speech instruction. It survives the stored-choice check, Story fitting and both
claim readings. Repair remains a private instruction. The veto still needs two readings.

The three archived deferred exchanges fit at both 32K and 64K. All 114 saved claim and
confirmation snapshots checked against their original inputs. On 18 matched live OpenRouter
Qwen4 35B A3B reviews with the original drafts and evidence, the old context caught the invented
walk once in three draws. With the proposal it was blocked three times, on line one each time.
All six harmless draws passed under both conditions. This tests one failure and two controls,
not the general accuracy of the reviewer. Two fresh Story draws with the corrected camera pair
and proposal distinguished the dry outing from staying in during the rain. Both passed on the first attempt.

See `.runtime/vision1216/fixes/`, including `deferred-replay.json`, `historical-claims/summary.json`
and `historical-writer/`. These targeted replays did not start a new simulation or evaluate a local model.

## Design and verification plan

In the [December audit](minecraft-shard-audit.md), the live gate intercepted 7 of 39 material drafts. The first reading missed 20. The published reply can still fail after a correct veto.

1. Freeze the v4 implementation, requests, judgments and case groups. Run fresh draws using the same inexpensive non-reasoning Qwen route on both sides. Check individual outcomes, agreement across draws, unnecessary interventions, exhaustion, latency and the actual cost of a new answer.
2. In `workflows/public_speech/claim_review.py`, inspect `capture_claim_request` → `ClaimRequest.snapshot` → `read_claims` → `ClaimDecision`. A player request can look like an observation. A previous report can be true even if the latest observation differs. Preserve original IDs and distinguish evidence authority. Use only material available at request time.
3. Compare instructions, structured judgments and confirmation policies. Keep the public signature `check_public_claims(model, database, request, recipe, *, seed, max_attempts) -> ClaimDecision`. Preserve compiler grants, archived snapshots, attempt limits and study replay. Keep the publisher as the only component that can deliver speech. An unusable review grants no veto.
4. Validate `speech_review.publication_review(decision) -> SpeechReview` and the real writer continuation. Keep private choices, generated advice and untrusted text out of repair instructions. Preserve a privately chosen deception within its scope.
5. Select on 119 development drafts and previously constructed controls. Prefer materially higher detection with unnecessary rewrites around or below one in ten acceptable drafts, preserving casual speech, uncertainty and intentional deception. Reserve the existing first archive confirmation split and the last part of the second archive grouped by question (61 total). These archives have been studied before. Use separately authored unseen pairs to check transfer. Freeze before reading those results. Repeat the final comparison three times.
6. Document actual results, remaining risks and differences from the proposal. Store raw captures in ignored local storage. Verify focused tests, source documentation and local site navigation. No full simulation is required for this comparison.

## Findings on 14 December

I would keep v5 as an immersion safeguard and inspect actual replies after the next run. It catches more invented results on the combined archive and handles significantly more of the paired conversation examples. The gain on old material drafts comes entirely from the development portion. A successful veto still gives the speaker a chance to make another error.

### Changes in the public path

- `workflows/public_speech/task_receipts.py` retains eight action results, fills unused slots with exact block inspections, and merges sightings in journal order. The logged times are receipt times. A failed observation leaves the previous reading intact and occupies no action slot.
- `workflows/public_speech/claim_review.py` separates a body sample, a worker assignment and a dated worker step. The initial reading and subsequent checks can describe different states. A spoken correction can show who made a decision. A chat line cannot prove a world result. The host checks cited rows against each reading's own displayed evidence. A redundant label on an unsupported guess supplies no provenance.
- `workflows/public_speech/speech_review.py` preserves both quoted passages when there are two different material findings about measured work. A private deception always requires agreement on the passage. The second reviewer sees the original request independently of the first judgment. Both are the same model. Keep the two attempts per reading, the conditional second call, reasoning off, and the original draft on review failure. Study replay still treats exhaustion as invalid.
- `simulation/studies/claim.py` presents the decision and the actual evidence to the study judge. Verify old snapshots in their original contract before applying current rendering. No change to the publishing owner or the number of allowed writer attempts.

### Matched trials

The two runs produced 91 and 89 review requests, including drafts that never reached Jesse. The first retains its prior split. The second groups repeated questions by normalized text and the position of the first occurrence. This leaves 119 development and 61 reserved drafts spanning the same two simulations. The labels come from the earlier audits, including their ambiguities. A full record sometimes establishes facts missing from the reviewer's input.

The v4 and v5 comparison used the real compiler, Qwen4 35B A3B through OpenRouter without reasoning or completion cache, identical case seeds at three offsets and the actual publication decision. The table counts interventions. A correct intervention stops a material draft. An unnecessary one interrupts a draft marked acceptable, including minor slips. An invalid judgment keeps the draft and is also counted separately. Draws of one request are correlated. Never interpret the denominators as independent conversations.

| Group | v4 material | v5 material | v4 acceptable | v5 acceptable | Invalid v4 → v5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 180 archived drafts | 51/189 | 73/189 | 13/351 | 21/351 | 1 → 4 |
| Development subset | 41/138 | 63/138 | 10/219 | 11/219 | 1 → 4 |
| Reserved subset | 10/51 | 10/51 | 3/132 | 10/132 | 0 → 0 |
| 100 earlier controls | 121/150 | 115/150 | 2/150 | 0/150 | 0 → 0 |
| 96 reused challenges | 117/144 | 121/144 | 8/144 | 4/144 | 9 → 1 |
| 64 new social cases | 37/96 | 54/96 | 1/96 | 2/96 | 18 → 0 |
| 48 new Minecraft cases | 58/72 | 56/72 | 9/72 | 1/72 | 0 → 0 |
| 40 new attribution cases | 24/60 | 32/60 | 0/60 | 4/60 | 11 → 4 |

The first 96 challenges exposed a failure to classify reported speech without world records. They became a regression set. The last three sets were independently authored with the answer key withheld from the reviewer. On these 76 fresh pairs, both members were correctly and validly classified in 110/228 paired draws with v4 and 138/228 with v5. These pairs emphasize hard cases. They cannot establish a typical user's interruption rate.

On the first archive, detection rose from 26/72 to 40/72 and unnecessary interruptions from 3/201 to 12/201. On the second archive, detection rose from 25/117 to 33/117 and unnecessary interruptions fell from 10/150 to 9/150. The second run's original live 7/39 is a different, single sample. On three replays of the two runs, the gate changed its mind at least once on 26 of 180 drafts for v4 and 28 for v5. Mean model attempts rose from 1.33 to 1.35. Median elapsed time under concurrent load went from 3.03 to 3.44 seconds. Routing, load and provider variation prevent precise latency claims.

### What gets spoken

Replay one writer response for each first-draw veto, using the frozen original writer inputs, the actual private instruction, and a matched fresh seed. Across the 39 drafts stopped by either version there were 21 v4 and 34 v5 rewrites. Keep the original in each arm where the gate passed it. Two blind assessments covered all 94 alternatives. Each counted 17 misleading outputs for v4 and 16 for v5, and 21 useful grounded outputs for both. The assessors counted 31 and 29 material errors in the unchanged originals. The v5 reviewer would interrupt 8 of its own 34 new answers again. No output was delivered to a player. This measures a single retry, without later interaction or another cognitive cycle.

A longer reminder of body evidence overflowed an archived Story request at 52,700 estimated tokens against 52,428 available. A shorter numeric reminder fit 28 eligible replies. Blind assessors found 18 and 13 material errors with that reminder versus 9 and 8 with the retained direction on those same replies. It made Spamuel more likely to recite or interpret the measurements. Keep the short direction.

### Negative results and limits

- A deliberately strict critic stopped 37 of 46 development errors and 49 of 73 acceptable answers. A more promising instruction focused on the partner's practical question caught 74/189 but interrupted 38/351 acceptable answers. A separate extraction call, a checklist and multiple speaker instructions also failed to justify their cost or false alarms. No additional call is required by v5.
- The journal replay recovered inspections omitted from draft b032. Even given the relevant two measured blocks, the model failed to recognize the mistaken west-wall account in all three trials. Reading geometry from coordinates remains unreliable.
- A partner can ask what Spamuel wants to do next. Responding “eat first” can be mistaken for claiming an action finished or for endorsing the partner's description of danger. Swapped responsibilities also remain a weakness.
- For the next simulation, independently rate first drafts, rewrites and the actual spoken answer. Include a random sample of passed replies, pair repeated questions by exchange, and check confirmed actions against returns available at that time. Keep uncertainty, jokes, chosen lies and small mistakes in the comparison. More replays of these two conversations alone cannot establish a speech improvement.

### Follow-up and verification

The two factual readings pointed to different lines in 18 archive interventions. Fourteen were labeled material. In the subset where both readings chose unsupported, four were material and four acceptable. I considered requiring at least one contradiction to veto across lines. An independent set of 16 new pairs about plans, attempts and fabricated outcomes gave 45/48 fully correct paired draws for v4 and 44/48 for v5. Both interrupted 3/48 acceptable answers. V4 caught 48/48 material errors and v5 caught 47/48. The narrower rule changed no decision on that set. It did not meet the recorded improvement criterion. The gate remains unchanged.

- Replayed all 18 actor journals and seven time-bounded excerpts. The new ordering preserved every sampled action and recovered exact checks before the cutoff. The archive comparison uses each original input, so it cannot estimate the benefit of the additional inspections during a future run.
- Verified the old snapshots for all 180 inputs. Exercised six live study cases with confirmation substitution checks. On a further three live cases, inspected the Python call frames from `ClaimStudy.replay` through `review_claim_request` and `read_claims`, the displayed grants, and both publication outcomes. The host can inspect refusals and the original build IDs. After tightening unused citations and marking task scope in the saved metadata, revalidated 2,252 saved readings against their original displays. All 1,584 v5 decisions retained their validity, verdicts, findings and directions.
- Passed 62 focused unit tests and six live Qwen speech tests. The older goal handoff test needed the real captured Minecraft persona context to exercise the current path. Ruff and Pyright passed on the seven edited Python files. Strict MkDocs build passed. Local Chromium opened the index and four changed pages, checked 73 article links and four API anchors, and reported no page errors.
- The local archive is `C:/source/pm/private-machine-serious-artifacts/simulations/2026-12-14-speech`, commit `83d1209`. Run `python score.py` there to recount the 3,360 matched decisions across 560 requests and inspect the blind assessments. The first 3,168 gate decisions cost about USD 0.60 combined according to the provider receipts. Including the other trials and writer variants, the saved lab calls reported about USD 3.03. Four had no price and the sum excludes separate smoke checks. No full simulation was launched.
