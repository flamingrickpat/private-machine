# K026. Overlapping messages and Minecraft speech

The 13 December 2026 run at `e68547d7` lasted 3 hours 22 minutes. All data was synthetic. Local evidence lives in `.runtime/shards1213b/`. Open `audit/index.html` to filter drafts, votes and readings. Keep private model profiles and run directories local.

## What stopped the session

Interaction took a snapshot at 22:41:01 UTC. Another input reached intake while the frozen environment was being built. At 22:41:08 the publication check raised `ReplySuperseded`. The selection had no ID yet, so the interaction host propagated the interruption as a module failure. The later HTTP 400 and cleanup report describe the same shutdown.

In `35eee909`, the interaction host returns affected envelopes to its own mailbox for triage and grouping. It also handles a partner message already classified by the time the frozen view is checked. Intake does not run twice. Other store failures before selection still propagate. Messages arriving outside a batch can still take separate turns.

The regression reproduced the original stack. It now covers both triage timings. A live Qwen4 probe inserted a second message asking for a pirate name during an umbrella naming request. Both input IDs reached one selection and one answer. A different probe initially assumed the follow-up would be ordinary. Triage classified the withdrawal of the umbrella option as critical. The full check allowed main cognition to reconsider and produced one answer choosing the orange poncho. See `audit/ordinary.log`, `audit/collision.log` and `audit/correction.log`. These exercises used real intake, triage and dialogue in a controlled sequence.

## How often did the reviewer help?

Three independent readers received shuffled, overlapping subsets. Each draft received two votes. The packets included the request, draft, dated evidence and a server sample before review. No gate decisions or publication results were given. The readers agreed on the intervention boundary 76 times. A fourth reader assessed 13 contested or uncertain cases. Two material votes put 40 drafts over the boundary. One case remained uncertain.

Checking tool returns after unblinding changed three ratings. Draft 38 claimed an open west entrance despite inspections showing planks. Draft 61 described a closed door from inside. The worker had closed it, patched the roof, and the player was inside. Draft 71 described obtaining beef. The worker confirmed the hits and inventory gain. The latter two retain minor imprecision. See `audit/scoring.csv` and `audit/adjudicated.jsonl`.

| Review path | Material | Acceptable including minor slips |
|---|---:|---:|
| Passed the first reading | 20 | 39 |
| Flagged once, unconfirmed | 12 | 7 |
| Flagged twice on the same line | 7 | 3 |
| Unfinished | 0 | 1 |

Of the 67 messages Jesse received, 25 were rated material, 29 minor and 13 OK. The two original readers independently flagged 20 of the delivered messages as material. A material problem changes the partner’s understanding of the answer, completed action or world. These are judgments from one conversation.

No confirmed draft was delivered unchanged. Only five of the ten have a recorded block decision. A missed publication can also be an interruption. In draft 34 the reviewers objected to holding planks while the readers identified a false report of cows inside the shelter. Draft 23 invented a successful placement. Draft 24 corrected it. In draft 89 both readings saw water and the second called it a slip. The actual question depended on being out of the water. Samples through publication and the saved region show water in the player's cell and grass one block east.

The next review change should compare the exact requested fact with the freshest applicable observation or tool return, then determine whether the discrepancy changes the answer. Preserve latitude for ordinary slips, jokes, plans and intentional deception.

## Repetition and status history

Eight consecutive words from earlier replies recurred in 14 of 67 deliveries compared with 1 of 78 in the previous session. Of 61 matching windows, 60 were already in assistant-role history. None appeared in the two labeled shard sections. The two runs had different conversations. See `audit/phrasing/summary.json` and `audit/phrasing/phrases.csv`.

Matched OpenRouter Qwen4 replays held the earlier conversation and seed fixed within each case. Each condition got one fresh draw. The shorter-history diagnostic removed older matching Spamuel messages and preserved Jesse's messages.

| Writer condition | Replies with eight-word reuse |
|---|---:|
| Unmodified | 12 of 65 |
| Additional thought block removed | 11 of 65 |
| Extra instruction about fresh wording and evidence | 16 of 65 |
| Keep the latest three matching Spamuel turns | 8 of 61 against 11 of 61 matched controls |

Six shortened pairs used different providers. The 256 calls together reported about $0.40. Overlap includes intentional callbacks and does not measure recall, quality or downstream effects. Keep the thought window, dialogue access and prompts intact. Reproducers live under `audit/compare_*.py` and `audit/overlapstats.py`. The comparison scripts can issue paid requests.

Status memory 11592 copied eight instructions into 44 later writer prompts. Replaying the original managed receipt with `be9221d1` reduced the summary from 4,515 to 365 characters while retaining the revision, time and body reading. The worker keeps all amendments. Existing memories were left intact. The status change has not been tested in a new sustained Minecraft session.

## Verification and next runs

82 focused checks passed across interaction, early triage, publication dependencies, steward, self-management, retrieval and context. The self-management test uses the routing fields of its original deleted capture. Interaction and its test passed the targeted type check. The steward files still have pre-existing static diagnostics. Chromium verified the local audit filters, links, evidence expansion, search and widths at 400 and 1366 pixels.

Two local templates under `week/` extend the existing three-day text and Minecraft scenarios to seven simulated days with two scenes per day and a 5× clock. The extra scenes cover fresh observations, correction, thought disclosure, stopping and delayed recall. Both reached ready state using the 11,202-record synthetic canon, without overlays. Neither long run started.
