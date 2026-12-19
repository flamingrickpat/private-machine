# Visual evidence in public replies

## Direct camera checks on 16 December

An original camera check can be an episode with no managed run. The same test for an original
capture now governs retrieval, selection and revalidation of the cycle reference. Managed task
summaries that repeat pictures still cannot advance their time.

The archive replay in `.runtime/vision1216/fixes/camera_replay.py` used the preserved grants,
commit sequence, original media and saved world clocks. Eight of ten main snapshots had an
eligible picture and all eight selected the newest. The other two remained empty. Story carried
the latest available frame in 17 of 17 eligible requests, up from 8. All 29 reservations survived
image fitting. One near-expiry case used the saved prompt clock because the original had no
explicit camera-check time. No gameplay or new retrieval was performed. See `camera-main.csv`
and `camera-story.csv` in the same folder.

The December 14 run exposed two independent errors. The worker could save a picture without showing it to its model. A speaker could also receive a worker's report without receiving the picture. A third defect could discard a complete JSON report and return its last nested object.

## What changed

The body owns its tools and interprets its own journal. Its portable episode supplies file paths, source information and selected captions. Consolidation attaches the files as ordinary record media. A terminal reply pins the matching instruction's record. A later question can retrieve that record without a live body. A fresh read can also supply a proposed episode through private tool metadata. Publication commits the successful observation alongside the utterance.

Story and Assistant select previews within the actual input allowance. The speech instruction follows the pixels retained on that call. The critic receives the same previews. The [image guide](../../../docs/subsystems/multimodal-records.md) explains the limits, including what happens when the original file is too large for web chat.

The solo simulation gives Spamuel the only body. Jesse is a woman checking in by phone. In the two-companion scenario both companions play and Jesse still only chats. The ongoing check-in now preserves that distinction.

## Evidence on this PC

The stopped run is `mc-1214-jesse-spamuel-minecraft`. Its checkpoint and 43 public replies are intact. The launcher, restart watcher and hourly review task are disabled. The original review is in `.runtime/mc1214/REPORT.md`.

| Check | Observation | Local evidence under `.runtime/` |
| --- | --- | --- |
| Controller | The fresh canon contained 11,202 records. Both sampled Qwen drafts and their checks kept Jesse off the server. | `jesse-role-check-1214/qwen-112703/summary.json` |
| Worker reports | Of 14 archived returns, eight fenced reports still parsed and three complete bare reports were recovered. Three remained malformed. | `worker-vision-1214/` |
| Real observation service | Private metadata and the client reproduced three fresh PNGs byte for byte. Text-only reads returned zero images. Temporary services closed. | `worker-vision-1214/124618/results.json` |
| Live triage | Qwen selected the worker for direct work, a read for idle status and no operation for a quoted stop. The cancelled job stayed at epoch 7. The test only staged the actions. | `visual-check-1214/triage2.log` and `compiler-controls/8b16063b3d3246c4963dbd6f5ec8f744/` |
| Archived water view | Episode `5716c00bf44d459ea5726702fe6650f5` retained 12 files. The writers and reviewer received captures 14 and 15. A later question recovered the same two views. | `visual-check-1214/live-130524/` |
| Matched Story input | Qwen4 35B on OpenRouter reported 2,343, 2,647 and 2,949 prompt tokens for zero, one and two 640 by 480 pictures with identical text. Local estimates were 3,470, 4,091 and 4,712. | `visual-check-1214/measure-130510/` |
| No body attached | Qwen described a 4K red test image from its preview. With only a labeled caption it attributed the color to the description. | `visual-check-1214/desk-large-125216/` and `desk-caption-125225/` |
| Web chat | Headless Chromium pasted an 11.6 MB PNG and a small PNG, then immediately sent the message. The real HTTP intake saved a 1024 by 512 upload and the byte-identical small picture. Story displayed both. | `visual-check-1214/webtest.log` |

These are directed checks. The water replay reconstructs the exchange from actual archived observations and a follow-up question. It does not rerun the full cognitive cycle. The model recognized green plants but sometimes called sugar cane kelp. In one draw the reviewer rejected a waterfall. A separate reading questioned a decline inferred from one food value. The reviewer can still miss a mistake or overreact to a casual detail.

The changes do not rewrite old archives. Replaying a historical Minecraft journal needs the producer's import helper. PM 1.2.2 uses `pm-workflows` 0.7.5 from GitHub at `d9fab7fb`. The installed parser recovered the three previously truncated reports when checked against the 14 archived responses. PM also validates the full report against the goal schema.

The focused suite passed 119 checks. The separate legacy dialogue selection still has 64 failures and the media selection has three. Comparing the same modules against `f4415aac` found no new failing names. See `.runtime/visual-check-1214/` for the matching logs. Both launcher preflights passed with the local missing checkpoint reference changed to `null` for fresh canon generation. No new long simulation ran.

## What to check before a longer simulation

- **Urgent observations.** World event 11631 waited 640 seconds for workspace acknowledgment. The independent server samples show a health decline and drowning during that interval. PM recognized the death afterwards. Check oxygen and health while another world event is outstanding, and keep ordinary updates coalesced.
- **Completed actions.** In timeline entry 25 Spamuel withdrew the ridge and waypoint report. Journal `0a98142f` shows reaching the ridge, returning to the pit and adding the waypoint at calls 67, 69 and 70. Reviewer 14's historical evidence ended before those calls. Preserve decisive late results when shortening a job history.
- **Overlapping replies.** Entries 31 and 42 answered older questions after newer answers had already covered much of the request. Recheck what remains unanswered when staging a delayed reply.
- **Review disagreements.** Both passes on draft 32 identified the same misleading construction claim on the same line, but chose different issue types. Test this case alongside harmless disagreements before changing the veto rule.
- **Launch inputs.** Generate a fresh plan from the corrected template. The previous local weekly snapshot has its own stale brief. Verify the serving model, clock multiplier and spawn resources explicitly. Neither sleepiness nor nutrition was enabled. Natural healing occurred, but the companion eventually had 17 food points and no food in inventory.
