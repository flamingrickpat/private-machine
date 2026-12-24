# Focused speech and independent activity

Rick asked for this change on Delta before the longer simulation. Scope includes a real supervised solo Minecraft run.

## Contract

The December 20 Spamuel Story call b81fc36f used 41,458 tokens for a plant joke. About 71% of its text came from interleaved background. The writer also saw raw thought 11456 despite its withholding decision. December 17 call 739e1db4 coupled a social reply to leaving a door unplaced.

1. Intake currently offers a second path through interaction. Route every accepted exchange to main cognition. Triage assigns effort. Preserve freshness, stop and task ownership checks.
2. The decision stage compares distinct options with private arguments. Carry one winning ActionPlan through review. A compatible body assignment can run beside speech. Only a verified outcome establishes a change.
3. Keep the full PublicContext for provenance and review. A shared selection in workflows/public_speech/writer_context.py supplies both writers with the purpose, relevant facts and permitted personal evidence. Story preserves attributed speech in assistant turns. Assistant keeps the two synthetic context calls. Neither needs the full shard or lifetime cover.
4. Limit ordinary agent requests to 65,536 tokens including output, within smaller configured limits. Keep native pm-coder sessions independent.
5. Test the actual messages, including retries, on the local model. Check the real embedding endpoint, fresh world and gameplay logs. Monitor the simulation for stalls and failures. Preserve run evidence in ignored storage.

The change can trade latency and recall for focus. Compare direct requests for detail with casual conversation. Check that withholding survives all writer inputs. Review options and world effects separately.

## What the real checks established

The local evidence directory is `.runtime/delta-1224/`. All runs used synthetic Spamuel. Rick still needs to judge Emmy's voice.

- Qwen replayed the saved plant request. The Story text fell from 182,309 characters to 11,737. The answer stayed on the plant but stretched the joke. See `plant2.log`. This is a text size comparison. The old 41,458 token count was measured by the server.
- A direct question inserted into the saved exchange elicited a private refusal. The withheld thought was absent from the writer input. See `self2.log`. A separate Assistant replay with saved bed evidence recognized an earlier sleep and a current location. It still added an unsupported claim about staying still. See `sleep6.log`.
- `.runtime/main-selection/group-max-live.log` records a replay of the actual overlap receipts. The combined Significant group got three options. One delivered reply resolved both pending inputs. The earlier test expected the category of one input. The mixed group must use the highest category.
- `probe.log` covers the 1,024-dimensional text and image encoder. `services2.log` records a real Fabric and MCP service check. The installed FastMCP client can return a typed result. PM now reads the structured wire payload.
- PM 1.4.0 resolves pm-coder 0.11.3 at bac53cb and pm-workflows 0.8.2 at 301f60b. The configured Pyright project and strict MkDocs build passed. A broader Pyright sweep still reports legacy errors in six files outside the configured check.

## Solo Minecraft

Run `delta1224-jesse-spamuel-minecraft` started on 24 December with the source at e662129b. The observer writes `watch-status.json`, `watch-history.jsonl` and `watch-alerts.jsonl` every minute or on an alert change. It never repeats a game action or restarts a worker.

In the first attempt, #11243 was deferred when the entity context changed. The provisional wait #11246 was wrong. Main cognition reconsidered the invitation, and #11299 started the archive job. The actor journal for 51cee732 records a crafting table placed at (-3, 68, 8) and subsequent mining. Failed attempts and tool diagnostics remain in the journal and process log.

The follow-up fix bases the quiet interval on dispatches actually released by the host. An explicit Sleep still wins. The first decision repeatedly confused silent work with parallel work. The revised instruction passed three local samples of that frozen request with three options each. See `redecision.log`. A running participant keeps the source captured at the start of its attempt.

The third phone message overtook #11428 while the previous choice was under review. The first published reply, #11530, reached Jesse about 14 minutes after the opening invitation. The two Story calls used 4,394 and 4,417 input tokens. The short response referred to Jesse’s croissant. The exact text was in the completed note job’s archive file. Its existence does not establish a physical archive in Minecraft.

PM 1.4.1 gives the solo actor a 90-minute story gap after two consecutive texts. A normal gap is 30 minutes. Reactions can still travel during either interval. The same saved controller state now schedules 09:30 instead of 08:30. See `schedule.log`. The final scoped run passed 331 checks in `focus9.log`. Some older integration checks still emit SQLite and transport resource warnings.

The worker completed the first room at (-6, 68, 6). Receipt #11587 describes a 5 × 5 shell with three courses of stone, an open north doorway and no roof. Screenshot `screenshots/call-00129-0.png` in managed task 51cee732 shows the opening during construction.

Both jobs finished before the coordinated checkpoint. Fabric saved all dimensions. Attempt 2 loaded the same world with 055b168b. A separate read of all 48 perimeter cells found 35 cobblestone, 11 mossy cobblestone and two air cells in the doorway. See `archive-post-resume.json` and `archive-inspection.log`. A restart does not need to repeat the build.

The next delivered reply #11642 used 2,603 Story input tokens. It stayed with Jesse's bakery story. It still copied the phrase “receipt candidate” from the selected purpose. Spamuel had joked about receipts in earlier dialogue. A smaller prompt alone does not settle the voice question.

After a wait, #11643 prompted a new decision without another text from Jesse. Spamuel chose to finish the roof in #11677. Task 433605c9 crafted planks and filled the top of the room. A separate read of all 25 cells at Y=71 found oak planks across the entire roof. See `archive-roof.json`.
