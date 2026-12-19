# Preserve compatible main cognition work

The paired December 16 checks rejected five main cycles after 143 model calls. The game run spent another eight minutes redoing its last cycle during shutdown. The requested fix keeps each accepted decision atomic and handles compatible writes locally.

## Implementation and verification plan

1. Keep each managed run receipt in `ManagedRunSupervisor._commit_receipt`. Change the action lifecycle only for an actual terminal transition. Test concurrent saves, resume, real changes and recovery using the local memory store.
2. Keep the frozen purpose in `guard_needs_record` and in main situational guidance. A run binding can arrive after selection. Require the exact outcome, live authority and unmodified evidence wherever these matter.
3. At `MainCogLoop.publish_output` check concurrent expectation resolutions under the existing commit lock. In `apply_expectation_outcomes(changes, view, work)` keep a compatible direct private resolution and skip its duplicate replacement. Guard the resolution as an input of the accepted cycle. Preserve the appraisal of the original evidence and leave incompatible revisions on the normal fresh-cycle path.
4. Inspect the original proposal and the winning writes in both local archives. Exercise the storage and validation boundaries on disposable data and check durable recovery. No provider or game server is required to reproduce these commit races. Keep a separate live gate for measured gains in future runs.

No new persistent owner, prompt or external effect is required. The main risks are accidentally granting later observations to the original decision, masking a correction and counting a forecast twice. The original source guards, one transaction and post-commit publication remain the boundaries.

## What the archive establishes

The scripts and receipts are in `.runtime/check1216/conflict-repairs/`. The original archives are `check-1216-jesse-spamuel` and `check-1216-jesse-spamuel-minecraft`.

| Conflict | Original evidence | Result at the affected commit boundary |
|---|---|---|
| 26e0addb | Main left 11319 and 11327 pending. Private thought had resolved both, one using a later message. | Kept 11368 and 11379. Updated 11320 and 11326. |
| ef5f35c3 | Main left 11426 pending. Private thought had resolved it. | Kept 11550. Updated 11427, 11481 and 11482. |
| 898ae235 | Main saw a selected action at revision 2. Run completion bound 11636 to a worker. | Accepted the purpose. An independent result guard still rejected the changed action. |
| fc14a34e | Main saw a selected action at revision 1. The worker failed after 11911 was selected. | Accepted the purpose without credit for success. The result guard remained strict. |
| 1dfc434a | Main saw 12017 at revision 3. Publication and acknowledgement repeated its completed state. | Preserved revision 3 and all three receipts. The exact action guard passed. |

The archived text source reproduced both original failures. Both updated replays passed with the original ratings, including a variant where the private resolution arrived after the main write batch opened. Recovery retained all three private decisions. The supervisor replay kept all nine terminal receipts for the three affected game actions.

Across the paired check and two older game archives, replacing 32 redundant terminal writes with dependencies on the preceding receipts kept the accepted transaction sets equal at all 1,255 tested journal boundaries. This comparison checks recovery membership. The direct supervisor replay separately checks revisions and receipt contents.

The 143 observed model calls came from rejected attempts. We have no measured savings from a fresh run yet. Replaying these boundaries does not regenerate the full cycle, measure live throughput or rule out a different conflict later in the same scene.

## Checks

The focused suite passed 122 checks on the local workflow kernels, memory store and cognition rules. A separate application startup and admission test passed using the simulation embedding service, for 123 tests in total. The supervisor test that reads through MCP now supplies the original inspected sources to the memory guard. A cancellation between the rating and commit invalidated the action as expected.

The archive scripts, commands, test logs and static baseline comparison are listed in `.runtime/check1216/conflict-repairs/VERIFICATION.md`. The eleven changed Python files introduced no new Pyright or readability diagnostics relative to the archived source. Existing findings remain. The next live check should count rejected main cycles, their model calls and elapsed time between the stop request and checkpoint separately.
