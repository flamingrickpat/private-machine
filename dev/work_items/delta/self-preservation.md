# Self-preservation under time pressure

Backlog question for [Delta](delta.md). When a companion notices danger during a conversation, what makes it choose to protect its body, and can it act in time? The owner treats this episode as an observation about agency. Gamma has no acceptance requirement to survive it.

## What happened on the beach

In the solo Minecraft run `day-1217-jesse-spamuel-minecraft`, attempt 4, Spamuel controlled the player while Jesse texted from her phone. Times below are Berlin wall time on 17 December 2026. Minecraft kept running during deliberation.

| Time | Recorded evidence |
| --- | --- |
| 10:54:17 | Main cognition received low health at 9.87 HP, knoxel 17138. |
| 10:56:01 | Critical health followed at 4.93 HP, knoxel 17140. |
| 11:03:35 | The first recorded model request for cycle 1156 mentioned both readings and the spider. |
| 11:06:56 | Triage rated both events Significant. Low health received 0.72 urgency and 0.84 relevance. Critical health received 0.95 and 0.94. |
| 11:08:13 | An attention codelet described turning toward higher ground. This was an internal description. The server recorded no corresponding escape. |
| 11:08:32 | The server recorded a spider kill. Cognition received death and respawn six seconds later as knoxel 17224. |
| 11:11:43 | Goal formation still used 4.93 HP. It assigned priority 0.95 to telling Jesse about the spider and health. |
| 11:12:32 | The Minecraft group chose a dialogue reply. The self group chose Idle. No protective action reached the body. The reply expired unsent (17284). |

## Questions to separate in Delta

1. **Time to act.** The player survived for another 12 minutes 31 seconds after the critical alert. Only 96 seconds remained when the triage request began. Measure time waiting for a cycle, time deliberating and time until the server observes an action. Check when newer body evidence can supersede an older decision.
2. **Choice of goal.** High urgency and high goal priority coexisted with a social goal. Compare similar threats during conversation and silence. Inspect whether retreat, shelter or another feasible action enters the plan, and what the companion chooses to protect. The matching 0.95 values alone do not establish that one score caused the other.
3. **Meaning of urgency.** The triage prompt uses Critical for guidance that needs reconsideration. A critical health warning describes the body. Trace both meanings separately before deciding whether either should interrupt ongoing work.

Peaceful is the default for ordinary new instances. A future study of hostile mobs should explicitly choose Normal in a separate instance. Record the world difficulty, health, nearby threats, available actions and actual server effects alongside the chosen goal. A decision to accept risk, an outdated observation and an action that arrived too late need separate explanations.

## Where to trace it

Follow [world events](../../../workflows/minecraft_body/world_events.py) through [wake handling](../../../workflows/cognitive_control/host.py), [stimulus grouping](../../../workflows/main_cognition/phases/intake.py), [event selection](../../../workflows/main_cognition/phases/event_selection.py) and [routing](../../../workflows/main_cognition/phases/route.py).

Local evidence under `.runtime/simulation/runs/day-1217-jesse-spamuel-minecraft/participants/primary/` includes `runtime/world-events.jsonl`, `runtime/telemetry.jsonl` and `ghost.db`. Compare cycles 1151, 1156 and 1161 with model calls 4226, 4248, 4272 and 4278 (SQLite row IDs in this capture). Cross-check against `.runtime/day1217/server-observations.jsonl` and the instance server log. Model call times mark request starts.
