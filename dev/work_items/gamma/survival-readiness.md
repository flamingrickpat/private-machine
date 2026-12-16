# Survival simulation readiness

The source incident is the stopped synthetic run `mc-1214-jesse-spamuel-minecraft`.
The original evidence remains in place. Local checks below use
`.runtime/starter1214/` unless stated otherwise. No week-long session ran.

## What changed

1. A waiting scenery observation can no longer hide a new danger. Health,
   oxygen and food cross independent warning and critical thresholds.
   A death counter can establish death even if the player already respawned.
   Worsening conditions interrupt a deliberate wait. Recovery records stay
   quiet. The poller shares the command lock and never orders an escape.
2. The ridge actions never reached the old report. The omitted returns were
   earlier mining actions. Movement receipts now separate actual feet from
   targets, and a saved waypoint records its location and the worker's label.
   The writer and reviewer both receive the evidence. A question about the
   current job no longer borrows an unrelated earlier build.
3. Before staging and publishing an ordinary reply, check whether another
   answer to a later input has reached the same partner. Reselect with that
   answer visible. A distinct question can still receive a reply.
4. Both fresh worlds use village seed `8860404904505513277` from
   [SeedMapView](https://seedmapview.com/best-seeds/1-19-village-seeds/).
   Default Minecraft spawn spread put a player on leaves in two probes.
   Set a radius of one around `(-5, 68, 9)` before anyone joins a new world.
5. The weekly template in `test_data/simulation/week-v1` uses the corrected
   six opening scenes and keeps the remaining eight. The local launcher
   reads this version, verifies its cast against the solo scenario and
   checks the effective participant image setting. It now records vanilla
   food, saturation and air, and the weekly report uses the running review
   policy. The three-day template and historical runs retain their own clocks.

There was also a narrow review disagreement. If one reader cites a prior
job record and the other marks the same passage unsupported in a measured
job report, request a factual rewrite. This exception does not apply to
a conversation citation, a cited picture, a slip or an authorized bluff.

## Directed evidence

| Question | Result | Local evidence |
| --- | --- | --- |
| Can danger reach PM while an ordinary record waits? | In a disposable glass tank, the first record stayed unacknowledged throughout. Food, air and health each escalated twice. The counter then established death and respawn in one sample. | `133507/tank.json`, `tank3.log` |
| Does the final clock limiter preserve those events? | At 5×, the same seven alerts arrived once each. Oxygen crossed the low and critical thresholds after 76 and 116 wall seconds. Respawn was visible by second 252. The original observation still awaited acknowledgment. | `134136/tank.json`, `finalbody.log` |
| Does the old ridge story reach both prompts? | The prior visit, return and marker at calls 67, 69 and 70 survived. So did the later walk, inspection and failed mining attempt at calls 6 to 8. | `../mc1214/history-replay/14/` |
| Would the existing reviewer change its decision? | Reusing all 62 stored readings changed only draft 32. With corrected evidence, fresh Qwen4 35B reads rejected the false ridge retraction and the claim of new gravel placement. Both factual controls passed. One primary reading still gave the older position too much weight. | `replay.log`, `review-133602/`, `re-evaluate2/` |
| Do delayed answers repeat? | Only actions 11637 and 11896 of 11 ordinary selections needed refreshing. Qwen returned no variants in both matched replays. | `../mc1214/later-answers.json`, `../mc1214/reselection-133555/` |
| Is the spawn usable? | All nine blocks had grass beneath them. Both players spawned at Y 68. The solo probe saw oak and hay within five blocks, wheat and water within sixteen. The real observation service passed three fresh images byte for byte and returned none on text-only requests. | `multipatch.log`, `pictures.log`, `133857/spawn.png` |
| Does resume override an existing world? | A copy of the solo world retained its seed and starting area when launched with different defaults. No spawn commands were issued. | `resume.log` |
| Is the weekly setup fresh? | The dry run reached ready state before scene one, with 11,202 canon records, no overlays, one player, Jesse by phone, 5× story time, Qwen4 35B on OpenRouter and images enabled. | `preflight.log` |

Babymode 0.7.0 had nutrition and sleepiness off, vanilla regeneration on
and tenfold underwater breathing time. An in-flight command can delay a
probe. The longest archived actor command lasted about 20 seconds. An
alert establishes that evidence arrived, without establishing how quickly
the companion will respond or whether it will survive.

The focused suite passed 194 checks. A separate legacy kernel test uses
the removed `MainCogLoop(tools_factory=...)` argument on this branch and
on the starting revision. Another legacy kernel test waited for an offline
embedding endpoint and was stopped. For the changed Python files, comparing
diagnostics with `957c7be6` found no new messages. Ruff went from 40 to
34 and Pyright from 104 to 75. See `finaltests.log`, `*-kernel.log`,
`ruff*.log` and `types*.log`.

The strict MkDocs build passed. Local links and anchors resolved on the
index and all four changed pages. No interactive debugger session ran.
The disposable servers and their clients were closed.
