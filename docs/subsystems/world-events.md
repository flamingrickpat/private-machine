# World observations and body warnings

## Summary

The Minecraft body can lose air or health while the companion is talking,
waiting for inference or already working. A slower observation about scenery
can still be waiting for its turn in cognition. The same read checks the
body independently so a pending observation cannot hide a new danger.
The observer supplies evidence. Cognition chooses whether to act.

Parent: [cooperative survival](cooperative-survival.md).
Owner: [`workflows.minecraft_body.world_events.WorldEvents`][].
Assembly: [`workflows.companion.build_app`][].
Transport: [`workflows.minecraft_body.mcp_client.MinecraftTransport`][].

## Activation and exact inputs

Real cognition enables the module by default.
Dummy cognition does not enable it.
`build_app` accepts `world_poll_seconds=120.0` and `world_quiet_seconds=120.0`, both measured in seconds.
`world_poll_seconds=None` disables both routine observations and body warnings.
A poll period must be positive and a silence interval cannot be negative.
The module samples every five application-clock seconds, or sooner if the
ordinary poll period is shorter. In simulation the Minecraft server keeps
wall time. Extra vitals reads wait at least four real seconds after the
last request so accelerated simulation time cannot flood the server.
The ordinary poll deadline still wins when due. A paused simulation clock
pauses sampling.

The endpoint is `minecraft.mcp_url` in the model configuration.
Without a `minecraft` section, the module does not start.
Each poll calls only `minecraft_observe` with `include_image=false`.
The read shares the endpoint's command lock with actor calls.
It never claims the body's mutation lease.
A command in flight or an unavailable body can delay the next reading.
The poll interval does not guarantee a response or an automatic rescue.

[`workflows.minecraft_body.world_events.world_conditions`][] selects position, inventory, vitals, body life, nearby blocks, and coarse world time.
Game time uses 6,000-tick day phases.
Camera rotation and individual time ticks do not create another cycle.
The full original observation remains in the record's evidence metadata.
No image interpretation occurs.

## When a warning reaches cognition

[`workflows.minecraft_body.world_events.Vitals.observe`][] checks every successful
sample. The first low reading and any escalation raise a warning. A reading
must reach the recovery threshold before the same warning can fire again.

| Measured quantity | Low | Critical | Recovered |
|---|---|---|---|
| Health | At most half of maximum | At most one quarter | At least 60% |
| Oxygen, out of 20 | 10 or less | 5 or less | 18 or more |
| Food, out of 20 | 17 or less | 6 or less | 18 or more |

Oxygen measures the player's air supply. The water flag only describes
the feet. A death can be observed directly or through an increase in the
same body's death counter, even when the next sample already shows a living
player. A new body session starts its own counter history.

One sample produces at most one event. The bus flag `vitals_alert` lets
[cognitive control](inference-wait.md) end a deliberate wait for a new
danger or death. A recovery alone records fresh evidence and leaves the
wait intact. The observation stays in the Minecraft workflow group and
creates no request for a public reply.

## Commit and publication

A user input resets the module's local silence clock on delivery, including during a queued read.
Startup also starts a fresh silence clock.
Stopped time does not count as observed activity.
The first ordinary silent poll establishes a baseline if no event exists yet.
Later ordinary polls emit only when selected conditions change.
After a baseline exists, active game work permits change observations during conversation too.
The record's `user_silent` field reports the silence clock at delivery.
`requested_at` records the request start and `executed_at` records the response time.

The memory store commits a `WorldEvent` record before publication on `minecraft.world`.
Its metadata contains `origin=minecraft.world`, `executed_at`, full `evidence`, `previous_conditions`, and `correlation_id`.
`self_origin=true` distinguishes this source from a user instruction.
The record remains an observed event rather than user speech or a private thought.

One ordinary record can await acceptance. A new body transition passes it
without displacing it. A `gwt.updated` event clears each pending record
whose ID belongs to that accepted workspace. After a rejected cycle the
observer checks the latest body state again. A rejection of an older warning
cannot revive it after a more recent transition.

## Remembering a managed task once

A task can report progress while cognition is still deciding what to do.
If a new partner message interrupts the cycle, the companion must reconsider
the report without experiencing the same progress twice.

The managed-run supervisor assigns each event an `event_id` before delivery.
[`workflows.main_cognition.host.MainCogLoop.prepare_input`][] uses that identity
to commit one `WorldEvent` for the event or question. Its source is the
supervisor receipt, so it survives a restart even if the interrupted cycle
never commits. A replay may have a different bus ID and delivery time.
The host reuses the first record and its original time, and includes the
record once if both deliveries arrive in the same batch.

For a task event, follow `metadata.evidence.event_id` back to the managed
run's control file. A later milestone with identical wording has its own ID.
Local status checks without a supervisor ID use the bus envelope identity,
so two independent requests can both report the same position.

## Answering while the body moves

The companion can answer a question before main cognition has appraised its latest experiences.
The accepted workspace still provides the last appraisal. Current measurements and delivered words establish what happened since then.
A message establishes who spoke. A thought establishes what occurred to the companion. Either can contain a mistake.

1. [Ordinary interaction][workflows.interaction.host.Interaction.prepare_input] freezes the world clock, body state, authorized task reports and committed sources for a new choice. It can show one camera preview with a longest edge of 384 pixels.
2. [Reply preparation][workflows.public_speech.public_dialogue.PublicDialogue.freeze_reply] restores that grant. Story, the assistant and review can fit different amounts of history. A new picture or thought waits for the next choice. A main action arriving later starts a fresh execution with its original motivation.
3. [Visual selection][pm.memory.observations.plan_observations] dates every picture. For five world minutes the latest eligible frame can serve as the current view. An observed change of viewpoint, session or connection retires it earlier. Older pictures remain available for historical questions. A still cannot establish motion.
4. Review sees the pictures displayed to the writer. An explicit tool result can add evidence to the same operation. Partner input, critical reconsideration, changed permissions and a new body life can still stop publication.

A body worker receives its original context at session start. At the next local tool response [the actor adapter][workflows.minecraft.continuation.ActorUpdates] can add recent dialogue and private thoughts that the worker has yet to see.
Each update carries at most four items and 512 tokens. Previous updates remain in the session history.
These lines grant no permission to change a task. They stay separate from the server result and the actor journal.

## State, cancellation, and failures

The module owns the sampling deadlines, warning state, last selected conditions,
pending deliveries and local silence clock.
Those values are local process state.
Accepted observations, cognition choices, and run receipts belong to their existing durable owners.
Restart does not replay a poll or fabricate stopped-time activity.

The local `world-events.jsonl` journal records committed events and unavailable reads under the runtime root.
Look for `vitals_alerts` and `vitals_recoveries` in the journal and the record metadata.
Transport failures retain their error without producing a world fact.
The next timer poll can retry the read.
An unsuccessful structured response follows the same path.
Logic errors still stop the application.

Shutdown cancels a queued command-lock wait.
A response that arrives after module shutdown cannot enter memory.
An already dispatched read can finish within its transport deadline.
Actor effects remain governed by their own cancellation and uncertain-outcome rules.

## Inspect a real run

1. Open `world-events.jsonl` under the selected runtime root.
2. Read the committed memory record named by `knoxel_id`.
3. Follow that ID into the accepted workspace and its action records.
4. Follow any dispatch into the managed-run receipt and original actor journal.
5. Read current inventory or exact world cells before claiming useful progress.
