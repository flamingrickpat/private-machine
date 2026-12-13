# Minecraft evidence, memory, and cleanup

Parent: [Minecraft run guide](minecraft.md).
Related: [Ghost](../ghost.md) and [earlier plan](../work_items/plan.md).

## Three different storage areas

| Area | Owner | Lifetime and purpose |
| --- | --- | --- |
| Managed task directory | Spamuel supervisor | Unique run evidence; retained after terminal state |
| MCP character directory | Minecraft MCP | Persistent notes, waypoints, skills, drafts, frames, and body log |
| Minecraft world directory | Minecraft server | Blocks, player state, and other world data |

The supervisor normally selects `<task_root>/<run_id>`.
For a console instance, the application runtime root is instance-specific.
A run therefore gets a fresh task directory without clearing the previous run.
A caller can override `artifact_path`; reusing that path defeats the default isolation.
Kernel workspaces and journals also use run IDs.

The MCP character directory is different.
Its default is `C:/source/pm/pm-minecraft/agent-data`, unless `MCMCP_AGENT_HOME` overrides it.
A new managed run does not change or clear that directory.
Deleting a task folder does not reset the MCP character or the Minecraft world.

## How results enter Ghost

The Minecraft role writes these artifacts:

- `scratch/observations.md`: observations before and after the action.
- `outbox/report.yaml`: goal, action results, evidence references, and acceptance result.
- `outbox/world.yaml`: structured places, objects, and a body episode.
- `screenshots/`: image files from MCP observations.

The sustained actor also writes `scratch/actor-journal.jsonl`, `scratch/task-card.md`, and `outbox/handoff.md`.
Its report keeps independent completion checks beside the model's candidate.
Read [sustained actor evidence](../subsystems/minecraft-actor.md#completion-evidence).

`workflows.companion.build_app` connects the supervisor terminal callback to [`workflows.memory_consolidation.artifact_consolidation.Consolidator`][].
This callback also handles failed and cancelled runs when evidence exists.
It inventories recognized top-level text artifacts and image directories.
It computes a run-and-evidence key, then proposes memories through a Ghost batch.

The current mapping is:

| Evidence | Accepted memory |
| --- | --- |
| Report summary | Private internal world-event Feature |
| Observation text | Private internal world-event Feature |
| Structured places | WorldPlaceKnoxel |
| Structured objects | WorldObjectKnoxel |
| Body episode and screenshots | BodyEpisodeKnoxel with image evidence |
| `scratch/result.md`, when present | Reportable inner-monologue Feature for reusable experience |

The Minecraft role does not normally produce `scratch/result.md`.
Consolidation is code-driven. It is not an extra LLM reflection or a learned survival policy.
It does not import all files from the MCP character directory.
MCP notes and installed skills do not automatically become Ghost knowledge.

Ghost validates references and durably commits memories with the consolidation receipt.
Repeated consolidation of the same run and evidence reuses that receipt.
Changed evidence produces a different key.
Images remain evidence metadata, not embedding text.
These memories become available to later Ghost readers.
They do not guarantee an immediate chat reply or that cognition retrieves every new record.

A terminal run receipt and a consolidation receipt are separate evidence.
The supervisor currently catches terminal-callback exceptions to preserve the run receipt.
Thus, **completed** alone does not prove that consolidation succeeded.
Check the Ghost consolidation ledger before you archive task evidence.
This missing visible consolidation-failure state is an implementation gap.

## From a request to a result

The companion delegates a task to the body. The initial worker and any repair of its final report also receive the player's original words to resolve ambiguity. A figure of speech can otherwise turn into a second instruction. Later revisions use their own directions. A normal terminal report goes directly to verification. The separate report repair runs when the actor's answer fails validation.

A position check compares the measured feet against the requested point and radius. Feet can be between blocks. An inspection or region boundary still requires whole block coordinates. When a report needs repair, the worker's latest observation remains available even if it made another read afterward. That lets the reviewer distinguish what the worker saw from what it inferred.

## Interrupt and resume a job

Ask the companion to stop and describe its surroundings. PM waits for a position reading after movement settles, or for a stop failure. The first acknowledgement from the task supervisor only records the request. The public answer can use rounded feet or the containing block. A block coordinate rounds down, including on the negative side of an axis. The speech summary identifies the nearest measured blocks. Area-wide counts remain available for planning. A later sighting can differ from an earlier one. Check the sample times in the actor journal before treating them as contradictory.

When the connected body is idle, a player can request a position, inventory or progress report directly. This also covers asking to freeze and report after a job has already ended. Input triage stages one speech action. The assistant reads the body and can inspect the cell exactly one block below the observed body cell. The observation has a five-second deadline and an optional floor inspection has three seconds. A busy command takes priority. If a read fails, the assistant should explain the gap in character. No worker starts or resumes for the report.

An active job still receives controls through self-management. Stopping waits for the real command to settle. The observation after that stop can differ from the final movement response, especially during a jump. Nearby sand only establishes the block underfoot if the cell matches. For recent actions, the report can include server returns from the latest eligible task for this player in the same scope. A refused attempt alone establishes neither physical contact nor a broken block. The claim reviewer sees separate citation labels for the measurements.

A reminder can keep an unanswered stop or status report alive. Triage must see the earlier request and classify the new turn as a reminder of that same request. The host checks the live exchange and action again before accepting the link. One utterance resolves both exchanges, including a reminder received while the assistant is composing. A different intervening instruction from the same player in the same scope breaks that link. Unknown input still holds publication. Other Critical instructions still require reconsideration.

A final result can overtake an unsent start acknowledgement. A stale report awaiting reconsideration cannot lend its task receipt to a fresh conversation. These decisions affect speech. World actions and their receipts survive.

A player redirecting a paused job can add new directions when asking to resume. PM records those directions before the worker takes its first step in the new execution epoch. A delayed request from a previous epoch cannot resume it again. A passive observation available when a body job starts, changes direction or resumes cannot, on its own, authorize another body job. The supervisor stores the latest record ID at each such boundary while retaining the original action as the cause of the run. Even a failed placement can follow a successful pickup.

During a checkpoint, new jobs, resumptions, answers to parked jobs and instruction revisions are closed. Already admitted workers can finish. You can still inspect or stop them. Thawing the same process reopens admission and lets a parked worker consume any revision accepted just before the save. Cold startup never automatically resumes that work. A checkpoint therefore does not guarantee that the world freezes on the exact tick of the save request.

## Cleanup policy

Normal runs do not automatically archive or delete their task folders.
Retain failed and cancelled evidence for inspection.
Archive a successful task only after its durable consolidation receipt exists.
Do not delete task evidence while its worker or consolidation is active.
The first delivery deliberately excludes automatic permanent deletion.

Do not erase the persistent MCP character directory between ordinary runs.
It contains durable waypoints, notes, and installed skills as well as temporary files.
A blanket reset would destroy useful character state.
For independent experiments, configure a separate `MCMCP_AGENT_HOME` before starting a separate MCP process.
That isolates character files; it does not isolate the world or serialize multiple body connections.

The MCP exposes `/test/reset` only in test mode.
That reset removes memory files and drafts, preserves installed skills, and clears selected in-memory test state.
It does not reset the world or clear every frame and log.
It is not a production per-workflow reset API.

## What the original plan required

At commit `6415dd0`, `docs/plan/workflows.md` required terminal evidence consolidation, validated Ghost commits, and reusable experience.
It required archival only after durable memory storage succeeded.
It required failures to preserve evidence and repeated consolidation to avoid duplicate memories.
It explicitly excluded automatic permanent deletion from the first delivery.
W8 delivered a bounded Minecraft body check, not sustained house-building.

That plan does not specify an implemented per-run MCP process or character-directory reset protocol.
The current architecture satisfies task-directory isolation, but not per-run isolation of MCP-owned files.
A future multi-action workflow needs verified goal postconditions, repeated instruction and cancellation boundaries, and bounded action batches.
If it writes temporary MCP files, it also needs a run-scoped staging area and an explicit import receipt before cleanup.
Persistent character memory and run scratch must have separate ownership.
These are proposed next steps, not current automatic behavior.
