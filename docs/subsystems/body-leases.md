# Minecraft body leases and epochs

## Summary

A body lease gives one PM task control of a Minecraft avatar.
An epoch is the number that the Minecraft MCP server assigns to that lease.
The server rejects commands from old leases before they can change the world.

Parent: [body recovery](body-recovery.md).
Related: [Minecraft actor controls](minecraft-actor-controls.md) and [durable projects](minecraft-tasks.md).

## Local ownership

[`workflows.minecraft_body.lease.BodyLeases`][] keys ownership by the normalized MCP URL.
It removes a trailing slash and normalizes `localhost` and `::1` to `127.0.0.1`.
The request's `body_id` remains a label.
Use one configured endpoint per avatar.

PM keeps the reservations, paused owners, and command locks in memory.
The legacy `minecraft.lease_directory` setting has no effect.
Use one PM process per avatar.
A second owner receives `BodyBusy` immediately.
The managed worker records that contention in the task receipt and publishes the reason.
[Singleton admission](managed-singletons.md) prevents overlapping starts within one supervisor before actor execution.
A queued command checks cancellation while it waits.

## Server ownership

The owning repository is `C:/source/pm/pm-minecraft`.
`mcmcp.body_fence.BodyFence` retains `body-epoch.json` in the configured character directory.
`mcmcp.server.CommandGate` orders claims against active commands.
The standard body tools keep their existing argument and result schemas.
Three transport tools add the fencing boundary:

| Tool | Inputs and behavior |
| --- | --- |
| `minecraft_body_claim` | Takes `owner` and `session`. Waits for the old command, then allocates and returns the next epoch. |
| `minecraft_body_call` | Token fields, original `tool`, and `arguments`; validates token and original tool arguments before dispatch |
| `minecraft_body_release` | Token fields; waits for cleanup and retains an inactive high-water epoch |

A claim with the current active owner and session returns the same token.
Legacy callers can also supply an explicit epoch.
Each fenced command must present the exact active token.
Direct read tools remain available.
Direct mutations without the active token fail while an owner holds the body.
Horizon scans require ownership because they rotate the camera.
The actor's model does not receive these transport tools in its schema list.

The server cannot release an in-flight command merely because its HTTP client exited.
The command thread retains the gate until its runtime call finishes.
The next claim waits at that gate before its fresh observation.
Concurrent `minecraft_stop` validates the same token and stops the current epoch's command.
This control path can complete while normal dispatch remains busy.

## Restart and deployment

MCP startup retains the last epoch and invalidates the old token.
If PM restarts, its first body task requests a new epoch and observes the body before it acts.
The server waits for any old command to finish before it grants that lease.
PM discards paused reservations at process exit.
[Explicit task resume](body-recovery.md) reads the retained action journal and reconciles uncertain effects.
An old token can still fail during a task if the body restarts.
PM reports the lease loss on that task and leaves earlier world effects in the journal for review.

The live transport remains `http://127.0.0.1:6767/mcp`.
The body HTTP service remains on port 6768 and the viewer remains on port 6769.
Run pm-minecraft 0.4.4 or newer with this version of PM.
[`workflows.minecraft_body.mcp_client.MinecraftTransport`][] requests the lease and attaches its token to each fenced command.
The root dependency lock does not install pm-minecraft; its separate process uses that repository's own interpreter and checkout.

The root client and native actor use a 660-second request timeout.
This covers the body's permitted 600-second navigation action and result reads.
The pinned pm-coder loader honors `requestTimeoutMs: 660000` in the actor's MCP descriptor.
An earlier five-minute client deadline left an actual navigation command active after its client timed out.
The repaired loader retains transport headers, environment expansion, discovery, and automatic compaction.

The protocol assumes trusted local clients and one active MCP service per avatar.
Epoch tokens provide stale-command fencing, rather than an authentication boundary.
The gate serializes effects; it does not roll them back.
