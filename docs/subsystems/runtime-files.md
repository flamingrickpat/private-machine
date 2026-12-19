# Runtime files and recovery

## Summary

The character database holds PM model requests and their completions.
Each agent home holds raw memory history, unlimited backups, process logs, and runtime artifacts.
Normal shutdown drains running work and saves parked workflows. A forced interruption remains separate.
Windows also removes child processes when their owning runtime exits.

Parent: [direct workflow execution](../runtime.md).
Related: [model connections](../models.md), [character home](character-import.md#home-folder).

## Locations

| Path | Content |
| --- | --- |
| `<home>/ghost.db` | Knoxels, FP16 embeddings, image bytes, causal receipts, and PM's prompt cache. Normal startup reads the accepted causal history. |
| `<home>/ghost_<tick>_<UTC datetime>_<suffix>.db` | Independent database backup after a successful main cognition commit. |
| `<home>/logs/prompts/` | Native pm-coder session files. |
| `<home>/logs/runtime_<UTC datetime>_<pid>.log` | Process diagnostics and native crash traces. |
| `<home>/runtime/` | Kernel journals, managed tasks, and workflow artifacts. |

With a stopped character, copying `ghost.db` gives you an independent character history. While PM runs, its backup operation uses SQLite to produce a consistent copy. Open the database in the [memory inspector](prompt-log.md) to read a PM request and its latest response.

## Restore accepted memory

[`pm.memory.store.MemoryStore.backup`][] holds the commit lock while it captures and writes a complete checkpoint.
The backup includes records, revisions, GWT turns, cycle state, managed runs, and commit receipts.
Main cognition writes the backup after its cycle commit and before it publishes bus events.
Its tick identifies that completed cycle.
Failed attempts, retries, and cancellations before commit create no backup.
Default recovery excludes a later message when no completed cognition run admitted its causal dependencies.
The raw backup can retain that provisional message for debugging.
A backup I/O error propagates after memory acceptance and prevents event publication. Earlier backups remain available.
An explicitly ephemeral store writes no backup.

1. Stop the agent and wait for its workers to exit.
2. Preserve the current `ghost.db` under another filename.
3. Copy the selected backup over `ghost.db`.
4. Start the agent with the same home.

A memory rollback does not reverse external actions or task artifacts.
Managed-run recovery still checks its durable control files and external outcomes.
Backups have no automatic deletion policy and can consume substantial disk space.

## Trace a stop or crash

[`pm.host.diagnostics.configure_logging`][] opens one process log in the home.
Lines show UTC time, process ID, thread ID, thread name, logger name, and severity.
Module, workflow, model, memory, and managed-run boundaries identify the last recorded operation.
Thread failures include their traceback and active invocation.
Native failures write all Python thread stacks to the same log when Python can handle the fault.

[`pm.host.diagnostics.join_thread`][] records each join.
If a worker remains active for five seconds, it records that worker's stack and continues to wait.
This preserves the location of an uncancelled external operation without abandoning its cleanup.

The first stop signal fences intake and timers, then drains runnable work.
Parked workflows retain their journals and workspace bytes in the ghost.
The terminal restores its previous signal handlers after cleanup.
If cleanup is stuck, a second stop signal records all thread stacks and forces exit with code 130.
Web sockets close, modules stop, and managed workers finish before the terminal returns.
The advertised web URL uses loopback when the server binds to all IPv4 interfaces.
Console memory searches also receive cancellation and join.
Partially started applications use the same cleanup path.

[`OperatingSystem`][pm.utils.operating_system.OperatingSystem] is the shared boundary for native host operations.
It owns process creation and tree termination, stop signals, native file locks, environment access, and low-level file publication.
Application modules keep their waiting, cancellation, and resource-ownership policy.
The class has no PM package dependencies, so memory and model access can use it without importing the host application.
Platform-specific branches stay in this class for later Linux and macOS changes.

[`install_child_cleanup`][pm.utils.operating_system.OperatingSystem.install_child_cleanup] places the Windows runtime and its children in an owned Job Object.
Windows kills remaining descendants after runtime exit, including a forced parent exit.
Existing external services stay outside that job.
See the [Windows Job Object contract](https://learn.microsoft.com/en-us/windows/win32/procthread/job-objects).
If a host rejects the job, the process log records the Windows error. Normal cancellation and joins still apply.
The method returns whether installation succeeded.
A runtime-owned job does not bind that runtime to an external shell that launched it.
The external launcher must own its own lifetime boundary if that relationship is required.
Existing model autorestart scripts remain separately owned and unchanged.
Historical development gates and test helpers use the same native boundary.
Their process streams, explicit deadlines, and file-sharing scenarios retain their existing policy.

## Causal recovery and exports

K002 adds immutable transaction history to the normal ghost file.
Each logical knoxel change creates a new ID and records its predecessor.
Delivery and execution updates use separate operational receipts.
Main cognition admits new stimuli; completed approved actions retain their exact input dependencies.
See [causal memory and recovery](../work_items/k002/causal-memory.md).

Normal startup opens the accepted view and resumes unfinished approved actions.
An explicit raw load supports debugging.
A clean export writes a new file and preserves the source history:

```powershell
uv run --locked python start_pm.py --home YOUR-HOME --clean .runtime/clean-ghost.db
```

The destination must not exist.
A bare legacy ghost cannot restore missing earlier payloads; its existing records become an explicit import baseline.

The [simulation](simulation.md) also retains the clock, timer deadlines, and participant routing ledger.
Failed multi-participant runs resume from a coordinated barrier for all participants.
Single-participant recovery retains its causally accepted progress.
