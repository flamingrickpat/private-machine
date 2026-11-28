# Ghost commits and bus delivery

## Summary

Ghost writes each complete batch to SQLite. Main cycles record the inputs that belong to accepted history.
Each bus subscriber receives an independent JSON copy.
The same module `step()` supports direct debugging and threaded operation.

Parent: [project README](index.md).

## Accepted state

The [`pm.memory.store.MemoryStore`][] owns accepted records, indexes, GWT records, revisions, counters, and commit receipts.
The persistent store keeps an ordered membership of knoxel IDs. Reading an ID loads its typed record. A weak reference lets readers share the object until the last caller releases it.
A snapshot captures membership and revisions. Its record values remain shared.

A [`pm.memory.write_batch.WriteBatch`][] captures record references and revisions and collects private proposals.
New records reserve integer IDs under the Ghost lock.
A discarded batch can leave ID gaps.
Other batches cannot read its proposals.

`snapshot(visible_ids)` returns shared records within the supplied set.
An empty set exposes no records. `None` selects all records for trusted host code.
A narrower view also excludes hidden revisions and GWT records that reference hidden memory.
The virtual Bash target uses this snapshot for each invocation.

## Commit order

The service performs these steps under one commit lock:

1. Reject cancellation, invalid references, or stale replacement revisions.
2. Construct the accepted record changes and causal receipt in memory.
3. Write the changed knoxels, causal transaction, and receipt in one SQLite transaction.
4. Publish the new heads to live readers after SQLite commits.

The module publishes its bus output after the commit returns.
No model or network call runs under this lock.

An unrelated append does not cause a conflict.
Two replacements of the same revision produce one winner and one `GhostConflict`.
A failed save preserves the previous checkpoint. Newer in-memory changes can be lost when the failed application stops.
The error reaches the direct caller or the application error handler.

Unchanged records retain object identity across every commit, including receipt-only commits.
No commit serializes records into dictionaries and then reconstructs the store.

A repeated commit ID returns its original receipt without duplicate memories.
Callers use the receipt's IDs, not IDs from a repeated attempt.
Cancellation before in-memory acceptance rejects the batch. An accepted batch is not rolled back by later cancellation.

## Direct debugger example

```python
from pathlib import Path
from pm.memory.store import MemoryStore
from pm.records.cycle_state import PersonaConfig
from pm.records.memory_records import Feature
from pm.records.enums import FeatureType

ghost = MemoryStore(PersonaConfig(user_name="Jesse", companion_name="Spamuel"),
              checkpoint=Path(".runtime/example-ghost.db"))
batch = ghost.begin_batch("example-turn", new_tick=True)
proposal = batch.create(Feature(feature_type=FeatureType.Dialogue, content="Hello, Spamuel."))
assert ghost.get_knoxel_by_id(proposal.id) is None
assert batch.view().get(proposal.id).content == "Hello, Spamuel."
batch.preserve_on_recovery()
receipt = ghost.commit(batch)  # breakpoint at validation and SQLite commit
ghost.save()  # explicit checkpoint boundary
restarted = MemoryStore.from_checkpoint(ghost.checkpoint)
assert restarted.get_knoxel_by_id(receipt.added_ids[0]).content == "Hello, Spamuel."
```

`replace(record)` stages a replacement of a visible record.
For an isolated edit, call `record.copy_for_edit()` before mutation.
This method deep-copies the record fields and retains the owner for reference lookup.
A getter loads the typed record by ID. The membership holds a weak reference while callers use it.
It retains the record's ID, class, scope, and creation tick.
The service validates typed memory references before acceptance.
It does not reinterpret IDs inside free-form metadata.

The old `add_knoxel()` and `replace_knoxel()` mutation helpers now raise errors.
Use `store_knoxel()` for one trusted host input.
Use a batch for related records, replacements, GWT state, and managed-run receipts.

## Persistence and restart

The CLI uses `<runtime-root>/ghost.db` by default.
`--checkpoint PATH` selects another checkpoint.
`--ephemeral` disables accepted-state persistence.
The `build_app()` function remains in-memory unless its caller supplies a checkpoint or a persistent Ghost.

An existing checkpoint takes precedence over the seed.
A missing checkpoint starts from the seed and saves on the first accepted change.
Loading a corrupt checkpoint raises an error. It never silently starts a new memory.
A bare store constructor makes no model requests.
Real application startup calls `initialize_embeddings()` before workflow execution.
It writes missing record embeddings into the character database as FP16 blobs.
New record commits also embed missing vectors before the store accepts those records.

The character database contains persona settings, knoxels, embeddings, images, workspace history, causal receipts, and PM HTTP requests.
The vector search ranks visible IDs by cosine similarity. Snapshots capture membership and resolve records on access.
Copy the closed database to branch a character. For a running character, use [`MemoryStore.backup`][pm.memory.store.MemoryStore.backup].

Convert a trusted existing pickle into a new database from the repository root:

```powershell
uv run python -m dev.tools.convert_pickle_character path/to/ghost.pickle path/to/ghost.db
```

Read [experienced memory](subsystems/experienced-memory.md) for attribution, retrieval, and interval queries.

Restart restores accepted memory, not threads or external effects.
Unfinished inboxes, unpublished replies, and parked workers are discarded on ordinary restart.
Historical records remain inspectable, but the application does not automatically answer old pending inputs.
An interrupted cycle has no intermediate state to resume. Recent unsaved messages can be lost.
Raw inspection preserves the original records. Clean export writes a separate accepted checkpoint without modifying its source.

## Bus behavior

[`pm.bus.bus.BusSystem`][] serializes each envelope before delivery.
Each subscriber receives a separate deserialized envelope, including its nested payload.
Predicates and delivery callbacks run outside the subscription lock.
The callbacks select or enqueue data. They do not run a workflow.

Envelopes retain message, correlation, causation, source, and target IDs.
Targeted data reaches only the named module through the default interest function.
Untargeted data reaches all interested modules.
Unsupported live objects and callback errors raise errors.

## Limits

This is one Ghost owner in one process, not a multi-process database.
Only that owner can write its checkpoint.
SQLite rolls back a partially written batch when the database reopens. A causal receipt determines whether a complete batch belongs in the recovered character.

The bus has no durable replay or exactly-once delivery.
A crash after the checkpoint save can leave an accepted result without a delivered event.
Repeated publication can repeat an event, but it must reference the accepted receipt.

The batch API is trusted host code, not a role permission system.
Inherited indexes and host attributes are internal mutable state, not a Python sandbox.
Workflow tools receive scoped payloads, write grants, and child-run boundaries.
The in-process read view retains typed references to the central records.

The terminal uses real cognition. The direct fixture tests also cover dummy modules.
These tests establish state and delivery behavior, not dialogue quality.

## Tests

For direct memory and application tests, run:

```powershell
uv run --locked python -m unittest tests.unit.pm.bus.test_bus_isolation tests.unit.pm.memory.test_store_commits tests.unit.pm.host.test_durable_application -v -b
```

These tests start no module threads. The full-seed test uses the real Spamuel seed.
The direct application tests run the real Python workflow kernel and virtual Bash environment.

For actual concurrent commits, run:

```powershell
uv run --locked python -m unittest tests.unit.pm.memory.test_store_concurrency -v -b
```

The concurrent tests use two real threads, barriers, and actual checkpoint files.
The failed-save test uses a real invalid filesystem target, not a mocked writer.

## Related guides

Read the [system map](concepts/architecture.md) and [development loop](workflows/development.md).
