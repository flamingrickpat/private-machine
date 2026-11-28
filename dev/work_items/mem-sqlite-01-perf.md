# MEM-SQLITE-01: Make character memory cost what it reads

Status: in progress (overnight work, 2026-11-27 into 2026-11-28).
Owner decisions: pin records in RAM (accepted), incremental persistence (accepted),
"just INSERT the knoxel and commit" is the target shape, checkpoint re-export is
overengineering to remove.

## Symptom and receipts

Emmy web chat accepted a message and produced no reply, no cognition, no model call.
Live instrumented run: `C:\Users\rick\.pm\private-machine\emmy-debug\logs\runtime_20261127T221530.765632Z_23392.log`

| Measurement | Value |
| --- | --- |
| `tick_id` six minutes after a user message | frozen at 288 |
| Single `RecordMembership.__getitem__` under contention | 3.2 s, 5.2 s, 6.8 s, 7.3 s |
| `MemoryStore.snapshot()` lock wait | 7.1 s |
| Idle module cycle (633 features, cold cache) | 0.83 s, repeating per module |
| `MemoryBashTarget.open()` cold, 8,047 knoxels | 8.7 s standalone; ~3.7 s per record under contention |
| `WriteBatch.create` entity lookup (string match, all knoxels) | 3.14 s, scanned 8,047 |
| `checkpoint_data()` all knoxels | 3.01 s |
| `write_checkpoint()` 42 MB | 1.15 s |
| Model call for the same work | 1.16 s |

Spamuel soaks the same day had bigger memories and were already hit: 11,239 to
12,363 knoxels, worst `main_cog` turn 138 s to 1,951 s, inside which
`Inference released role=cognition active_seconds=1.156`. Unattended virtual-clock
soaks finish anyway, so latency never showed up as a failure.

## Cause

Commit `204fe72` (2026-11-27 18:01) replaced the pickle-era in-memory
`dict[int, RecordBase]` with `RecordMembership`, which loads each record from
SQLite on demand and caches it behind a weakref. Consequences:

1. Nothing pins a record, so every scan re-reads and re-validates the whole
   collection. Idle modules pay this every cycle.
2. Each load opens a new SQLite connection and holds the store `RLock` through
   JSON parse, Pydantic validation, and freeze. Thousands of short critical
   sections from several threads saturate the lock, so one load takes seconds.
3. `MemoryBashEnvironment.__init__` iterates every visible knoxel, a line that
   was free when the collection was a dict and is now 8,047 record loads. One
   user message makes `input_triage`, `main_cog`, and `inner_thought` do this at
   once.
4. `backup()` re-exports the whole character (serialize all + rewrite 42 MB)
   although `append_commit()` already persists a commit incrementally.
5. `commit()` metadata family guards and `WriteBatch.create` entity lookup scan
   all knoxels.

## Measured RAM constraint

`C:\Users\rick\AppData\Local\Temp\measure_pinning.py` against the 8,168-knoxel copy:

```
open store (lazy):            rss   143.1 ->  165.8 MB  (+22.7)
pin all 8168 knoxels:         rss   165.8 ->  625.2 MB  (+459.4 MB, 56,240 bytes/record)
embedding dimensions seen:    {1024: 400}
json payload strings only:    +23.5 MB for 8168 records (2,881 bytes/record, vectors removed)
projection at 50,000 knoxels: 2.7 GB pinned
```

53 KB of the 56 KB per record is the embedding restored as a Python list of 1024
floats. Pinning records is therefore only viable if their vectors stop being
materialized in RAM. Similarity search already reads the `knoxels.embedding`
column through `VectorIndex.search` and `EmbeddingService.search`, so the RAM copy
is duplicate state for two hot consumers only:
`workflows/main_cognition/csm_view.py` and `workflows/public_speech/context_planning.py`.

## Target design

1. **Vectors stay on disk.** Loaded records carry `embedding_model` and no vector.
   `MemoryStore` gains a typed vector read for the two consumers. Presence checks
   use the database column, which `EmbeddingService.search` already does.
2. **Pinned record cache.** `StoredRecord` holds a strong reference. Loaded bodies
   cost about 3 KB each: roughly 25 MB at 8k knoxels, 150 MB at 50k.
3. **One reader connection per membership**, and parse/validate/freeze outside the
   store lock. The lock guards publication into the cache, not deserialization.
4. **Lazy bash environment.** The virtual filesystem resolves a record when `cat`
   reads it; opening an environment costs an ID list, not a store materialization.
5. **Incremental persistence only.** `backup()` uses the existing
   `copy_database()` SQLite online-backup path. `checkpoint_data()` and
   `write_checkpoint()` remain only for creating a new character or seed.
6. **Indexed guards.** Metadata family guards and the entity-content lookup in
   `WriteBatch.create` become indexed queries instead of full scans.
7. **WAL and one writer connection** for the character database, with busy timeout.

## Verification plan

- Targeted unit tests under `tests/unit/pm/memory/` (real SQLite files, no fakes).
- Repeat the table above on the same 8,168-knoxel copy after each step.
- Real simulation scenario on a seeded 11k-knoxel character: `main_cog` turn seconds.
- Real Emmy debug session: message to first visible reply, `tick_id` advance, prompt log.
- Live Minecraft body session if the model endpoint stays free.

## Step 1 result: pinned bodies (commit `66f1e60`), verified live

Real session against a copy of Emmy's home
(`C:\Users\rick\.pm\private-machine\emmy-debug`, port 8791, real body on the real
server, real `qwen` on 8080, real embeddings on 8081). Runtime log:
`logs\runtime_20261127T232559.896906Z_15632.log`. Two chat messages were posted.

| Measurement | Before (`98984e9`) | After (`66f1e60` live) |
| --- | --- | --- |
| Reply to a chat message | never (tick frozen at 288) | round 1 in 899 s, round 2 in 1,166 s |
| `tick_id` progress | frozen | 288 to 290 plus module cycles |
| Idle 633-member scan, per module, per second | 632 loads, 0.39 to 0.91 s | 0 loads, 0.001 to 0.003 s |
| Full 8,047-knoxel walk | 2.2 to 3.1 s, repeats | 2.96 s once, then `loads=0` |
| `snapshot()` | 7.1 s lock wait | 0.000 s |
| Single lazy load under load | 3.2 s, 5.2 s, 6.8 s, 7.3 s | worst 0.50 s in two message rounds |
| Loads slower than 1 s, per message round | 423 in six idle minutes | 0 |
| `MemoryBashTarget.open()` | 8.7 s cold | 0.6 to 1.9 s |
| Memory share of wall time in a message round | dominant | 3.4% and 3.6% |
| PM process working set | n/a | 1,079 MB then 1,155 MB at 8,100 knoxels |

Corrupt-free collateral check: `tests/unit/pm/{memory,app,bus,console,context_render,host,introspection,records,runs,tools,utils}`
run on this commit and on `98984e9` in a worktree. 37 failing/error tests here,
38 there, no new failure, one baseline lock-ownership error not reproduced.
Full receipts: `.runtime/mem-sqlite-01/MORNING-REPORT.md`.

Persistence status found during verification: normal commits already take the
incremental `append_commit()` path, and `save()` takes the small `json_set`
`character`-row update when the store is bound to the live database. No
`checkpoint_data()` re-export and no `Memory backup` event appeared in 60 minutes
of live cognition. The database grew 41.96 MB to 44.3 MB. Target items 5 and 7
therefore need only the removal of the re-export branches plus WAL, not a rewrite.

## New blocking finding: the model slot, not memory

After the memory fix, chat latency is model queueing. The llama.cpp server behind
`http://127.0.0.1:8080` reports `total_slots: 1`, while Emmy's
`config/model.yaml` sets `max_concurrent_requests: 4`, and PM shares one admission
gate per endpoint across the `cognition`, `interaction`, `triage`, and `private`
roles. Measured in the same two rounds: 20 and 34 requests held a PM slot for
2,406 s and 3,301 s against 899 s and 1,166 s of wall time (2.7x to 2.8x
oversubscription of one slot), and `/metrics` showed `queue_depth: 2`.

Server metrics for the same window:

| Request | prompt tokens | prefill | decode |
| --- | --- | --- | --- |
| largest cognition calls | 96,116 / 97,285 / 97,538 / 97,891 | 21.1 to 23.8 s | 39 to 57 tok/s |
| smaller appraisals and triage | 3,603 to 15,034 | 4.1 to 7.9 s | 45 to 80 tok/s |

`override_context: 86000` with `context_input_fraction: 0.8` budgets 68,800 tokens,
yet PM's estimator lets 97,891 tokens reach the server. Either the estimate is
loose for this tokenizer or a caller bypasses the context fitter. This needs its
own measurement; it is not caused by the memory store.

## Owner decisions still open

1. Removing `embedding` from the loaded record body changes a public contract with
   50 `.embedding` references. Options: (a) lazy vector property that reads the
   SQLite column per record; (b) keep the field and store float16 numpy instead of
   `list[float]` (about 4 KB instead of 53 KB per record); (c) keep status quo and
   raise `MEMORY_PINNED_RECORDS` cost in RAM. Target design item 1 assumed (a).
2. `MEMORY_PINNED_RECORDS = 8_000` costs a 1.1 GB PM process at 8,100 knoxels.
   Keep, lower, or make it a config field?
3. Chat latency: set `max_concurrent_requests` to 1 to match the server slot, run
   llama.cpp with more slots, or add a total in-flight cap plus a first reply before
   deep cognition?
4. Should `main_cognition` still call `backup()` per cycle? No backup event appeared
   tonight, so the caller may be dormant; confirm before deleting the branch.
