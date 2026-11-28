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

## Step 2 experiment: PM admission limit 4 versus 1 (debug home only)

Same debug home, same questions, same code. `emmy-debug/config/model.yaml` was changed
from `max_concurrent_requests: 4` to `1`; the previous file is kept as
`config/model.yaml.bak-concurrency`. The live `emmy-fresh` config was not touched.

| Measurement | limit 4 (rounds 1 and 2) | limit 1 (round 3) |
| --- | --- | --- |
| Message to visible reply | 899 s, 1,166 s | 665 s |
| Model requests per round | 20, 34 | 22 |
| Sum of request seconds against wall | 268%, 283% | 104% |
| Typical single request duration | 145 s, 156 s, 183 s | 6.5 s to 35 s |
| Worst single request duration | 367 s | 106 s |
| Server `queue_depth` | 2 | 0 |
| PM-side `queue_seconds` total | about 0 | 1,322 s |
| Memory share of wall | 3.4%, 3.6% | 5.6% |

The server has one slot, so four in-flight requests added no throughput. They made
every request wait inside its own HTTP call, where the owner cannot see it. With one
in-flight request the wait appears as `Inference admitted ... queue_seconds` and the
round got 26% to 43% faster. The cost is head-of-line blocking: the gate is FIFO per
endpoint (`pm/llm/concurrency.py:InferenceAdmission.slot`), so at limit 1 `dialogue`
and `input_triage` can sit behind nine queued `main_cog` calls. Per-role reserved
capacity, or priority for dialogue-shaped roles, is the better fix.

Two more measured levers in the same window, neither about memory:

1. The largest cognition prompt reached 105,569 served tokens with 42.3 s prefill and
   it grew through the night. That one call took 61 s of a 665 s round.
2. Two requests generated 6,494 and 6,413 output tokens and took 91.1 s and 91.2 s.
   `completion_token_limit: 8192` let a small role spend 182 s of one round on
   free-form output.

## The 80 percent context ceiling is not what the server sees

`pm/context_render/tokens.py:15` counts with tiktoken `o200k_base` and its docstring
claims that is "the one the local model servers use". The server hosts
`Qwen3.5-Coder-480B-A36B`, which uses its own vocabulary. Measured directly by
sending controlled text to `POST /v1/chat/completions` with `max_tokens: 1` and
reading `usage.prompt_tokens`:

| Sample content | `o200k_base` count | server `prompt_tokens` | ratio |
| --- | --- | --- | --- |
| repeated prose | 1,153 | 1,228 | 1.07x |
| repeated JSON-like records | 864 | 1,072 | 1.24x |

So a prompt PM fits to the 68,800 token ceiling (0.8 of `override_context: 86000`) is
served as roughly 74,000 to 85,000 tokens. That is a real defect: the ceiling the
owner set is 80 percent of the window measured in the server's units, and PM measures
in the wrong units for this model.

It does not explain everything. The server also served requests of 96,116 to 105,569
prompt tokens, and across the two sessions there were zero `Context reduced` events and
zero `ContextWindowExceeded` errors. Something above the ceiling was therefore never
seen as over-ceiling by the fitter. Open candidates, in the order I would test them:

1. prompt parts added after fitting (instructions, tool schemas, chat template) are
   not counted in the estimate;
2. some request path does not go through `pm/llm/context_window.py:fit_context_to_budget`
   at all — `workflows/main_cognition` never calls it directly, so it relies on the
   `pm/llm` layer doing it for every role;
3. the fitter's per-shard bookkeeping works from `context_bytes` as well as tokens and
   may accept a total above the limit when only byte budgets are consulted.

Fixing the unit mismatch is small: count with the served model's tokenizer, or keep
`o200k_base` and divide the limit by the measured per-endpoint ratio, and log the
estimate next to the served `prompt_tokens` for each request so the gap is visible
instead of inferred. At 480B on one slot, a 42.3 s prefill for a 105,569 token prompt
is about 14 s of pure extra waiting against a 68,800 token budget.

## Bash laziness is not the next job

`.runtime/mem-sqlite-01/bench_bash_open.py` splits one `MemoryBashTarget.open()` into
the phases of `MemoryBashEnvironment.__init__` on the 8,047-knoxel copy, warm:

| Phase | Cost |
| --- | --- |
| `snapshot(None)` | 0.003 s |
| records mapping iteration, bodies resident | 0.002 to 0.003 s |
| gwt turn dict plus `model_dump` | 0.006 s |
| virtual file map plus index entries | 0.023 s (0.275 s the first time) |
| `BashMachine()` plus skeleton `mkdir` plus `add_user` | 0.005 s |
| `machine.write_texts` of 8,455 virtual files | 0.54 to 0.88 s |

Record materialization is no longer the cost. Registering eight thousand virtual files
inside `just_bash` is, and that needs a lazy filesystem backend in the external bash
machine rather than a change in `pm/memory/bash_view.py`. Target design item 4 is
downgraded: rounds used about five bash environments, so this is 3 to 4 seconds of a
665 second round.

One measured risk of the blunt limit 1: with the debug session left running idle from
01:18 to 02:33, `main_cog` queued work grew from 9 items to 12 items, and I found no
staleness or coalescing rule in `pm/runs/` that drops a superseded cognition cycle. A
single shared FIFO slot can therefore accumulate a backlog of deep thinking that keeps
getting older. Whatever admission policy is chosen, cognition cycles that have been
overtaken by new world state should be dropped rather than executed.

## Owner decisions still open

1. Removing `embedding` from the loaded record body changes a public contract with
   50 `.embedding` references. Options: (a) lazy vector property that reads the
   SQLite column per record; (b) keep the field and store float16 numpy instead of
   `list[float]` (about 4 KB instead of 53 KB per record); (c) keep status quo and
   raise `MEMORY_PINNED_RECORDS` cost in RAM. Target design item 1 assumed (a).
2. `MEMORY_PINNED_RECORDS = 8_000` costs a 1.1 GB PM process at 8,100 knoxels.
   Keep, lower, or make it a config field?
3. Chat latency: limit 1 measured 26% to 43% faster rounds with visible queueing, but
   with FIFO head-of-line risk for `dialogue`. Choose between
   `max_concurrent_requests: 1`, more llama.cpp slots, or per-role reserved capacity
   plus priority for dialogue roles. The debug home is left running at 1; the live
   `emmy-fresh` config still says 4.
4. Should `main_cognition` still call `backup()` per cycle? No backup event appeared
   tonight, so the caller may be dormant; confirm before deleting the branch.
5. Context ceiling units: `pm/context_render/tokens.py` counts with tiktoken
   `o200k_base` while the served model is Qwen, measured 1.07x on prose and 1.24x on
   JSON-like content. Choose the source of truth: the served model's tokenizer, a
   measured per-endpoint correction factor, or server-reported `prompt_tokens` fed back
   as calibration. A second gap remains open: requests of 96k to 105k served tokens
   produced no `Context reduced` and no `ContextWindowExceeded` event, so either prompt
   parts are added after fitting, or a path bypasses `fit_context_to_budget`, or only
   byte budgets are consulted.

## Populated SQLite regression, November 28

The shipped Spamuel overnight archive contains 15,125 records and 979 cycles. The accepted projection initially contains 14,799 heads. Two passes over the same populated snapshot reproduced the 8,000-body cache eviction cycle. The second pass loaded 14,373 bodies and took 6.26 seconds. With shared resident bodies it loaded zero and took 0.0031 seconds. The cold pass still takes about six seconds. RAM grows with the number and size of bodies read.

A normal restart of this archive discards unfinished work. Its first write now appends the disposition receipt. It previously selected a full checkpoint export. The archive also has a 12 MB character header. Allocation counters now have their own SQLite row and advance in the record transaction. Read-only opens retain the old format. Use the updated reader for databases that have advanced through the new counter row.

On the populated test copy, two dialogue commits took 0.173 and 0.174 seconds and issued 49,716 and 57,916 process write bytes. The original header was byte-for-byte identical afterward. Reopening recovered the new record and tick. The OpenRouter encoder round trip preserved the 1,024-dimensional vector through restart and clean export. The second initialization made only its encoder quality probe.

Reproduction and evidence are under `.runtime/sqlite-repair/`. `check_position.py` measures cold and warm scans, process I/O, and durable writes. `verified.py` runs the ordinary companion assembly against a fresh extraction of the synthetic archive with the configured real services. The private character was unavailable.

The uncached storage path on a fresh archive opened in 34.14 seconds including startup embedding work. The configured OpenRouter run published a reply after 368.1 seconds and logged 53 successful chat-completion requests across the session. After graceful shutdown, the accepted projection reopened in 10.64 seconds at tick 1206. Jesse's input 16873, Spamuel's reply 16941, and acknowledgement `public-ack:16941` survived. See `verified.txt`, `verified-log.txt`, and `reopened.txt`. The final vector write and rebuild changes were checked separately against the real encoder and by the 96 focused tests. No private-character run or interactive IDE session was performed. The commit call frame and its typed transaction and receipt were inspected with Python profiling.

## Private inquiry recovery and model-free scale test

The reported crash occurred while saving an invalid private proposal. Repeated scratch writes on an empty virtual memory view reproduced the interpreter limit on write 5,881. Private Python children now exchange the selected evidence and report in an invocation-local text workspace. The parent retains its frozen memory view. The inquiry child saves the rejected answer beside its kernel journal and requests a fresh correction. A second rejection yields to the parent's scheduled retry.

`python -m unittest tests.live.test_private_inquiry_repair` used local Qwen on port 8080. The test put an invalid operation in an isolated completion cache and ran the real child kernel twice. Each run read the rejected answer, saved its diagnostic, made one fresh model request and accepted a valid step. The live call stack and correction inputs are in `.runtime/sqlite-repair/local_repair_stack.txt`.

`python -m dev.tools.stress_ghost --records 2000000 --dimensions 64` generated a 2,083,520,512-byte temporary character. SQLite recovery took 27.257 s, opening and reading a scoped memory tool took 0.247 s, and full vector search took 6.098 s. The next input committed in 0.340 s and survived a second restart in 29.351 s. A second fixture used 32,768 records with 1,024-dimensional vectors. Both used synthetic stimuli with backward lineage links and real SQLite commit receipts. This gate measures storage and retrieval, with no main cycles or model calls. Timings are in `.runtime/sqlite-repair/inquiry-scale.txt` and `inquiry-scale-1024.txt`.
