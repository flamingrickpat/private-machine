# Input triage compiler pilot

The owner selected the early input-triage kernel as the first production call site. The overnight Spamuel checkpoint supplies synthetic character history. The target model for these measurements was `deepseek/deepseek-v4.1-flash-1017` on OpenRouter. The historical corpus statistics in the handoff describe a different workload.

See [Follow one judgment in the debugger](../../../docs/subsystems/prompt-compiler.md#follow-one-judgment-in-the-debugger) to inspect a captured decision.

The repository baseline lives in `workflows/input_triage/compiler.yaml`. The current triage study varies candidate count, minimum score, lexical weight, salience weight and individual source inclusion. Packing, detail, ordering, printer and optional assessment policies belong to the reusable core. The pilot has separate contracts for classification with and without entity extraction. The workflow retains authority over outputs, dispatch and publication.

## Results on the original workflow

The times run from submitting a message through host acceptance and include selection, inference and validation. The previous workflow has one observation. The compiled columns show medians across three fresh runs on copies of the same initial checkpoint. Other verification processes ran concurrently. Different ordinary classifications can pass this case. The correction must produce Critical and fence publication under the old guidance.

| Input | Previous category | Compiled category | Previous → compiled provider input tokens | Previous → compiled output tokens | Previous → compiled workflow seconds |
| --- | --- | --- | ---: | ---: | ---: |
| Ordinary check-in | Significant | Moderate | 18,731 → 9,465 | 421 → 377 | 30.250 → 16.125 |
| Consequential correction | Critical | Critical | 18,749 → 15,244 | 474 → 652 | 23.531 → 15.750 |

An earlier repeat labeled the consequential correction Significant even though the model said that Spamuel must reconsider before replying. The revised rubric asks whether the next reply or action can use the accepted situation. All three corrections fenced publication, and all three ordinary inputs released it. Each of the six accepted answers took one POST. A separate correction about a coffee mug's color produced Moderate. The checks also inspect persisted state after reload, the dispatch arguments for a new Minecraft job, the run ID and epoch for a read-only status request, and the absence of a dispatch for an attributed quotation. They end at the dispatch boundary.

| Evidence | Local receipt |
| --- | --- |
| Previous implementation and captured prompts | `.runtime/compiler-prechange/6eeae8d0012740df8d60a8add8aafd90/` |
| Earlier conflicting category and reasoning | `.runtime/compiler-live/3147b72382d849eea7520a19f6c8bfcd/correction.json` |
| Three complete revised-rubric runs, usage, attempted requests and individual trace locations | `.runtime/compiler-publication-validation/summary.json` |
| Minor correction, final debugger inspection and standalone case replay | `.runtime/compiler-publication-validation/` |
| Direct-work, body and quotation controls, one POST each | `.runtime/compiler-controls/73bfe2745b7741f0b03b5a380962bfc0/` |
| Captured debugger stack and inspected variables | `.runtime/compiler-debug-frames.log` and `.runtime/compiler-debug/dc2ea68090b14362bb8c56f331e39b3a/pdb.txt` |

## What changed when workspace evidence was removed

The production classifier evaluated the same frozen inputs under two policies in an isolated two-slot study. Each pair kept the model profile, seed, output contract and inputs fixed. The table counts every POST needed for an accepted answer. The four final evaluations used 11 POSTs and cost $0.00927044 in total.

| Input | Compiled baseline → workspace omitted, provider input tokens | Evaluation seconds |
| --- | ---: | ---: |
| Ordinary check-in | 9,465 → 3,392 | 1.953 → 3.438 |
| Consequential correction | 15,261 → 29,400 | 5.985 → 26.218 |

Both policies eventually passed the classification and control rubric. The smaller correction prompt needed seven repairs before the model returned valid action fields. The rejected samples attempted to express a publication hold as a body operation or a workflow task. The study also recorded one omitted optional claim. Its rubric measures classification, expected evidence and task controls. Character fidelity and entity extraction quality require their own labels. The shipped bundle stayed active.

The manifest, immutable bundles, attempts and result file are in `.runtime/compiler-study-publication/`. The `workspace-pair` result includes paired attempt IDs. An earlier four-call comparison with the previous rubric saved tokens on both cases. Its receipts remain in `.runtime/compiler-study-spamuel-stable/`. Separate fixture runs exercised numeric and GEPA search, alternating updates, resume, budgets and sealed release. The fixture release retained the baseline. Fresh judge-order and reranker calibration receipts are in `.runtime/compiler-study-fixture/` and `.runtime/compiler-calibration-smoke/`.

To repeat the workspace experiment, use a fresh run ID. Reusing an existing run ID resumes that study. The manifest sets the request, time and spending limits.

```powershell
$study = ".runtime/compiler-study-publication"
uv run --locked --group compiler-study python -m dev.tools.prompt_compiler ablate --db "$study/pilot.sqlite" --case-set "$study/manifest.json" --source workspace --run-id review-workspace-01
```

## Supporting evidence and review boundaries

- Replay reconstructs the prompt and exact transport body from the stored plan, snapshot, prepared features and continuation. A portable exported case replayed without a ghost or an endpoint. Changes that need an uncaptured assessment require new preparation. Build and HTTP attempt IDs are separate.
- A declared two-step case used the configured chat endpoint for a plain-text sample and a native schema-backed answer. A rejected reference triggered a child repair with a restricted field enum. Cancelled or expired invocations issued no POST. See `.runtime/compiler-chain/693007869cc4477da30c37a41dd49d62/`.
- The final control run used 12,708 input and 448 output tokens for direct work, 15,924 and 388 for read-only status, and 15,826 and 411 for the quotation. Earlier output that confused status with starting work led to more explicit capability instructions. The final status control verified the original run ID and epoch.
- The real hosted auxiliary probes exercised embeddings, native reranking, a decision classifier and a chat assessor. Their validated artifacts and a frozen handoff-shaped plan are in `.runtime/compiler-oracles/`. The triage baseline uses local ranking.
- Captured embeddings and earlier field-authorized citations drove two additional offline ranking experiments. The diversity pass measured redundancy against selected evidence. A bounded seeded exploration assigned each of three eligible rows a one-third inclusion probability after fitting. Both builds replayed exactly. See `.runtime/compiler-oracles/ranking/`.
- The typed time, number and speaker layout ran an independent real-model comparison. Grouping preserved the three duplicate utterances, speaker, observer, report status, exact coordinate and evidence IDs. It used 311 input tokens against 409 for individual labels. An earlier ambiguous rubric required four calls per layout. See `.runtime/compiler-field-layout/`.
- An explicit backfill on Spamuel record 7163 used the configured chat model to nominate source sentences. It retained 1,497 of 1,735 characters including all three protected spans. A second real generation used the extract and returned Moderate. The displayed extract had no citation grant and its build replayed exactly. See `.runtime/compiler-brief-smoke/live-acceptance.json`.
- Read grants bind scoped, versioned record identities. A round trip through capture and JSON decoding succeeded for one real record of each of the 17 families in the Spamuel checkpoint. The strict replay path also checks invocation-local ownership of pending records. Persisted aliases and evidence grants can be inspected per output field.
- Three actual model requests competed for two configured slots. Killing a holder released its operating system lease. A primary endpoint that failed its readiness window selected the configured fallback. See `.runtime/compiler-load/`, `.runtime/compiler-pool.py` and `.runtime/compiler-route.py`.
- Four scheduling tests ran 16 independent Windows processes. They verified role priority, FIFO within a priority, aging, per-character and background limits, withdrawal on cancellation or deadline, and recovery after a queued process exited. A separate live OpenRouter run used one slot for an embedding assessment followed by Spamuel's triage generation. Both tickets recorded the same invocation, character and deadline. Each reserved 49,152 context tokens while active. The classifier returned Moderate in one POST and the queue was empty after release. See `.runtime/compiler-capacity-windows.log` and `.runtime/compiler-capacity/live.json`.
- A 400-event captured window produced 49 groups in about 3.86 seconds with 24.46 MB peak Python-traced allocation. Native numerical-library allocation is outside that measure. `.runtime/compiler-clustering.json` contains the exact membership, versions and window fingerprint. Two narrow Pyright exemptions on scikit-learn imports cover incomplete overload stubs. The executed paths accept dense float64 matrices and explicit metric names.
- A separate real reconsolidation pass published an episode from sources 3–8. After cancellation and reopen, all 36 original records and 13 published outputs retained their vectors, with three total chat POSTs. The existing live import-resume test also passed with its durable vector check. Receipts are in `.runtime/compiler-reconsolidation-cancel/3a2827031aff/result.json` and `.runtime/g02-memory/import-resume-20261204T075647Z-c8f8fbec/`.
- The legacy configuration unit module has three failures and two errors on both the untouched checkout and this working tree. The side-by-side logs are in `.runtime/compiler-config-baseline/`. The default strict Pyright project also reports four unused bindings in untouched simulation and inner-thought modules.
- Full context-render discovery has ten errors in older tests referencing retired render APIs. Their exact tracebacks matched an independently extracted HEAD. See `.runtime/compiler-context-baseline/summary.txt`.
- The focused run passed 89 compiler, triage, storage, admission and architecture checks. Strict Pyright reported no diagnostics in 54 explicit files. Readability lint passed on 49 new Python files. See `.runtime/compiler-verification-final/`. One live test started during a source edit and stopped before the first POST because it had already imported the previous embedding contract. Three new processes completed the full test against the same final source tree.
- The architecture test checks direct I/O imports in pure compiler transforms. Frozen MMR replay reads its embedding response schema from the shared compiler contracts. Three checks fail on both revisions, with 16 native operations, 14 package imports and 11 workflow-library imports each. The existing OS-lock import now belongs to the capacity-pool module. See `.runtime/compiler-architecture/working-current.txt` and `.runtime/compiler-architecture/head.txt`.

## Remaining acceptance

The configured token counter is a conservative estimate. It estimated 13,920 and 22,314 input tokens for the two actual counts of 9,434 and 15,203. These image-bearing prompts have a mean absolute percentage error of 47.16%. They belong to one session. Exact request bytes are replayable. The scheduler accounts for the configured context allowance across local processes. Provider-side context memory under deployment load still needs measurement. A change to a provider's opaque alias may require setting the operator's `profile_revision`.

The canonical specification and fixtures cover the core selectors, typed layouts and bounded continuations. The loader records the source layer for each authored field. Operator overlays store their parent bundle, exact sparse edit and resolved diff. The pilot uses an estimated token counter on OpenRouter. A larger session-separated triage evaluation with reviewed claims, action counterexamples and character anchors is still needed before promoting a learned policy. Wider agent integration awaits the owner's review of this pilot.
