# Memory debugger

Open a character home to follow one input from Jesse's public message to the model request, the records it used, and the next decision. The simulation workspace opens the same debugger as the standalone command.

```powershell
.\.venv\Scripts\python.exe debug.py --home .runtime\characters\jesse-spamuel --config config.yaml
```

Open [the standalone debugger](http://127.0.0.1:8771/). For a simulated participant, pass its actual home under the run's `participants` directory. A missing model configuration allows inspection and displays **READ ONLY - NO MODEL CONFIGURED**.

## Follow a decision

| View | What you can inspect |
| --- | --- |
| Overview | Stored record and cycle counts, recent prompt activity, and the number of replayable triage decisions. Start or cancel an optimization here. |
| Chat | The conversation opens at the latest message. Scroll up for earlier messages or search the accepted dialogue. Select a bubble to see its knoxel and the evidence recorded for that cycle. |
| Profiler | Click a cycle to isolate it, or use the checkboxes to compare several. Read overlapping work on one timeline. Select a bar or search the execution tree to inspect inputs, outputs, model calls and memory. |
| Records and Clusters | Search and sort the stored records before paging. Open a record for its content, rendering and references. Stored evidence can include interrupted work. |
| Relations | Select a knoxel, filter edge fields and node types, then follow a directed reference to its neighbor. |
| Agents | Choose a registered agent and a call. For triage, inspect the compiled messages, selected or omitted evidence, renderer source and model attempts. Open the playground to replay the same frozen input. |
| Optimization | Follow the parent lines across generations. Choose **Before** and **After** to compare any two saved versions. Inspect the annotated context or prompt changes, or open **Full recipe YAML** for a unified or side-by-side diff. Select an attempt to inspect its captured input and replay. |

Chat follows the ghost's story clock. The profiler positions execution spans by wall time and uses a recorded monotonic duration where available. Overlapping spans from other workflows appear in the same window. Select **Native threads** to see recorded thread identities, or inspect **Trace provenance** for the evidence behind a parent or cycle link. **Unassigned activity** includes work without a recorded cycle link. Old checkpoints can contain a cycle's state and codelet activations without timing data.

Use the **Zoom** and **Pan** sliders to inspect short operations. You can also drag the timeline to pan or use Ctrl and the mouse wheel to zoom around the pointer. The mental-state plot above it samples the selected cycles in tick order. Open **Choose channels** to find an axis by name or group. **Fit plotted values** reveals small changes. **Full channel bounds** shows their size on the model's declared scale. Missing measurements appear as gaps.

Select a knoxel reference to open its inspector over the current view. **Record** shows the stored content and its prompt renderings. **Relations** opens the graph around that knoxel. Type markers identify record kinds and feature subtypes. Close the inspector to return to the same selection and scroll position.

## Ask about a recorded decision

Open **Reality check** on a compiled prompt, model call, or optimization study. Ask a question such as *Which input made this version hold publication, and what did the earlier version do?* The model named in the dialog uses a read-only tool to inspect sections of the selected evidence. Those sections can contain model requests, responses, diagnostics and study measurements. The review runs outside the companion's cognition. Its questions and answers go into separate tables in `ghost.db` and create no character memories or actions. [Evidence reader][simulation.reality_evidence.RealityEvidence] · [Review storage][simulation.ghost_reviews.GhostReviews]

Choose **Overview → Saved reviews** to browse the ghost's review history. Open a conversation and bookmark its address to return to that thread. On a particular prompt, call, or study, **Reality check → Saved conversations** lists reviews for that target. A follow-up retains the earlier turns. **New conversation** starts a separate thread and keeps the old one. A debugger opened without a model configuration can read saved reviews. A new answer requires a configured model.

## Evidence ownership

```mermaid
flowchart LR
    C["Companion handles input"] --> G["Character home / ghost.db"]
    G --> R["Inspector reads evidence"]
    R --> S["Operator starts triage study"]
    S --> M["Configured model replays captured input"]
    M --> G
    G --> V["Compare attempts and saved YAML"]
    V --> A["Use on this ghost"]
    A --> F["Continue from this ghost"]
    F --> N["Child home with active recipe"]
```

The HTTP mount resolves one home. Ordinary browser reads leave it unchanged. The runtime records model call identities and wall-clock spans with the ghost. The profiler also reads older span and usage streams from a restored participant or attempt. An archived request with no recorded owner appears under unattributed calls. [Home reader][simulation.ghost_inspector.GhostInspector] · [Activity projection][pm.tools.inspector.activity.GhostActivity] · [Profiler writer][pm.host.cognition_profiler.CognitionProfiler]

## Interpret an optimization

A **case replay** runs one recipe on one frozen input. The original character call and its matching triage commit identify the case. The first replay call can succeed, or the model can need several calls to produce an acceptable answer. Open **Compare replay calls**, choose the same capture on both sides, then switch between **Full prompt** and **Model output**. A later model call shows the rejected answer and the validation feedback the model received for repair.

An **accepted** call can contain a validation error in its prompt. That error describes the previous answer. The accepted status belongs to the new output. **Agents** hides experimental calls by default. Select **Show optimization prompts** to include replay calls, their repairs and optimizer agents in that view.

| Measure | What the number answers |
| --- | --- |
| First pass | How many replays passed validation on their first model call? A red retry count gives the number of additional calls for that input. |
| Valid | How many replays eventually passed the response checks? Inspect the reason and any omitted memory claims separately. |
| Agreement with the captured decision | How often did the replay reproduce the validated category and controls recorded in the ghost? A host fallback supplies no model judgment to match. For that measure the case is unscored, even when its replay succeeds. |
| Reviewer agreement | In studies with a blinded review, how often did the replay match a separate model judgment on category, holding publication, and dispatch? The reviewer sees the available pre-decision evidence and controls. It uses the study model and can share its mistakes. Check how many inputs actually called for a hold or dispatch. |
| Tokens | How many tokens did the provider report across the classification calls for this replay, including rejected answers? The input count measures prompts. Total tokens also include completions. A separate reviewer call or embedding request sits outside this count. |

On **Overview**, expand **Replay settings** to choose the recent captures, rounds and time limit. To judge a disagreement yourself, read the incoming message, the premise behind the next reply, and both model outputs. A **Critical** classification instructs the host to hold publication. A **Significant** host fallback after validation exhaustion records what the host did. [Triage projection][workflows.input_triage.projection.capture_triage] · [Replay scoring][simulation.ghost_trials.ReplayMetrics]

### Concurrent studies

Run `python optimize.py --home PATH --config config.openrouter.yaml --agents all` in a separate terminal for each **working copy**. One process locks a home until all its studies finish. Each study has its own cancellation signal, clock, budget and journal. The CLI defaults to input triage when you omit `--agents`.

The terminal shows changed studies. For GEPA proposals and scores, open `optimizations/<run_id>/gepa/run_log.txt` inside the working copy. Press Ctrl+C once to cancel active and queued studies in that terminal. Wait for the process to release the home lock. Completed rankings stay on disk. A new invocation starts fresh studies, so use `--agents` to select just the decisions you want to repeat.

Replay, blind review and instruction revision use the model file's [optimizer limits](../models.md#optimizer-limits). The study can give input triage a larger window and social move review a longer answer than ordinary conversation allows. A result measured with a different serving profile cannot be adopted directly into normal triage. Run a matched comparison with `optimizer: null` before adopting it there.

By default each study samples up to 24 cases and needs at least 12 eligible cases after sampling. Below that threshold it records insufficient evidence without an inference call. Use `--min-replay-cases-for-optimization` to change the threshold.

Up to eight studies share 16 case workers per process. Cases of a fixed recipe can run together. Search rounds remain ordered within a study. Set `--max-concurrent-agent-optimizers 1 --max-concurrent-cases 1` for serial evaluation. The model's finite request limit still applies. Transport retries wait 30 seconds between temporary failures and consume the study's request and time budgets. Set `inference_io.transient_retries: 0` in the supplied model configuration to disable automatic HTTP retries for that configuration.

Before spending model calls, run `python optimize.py --home PATH --agents all --inventory`. Use the printed decision names with `--agents` to choose a subset. Run this on a working copy containing `ghost.db` and the character files. Put the matching controller's `simulation.db` and run's `state.json` beside the working database. These files supply the actor and director evidence and the times of actual stage deliveries. The model comes from your supplied config. Set its context window for the **reviewer's** input as well as the writer's. The full triage review can exceed the window needed to answer the original prompt.

| Study input | What the comparison measures |
| --- | --- |
| Committed input triage | Classification, holds, dispatch and claim handling |
| Structure binding, percept conversion and theory-of-mind vignette | Groups offered to attention, cues delivered to the situational model, and a private reading offered for conversion |
| Event triage, memory selection and social inhibition | Priority and evidence, memories offered for activation, and whether to reconsider a proposed move |
| Minecraft history, goal handoff and terminal report | Dated evidence available for speech, the worker's proposed checks, and the report grounded in host receipts. No world action is repeated. |
| Public speech claim review and Story | Publication decision and director notes, or a spoken candidate from the frozen Story kernel |
| Scenario writer, draft checker and stage director | The draft, rewrite decision and facts established by a delivery. A delivery alone cannot establish that the companion helped. |

A provider call may lack the authorized input needed to replay a decision. For Story, retain the kernel's `story-request.json` under `optimization-inputs/dialogue_story/`. For a terminal formatter, retain the full terminal report case under `optimization-inputs/tool_terminal_report/`. Each directory is relative to the working home. [Decision owners][simulation.studies.targets.StudyAgent] ? [Frozen cases][simulation.studies.contracts.StudySource]

The CLI compares the authored alternatives and uses GEPA to propose instruction changes on eligible targets. `--no-gepa` keeps the authored comparison. Minecraft history varies deterministic selection settings. The input-triage search uses its own instruction editor and selection rule.

```mermaid
flowchart LR
    Capture[Authorized inputs] --> Split[Freeze related cases]
    Split --> Dev[Development replay]
    Dev --> Edit[Instruction proposal]
    Edit --> Dev
    Dev --> Rank[Rank by failures and quality]
    Split --> Reserve[Reserved cases]
    Rank --> Compare[Check against source]
    Reserve --> Compare
    Compare --> Files[Ranking and case receipts]
```

With a matching timeline, the optimizer groups many workflow calls by the last stage delivered when the prompt was built. Body sessions, private packets and other decisions use their own group identities. A single group supplies development evidence only. A reserved scene within one conversation is weaker evidence than an independent conversation. If a case influenced an authored edit, treat that comparison as development evidence even when the mechanical split reserved it.

For the additional targets, open `optimizations/<run_id>/ranking.json` and follow each split's result folders to `result.json`. Read the frozen evidence, consumer outcome, judgment and actual charges together. Missing usage stays unknown. The replay and reviewer databases retain the model requests and failures. The reviewer sees one anonymous product at a time and scores it from zero to four. Failed outputs score zero. Fewer failures take priority over mean quality. A winner with confirmation failures or lower confirmation quality keeps the baseline selected. Review these exports manually. Automatic activation is disabled for these studies. [Comparison and ranking][simulation.studies.search.Search.compare]

### Input triage selection

The optimizer compares development recipes on validity, valid replies with no discarded claims, and reviewer agreement on category, hold and dispatch. When these measures tie, it prefers fewer discarded claims, more first-pass successes, fewer calls, then lower measured token cost. Historical agreement helps explain behavior changes.

In a study with confirmation captures, the optimizer reserves recent scenes, or the newest captures when scene metadata is unavailable, before reviewing the inputs. The instruction editor receives development cases. If the development winner loses ground to the baseline on the reserved validity, claim or reviewer measures, the baseline stays selected. Both groups can belong to the same conversation, so inspect their size and the situations they cover. [Selection rule][simulation.ghost_optimization.OptimizationWorker.select_result]

The operator decides whether to use the selected candidate on this ghost. The result and YAML live in the checkpoint. Copying that checkpoint carries the active recipe and its provenance into a continuation. A new triage call identifies the recipe it actually used. [Optimizer][simulation.ghost_optimization.GhostOptimization] · [Input triage compiler][workflows.input_triage.compiler.InputTriageCompiler] · [Simulation walkthrough](../workflows/simulation-workspace.md)

In **Full recipe YAML**, a minus line belongs to **Before** and a plus line belongs to **After**. Both versions use the same YAML export format for comparison. **Show all lines** includes the unchanged sections. An older downloaded file can use different quoting or line breaks for the same values.
