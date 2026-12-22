# Memory debugger

Open a character home to follow one input from Jesse's public message to the model request, the records it used, and the next decision. The simulation workspace opens the same debugger as the standalone command.

```powershell
.\.venv\Scripts\python.exe start_memory_debugger.py --home .runtime\characters\jesse-spamuel --config config.yaml
```

Open [the standalone debugger](http://127.0.0.1:8771/). For a simulated participant, pass its actual home under the run's `participants` directory. A missing model configuration allows inspection and displays **READ ONLY - NO MODEL CONFIGURED**.

## Follow a decision

| View | What you can inspect |
| --- | --- |
| Overview | Stored record and cycle counts, recent prompt activity, and the number of replayable triage decisions. Start or cancel an optimization here. |
| Chat | The conversation opens at the latest message. Scroll up for earlier messages or search the accepted dialogue. Select a bubble to see its knoxel and the evidence recorded for that cycle. |
| Profiler | Click a cycle to isolate it, or use the checkboxes to compare several. Read overlapping work on one timeline. Select a bar or search the execution tree to inspect inputs, outputs, model calls and memory. |
| Cycle flow | Follow a knoxel through an operation, inspect the stored state, and jump back to the exact timed operation. Compare up to 32 selected cycles. |
| Records and Clusters | Search and sort the stored records before paging. Open a record for its content, rendering and references. Stored evidence can include interrupted work. |
| Relations | Select a knoxel, filter edge fields and node types, then follow a directed reference to its neighbor. |
| Agents | Choose a registered agent and a call. For triage, inspect the compiled messages, selected or omitted evidence, renderer source and model attempts. Open the playground to replay the same frozen input. |
| Optimization | Follow the parent lines across generations. Choose **Before** and **After** to compare any two saved versions. Inspect the annotated context or prompt changes, or open **Full recipe YAML** for a unified or side-by-side diff. Select an attempt to inspect its captured input and replay. |

Chat follows the ghost's story clock. The profiler positions execution spans by wall time and uses a recorded monotonic duration where available. Overlapping spans from other workflows appear in the same window. Select **Native threads** to see recorded thread identities, or inspect **Trace provenance** for the evidence behind a parent or cycle link. **Unassigned activity** includes work without a recorded cycle link. Old checkpoints can contain a cycle's state and codelet activations without timing data.

Use the **Zoom** and **Pan** sliders to inspect short operations. You can also drag the timeline to pan or use Ctrl and the mouse wheel to zoom around the pointer. The mental-state plot above it samples the selected cycles in tick order. Open **Choose channels** to find an axis by name or group. **Fit plotted values** reveals small changes. **Full channel bounds** shows their size on the model's declared scale. Missing measurements appear as gaps.

Select a knoxel reference to open its inspector over the current view. **Record** shows the stored content and its prompt renderings. **Relations** opens the graph around that knoxel. Type markers identify record kinds and feature subtypes. Close the inspector to return to the same selection and scroll position.

## Trace a decision through the cycle

Start with the exact message in **Chat** or a model bar in **Profiler**. Open **Cycle flow**. Blue operations represent work, green workspace cards describe a saved state or selection, and knoxel cards show the stored type, ID and content. Select the card to read the complete available text. For an operation, use **Zoom in Profiler** to check duration and concurrent work. The same span ID links the two views. A prompt-based operation name is marked as inferred in the evidence. [Operation names][pm.tools.inspector.profile_calls.describe_call] · [Flow projection][pm.tools.inspector.flow.cycle_flow]

1. Follow an input to its triage attempt and assessment. Check the owning tick. A classification can precede the main cycle that claims the input.
2. Inspect the current situational model (CSM), codelet competition, structures, attention ratings and GWT shard changes. A snapshot describes the saved cycle boundary. Check the model call or compiled prompt for what an individual operation saw.
3. Inspect **Intentions** for active heads and changes. Follow a superseded intention to its successor. Use **Relations** and **Trace lineage** to look beyond the selected ticks. In Relations the arrow points from the record to the ID named by its field, so a successor points back to its predecessor. In Cycle flow the predecessor leads forward to the successor.
4. Compare the action-selection instruction with the returned plans, retained variants and dispatch. A constant labeled current describes this checkout. Only a captured instruction establishes the request used in that run. Confirm delivery or an observed effect separately.

**Highlights** starts with a subset. Switch to **All** for the projected records and operations, then filter by subsystem, type, subtype or link. Counts describe the projection. Unrelated bulk records can be summarized. **By cycle** and **By time** use ordered columns, with equal spacing independent of elapsed duration. The profiler measures elapsed time. The lane layouts group by subsystem or thread. **Dependencies** uses automatic layout. Drag cards to untangle a particular path and use **Center** to find the selection again.

Select an edge to inspect its basis. Dashed links can indicate matching text, including identical passages in different revisions. Text overlap alone cannot prove which record influenced the decision. Use **Recorded links only** to remove inferred edges. Check whether a link describes an input, an output, membership, a reference or execution nesting before attributing a cause. [Graph evidence][pm.tools.inspector.flow_graph.FlowEdge] · [Directed references][pm.tools.inspector.relations.neighborhood]

The graph bundle ships with the debugger. After editing its TypeScript or CSS, run `npm.cmd --prefix pm/tools/inspector/graph ci` and `npm.cmd --prefix pm/tools/inspector/graph run build` from the repository root.

## Ask across views

Open **Ask debugger** in any tab. A question sends the current selection, a text excerpt and the conversation to the configured model through pm-coder. Its MCP tools read evidence for this ghost and can return links or navigate to a matching view. Ask *Which triage followed my message near 12:30?* or *Find the first occurrence of this phrase in a record, a prompt and a generated answer.* Check the time basis and the linked evidence. A phrase match can establish a recorded occurrence, while its cause may remain unknown.

The conversation follows tab changes and clears on reload or **New chat**. The assistant uses temporary session storage, separate from the saved reviews below. **Stop** cancels the active question. [Assistant][simulation.inspector_assistant.InspectorAssistant] · [Inspection tools][simulation.inspector_assistant_tools.InspectorTools]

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

An **accepted** call can contain a validation error in its prompt. That error describes the previous answer. The accepted status belongs to the new output. **Agents** hides study calls by default. Select **Show optimization prompts** to include replay calls, their repairs and optimizer agents in that view.

| Measure | What the number answers |
| --- | --- |
| First pass | How many replays passed validation on their first model call? A red retry count gives the number of additional calls for that input. |
| Valid | How many replays eventually passed the response checks? Inspect the reason and any omitted memory claims separately. |
| Agreement with the captured decision | How often did the replay reproduce the validated category and controls recorded in the ghost? A host fallback supplies no model judgment to match. For that measure the case is unscored, even when its replay succeeds. |
| Reviewer agreement | In studies with a blinded review, how often did the replay match a separate model judgment on category, holding publication, and dispatch? The reviewer sees the available pre-decision evidence and controls. It uses the study model and can share its mistakes. Check how many inputs actually called for a hold or dispatch. |
| Tokens | How many tokens did the provider report across the classification calls for this replay, including rejected answers? The input count measures prompts. Total tokens also include completions. A separate reviewer call or embedding request sits outside this count. |

On **Overview**, expand **Replay settings** to choose the recent captures, rounds and time limit. To judge a disagreement yourself, read the incoming message, the premise behind the next reply, and both model outputs. A **Critical** classification instructs the host to hold publication. A **Significant** host fallback after validation exhaustion records what the host did. [Triage projection][workflows.input_triage.projection.capture_triage] · [Replay scoring][simulation.ghost_trials.ReplayMetrics]

### Personal optimization

A companion can accumulate thousands of decisions in one relationship. Personal tuning asks whether this companion on this model would handle later decisions better. Research asks whether a repository recipe helps on unfamiliar scenes. Both modes use the same generator, evaluator, calibration and immediate consumers.

| Option | Personal tuning (default) | Research |
| --- | --- | --- |
| Command | `--mode personal` | `--mode research` |
| Reference | Active recipe, including a compatible personal overlay | Repository source |
| Unit of evidence | A short time window with related calls kept together | A complete simulation scene including all resumed attempts |
| Use of a qualified result | Manual adoption on the same home and profile where supported | Export and independent source review |

Run the following commands from the repository root. Replace `HOME` with the directory containing the companion's `ghost.db`. Add `--config PATH` for a different serving profile.

```powershell
uv run --locked --group compiler-study python start_optimizer.py --home HOME --agents all --inventory
uv run --locked --group compiler-study python start_optimizer.py --home HOME --agents all --dry-run
uv run --locked --group compiler-study python start_optimizer.py --home HOME --agents all --evaluation balanced --history-days 28 --max-cases 100 --rounds 2 --max-minutes 240
```

Inventory and dry runs inspect local history without contacting a model. Review the model names, estimated request count, available confirmation groups and unpriced work. Historical times and prices are estimates. Provider availability, context fitting, model reasoning, parallelism and retries can substantially change them.

For the [needs study][simulation.studies.needs.NeedsStudy] use `--agents needs_appraisal`.
Open **Selection** to inspect which events could justify changes, **Attempts** for repairs and
**Playground** to preview a different instruction against the same history.
The [immediate readout][simulation.studies.evaluation.needs.contribution] reports both the applied
sample and the displayed needs level. Later speech and behavior require a separate observation.

Use `--agents` with a space-separated list for selected roles. Omitting it studies input triage. The home lock covers the batch, including queued studies. Ctrl+C cancels the batch and waits for pending operations. Every role has its own wall-clock deadline, optional POST limit, progress and receipts. Limit simultaneous roles and case workers independently with `--max-concurrent-agent-optimizers` and `--max-concurrent-cases`. Endpoint capacity still applies.

| Preset | Development and confirmation | Main cost drivers |
| --- | --- | --- |
| `fast` | 24 cases, one draw, one round | One review order. Skips historical investigations and consumer replay. |
| `balanced` | 24 cases, two confirmation draws, one round | Investigates disputed evidence and rechecks finalists in both orders with immediate consumers. |
| `deep` | 80 cases, two development draws, three confirmation draws, three rounds | Repeats development, investigates and observes candidate pairs, checks both orders. |

Use `--evaluation deep --help` to see the individual controls and defaults. Explicit options override the preset. The model under study keeps its normal serving limits. The [optimizer limits](../models.md#optimizer-limits) govern proposal and review work. OpenRouter defaults to economical Qwen for those two jobs. Use `--reviewer-model` and `--proposer-model` to select other models on the configured endpoint. Remember that hosted reviews can transmit personal case evidence to that provider. Historical investigations also expose the authorized earlier memory to the configured reviewer.

### Comparing source recipes

Use a [participant archive](simulation.md#participant-archives) as `HOME`. Run the roles of interest in the same batch so they share a reservation. The [research split][simulation.studies.sampling.research_split] takes the latest complete scenes before looking at individual roles. A scene opened for one role can no longer be fresh in a later batch on that home. Repeats, adjacent time windows and resumed attempts in one scene cannot inflate the count. Older archives without verified scene intervals support development only. Check both group counts and warnings in the inventory.

```powershell
uv run --locked --group compiler-study python start_optimizer.py --home HOME --mode research --agents all --inventory
uv run --locked --group compiler-study python start_optimizer.py --home HOME --mode research --agents structure_binder --research-variant 2 --dry-run
```

The second command fixes the comparison to the second authored alternative listed for the binder. Remove `--dry-run` to execute. The optimizer skips proposal rounds and compares that alternative with the repository recipe, including on fresh scenes if it loses during development. This prevents a cross-character report from silently losing the cases where the challenger did poorly. Without a fixed variant, development selects one challenger for confirmation.

For a study across companions, run the same comparison on each independently collected archive. Supply the resulting ranking files to the [offline research report][simulation.studies.research_report.summarize].

```powershell
uv run --locked --group compiler-study python -m simulation.studies.research_report A/ranking.json B/ranking.json C/ranking.json
```

The report separates incompatible recipe pairs, model profiles and settings. It averages comparable runs within each companion name before giving each character equal weight. Check exclusions, regressions and vetoes individually. Changing only the companion still leaves the same user viewpoint in the data. A result from one relationship supports a claim about that relationship.

### How a decision becomes a comparison

[Sampling][simulation.studies.sampling.sample] indexes the selected history before applying the case limit. The default horizon is 28 days. Use `--history-days 0` for all available history. Sibling calls share a group. Short time windows let a long conversation contribute multiple separate decisions. The default reservation is the newest fifth of the groups. Reused evidence, undated packets and previous development exposure cannot constitute fresh confirmation. The optimizer keeps a local exposure ledger and honors existing compiler release reservations.

At least 12 sampled cases are required by default. A role with insufficient captures consumes no model calls. A role with sufficient development examples and too little fresh confirmation can export alternatives while retaining its current recipe.

```mermaid
flowchart LR
    Inputs[Authorized decisions] --> Groups[Group and reserve]
    Groups --> Dev[Development examples]
    Dev --> Search[Authored edits, GEPA, Qwen swarm, context]
    Search --> Compare[Matched decisions and evidence]
    Compare --> Choice[Lock one challenger]
    Groups --> Recent[Reserved recent decisions]
    Choice --> Verify[Compare on fresh draws]
    Recent --> Verify
    Verify --> Report[Selection and evidence]
    Report --> Operator[Personal adoption review]
    Report --> Source[Research export]
```

[Search][simulation.studies.search.Search] includes the source default alongside a distinct active recipe in personal mode. The swarm gives three independent writers different priorities and asks a fourth to synthesize one edit. GEPA revises one declared instruction using development feedback. A proposal can receive a separate matched comparison even when GEPA skipped it internally. Context edits must fit the owning recipe's declared bounds. Additional rounds can combine the strongest prior instruction and settings. The optimizer preserves every measured recipe.

| Decision | Immediate endpoint |
| --- | --- |
| Input triage | Holds and permitted dispatch |
| Structure binding | Attention and temporary workspace entry |
| Percept conversion | Situational model activation and pruning |
| Memory selection | Retained evidence, goals and proposed beliefs |
| Event triage and social inhibition | Event appraisal and decision reconsideration |
| Public speech claim review and Story | Revised draft, review disposition and factual checks |
| Minecraft history, goal handoff and terminal report | Draft evidence, accepted goal conditions and reconciliation with recorded results |
| Participant writer, draft check and stage direction | Draft assessment, writer disposition and validated stage transition |
| Theory-of-mind vignette | Immediate interpretation and percept routing |

[Consumer replay][simulation.studies.evaluation.consumer.observe] uses isolated receipts and the real immediate reader. It stops before external delivery or further cycles. A missing original boundary produces an unknown observation. Changed percept excerpts can require fresh embeddings. Keep the original kernel inputs and matching controller database beside the ghost when preserving a simulation.

### Interpreting a ranking

Open `optimizations/RUN_ID/ranking.json` in the home. The run has a frozen `split.json`, resolved settings, candidate YAML files, a locked challenger and `selected.yaml`. The ghost database records progress and selection. Local case directories hold model attempts and repair chains, separate legacy scores, matched votes and any consumer observations. The `blind` directory omits candidate identity for independent auditing. Treat all these files as private.

A reviewer compares anonymous decisions against the available evidence. The [historical view][simulation.studies.evaluation.guest_view.HistoricalView] restricts a compiled request to evidence created strictly before its original build. When a read grant exists, records must also match its source fingerprints. The original answer and sibling writes cannot authorize evidence. Standalone packets without a verified memory boundary use packet evidence only. A missing input can explain an upstream failure.

A pair of usable equivalent answers ties. A failed generation counts against its own recipe and leaves the pair unresolved. It cannot provide quality credit, downstream evidence or a retry saving. The [selection rule][simulation.studies.evaluation.selection.Score] averages measured repetitions per decision and then weights groups equally. A draw counts only when every enabled endpoint resolves on that same draw. The default requires three resolved groups and 75% coverage. In a reversed comparison the two orders must agree. Disputed evidence can trigger a fresh pair with verified findings. Critical regressions and newly invalid decisions block adoption. Equivalent quality favors reliability, then fewer measured retries on usable pairs. Inspect the time and cost per usable output and total completion tokens. A longer answer can avoid a retry and still cost more.

[Calibration][simulation.studies.evaluation.controls.calibrate] tests harmless changes, verified defects and repairs separately on decisions and observed outcomes. Only an observed result can seed a consequence control. The original endpoint and scope stay fixed. A change that fails verification is listed as skipped. With controls enabled, each scored boundary must catch at least one verified defect and meet the minimum coverage fraction on verified defects. Repeated misses or false alarms prevent selection. Setting `--controls-percent 0` explicitly disables this check.

Independent review is required when the margins point in opposite directions beyond the tie band, when two or more groups contain opposed votes, or when even one such disagreement is critical. The incumbent stays active. Give a human or independent Sol only the `independent-review` folder. Each file keeps the same anonymized sides for the decision and immediate outcome. Keep the orientation key private until the review finishes. An inconclusive run grants no adoption rights. Use fresh evidence after changing a recipe or a reviewer.

### Apply or restore a recipe

```powershell
uv run --locked --group compiler-study python start_optimizer.py --home HOME --status RUN_ID
uv run --locked --group compiler-study python start_optimizer.py --home HOME --adopt RUN_ID
uv run --locked --group compiler-study python start_optimizer.py --home HOME --rollback RUN_ID
```

[Deployment][simulation.studies.deployment.DeploymentSelection] checks the actual serving route, companion, source, contract, schema and generation. Only a confirmed selection can replace its recorded predecessor. Rollback restores that predecessor while the same selection still owns the active generation. A changed model or changed source needs a new measurement. The simulation participant, Story, Minecraft history, draft check and stage director use other recipe owners and export their selections for inspection.


In **Full recipe YAML**, a minus line belongs to **Before** and a plus line belongs to **After**. Both versions use the same YAML export format for comparison. **Show all lines** includes the unchanged sections. An older downloaded file can use different quoting or line breaks for the same values.
