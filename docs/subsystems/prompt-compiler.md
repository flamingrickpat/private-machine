# Prompt compiler

Input triage judges whether a new message can proceed under the companion's current guidance. The judgment needs the original message, the character's situation, and enough evidence to interpret what changed. The host captures the evidence it can authorize at that moment. The compiler decides which optional records to show within the configured model's budget.

The last private workspace broadcast can be much longer than the message that prompted it.
[`capture_triage`][workflows.input_triage.projection.capture_triage] keeps the broadcast as required evidence.
When it exceeds 4,096 characters, triage sees the first and last 2,048 characters and the omitted count.
The accepted cycle still holds the full text. Incoming messages retain their complete wording.
The compiler checks the whole prompt against the configured token budget after this projection.

## Multiple passes

A workflow can use one evidence selection for several successive judgments.
The fields of a [named result][pm.llm.prompt_compiler.PassOutputs] specify each answer's
name, order and type. The recipe supplies the follow-up wording. The compiler checks the
ordered contracts before sampling. The workflow retains ownership of which results it publishes.

For example, the [experience phase](cognition.md#what-reaches-the-workspace-from-a-private-experience)
uses two text fields. Its recipe has a step for each field.

```yaml
steps:
  - name: experience
  - name: compact
    include: ../../../../pm/llm/prompts/telegraphic_english.yaml
    instruction: Preserve mixed emotions and unresolved conflicts.
    generation:
      temperature: 0.2
```

The loader reads the shared instruction relative to the recipe and freezes its text before
the local instruction. The [chain][pm.llm.compiler_chain.CompilerChain] appends the previous
accepted answer as an assistant turn and the combined instruction as a user turn.
Each pass checks the growing conversation against the model window. A rejected sample
consumes the current pass's retry budget. Earlier accepted answers remain in the conversation.
Each attempt links to its build and the preceding attempt so an inspection can recover
the exact model input, including any correction turns.

## Who is in the decision?

A name alone can invite a wrong guess about a speaker. Two people can also have
very different relationships with the same companion. The host [captures the
participants][pm.context_render.identity.capture_identity] from the decision's
memory view, including their permitted reality, time and conversation. A review
of one partner's proposed move narrows that audience again.

The recipe selects what belongs in its required opening. For example, early
triage uses the first descriptive paragraph of the card and the latest self-image.

```yaml
identity:
  companion: {character_card: intro, narratives: [SelfImage]}
  participants: {established_identity: true, narratives: [PsychologicalAnalysis], relationship: true}
```

The [identity frame][pm.context_render.identity.IdentityContext.render] distinguishes
[a person's own words][pm.memory.identity_facts.established_identity] from a
psychological interpretation. An imported quotation needs the original attributed
dialogue. A subsequent accepted self-report can supersede it. A disputed report
does not establish a preference. When evidence is missing, use the person's name.
The companion's general relationship narrative concerns the configured partner.
Another participant needs their own relationship record.

The binder uses the latest account of attention. Event triage and percept
conversion use emotional triggers, recall uses goals, the private interpretation
of a partner's speech uses the companion's psychological profile, and move review
uses the companion's action tendencies. Story quality uses self-image and the full
card. These accounts describe tendencies. The current conversation can contradict them.

The [compiler][pm.context_render.compiler.plan.Plan.with_identity] fits the
opening before optional history competes for places. Inspect `identity_source_ids`
on the fitted candidate to find its original records. An archived decision can
only show identity evidence frozen at capture. Replaying a request that predates
this capture cannot recover details from a later conversation.

## Follow one judgment in the debugger

Open the character home containing the captured decision. In PowerShell, set `$characterHome` to the directory containing its `ghost.db` and launch the debugger from the repository root.

```powershell
.venv/Scripts/python start_memory_debugger.py --home "$characterHome" --config config.yaml
```

1. Open **Agents**, select **input triage**, and choose a compiled call. Read the actual message roles in order. Click a highlighted identifier or select a phrase to inspect that occurrence.
2. Read **Literal provenance**. The inspector compares the displayed text with the original captured knoxel and the strings returned by tagged Python functions. Click a formatter to open its emitting line.
3. Use **Captured source**, **Committed source**, or **Current checkout** to inspect a revision. The source panel shows the local path, commit and working-tree status. An unversioned file or an older trace can lack a commit. The panel marks this and offers the current file.
4. Open **Selection** to see a candidate's score, admission or omission reason and source revision. **Attempts** shows the provider usage, raw answers, validation diagnostics and HTTP deliveries. **Wire** downloads the exact serialized request.
5. In **Playground**, load the chronological candidate or edit the recipe. **Preview edits** compiles the same frozen input. **Sample model** makes a new model call through the triage validator. **Compare** shows the text diff, selection changes and token estimates. **Optimization** links each recorded experiment or study sample to its evidence.

Playground edits and their resulting traces stay in the selected home. An explicit model configuration enables edits and live samples. Previewing a recipe keeps the ghost's active recipe intact. [Playground][simulation.prompt_debugger.Playground] · [Inspection queries][pm.tools.timeline.studio.PromptInspector]

Open **Optimization → Compare replay calls** to read what two versions received for the same captured input. Choose a model call on each side to inspect an initial request or a repair. In a replay receipt, **Compare replay with captured input** compares the replay against the original character call. [Reading optimization results](timeline.md#interpret-an-optimization)

The `@render_field` and `@render_section` decorators leave the original functions directly callable. A scoped observer records their actual text returns during triage. The inspector checks whether a complete recorded return covers the selected occurrence in the final message. Multiple matches remain visible. If the build lacks a matching return, use **Search repository** to look for the formatting expression. [Source capture][pm.context_render.provenance.RuleCapture] · [Entity claim formatting][workflows.entity_context.projection.render_entity_context]

| Breakpoint | Named state to inspect |
| --- | --- |
| [Workflow entry][workflows.input_triage.steps.run] | The frozen request read from the kernel inbox and the configured model session |
| [Classify][workflows.input_triage.compiler.InputTriageCompiler.classify] | The task contract, active bundle, snapshot, built prompt, validation context and returned assessment |
| [Project the request][workflows.input_triage.projection.capture_triage] | The original sources, record revisions, capability instructions, optional claims and their field-specific citation grants |
| [Prepare inputs][pm.context_render.compiler.preparation.PromptInputs] | The authorized candidate population, query features and any requested external assessments |
| [Select and fit][pm.context_render.compiler.plan.Plan.build_parts] | Candidate scores, required inputs and pinned plan |
| [Finish the layout][pm.context_render.compiler.plan.BuiltParts.finish] | Dependencies, attempted reductions, reasons for omission, measured input estimate and final turns |
| [Execute][pm.llm.prompt_compiler.CompilerRuntime.complete] | The stored wire body, model binding, attempt ID, raw sample, validation errors and accepted answer |

The host owns acceptance and publication. A successful answer can propose a classification, an entity claim or an explicitly requested operation. The workflow validates each proposal against the sources and capabilities it displayed. Its host still checks the live dependencies before committing effects.

```mermaid
flowchart LR
    Inbox["Frozen triage request"] --> Snapshot["Authorized snapshot"]
    Snapshot --> Preparation["Candidate features"]
    Preparation --> Build["Selection and fitted turns"]
    Build --> Trace["Local compiler journal"]
    Build --> Model["Bound chat session"]
    Model --> Validator["Workflow validation"]
    Validator --> Host["Host acceptance"]
    Validator --> Trace
```

## Inspect and replay

Set `$trace` to the SQLite path and `$build` to the ID printed by the debug run. Inspection reads the stored decisions. Exact replay rebuilds the turns from frozen evidence and compares the build, encoded request and hash. Reselection applies a different plan to the captured evidence. A changed assessment recipe can require a new preparation run.

```powershell
.venv/Scripts/python -m dev.tools.prompt_compiler inspect --db $trace --prompt-id input_triage
.venv/Scripts/python -m dev.tools.prompt_compiler inspect --db $trace --build-id $build
.venv/Scripts/python -m dev.tools.prompt_compiler replay --db $trace --build-id $build --mode exact
.venv/Scripts/python -m dev.tools.prompt_compiler export-case --db $trace --build-id $build --output case.json
.venv/Scripts/python -m dev.tools.prompt_compiler replay --case-file case.json --mode exact
.venv/Scripts/python -m dev.tools.prompt_compiler compare --db $trace --build-id $build --against-db $otherTrace --against $otherBuild
.venv/Scripts/python -m dev.tools.prompt_compiler calibrate-tokens --db $trace --output tokens.json
```

The journal records the original workflow input, complete candidate capture, selected views, citation permissions, estimated token budget, exact outgoing protocol, validation attempts and provider usage. The estimate drives fitting. The provider's usage measures the actual call. Include repair attempts when comparing the cost of obtaining an accepted answer. [Build journal and replay][pm.context_render.compiler_trace.ReplayService]

Use `inspect --full` to see each captured input, wire request and raw answer. Use `inspect --failures` to investigate an input that failed during preparation or fitting. A portable case contains the original conversation and evidence. Exact replay can read that case without a character database or network connection.

## Compare selection policies

Jesse can report today that she bought a gift yesterday. The host's capture determines when that report becomes available to Spamuel. When a knoxel represents yesterday's purchase, its in-world end time places it among yesterday's events. An earlier capture can only use evidence available when the host froze it. [Capture and read grants][pm.context_render.compiler.records.RecordEnvelope]

In `workflows/input_triage/compiler.yaml`, `selection` controls which optional knoxels compete for space. The baseline weights normalized BM25 lexical relevance at 0.45 and source salience at 0.55. It uses a score threshold of 0.18 and allows up to ten optional candidates across the pools. The source definitions identify authorized pools. A recipe can add a filter, ranking rule or packing limit to an individual source. Required inputs and the model's token budget still apply. [Authored sources and parameter resolution][pm.context_render.compiler.specification.SpecificationLoader] · [Selection and fitting][pm.context_render.compiler.plan.BuiltParts.finish]

For example, the sibling `hybrid.yaml` inherits that layout and edits the `rank` rule for dialogue and workspace. Its `embedding` input sets `prefilter: bm25` and `max_candidates: 24`. Each pool's lexical shortlist bounds the work sent to the embedding service. The resulting similarity scores contribute to selection alongside lexical relevance and salience. [Candidate preparation][pm.context_render.compiler.preparation.PromptInputs]

The end of the triage layout reads as follows. The preceding frames contain the system instruction, identity, response contract and available capabilities.

```yaml
  - chronological: {sources: [dialogue, workspace, guidance, claims]}
  - citations: true
  - protocol: {source: stimuli}
```

`chronological` merges the selected items from those sources into one history. Captured records use `timestamp_world_end`. Other evidence, such as a claim, uses its projected event time. The history starts with an **Undated** group when needed, then advances by UTC day and time. A change of record scope appears at the transition. The reference guide lists the aliases allowed for each response field, and the complete incoming message follows it. The model can cite a line from history while a human reads the exchange in story order. [History rendering][pm.context_render.compiler.presentation.frame_messages] · [Triage projection][workflows.input_triage.projection.capture_triage]

For an offline comparison, copy the spec, change the optional candidate cap or a ranking weight, and run reselection.

```powershell
.venv/Scripts/python -m dev.tools.prompt_compiler replay --db $trace --build-id $build --mode reselect --spec candidate.yaml
```

A model-backed study calls the same workflow classifier on saved inputs in isolation. Its manifest supplies expected outcomes, scenario splits, profile, limits and release criteria. The study distinguishes reading a stored answer from obtaining a new generation. Use the `compiler-study` dependency group for Optuna and GEPA.

The ghost database stores study events, samples, optimizer state and final reports. Context proposals record their parent recipe and scores. Reflection records the teacher's input, answer and rejected proposals. Pass `--output` to also export study files. A case score measures the checks in that case's manifest. Open the sample to inspect its expected category, controls, evidence and actual response. [Study event storage][pm.context_render.compiler_history.StudyHistory]

```powershell
uv run --locked --group compiler-study python -m dev.tools.prompt_compiler evaluate --help
uv run --locked --group compiler-study python -m dev.tools.prompt_compiler optimize --help
```

An optional source can offer a shorter extract of a captured record. Use `backfill-briefs --help` for the selection options. Backfill copies selected original sentences, keeps protected spans, and records the exact source revision and recipe. The compiler can use the extract when the active source policy authorizes it. Inspect the prepared artifact to see the selected sentences and citation permissions.

A deployment bundle pins a spec to a prompt, character scope, base revision and model profile. Private operator feedback stays in the compiler journal. Promotion requires a release decision and the expected active generation. A rollback selects a retained bundle. The next invocation resolves the active pointer when it starts. [Deployment storage][pm.context_render.compiler_deployment.BundleService]

To try a sparse overlay, put the edits in a YAML file. For example, `params: {candidate_cap: 6}` changes the cap for optional candidates. The `propose-overlay` command takes `--db`, `--base-bundle`, `--patch` and `--reason`. It returns a retained bundle ID for evaluation. An optional limit can be removed by naming its existing path in `remove_paths`, for example `/sources/workspace/cap`.

## Compare the replies a person would receive

Matching a captured triage category measures one decision. To see its effect on the conversation, replay the same incoming message from the same pre-input ghost checkpoint with each candidate. The ordinary companion runtime proceeds through publication or settled silence. The reviewer receives the character, recent dialogue, incoming message, public outcome and retained claims. A separate calculation combines its ratings with the measured elapsed time and token usage. The agent's `optimization.yaml` defines the aspects, their weights and the costs that earn full credit.

For triage, a manifest assigns every checkpoint to a named conversation and split. Reserve whole conversations before comparing candidates. The development mean and declared gates determine the leader. The reserved mean shows how the recipes perform on the other conversations. A failed gate remains visible alongside the numerical score. The capture, message and character fingerprints are checked when resuming an existing run. The replay starts in `simulation.experience_study.ExperienceStudy.run_manifest`.

In the debugger, compare two recipes and open **Public reply score** to see how individual turns, reviewer ratings and measured costs contributed to the development mean. **Changes in the recorded prompt** instead compares the first triage call for the selected shared capture. A recipe's `projection` field names the code path that prepares its evidence. When the identifier changes, **Renderer implementation diff** shows the corresponding source branches and observed rendering functions. Each file identifies its captured or working-copy origin. Input-dependent branches retain their conditions. The recorded prompt shows which text reached the model for that capture.

```powershell
.venv/Scripts/python -m simulation.experience_study $ghostHome $studyId $inputs $result --manifest $manifest --versions V1 V2 V6 --minutes 1200
.venv/Scripts/python -m dev.tools.experience_review export $result $packets
```

Give an independent reviewer the packet directory. Each packet uses fresh reply letters for that case. Its Markdown contains the original rubric and evidence. Keep the answer key beside the original result. To import the second opinion, place one `case-NN.json` in the ratings directory per input. Each file has a case number and a `replies` array. Every reply carries its letter and one integer rating and reason per configured aspect. Import reuses the measured costs and gates. The optional ghost argument adds the completed comparison to the same study in the debugger.

```powershell
.venv/Scripts/python -m dev.tools.experience_review import $result $ratings $secondResult --reviewer "Independent reviewer" --ghost $ghostDb
```

Story dialogue uses the same scoring profile format. Its replay starts closer to the output: each candidate receives one saved Story request and runs through the Story kernel. Supply the corresponding ghost, request and candidate prompt files. The output folder retains each candidate's YAML, drafts, model-call database, judgment and cost. Here the latency covers the Story kernel and the token count covers generation. Compare candidates within that measurement boundary.

```powershell
.venv/Scripts/python -m simulation.dialogue_replay --ghost $ghostDb --request $request --prompts $baseline $trial --output $newFolder
```

## Bind a model

Input triage uses the companion's stage model by default. In the model configuration, `compiler_endpoints` maps endpoint names to connection settings. A `compiler_routes` entry contains a `prompt_id`, an `endpoint_id`, and an optional `ghost_name`. A character-specific route takes priority over the general prompt route. The configured `profile_revision` can identify a checkpoint, tokenizer or template revision that an endpoint's public alias omits. Keep the revision current when replacing that deployment. [Route resolution][pm.llm.workflow_sessions.WorkflowModels.compiler_model]

`load_group_id` identifies deployments that replace each other when activated. A route can specify ordered fallback endpoints and a readiness timeout. The build records the selected endpoint, rejected routes, effective window, model profile and activation epoch.

## Share inference capacity

When two local processes use the same finite model service, their requests compete for the same slots. Give their connections the same `capacity_pool_id`, `max_concurrent_requests`, scheduling limits and cache directory. Each occupied slot reserves an equal share of `shared_context_tokens` when the connection declares that limit. An existing `single_slot_lock` also supports a shared queue beside the lock file. [Connection admission][pm.llm.concurrency.connection_admission]

A new triage request can take the next free slot ahead of queued background work. Requests at the same priority enter in arrival order. After `aging_seconds`, the scheduler admits the oldest waiting request that fits the limits. Under `pool_scheduling`, set `max_per_character` to limit each character's active calls. Set `max_background` to limit private work, optimization and reconsolidation together. Optimization and reconsolidation also have individual limits. [Scheduling settings][pm.llm.config.PoolScheduling] · [Queue selection][pm.llm.capacity_pool.ProcessCapacityPool.choose]

An optional assessment takes its own slot during preparation. It releases that slot before the classifier requests one. To inspect a live wait, break in `ProcessCapacityPool.advance` and open `self.journal`. Its `queue.json` contains the invocation, character, role, cancellation ID, deadline and queue position. An active ticket also records its slot and reserved context tokens. Cancellation withdraws the ticket. After a process exits, the next caller checks the operating system locks and removes abandoned tickets before admitting work. [Shared queue][pm.llm.capacity_pool.ProcessCapacityPool.advance] · [Journal fields][pm.llm.capacity_pool.PoolJournal]
