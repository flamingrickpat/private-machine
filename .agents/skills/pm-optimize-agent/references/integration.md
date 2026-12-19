# Where the integration lives

**Permanent owner instruction for Dialogue Story.** The assistant is the writer of all entity dialogue. Only real, attributed utterances go in assistant turns, including the newest line from the partner. The user is the director. Put the stable character frame in the first user turn. Interleave subsequent speech with world-time-ordered user turns for private features, memories and GWT. On a Story retry, reuse the fitted original scene and append only concise director notes at the end of the last user turn. The rejected draft and reviewer's reasoning are diagnostic records. Verify these boundaries on the provider wire for every Story recipe.

Start with `start_optimizer.py --help` and the live role registry in `simulation/studies/targets.py`.
Trace a saved decision through the matching study, evaluator and consumer. For
the original triage implementation see `git diff 4fb59ed bd6037e -- workflows/input_triage workflows/companion.py workflows/cognitive_control/host.py`.

| Responsibility | Read in this checkout | What to verify for the new agent |
| --- | --- | --- |
| Capture and ownership | `workflows/input_triage/host.py`, `schemas.py`, `entity_updates.py`, `steps.py` | Capture the exact authorized input and available capabilities at the decision boundary. The owner still commits the result. Capture once before later memories or replies can contaminate it. |
| Evidence and output | `workflows/input_triage/projection.py`, `references.py`, `compiler.py` | Trace `TriageTarget`, `InputTriageCompiler.classify` and `TriageReferences.from_prompt`. Define this agent's own task contract, allowed references per field and mapping back to host types. Recheck quotes against both displayed and original evidence where quoting is required. |
| Editable recipe | `workflows/input_triage/compiler.yaml`, `chronological-refined.yaml`, `hybrid.yaml`; `pm/context_render/compiler/` | Use the current YAML reader and validate the resolved spec. Declare named blocks, authorized pools and bounded tunables. Use existing BM25, salience and optional embedding rank inputs where useful. Show the selected, omitted and mandatory evidence after fitting. |
| Live model | `workflows/companion.py`, `pm/llm/workflow_sessions.py`, `pm/llm/prompt_compiler.py`, `pm/utils/llm_validation.py` | Bind the correct workflow, character and model profile. Use the same typed validation path in live and replay calls. Check effective thinking and repair settings against provider receipts. Triage's policy exposes `max_attempts_before_disable_thinking` (default 4); unset reasoning effort leaves the effort to the model. |
| Replay and scoring | `simulation/studies/targets.py`, `search.py`, `sampling.py` and `evaluation/` | Follow the target’s real replay. Inspect the input grant in `guest_view.py`, decision and immediate consequence, controls, coverage, critical errors and disposition in `selection.py`. |
| Proposals | `simulation/studies/settings.py`, `gepa_search.py`, `search.py` | Include the authored control. Check which of GEPA and swarm ran, exactly what changed and whether the model saw the changed evidence. |
| Inspection and adoption | `start_optimizer.py`, `simulation/ghost_optimization.py`, `simulation/ghost_inspector.py`, `simulation/studies/deployment.py` | The CLI defaults to input triage. Select the intended role explicitly. Check its runtime binding and the scope of any deployment. Source research exports evidence and leaves the companion unchanged. |

### Check a real history first

```powershell
$character = Read-Host 'Character home containing ghost.db'
uv run --locked --group compiler-study python start_optimizer.py --home $character --agents all --inventory
uv run --locked --group compiler-study python start_optimizer.py --home $character --agents input_triage --config config.yaml --dry-run
```

For research, inventory a participant archive with `--mode research`.
Check its controller metadata, replay packets, serving profiles and complete
scene intervals before interpreting a zero count. Review the projected work
before starting generation. For a pm-coder role inspect the catalog, preloaded
guides, live tool schemas and permissions alongside the editable instruction.
They can change the answer even when the recipe is identical.

### A chronological recipe

In the v2 authored syntax the chronological container is a **layout entry**. For example, triage uses `- chronological: {sources: [dialogue, workspace, guidance, claims]}` after its fixed frame and before its new stimuli. The source definitions control eligibility and retrieval. Chronological presentation is applied after selection. For a summary written today about yesterday, use the known `timestamp_world_end` of the summarized event when placing it. Indicate the interval or unknown time when it matters. Preserve deterministic tie order. Inspect the final fitted messages with a deliberately late-written summary.

A source projection can change wording, attribution or the placement of feelings while producing a one-line YAML diff. Inspect the resolved recipe, projection source revision, **and the actual messages** on both sides. Verify the new prompt uses the intended evidence on replay and on a fresh causal call.

### Choose the replay boundary

For a targeted investigation outside a standard study, inspect `simulation.dialogue_replay` with `--help`. Its single-case entry point takes a captured request, matching ghost, candidate prompts, profile and output directory. Its batch entry point takes a manifest that pairs each request with its own ghost. For a decision like triage, `simulation.experience_study` takes a source ghost, existing study, input snapshots, destination, version list and case manifest. It measures the branch through the resulting public turn. These runners accept different inputs because they answer different questions.

For a binder or feeling codelet, freeze the inputs as seen at that phase, run the real phase, and inspect its typed result and downstream use. Reuse `ExperienceProfile`, `Judgment` and `rank_outcomes` where their semantics fit. The existing `rate_outcome` constructs a public-conversation prompt. Give a private-artifact reviewer the actual candidates, selected product and consumer evidence with its own anchors. Validate a small matched replay before scheduling the larger simulation.

### What the owner should see

Open an actual character home in the memory debugger. From the agent, open one causal call. From its optimization study, select the same captured input and compare two versions side by side. Read their first calls, then a repaired call, its output, and its validator diagnostic. Check that the view distinguishes original captures, isolated replays, host exhaustion, accepted model output and any omitted work. Replay calls should be opt-in in the ordinary agent history. Show additional retries, provider cost, ranking criterion, split and reviewer; distinguish final rank from raw agreement. Verify any adoption by inspecting the binding on the next live call and confirming rollback can select the previous recipe.

Keep readable case packets, raw receipts, local model configuration and independent reviewer sessions in the ignored runtime area or an owner-selected external folder. The source tree should contain the baseline, recipe, rubric and reusable implementation.

For a readability check, give a blind reviewer the fitted prompt. Ask them to identify the speaker, current question and eligible actions from the prompt, then point to the exact lines it used. Try the same questions on the other version before revealing scores. If a reader has to guess where history ends or cites private speculation as an observed event, inspect that section of the wire prompt. The saved exchange is useful debugging evidence; a favorable critique alone does not establish improved behavior.
