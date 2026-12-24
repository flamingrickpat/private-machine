# Main cognition

A companion needs time to reconsider an event that changes what matters.
Main cognition brings the event together with memories, feelings, and goals.
Even an [ordinary exchange](ordinary-interaction.md) follows this sequence.
Triage sets the cycle's codelet budget and the number of alternatives per group.

```mermaid
flowchart LR
    A["Stimuli and workspace"] --> B["Group and rate"]
    B --> C["Appraise and retrieve memories"]
    C --> D["Codelets propose connections"]
    D --> E["Build structures and allocate attention"]
    E --> F["Write experience and propose goals"]
    F --> G["Decide and route"]
    G --> H["Commit state and release actions"]
```

[`CycleRequest`][workflows.main_cognition.cycle_work.CycleRequest] carries the input.
[`CycleWork`][workflows.main_cognition.cycle_work.CycleWork] holds intermediate results.
The [workflow role][workflows.main_cognition.steps.run] runs the phases in order.

The story frame gives each mechanism the character card, current workspace,
subjective state, and stimuli. The last instruction specifies the mechanism’s job.
Later phases read workspace changes made by [attention](workspace.md).
The renderer fits the prompt to the serving budget and records evidence selection.
See [context planning](context-planning.md) and the [triage renderer][workflows.main_cognition.phases.triage.render_triage].

## What reaches the workspace from a private experience?

The [experience phase][workflows.main_cognition.phases.experience.run] gives the companion
room to express a reaction privately. Reusing the wording of that reaction in later prompts
can make it an unintended example of how to speak. A second pass asks for the same meaning
in short third-person notes. Only the compact text enters the self shard and the cycle summary.
The compiler trace retains both answers for comparison.

The whole moment and each group in a multi-group cycle get separate conversations.
Each group sees its own story and the shared self context. The phase keeps the new whole-moment
experience out of those group prompts. See the [prompt compiler](prompt-compiler.md#multiple-passes)
for how a follow-up reads the original answer.

To step through the [model call][workflows.main_cognition.phases.experience.experience_continuation],
run this from the checkout with a configured model in `config.yaml`.

```powershell
uv run --locked python workflows/main_cognition/phases/experience.py
```

The default uses synthetic records. Add `--ghost PATH` to read a captured experience from an
unpacked Spamuel home, its `ghost.db`, or a debug trace. The model generates fresh answers using
the current configuration. The source stays read-only and the new trace goes under
`.runtime/dummy_data/`. Replay starts at the saved model input, after story selection.

## How private drafts become knoxels

A private draft can contain a near-complete reply. If it circulates as an example,
later agents may copy its wording. Each participating producer keeps its draft in
`metadata["original_text"]` and puts the compact wording in the knoxel's content.
An inspector can compare both. The workspace reads the content. Recorded dialogue
and observations retain their original wording.

| Producer | What the follow-up can change |
| --- | --- |
| Appraisal | Feeling and reasoning. The accepted axes and evidence stay fixed. |
| Codelets | Recommendation and percept wording, after checking the source excerpts. |
| Goals | Proposed intention text. The first decision supplies the stable key and lifecycle change. |
| Action selection | The selected intent, separately for each group. The router sees the reviewed plan. Speech receives the intent. Executable tool requests keep their original decision. |
| Inner thought | Private monologue, alternatives and nominations. The workflow retains their references. |
| Reflection | A proposed or revised finding. Experiment controls stay with the original decision. |
| Memory reconsolidation | Episode, period and profile summaries. Recorded affect has a separate draft in `original_emotion_description`. |

When several fields belong to the same decision, the [extraction pass][workflows.main_cognition.phases.compact.compact_notes]
checks the returned IDs against the drafts before pairing them. A quiet decision with
no text needs no rewrite. The [runtime][pm.llm.prompt_compiler.CompilerRuntime.complete_rendered]
can continue an accepted answer after a workflow has checked or repaired it.
The follow-up shares the selected context. It still costs a model call, and a short
note can lose meaning. Compare the draft with the content when investigating a change
in attribution, uncertainty or intent.

The runtime commits the cycle before releasing action requests.
Use [the memory debugger](../workflows/inspect-spamuel.md) to follow a cycle
from its workspace into its workflow and model receipts.
