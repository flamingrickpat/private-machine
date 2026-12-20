# Main cognition

A companion needs time to reconsider an event that changes what matters.
Main cognition brings the event together with memories, feelings, and goals.
For routine conversation, see [ordinary interaction](ordinary-interaction.md).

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

The whole moment and each significant group in a multi-group cycle get separate conversations.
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

The runtime commits the cycle before releasing action requests.
Use [the memory debugger](../workflows/inspect-spamuel.md) to follow a cycle
from its workspace into its workflow and model receipts.
