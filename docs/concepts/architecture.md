# System map

PM gives a companion a persistent viewpoint. It keeps track of what happened,
what matters now, and what the companion intends to do. These are computational
models of cognition.

## Data

```mermaid
flowchart LR
    A["Chat or world event"] --> B["Stimulus"]
    B --> C["Triage"]
    D["Memory records"] --> E["Selected evidence and workspace"]
    C --> E
    E --> F["Reply or action request"]
    F --> G["Public output or tool outcome"]
    G --> D
```

[Memory](../subsystems/experienced-memory.md) stores events and experiences.
[Context planning](../subsystems/context-planning.md) prepares evidence for a prompt.

## Execution

```mermaid
flowchart LR
    A["Triage this input"] -->|"Effort and evidence"| B["Main cognition"]
    B --> C["Compare options and route the winner"]
    C --> D["Commit state and release actions"]
    D --> E["Public dialogue"]
    D --> F["Managed workflow"]
    F -->|"Observed results"| B
```

The bus passes messages to the modules that own them.
[Input triage][workflows.input_triage.host.InputTriage] judges the new event.
Every [ordinary exchange](../subsystems/ordinary-interaction.md) reaches
[main cognition](../subsystems/cognition.md). A simple reaction needs fewer
options than a decision with competing goals. A reply can accompany
[managed work](../subsystems/managed-work.md) without waiting for its result.

## Evidence

```mermaid
flowchart LR
    A["Accepted memory and cycle IDs"] --> D["Debugger"]
    B["Workflow receipts and prompt logs"] --> D
    C["Profiler spans and chat"] --> D
```

Use the [Spamuel inspection guide](../workflows/inspect-spamuel.md) to see
how a visible reply connects to prompts and workflow decisions.
