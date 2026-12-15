# Experienced memory

A companion needs a record of what happened and what it made of the event.
PM saves dialogue, observations, and accepted cognitive changes in its memory
store. Later cycles can use that evidence to recall an experience or revise a goal.

```mermaid
flowchart LR
    A["Dialogue and world observations"] --> B["Accepted records"]
    B --> C["Retrieval and attention"]
    C --> D["Current workspace"]
    D --> E["Experience, goal, or action"]
    E --> B
```

A cycle reads a stable view. It commits related state changes together before
releasing actions. Retrieval can use cached embeddings and record relationships.
The workspace carries selected records into later decisions.

## Similarity across model changes

PM records the embedding profile and the fitted dialogue echo threshold in
`ghost.db`. A new profile triggers an encoder check and re-encoding. A change to
the calibration data or fitting rule alone triggers a new fit. A prepared
Spamuel simulation seed carries the result into later forks.

`pm/memory/echo_calibration.json` contains 4,000 distinct synthetic utterances.
Of these, 1,873 come from archived conversations and 2,127 from generated
scenarios. Only the 6,632 labeled same-speaker comparisons contribute to the
fit. The cutoff maximizes the mean of the true positive and true negative
rates using the precision of the stored vectors. Similarity is a cue to the
codelet selector. Repeated scenery and shared vocabulary can still produce
false positives.

- [Finding pictures from words](multimodal-records.md#finding-a-picture-from-words)
- [Memory store][pm.memory.store.MemoryStore]
- [Workspace and attention](workspace.md)
- [Episode formation, calendar summaries, and sleep](character-import.md#memory-reconsolidation)
- [Experience consolidation](memory-consolidation.md)
- [Inspect Spamuel’s final memory](../workflows/spamuel-baseline.md)
