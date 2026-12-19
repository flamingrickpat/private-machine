---
name: memory-timeline
description: "Check corrections, conflicting accounts, time, valid and expired links, and the difference between a plan, a report and a result."
---

# Reconstruct what was true when

First decide which question you have. What did someone believe then? What changed later? What is true now? The same record can answer one and mislead on another.

## Put the records in order

1. Set the boundary from the task. For “what could they have known then?”, keep later discoveries out of that judgment. Stay inside the supplied view. A later correction can explain a discrepancy when the task asks about consequences.
2. Recover the first account. Search by object and action, then open the record with `memory_memory_get`. Read the speaker, type, world time and full sentence including negations. A recollection today can describe an event from years ago.
3. Look for an update. Use the same distinctive object with revised wording. Try the substitute person, new location or updated plan. Look for phrases like “actually”, “I meant”, “changed”, “instead” or “used to”. Searching only for a word like “correction” misses ordinary replies. Try a short second query without the old interpretation.
4. If you have a summary, use `memory_memory_sources` and inspect the relevant originals. A semantic record may end with `Contradicting sources` or `Superseded by`. Open the named IDs. If a link is unavailable, state only what the visible records support. See `memory-graph` for link traversal.
5. For each competing account, identify the speaker, the thing it describes, the time it refers to and the scope. Check whether both accounts can hold for different people, places, occasions or conditions.

Use timestamps and the actual sequence described in the text. Relevance rank, numeric ID and order within a source list cannot establish chronology. A header may only show minutes. If two events share a minute, look for a direct answer, correction or explicit sequence. Keep the order uncertain if the records cannot decide it.

## Read the evidence at the right level

- Dialogue establishes what the speaker said. Preserve who reported a fact and who was being described. “They told me they finished” supports a report.
- A request, promise, attempt and completed action are different stages. For completion, seek a recorded result or a later observation showing the change.
- A thought or self-narrative can explain expectation, fear or self-image. An imagined scene can explain anticipation. Neither establishes that the feared or imagined event occurred.
- An observation of a changing world has an age. For current conditions, use a fresh observation if the host allows one. If only history is accessible, say when the condition was last seen.
- On a GraphEdge, read `Valid from` and `Invalid from` with `memory_memory_get`. Apply a stated starting boundary inclusively and stop using the claim at its invalidation time. An absent boundary leaves the date unspecified. Check newer evidence before applying an old preference now.
- Confidence, repeated summaries and the most recent retelling can all reflect the same earlier mistake. A direct correction by the person describing their own preference usually settles that preference. One person's correction about somebody else's motives can remain contested.

## Worked case

Suppose a summary says the visitor canceled a rehearsal. The task asks whether a room should still be held. Use IDs from your actual results in place of these examples.

1. `memory_memory_search(query="rehearsal cancellation", limit=4)` finds summary 810. `memory_memory_sources(record_id=810, limit=6)` points to message 706.
2. `memory_memory_get(record_id=706)` reveals “I may have to cancel if the bus is late.” Record the condition.
3. `memory_memory_search(query="bus rehearsal moved", limit=5)` finds message 729. `memory_memory_get(record_id=729)` gives the same visitor's later “I meant the bus was canceled. Keep the room.”
4. The instruction to keep the room stands. The bus was reported canceled. Whether the visitor arrived is still unknown. A later summary repeating the old cancellation adds no independent support.

Use the corrected detail in the host's requested form. Cite the correction itself. Include the older record when the change or earlier misunderstanding matters. If a conflict stays open, preserve that uncertainty and avoid a fabricated compromise.
