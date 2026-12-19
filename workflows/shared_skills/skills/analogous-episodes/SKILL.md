---
name: analogous-episodes
description: "Find a genuinely earlier episode with the same dynamic. Separate the event from retellings, compare outcomes and recall one scene accurately."
---

# Recall a comparable episode

Find a time when the character faced a similar choice. Keep the memory separate from today's interpretation. The task wants the recalled episode and what it stirs now.

## Search for the interaction

1. Read the present cue. Identify who did what, what the character wanted, and the uncertainty. For example, someone offers to help after the character has insisted they can manage alone. The key tension may be accepting help without losing face.
2. Search by an observable exchange. Try `memory_memory_search(query="offered help declined", limit=6)`. For a second angle try `memory_memory_search(query="someone took over a task after a mistake", limit=5)` if needed. Substitute the current dynamic. A repeated object or familiar metaphor can hide a different interaction.
3. Look for up to three strong **distinct earlier episodes** as the task requests. If fewer can be found, use the available ones. Exclude the current exchange, predictions about it and its retellings. Use time, participants and the concrete action to group duplicate hits. Three summaries of one incident give one candidate.
4. For a promising summary or belief, follow `memory_memory_sources` to the actual exchange. Open the key IDs with `memory_memory_get`. A graph relation can suggest a habit or boundary. Follow its source to find an occasion where it mattered. Load `memory-graph` if needed.
5. Check what followed. For each candidate, identify the request or choice, response, known result and the character's feeling at the time. Search a distinctive detail from the event if the outcome is missing. A worry beforehand and relief afterward can both be true. Leave any missing stage open.

## Choose a single scene

Prefer the closest dynamic with a supported outcome. Use the same relationship, current concerns and recency to break a close tie. An older incident where the character accepted help reluctantly may fit better than yesterday's conversation about the same project. An incident ending well can be as useful as a failure.

Suppose today's offer concerns a difficult recipe. One memory mentions the same dish at a party. Another shows the character accepting a friend's help fixing a chair, then insisting on tightening the final screw alone. If pride is at stake, the chair episode is the closer match. Use its own setting, people and result. Keep the recipe in the present.

Write the requested short third-person recall. Give one concrete detail, the feeling then, what happened next if known, and the impulse the memory creates now. Avoid importing the outcome or emotional detail of a runner-up. A remembered outcome does not predict the present one. If there is no supported parallel, use the task's quiet response.

Return only the requested fields. Put IDs in `evidence_ids` for the sources you used, including the direct record of the chosen scene if available. Check each number against this attempt's mind view or tool results.
