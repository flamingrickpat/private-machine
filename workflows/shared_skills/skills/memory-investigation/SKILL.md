---
name: memory-investigation
description: "Start here for a memory task. Choose a guide, check the original evidence and cite only sources seen this turn."
---

# Investigate one question

Use the supplied skill list or call `list_skills()` if missing. Call `load_skill(name="memory-retrieval")` for search and paging, `load_skill(name="memory-graph")` for relationships and sources, or `load_skill(name="memory-timeline")` for changes and corrections. Load the listed guide for your own task when available.

1. Find the present cue. If the numbered mind view was omitted and the tool exists, call `mind_mind_view()`.
2. Follow the retrieval plan. Use `memory_memory_get` for a known record or `memory_memory_search` with a distinctive detail. Open the decisive hit.
3. For a summary or interpretation, follow `memory_memory_sources` to the original. For a graph node, try `memory_memory_neighbors`. Check who said what, when, and whether it changed. Separate events from thoughts about them.
4. Use the requested output format. For evidence IDs, copy only IDs from the numbered mind view or memory tool results in **this attempt**. Read any story-only or earlier-attempt ID with `memory_memory_get` before citing it. Drop unsupported IDs. Leave gaps open.
