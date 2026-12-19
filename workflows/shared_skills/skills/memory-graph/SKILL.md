---
name: memory-graph
description: "Trace a summary to original sources. Find a graph node, follow incoming or outgoing relations, verify a claim and avoid scanning a large person's entire history."
---

# Trace a claim through memory

You have two ways to follow a link. Choose the one that answers the question.

- “Where did this claim come from?” Use `memory_memory_sources` on the claim, summary or interpretation. It follows references inside records. This works even if graph tools are absent.
- “Who prefers this, who requested it, or what else is connected to it?” Find a graph node and use `memory_memory_neighbors`. It follows directed relations between nodes. Then check the evidence behind the relation.

Use the actual IDs returned by this session. All numbers and objects below are invented to show the procedure. Tool calls use their full MCP names.

## Trace a summary to an original

1. Read the claim with `memory_memory_get(record_id=610)`. Decide exactly which part needs support. One paragraph may describe several people and events.
2. Call `memory_memory_sources(record_id=610, offset=0, limit=8)`. Only the integer `record_id` is required. Offset counts **records** from zero. The default limit is 8, bounded by the view's search limit. Use a smaller page for a broad summary.
3. Read the entries under `Supporting sources for 610`. Each gives a source ID, type and up to 240 characters of content. The tool follows typed references through multiple levels. It removes duplicate IDs, excludes the starting record and sorts by numeric ID. You may see people, parent summaries, related claims, contradictions and originals together. The list alone cannot tell you which record proves the claim or how close the link is.
4. Pick a likely original by its words and type. Call `memory_memory_get(record_id=503)` to check the full text, speaker, time and origin. For a statement, look for the actual utterance. For an action, look for an observation of the result. For a feeling, a private thought can be the best direct source.
5. If the result ends in `More sources`, continue with the indicated offset, for example `memory_memory_sources(record_id=610, offset=8, limit=8)`. Keep the same record ID. A header alone means that page contains no visible linked records. Search for a distinctive phrase instead of guessing nearby IDs.

One episode can produce a summary, a belief and several reflections. If these repeat a sentence from one speaker, count one report. A contradictory source deserves a read even when the heading says “Supporting sources”. For conflicting versions load `memory-timeline`.

## Enter the graph at a useful point

Check that `memory_memory_neighbors` is available. If uncertain, `memory_memory_view()` shows whether graph search is enabled and which types are present. There is no separate graph search command. Use `memory_memory_search(query="quiet carriage", method="lexical", limit=6)` or search by meaning when wording differs.

Read the type in each `Source` header.

- **GraphNode** represents a particular person, object, place or topic. Read it with `memory_memory_get` to check its name and description. This ID can be an endpoint of a relation.
- **GraphEdge** is a claimed relation. Read it directly. The `Relation` line gives two endpoint IDs and a label. Its own ID identifies the claim. Use that ID for `memory_memory_sources`, and an endpoint ID for `memory_memory_neighbors`.
- **ConceptNode** describes a broader concept. Search the concrete name from its description or inspect its sources. A concept, a speaker's entity ID and a graph node can all refer to the same person through different IDs.
- **Feature, Narrative, SemanticRecordKnoxel, MemoryClusterKnoxel** and other memory hits can supply a phrase, account or source. Follow their references or search the distinctive noun. Calling neighbors on ordinary dialogue rarely finds a graph relation.

When you have a useful edge already, inspect it first. When a person has hundreds of outgoing edges, start from the more specific endpoint, such as a destination or preference, and look at incoming relations. Search matches node names and edge statements. A bare relation label may never appear in the searchable text.

## Read the direction correctly

`memory_memory_neighbors(record_id=430, direction="both", offset=0, limit=8)`

Only the integer ID is required. The optional arguments shown are the defaults. Direction is relative to that ID.

- `incoming` keeps arrows **ending** at the given ID. If 430 is a place, this can find people who prefer it.
- `outgoing` keeps arrows **starting** at the given ID. If 420 is a person, this can find what they prefer, value or request.
- `both` shows either direction. Read each arrow before assigning roles.

A result can look like this.

```text
Relations for source 430:
Source 551: 420 --prefers--> 430
The traveler prefers a quiet carriage on early trains.
```

Here **551** is the edge, **420** is the person and **430** is the object of the preference. The words after the arrow may qualify the claim. The early-train condition matters. A `requests` relation records a request. An `intends` relation records an intention. Neither proves completion.

Offset counts **relations after the direction filter**. The graph has its own page limit, normally 16. Use a small positive limit. If a `More relations` line appears, keep the same direction and use the exact next offset, for example `memory_memory_neighbors(record_id=430, direction="incoming", offset=4, limit=4)` after a page of four incoming relations. Switch direction with offset zero. Results do not promise time or relevance order. A header alone gives no relations for that page and direction. Check the ID type, try the other direction if relevant, or return to search.

## Worked investigation

The question is whether a traveler wants a quiet seat for tonight. You already have a record of the evening trip.

1. `memory_memory_search(query="quiet carriage", method="lexical", limit=6)` finds a GraphNode with ID 430. If a relevant GraphEdge is returned, you can skip straight to reading it.
2. `memory_memory_get(record_id=430)` confirms the object. `memory_memory_neighbors(record_id=430, direction="incoming", limit=4)` shows the example above.
3. `memory_memory_get(record_id=420)` checks the traveler. If several people are present, match the name to the current speaker. A preference belonging to a companion cannot decide the traveler's seat.
4. `memory_memory_get(record_id=551)` reads the whole relation. Check for `Valid from` and `Invalid from`. The neighbors list omits these. Missing dates leave the interval uncertain. An expired edge can still explain an older decision.
5. `memory_memory_sources(record_id=551, limit=6)` gives possible originals. Open the relevant message with `memory_memory_get`. Suppose the traveler asked for quiet **only before breakfast**. That is useful background. Tonight remains open.
6. If tonight matters, search for the specific evening trip and read any newer instruction. Use the direct request for this journey. Keep the older preference scoped to mornings.

Stop once the decision is supported or the missing fact is clear. A second hop is useful when it resolves a specific uncertainty, such as whether the location on a relation is the location in the task. Avoid following every edge from a person. Keep track of IDs already visited. A loop back to the same claim adds no evidence. Cite the original records you relied on according to the host's format.
