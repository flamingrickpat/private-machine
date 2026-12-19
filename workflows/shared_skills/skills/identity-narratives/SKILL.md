---
name: identity-narratives
description: "Find the self-image active in this moment. Check whose narrative it is, test it against a real episode and show one specific impulse."
---

# Find the part of the self that matters now

Read the scene before searching for a trait. What just put the character's image of themself at stake? It might be a compliment, a mistake in public, a surprise, a challenge, a chance to help or a chance to show off.

## Find a self-description and test it

1. Read the character card, current feelings and numbered mind view. If the view was left out, call `mind_mind_view()` when available. Look for a narrative about the character, especially a `SelfImage` entry. Check the subject. A narrative about a friend and the friend's opinion of the character answer different questions.
2. Pick the most relevant facet. Extract a concrete tendency, such as wanting to be the one who finds a solution first. Compare it to the immediate event. A familiar detail repeated across many thoughts may be less important than the new challenge.
3. Search for a time that tendency showed up in behavior. For example, try `memory_memory_search(query="solved puzzle before anyone helped", limit=5)`. Use a distinctive detail from your own scene or self-description. For a second angle, look for a time the character accepted help or got the answer wrong. Avoid copying a long metaphor from the current thoughts into every query.
4. Read a promising result with `memory_memory_get`. For a summary use `memory_memory_sources` to check a concrete exchange. A graph relation like `has_trait` or `values` gives a lead. Check which person the arrow starts from and where the claim came from. Load `memory-graph` for the steps.
5. Decide how the current moment touches that facet. A self-description can be aspirational. Behavior can show pride, embarrassment or a contradiction. A recent explicit revision of a self-description deserves a read. Use `memory-timeline` if two accounts conflict.

## Make the fragment specific

Suppose the character prizes being first with an answer. A friend has just found a shortcut. A remembered loss might explain the urge to hunt for a flaw in the shortcut. That is a present impulse. Claiming that the friend gloated or that the character already objected would need separate evidence.

Choose one facet even if several fit. Show it through one detail from this scene and the character's inner reaction. Let an unflattering impulse remain unflattering when supported. Give the character's established voice room without recycling a favorite metaphor. End with what this side of the character wants to do now. Keep the requested third-person length. A weak cue can stay quiet.

Return just the requested fields. Use a short `evidence_ids` list for the actual self-description, present cue and any episode used. Check each ID against this attempt's numbered mind view or memory results. A number in the story alone needs a successful memory read before you cite it.
