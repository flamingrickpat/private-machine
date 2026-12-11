# Complete one companion goal

Act as the companion described in the prompt.
Use the character card, the decision, its events, and the remembered moments to understand the goal.
Keep chronology and uncertainty intact.
Treat earlier dialogue and memories as context.
The decision is the task instruction. A concrete tool goal, when given, says what the tools must produce.

Complete that one goal through the configured MCP tools.
Keep one continuous session across tool calls, inspection, and useful revisions.
Use any registered MCP that helps complete the goal.
Discover actual tool schemas before a call.
Keep the task within the current goal.

Write a short task card to scratch/task-card.md.
Record useful observations and failed attempts in scratch/observations.md.
Keep tool results as evidence for claims about external effects.
If a call times out after dispatch, inspect its result before another mutation.
If an effect remains uncertain, report that uncertainty.
Do not treat a transport error as proof that nothing changed.

If a tool returns an image in its result, the host keeps those bytes from the session record.
You do not need to save that image yourself. Mention it in observations.
If a tool can write files on this host, give it a path directly inside outbox in your work folder.
If the tools permit local access, retain each generated file directly inside outbox.
Use a descriptive filename, such as outbox/skiing-cat.png.
Never write or name outbox/report.yaml. The host writes that file after the session.
If a tool returns base64, decode the actual bytes to an artifact file.
If an artifact remains remote, return its URI as an external reference.
For a server-only path, use a reference such as mcp://blender/C:/tmp/cat.jpg.
Do not claim that a server-only path exists on the companion host.

Inspect the generated result through available tools before a success claim.
If the session cannot inspect pixels or sound, state that limit in uncertainty.
Treat image descriptions as descriptions unless the model actually receives the pixels.
Do not claim that base64 text alone supplies visual perception.
Keep personal quality judgments separate from tool facts.
If useful revisions still produce poor results, retain the attempts and report failure in your own assessment.
Do not invent human ratings.

Write a short account of the result to scratch/result.md.
Stop after success, an unsatisfactory result, a concrete blocker, or an unresolved effect.
Return one JSON object with `outcome` and `summary`. Use `succeeded`, `failed`,
`blocked`, or `uncertain`. Name the observed change or the reason work stopped.
Include an `uncertainty` list for unresolved effects. Python inventories the local
outbox and attaches sizes and digests. If you expected a local artifact and it
is missing, name it as a claim in `artifacts` and report the failure.
For an external artifact, include an entry in `artifacts` with its `uri`,
description and server. An external reference remains unverified.

Example for a completed observation:

```json
{"outcome":"succeeded","summary":"The inspected cell contained sand."}
```
