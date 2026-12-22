# Follow a decision through a captured cycle

The owner's investigation starts with a message, a slow bar, an intention, or a repeated phrase. It should end at a concrete model input, recorded output or an explicit gap. Keep cognition and its persistence unchanged while investigating the design.

## Plan

1. Both mounts call `GhostInspector.get` and `.post`. The current `MemoryIndex` sees only heads, so Relations loses historical records such as #11347. Include snapshot history for detail and references and keep the catalog's head search distinct. Extend `NeighborhoodQuery` with an explicit record set for induced graphs. Keep existing directed fields. Supply full node contents and revision state.
2. `GhostActivity.profile(ProfileQuery)` already correlates receipts. Name operations with recorded evidence. Add `cycle_flow(activity: GhostActivity, cycles: tuple[int, ...]) -> CycleFlow` in the inspector. Use the same span IDs, explicit record IDs, cycle membership and distinguish inferred connections, current code and missing evidence. Timed overlap alone does not establish a data dependency.
3. Replace the SVG in relations.js with one typed React Flow bundle shared with a Cycle flow tab. Serve local flat assets through the existing mount. Use cycle selection, graph layout, filters, and a resizable evidence pane. Reuse the knoxel dialog and link both directions to the profiler. Keep large graphs navigable at readable zoom.
4. The workspace owns a temporary chat and sends selection with each explicit question. `InspectorAssistant.ask(AssistantRequest, connection)` in simulation uses configured pm-coder with scoped MCP queries and navigation results. Validate at the boundary, expose status and cancellation, disallow arbitrary URLs, writes, shell and unrestricted file access. No config means no model. Do not mount new servers.
5. Check on literal4-20261220-0504-jesse-spamuel attempt 1 primary evidence. Compare query results to SQLite, inspect multi-cycle navigation, filters, dialog return and model tool behavior. Review desktop and narrow screenshots independently. Type-check and build assets and manual.

The main risks are confusing history with active state, inferring causes from concurrency, overloading the layout, and the model mistaking archived instructions for user intent. Keep evidence paths inspectable. Decisions about behavior streams and new memory mechanisms stay with the owner.

## What the recording showed

The read-only projection uses profiler span IDs, saved cycles, workspace turns, knoxels and lifecycle receipts. The operation panel separates current limits from the captured instruction and output. In cycle 819 the recorded action selection prompt allowed one plan or an empty list. The response had one plan. The recorded dispatch history distinguishes deferred action #11499 from action #11508 and its published message #11516. Click **Routing** to inspect the group decisions.

Three records mention list-keeping. #11467 supersedes #11347. #11407 has no recorded family link to either. A screenshot review misread the connection across the middle card. The revised graph states the IDs on each end and marks the disconnected record. The local model then identified all three correctly, although its generic explanation of arrow direction was inconsistent. Read the stored field on the edge.

## Verification

- Projected all 816 catalog cycles in batches from the owner's literal4 Spamuel attempt 1 primary checkpoint. Cycle 819 had 518 nodes and 2,893 links before filtering. The recorded and current limits, inferred text matches and missing capture evidence are labeled separately.
- Ran nine focused tests including the live configured model and the real MCP server. The flow, timing and record views share links to captured IDs. The 12:30 local query found no triaged input within ten minutes and stayed on the selected intention.
- Built the TypeScript bundle and checked the changed Python files with Pyright, Ruff and the repository readability check. Built the manual with strict MkDocs and inspected the rendered guide.
- Browser entry point is `pm/tools/inspector/graph/inspect.mjs`. Set `DEBUGGER_URL` to the standalone debugger for this home, and `ASK_DEBUGGER=1` for two real questions. Run from the repository root with Node and Playwright Chromium available. Local screenshots, browser logs, model reviews and the database digest are in `.runtime/flow-debug/`.
- Exercised the standalone debugger. The simulator uses the same inspector. A full simulator run and an interactive PyCharm session were outside these checks.
