---
name: pm-web-inspection
description: Design and verify private-machine operator web interfaces for inspecting a simulation, a ghost, or a prompt optimization. Use when changing the layout, navigation, evidence views, or browser interactions in these tools.
---

# PM web inspection

Start with one question the owner should be able to answer. For example, “Why did input triage classify this message as critical?” Open an existing capture through the same entry point the owner uses. Follow the message to its cycle, call, compiled prompt and supporting knoxel. Use the point where that investigation becomes difficult to choose the change.

## Workspace and navigation

- Use the memory debugger's [light workspace palette](../../../pm/tools/inspector/static/theme.css). Keep controls close to the data they affect. Spend extra width on readable evidence, a timeline or a comparison. Keep labels and bars at readable sizes as the viewport grows.
- An asynchronously loaded view should acknowledge the click immediately and identify work in progress. Distinguish an empty result, an active filter, a failed request and a ghost with no model configuration.
- Let readers search and sort the relevant dataset across pages. Keep the active ghost, filters, selected rows, scroll and keyboard focus when opening evidence or returning. Provide a direct link for reopening a useful selection or comparison.
- Use the [shared knoxel inspector](../../../pm/tools/inspector/static/knoxel-inspector.js) wherever a view identifies a record. Offer the full **Record** and **Relations** views over the current screen. Use the [shared type markers](../../../pm/tools/inspector/static/record-links.js) so the same record or feature subtype reads consistently in a chat, a graph, or a collection.

## Choose the interaction that matches the evidence

| What the owner is reading | Interaction to preserve |
| --- | --- |
| Conversation | Open at the latest message. Keep messages in chronological order and speakers visually distinct. Load history above the oldest visible message and preserve its position. Follow new messages while the reader is at the bottom. Keep the selected message beside its cycle evidence. |
| Execution | A cycle click isolates it. Checkboxes add cycles to the same horizontal wall-clock timeline. Keep overlapping work aligned across workflow or native thread lanes. Allow zoom, pan and selection of short spans. Put the selected operation, its call tree and evidence in a resizable detail pane. Expose the source of inferred links and gaps in timing. |
| Mental state | Use the recorded vector and its declared channels. Provide a searchable, grouped channel picker, a compact chart, and both fitted and full-scale axes. Preserve missing samples as gaps. Prefer a maintained chart library for plotting, axes and scaling. |
| Optimization | Draw parentage left to right with named versions. Place lineage and diff side by side when space allows. State what a score measures and show unrated attempts distinctly. Compare any two saved versions as **Before** (−) and **After** (+). Offer annotated field changes and the full recipe YAML in unified and side-by-side views. |
| Compiled prompt | Show the messages in model order with readable line breaks. Let the reader expand each section to inspect its knoxels, rendering rule, source path and revision. Identify a working-copy fallback. Link an optimized recipe to its run. Keep the exact payload available for final inspection. |

Use the [debugger walkthrough](../../../docs/subsystems/timeline.md) for entry points and current behavior. A simulation opens the same ghost inspector as the standalone debugger.

## Open current evidence

Start `start_memory_debugger.py --home HOME` on a local copy of a character
home or a run's `participants/primary` directory. Keep logs and replay packets
beside `ghost.db`. Pass `--config` with an absent path and check for `READ ONLY`
when inspecting without a model. Use `start_simulator.py --home .runtime` for the
workspace. Inspect a recent exchange in [Spamuel's debugger](../../../docs/workflows/inspect-spamuel.md).
The older screenshots in the README illustrate a different capture.

Check **Overview** counts against the home. Trace one message through **Chat**,
**Relations**, **Records** and **Agents**. Inspect the compiled prompt, source
IDs, actual image parts and provider attempts. Distinguish missing capture
data from a rendering fault. Check that the **Optimization** view explains a
ghost with no studies as well as one with results.

## Verify the return trip

Render the actual app against a representative ghost. Use Playwright with Chromium or another available browser. Inspect screenshots at narrow and ultrawide widths, then operate the controls. For a changed investigation, open evidence by keyboard or pointer, follow one reference, close it and check which item has focus and which data is still visible. For a comparison, swap the versions and verify the signs reverse. For scrolling history, load an older page and observe the same message before and after the prepend.

Report the capture, the interaction exercised and the observed result. A missing capture or unavailable browser belongs in the verification report.

## Check a cycle graph

- Compare **Profiler** and **Cycle flow** by span ID. From a timed action selection, open the exact operation, read its available inputs, output and constraint, and return to the same bar. Check a short overlapping operation too. Keep inference, recorded links, omission, and current checkout limits distinguishable.
- Follow a dialogue knoxel through triage. Inspect CSM membership, a codelet, an attention result, a GWT shard and a deferred or completed action. Follow an old intention revision into the shared inspector. Relations points toward referenced IDs. Flow orders a succession from predecessor to successor.
- Exercise multiple cycles, type filters, a dense memory neighborhood, layout changes, card dragging, edge evidence, center and fit. Check that edges stay behind card text and readable content survives at the default zoom. Verify the screenshot with an independent reader. Use the same graph bundle from both mounts. Build it with `npm.cmd --prefix pm/tools/inspector/graph run build` after installing its locked packages.
- Test **Ask debugger** from more than one tab with the real configured model, including a no-match question. Verify a returned target against the underlying ID and confirm that queries leave the checkpoint unchanged. Report the scope of any phrase search and its time basis.
