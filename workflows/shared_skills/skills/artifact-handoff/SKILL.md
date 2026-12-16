---
name: artifact-handoff
description: "Verify and return an image, local file, byte payload or remote asset without confusing host and service paths."
---

# Locate the actual deliverable

Match the return type to the delivery method. Preserve the tool receipt.

1. **Inline image in the tool result.** The host keeps these bytes with the call. Refer to the relevant result in your observations. Check only the pixels you received. Avoid an unnecessary second generation.
2. **File you can read in the task workspace.** For a tool writing to this host, request a simple direct child of the task's `outbox`, such as `outbox/sketch.png`. Verify the file exists and opens as the intended format. Keep intermediate work in `scratch`. The host owns `outbox/report.yaml`.
3. **Remote link or service-local path.** A service might run on another computer. Keep its exact URI or identify the server and path. Use a supported export tool if local delivery is required. Record a remote reference when you cannot retrieve the bytes.
4. **Encoded bytes.** Decode an actual complete payload using the declared encoding. Check that the decoded file opens. A truncated display is insufficient. Prefer an export or attachment over pasting a large payload into the conversation.

Compare the finished artifact to the requested subject, quantity and format. Keep technical checks separate from taste. If a viewer is unavailable, say what you verified, such as successful export and file size. Never invent what the artifact looks or sounds like.
