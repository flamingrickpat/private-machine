---
name: check-effects
description: "Handle an interrupted command, partial success, stale evidence or a contradiction before trying again."
---

# Did the operation actually happen?

First decide which situation you have.

| Last response | Next check |
| --- | --- |
| Missing parameter, unknown name or bad type | Read the exposed schema again. Correct the specific argument. Do not copy a made-up tool name from an example. |
| The service rejected the operation | Read its reason. Check permission, target, prerequisites or state before attempting a different method. |
| Timeout, lost connection or cancellation after dispatch | The outcome is unknown. Find the operation ID, destination or state that would prove the effect. Read it before retrying. |
| The service accepted or queued the operation | Read status for that same operation. If still running, respect the offered wait or progress mechanism. |
| The service completed only part of the task | Check what remains. Keep successful parts. Retry only the missing part when the task still permits it. |
| Two sources disagree | Compare their times, subject, scope and units. Prefer the observation that directly measures the requested effect. Keep the conflict visible if unresolved. |

## Worked decisions

- A creation command times out. A fresh lookup finds an object with the returned ID. Open it and compare the requested properties. Avoid creating a duplicate. If only a similar name matches, check ownership and time first.
- A service says “sent” but offers no receipt. Report submission. Leave receipt or delivery uncertain until there is evidence.
- A result contains an image ID. If an image was actually attached you may interpret the visible parts. An ID alone can help retrieve it with an available tool. If retrieval is unavailable, state that limit.
- You were asked to check a condition and act only if it holds. A failed read leaves the condition unknown. Stop or use another authorized observation.

When considering another call, name what would be different. Repeating an identical failing request without a changed input, state or reason to expect recovery rarely helps. If no independent check exists and retrying could duplicate an effect, report what was attempted and what is unresolved.
