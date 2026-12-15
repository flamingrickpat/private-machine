# Inference limits

Inference can take time even when an event needs immediate attention.
The model connection limits concurrent requests and bounds the prompt and response.
The inference queue admits work according to priority.

| YAML field | Purpose |
| --- | --- |
| `inference_io.validation_attempts` | Maximum samples for one validation decision, including the first. Defaults to 10. |
| `max_concurrent_requests` | Caps simultaneous chat requests admitted by PM to the same endpoint URL. Presets that share the URL use the lowest finite limit. |
| `inference_io.single_slot_lock` | Processes that use the same lock file share one chat slot. Relative paths start beside the model YAML. |
| `request_timeout_seconds` | Includes time queued at the model server. |
| `context_window` and `override_context` | Supply and cap the serving context. |
| `context_input_fraction` | Reserves part of the window for response and framing. |
| `completion_token_limit` | Caps ordinary completions. |
| `retry_completion_token_limit` | Permits a larger completion after output truncation. |

With one slot, an active request holds the slot until it finishes or is cancelled.
Priority decides who gets the next slot. A single cognitive cycle can make many consecutive requests.
Restart the process to raise a previously applied endpoint limit.

In a simulation, each PM persona gets its own configured chat capacity. With one slot,
the persona's cognition, speech, and task workers share the lock in its runtime directory.
Other personas can make requests at the same time. Simulated human messages, direction,
and evaluation use the provider independently of the personas. Embedding requests run independently.

Structured generation and its output repairs share the same sample count. A valid answer ends the decision immediately.
After exhaustion, ordinary interaction can retain a usable decision and choose a sample from the most frequent executable route.
Triage can keep attributable categories without authorizing an operation. Flexible Minecraft plan review can release a structurally valid plan.
The worker still needs evidence of the result before it reports success.

A successful HTTP response can still contain a generation stuck in a loop.
The [chat client][pm.llm.activation.ChatMessage.check_repetition] checks visible prose
for a repeated ending or two unusually frequent words, excluding common English words
from the frequency check. Tool calls, structured answers and private reasoning are exempt.
The [stage model][pm.llm.stage_model.complete_chat_with_retry] logs the rejection and
resamples the same prompt with a fresh seed when the decision has attempts left.

A workflow can select reasoning settings appropriate to its task. The client
translates those settings for the provider. During a live run, use the
[profiler](timeline.md) to compare generation time with waiting time.

- [Model configuration](../models.md)
- [Connection contract][pm.llm.config.Connection]
- [Model client][pm.llm.activation.ChatClient]
