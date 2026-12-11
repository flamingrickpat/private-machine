# Prompt compiler

The compiler selects evidence, fits messages to a model budget and records what reached inference. Open the **Agents** tab in the memory debugger to inspect captured calls.

## Bind a model

Input triage uses the companion's stage model by default. In the model configuration, `compiler_endpoints` maps endpoint names to connection settings. A `compiler_routes` entry contains a `prompt_id`, an `endpoint_id`, and an optional `ghost_name`. A character-specific route takes priority over the general prompt route. The configured `profile_revision` can identify a checkpoint, tokenizer or template revision that an endpoint's public alias omits. Keep the revision current when replacing that deployment. [Route resolution][pm.llm.workflow_sessions.WorkflowModels.compiler_model]

`load_group_id` identifies deployments that replace each other when activated. A route can specify ordered fallback endpoints and a readiness timeout. The build records the selected endpoint, rejected routes, effective window, model profile and activation epoch.

## Share inference capacity

When two local processes use the same finite model service, their requests compete for the same slots. Give their connections the same `capacity_pool_id`, `max_concurrent_requests`, scheduling limits and cache directory. Each occupied slot reserves an equal share of `shared_context_tokens` when the connection declares that limit. An existing `single_slot_lock` also supports a shared queue beside the lock file. [Connection admission][pm.llm.concurrency.connection_admission]

A new triage request can take the next free slot ahead of queued background work. Requests at the same priority enter in arrival order. After `aging_seconds`, the scheduler admits the oldest waiting request that fits the limits. Under `pool_scheduling`, set `max_per_character` to limit each character's active calls. Set `max_background` to limit private work, optimization and reconsolidation together. Optimization and reconsolidation also have individual limits. [Scheduling settings][pm.llm.config.PoolScheduling] Â· [Queue selection][pm.llm.capacity_pool.ProcessCapacityPool.choose]

An optional assessment takes its own slot during preparation. It releases that slot before the classifier requests one. To inspect a live wait, break in `ProcessCapacityPool.advance` and open `self.journal`. Its `queue.json` contains the invocation, character, role, cancellation ID, deadline and queue position. An active ticket also records its slot and reserved context tokens. Cancellation withdraws the ticket. After a process exits, the next caller checks the operating system locks and removes abandoned tickets before admitting work. [Shared queue][pm.llm.capacity_pool.ProcessCapacityPool.advance] Â· [Journal fields][pm.llm.capacity_pool.PoolJournal]
