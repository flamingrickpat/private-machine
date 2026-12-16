# Recorded scenario replay

## Summary

A recorded scenario replays one real cognitive situation without paying for the model again.
You record it once against the configured endpoint, then replay it as often as you like.
The replay uses the same classes, the same memory store, the same kernels, and the same control fences as the running application.
Only the model answers come from the recording instead of from a provider.

This answers a question the long live gates cannot answer cheaply: *did this change alter what the architecture does with the same evidence and the same model answers?*
It does not answer whether the model is good, and it does not replace the integrated live gates at the end of a milestone.

The canonical owner is `tests.replay`; start at its package docstring.
The private-loop behaviour it was introduced for is described in [the private thought loop](../subsystems/private-loop.md#what-supersedes-private-work).

## Why it exists

Live gates cost provider money and take minutes.
Editing one control fence and re-running a live gate for every iteration would spend the milestone budget on checking that a loop still terminates.
Resampling the model is also a poor comparison: a difference between two live runs could come from the code or from the model drawing a different sentence.

A recording fixes the model, so a difference between two replays comes from the code.
A recording is also a *sample*: the model is stochastic, so several recordings of the same situation capture several continuations, and a change that only works for one lucky sample is not working.

## What a recording holds

Each sample directory holds:

| File | Content |
| --- | --- |
| `calls.jsonl` | Every model request in call order, with the exact request text, the recorded answer, and the provider usage receipt of each completion |
| `ghost.pickle` | The starting memory store, written before the run and never written again |
| `situation.pickle` | The store at the end of the run, useful for inspection |
| `manifest.json` | Scenario, sample, model, endpoint, revision, request count, summed provider usage, and whether the trace is complete |
| `outcome.json` | The typed scenario outcome: what the run actually did |
| `runtime/` | The kernel artifacts: prompts, reports, and repair samples |

A replay writes `replay-<sample>.json`, `replay-outcome-<sample>.json`, and `replay-<sample>.pickle` beside them and never modifies the recording.
A later replay of the same sample replaces those three files, so copy them first when an earlier replay result must be kept.

### Current scenarios

| Scenario | Situation | What it shows |
| --- | --- | --- |
| `private-baseline` | three private cycles, nothing competes | the uninterrupted inquiry path |
| `private-continuity` | an unrelated ordinary message arrives while a private step is calculating | the step is accepted, not discarded |
| `deliberate-entry` | a selected mental action arrives while a spontaneous inquiry holds the private slot | the spontaneous inquiry is parked with a receipt, the deliberate episode runs to its outcome, and the result is delivered under the action's correlation |
| `deliberate-reflection` | the same entry, with `reflection_review` as the first operation | the reflection step receives the scoped experiment and episode evidence, and the next step inspects a retained episode |
| `private-dwelling` | Jesse answers a long Spamuel message with one short ambiguous line, from a committed cycle with a non-neutral mental state | the private loop dwells on the reply across connected steps, the repeated-concern trigger reads a stalled graph step, and a noticing step carries its recorded activity facts to main cognition while the episode continues |
| `perspective-morning` | a `theory_of_mind` action works out when Jesse is usually available in the morning, from five synthetic Jesse lines and one accepted entity claim about Jesse | a deliberate perspective episode runs through the real stages, each thought prompt carries the accepted claim and the original line behind it, and the outcome reports the finding, the proposed entity revision, and the owner's staging answer |

`private-dwelling` records no model answer as a requirement.
The outcome reports the nominations, the selection, each step's operation, outcome, progress kind, and sources, the stop reason, whether `repeated_concern` fired, whether a later nomination cited earlier private thinking, any felt-state record, and every noticing step with whether it received its activity facts, whether it was delivered as `thought.created`, and whether the trigger stayed quiet afterwards.
A model that declines to dwell, or that makes progress instead of stalling, is a recorded quality result.
See [private loop](../subsystems/private-loop.md#noticing-its-own-thinking).

`perspective-morning` commits one `theory_of_mind` action at the dispatch boundary, exactly like `deliberate-entry` commits its action.
The situation holds one accepted report about Jesse, staged through the real entity owner from the oldest synthetic line.
The action names only the four newer lines, so the oldest line reaches the inquiry through the accepted model and not through the action.
The outcome reports the executed operations, the episode status, the finding or the notice, how many thought requests carried the perspective block, how many of those showed an accepted entry and an entity-evidence candidate, any stored revision claims (kind, layer, confidence, sources), whether any claim is an observation (the validator forbids it), and the real entity owner's rehearsal answer for each proposed batch.
The rehearsal uses a batch that is never committed. A recorded sample ends before main cognition appraises the finding, so it holds no `tom` entry.
A sample without a finding or without a revision is a recorded quality result; the harness never changes a validator or prompt to rescue it.
See [theory of mind](../subsystems/deliberate-mental-work.md#theory-of-mind).

`deliberate-entry` commits the action record and its request itself, as synthetic input at the dispatch boundary.
The harness cannot record a main cycle, so the scenario does not show that main cognition selects such an action.
It names an explicit first operation, because the default one, recall, sends an embedding request.
See [deliberate mental work](../subsystems/deliberate-mental-work.md).

### What a recording cost

The recorder keeps the usage block the provider returned with each completion.
`tests.replay.script.ProviderUsage` holds one receipt, and `tests.replay.script.UsageTotal` in the manifest holds their sum for the sample.
The price is the provider's own reported number, not a wallet reconciliation.
A total is `null` when at least one completion reported no value, because a partial sum would read as a complete receipt.
A recording made before the harness kept usage has no receipt; its manifest states only the request count.

The harness turns the separate prompt log off, because that log draws identity values a replay does not draw.
The receipt therefore comes from [`pm.llm.stage_model.LazyStageModel.complete_chat`][], which returns the provider result that `complete` reduces to text.

## Commands

```powershell
python -m tests.replay list
python -m tests.replay record --scenario private-continuity --samples 3
python -m tests.replay replay --snapshot .runtime/replay/private-continuity-20261114T104837Z
python -m tests.replay compare --snapshot .runtime/replay/private-continuity-20261114T104837Z
python -m tests.replay replay --snapshot .runtime/replay/deliberate-entry-20261114T110610Z
python -m tests.replay replay --snapshot .runtime/replay/deliberate-reflection-20261114T110440Z
```

`record` spends provider money: every sample is one independent live run.
`replay` spends nothing and needs no reachable provider; it serves the recorded answers over a copy of the recorded checkpoint.

The harness reruns itself once under `PYTHONHASHSEED=0`.
Python randomizes string hashing per process, so a set of names prints in a different order in each run, and some of that text reaches prompts.
A replay can only compare identical prompt text if the search order is fixed.

## What determinism requires

A replay must ask the recording's questions, in its order, or the comparison means nothing.
`tests.replay.script.ReplayDivergence` stops at the first difference and reports both texts, so a change that alters a prompt is a loud result rather than a silent cache miss.

Three things made that possible, and each is worth knowing before you write a scenario:

- **Identity is repeatable.** `tests.replay.determinism.deterministic_identities` replaces the process identity source with a seeded counter for the duration of one run. Invocation ids and commit ids reach prompts, so they must repeat.
- **Measured durations are normalized.** `tests.replay.script.normalize_timing` replaces accumulated wall-clock seconds with a placeholder. That number is a receipt of how long the run took, never evidence the model reasons about.
- **The virtual clock starts where the recording started.** The manifest retains it, because every record timestamp, opportunity age, and deadline reads it.

## Deliberate limits

- **Replay proves behaviour, not model quality.** A recorded answer is evidence of what the model said once.
- **A recording is valid only for the prompts that produced it.** A changed prompt stops the replay; re-record to sample the new code.
- **Replay serves the recorded context measurement.** It cannot discover that a newly lengthened prompt no longer fits the context window. A recording does hit the real budget check, so re-record when prompts grow.
- **An aborted invocation cannot be replayed.** A cancellation races the model call, so the recording is a partial trace. The manifest marks such a sample and replay reports `NotReplayable` instead of blaming the current code.
- **Only the modules a scenario steps are exercised.** A scenario that never steps main cognition says nothing about it.
- **Embedding requests are not recorded.** Only chat completions and context measurements go through the scripted model. A scenario that reaches memory search, or that has several displaced questions waiting, sends real embedding requests during a replay too. The recordings made so far reached neither.

## Adding a scenario

A scenario is a small script over `tests.replay.runtime.ScenarioRuntime`.
It states its own starting situation, drives the real modules in an explicit order, and returns a typed outcome whose `summary` is what a replay compares.

The runtime starts no threads.
It calls `BusModule.step(block=False)` in an order the caller states and advances the virtual clock when it wants a timer tick, so the production module graph runs in one thread with no wall-clock scheduling.

When a scenario has to deliver outside input *while a module is thinking*, it installs `ScriptedModel.call_hook`.
That hook fires inside the model call, which is where the running application would also be.
If such an injection cancels work, say so in the outcome's `replay_blockers`.

A replay writes its result files into the snapshot directory and replaces earlier ones.
Replay a copy of the snapshot when the result may diverge and the earlier success should stay readable.

## Related material

- [The private thought loop](../subsystems/private-loop.md) explains what the current private scenarios exercise.
- [Prompt log](tool-call.md) records individual live prompts beside a run; a recording serves a similar purpose for repeated comparison.
- The <a href="../../dev/work_items/beta/beta-b05.md">B05 engineering record</a> holds this harness's first results and their limits.
