---
name: main_cognition
driver: {kind: python}
human_resolver: {mode: forbid}
state_policy: {mutation_model: append_only}
failure_policy: {max_attempts_per_phase: 1}
roles:
  phase:
    skill: workflows/main_cognition/steps.py
    tools: []
    result_contract:
      type: json
      schema:
        status: {enum: [done]}
        summary: string
phases:
  - name: cycle
    kind: role
    role: phase
    on_status: {done: stop}
    on_invalid: {action: stop}

---

# Main cognitive cycle

One kernel role runs the ordered Python phases in memory. All phases share one
`CycleWork` object (see `workflows/main_cognition/cycle_work.py`). Intake validates
the request once. Ordinary conversation follows the same cycle as work requests.
The private story prefix supplies the situation for each group.

- intake groups the stimuli by entity, workflow, or self.
- triage sets the shared codelet budget and rates each group. Its category
  allocates one, two or three options. Appraise checks the open expectations
  and appraises the events.
- retrieve and the codelets fill the current situational model (CSM). The
  structure builders bind its items, and attention moves them into the
  workspace shards.
- experience writes the subjective experience into the self shard tail.
  goals reads it.
- decide compares distinct effects for each unclaimed group. It can select
  one option or take no action. The case for each option stays private.
- route checks the winner against available workflows and resource conflicts.
  A reply may include separate independent Minecraft work. The speech writer
  gets the purpose and permitted facts. The worker gets its own instructions.
- commit writes the final report. The host commits the write batch and then
  publishes the released dispatches with their expected reactions.

A role with a Markdown skill runs as a pm-coder agent, so a later item can
insert an agent phase between two phases.

Each phase runs once per cycle. Invalid model output gets repair turns inside
the phase. Exhausted repairs stop the run, and the module retries the whole
cycle from fresh state. Other errors stop the application.
