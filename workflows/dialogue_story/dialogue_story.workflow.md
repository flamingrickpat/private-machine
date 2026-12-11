---
name: dialogue_story
driver: {kind: python}
human_resolver: {mode: forbid}
state_policy: {mutation_model: append_only}
roles:
  story:
    skill: workflows/dialogue_story/steps.py
    tools: []
    result_contract:
      type: json
      schema:
        status: {enum: [done]}
        summary: string
phases:
  - name: story
    kind: role
    role: story
    on_status: {done: stop}
    on_invalid: {action: stop}
---

# Story dialogue

The system names the story writer. The first user message carries the stable
character background. Later assistant turns contain the attributed words
actually spoken by all entities, including the partner. User turns direct
the scene with chronologically placed cognition, observations and time. A
retry appends concise private director's notes to the frozen scene. The
attempt report retains the draft and review. The caller owns public delivery.
