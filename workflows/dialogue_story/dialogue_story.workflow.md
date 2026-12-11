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

The writer receives the character, dated evidence and attributed public
dialogue. The source recipe assigns assistant turns to the companion and
places the current partner message at the end. Each sampled draft and its
context selection are recorded. The caller owns public delivery.
