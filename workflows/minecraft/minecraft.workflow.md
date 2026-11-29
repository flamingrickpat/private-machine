---
name: minecraft
driver: {kind: python}
human_resolver: {mode: forbid}
state_policy: {mutation_model: append_only}
roles:
  body:
    skill: workflows/minecraft/steps.py
    tools: []
    result_contract:
      type: json
      schema:
        status: {enum: [done]}
        summary: string
phases:
  - name: body
    kind: role
    role: body
    on_status: {done: stop}
    on_invalid: {action: stop}
---

# Minecraft body

The default role plays the whole accepted goal through a scoped Minecraft MCP gateway.
The gateway journals body actions and checks the current player instruction before each mutation.
The worker can publish milestones and propose completion conditions for fresh world checks.
Explicit project leaves use the specialist contract. Explicit body actions use the boundary-check path.
