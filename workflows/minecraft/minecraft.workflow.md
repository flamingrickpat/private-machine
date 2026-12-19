---
name: minecraft
driver: {kind: python}
human_resolver: {mode: forbid}
state_policy: {mutation_model: append_only}
roles:
  planner:
    skill: workflows/minecraft/steps.py
    tools: []
    result_contract:
      type: json
      schema:
        status: {enum: [strategize, play]}
        summary: string
  specialist:
    skill: workflows/minecraft/steps.py
    tools: []
    result_contract:
      type: json
      schema:
        status: {enum: [play]}
        summary: string
  body:
    skill: workflows/minecraft/steps.py
    tools: []
    result_contract:
      type: json
      schema:
        status: {enum: [done]}
        summary: string
phases:
  - name: plan
    kind: role
    role: planner
    on_status: {strategize: strategize, play: body}
    on_invalid: {action: stop}
  - name: strategize
    kind: role
    role: specialist
    on_status: {play: body}
    on_invalid: {action: stop}
  - name: body
    kind: role
    role: body
    on_status: {done: stop}
    on_invalid: {action: stop}
---

# Minecraft body

For whole goals the planner reads determine-complexity and the gameplay skill catalog.
It chooses the effort and relevant skills. Complex work gets a strategy based on those skills
and a current observation. Only the body role operates the avatar through a scoped Minecraft MCP gateway.
The gateway journals body actions and checks the current player instruction before each mutation.
The worker can publish milestones and propose completion conditions for fresh world checks.
Explicit project leaves use the specialist contract. Explicit body actions use the boundary-check path.
