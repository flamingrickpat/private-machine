# Sustained Minecraft specialist

## Summary

The companion gives an accepted gameplay goal to one pm-coder session. The worker can gather, craft, travel, and build under the same instruction.
A scoped gateway holds the avatar lease and records every dispatched call.
Instruction updates invalidate the next planned call.
The worker can combine numeric readings and pictures when its model accepts images.

Parent: [managed work](managed-work.md).
Operation: [actor controls](minecraft-actor-controls.md).
Projects: [durable subtasks](minecraft-tasks.md).
Choices and accepted relationship state: [cooperative survival](cooperative-survival.md).

## Request and execution

[`workflows.companion.build_app`][] configures the `minecraft` managed workflow.
[`pm.runs.workflow_spec.WorkflowSpec`][] supplies its manifest, tool factory, optional agent model, and MCP descriptors.
[`pm.runs.supervisor.ManagedRunSupervisor.start`][] commits the accepted receipt before it starts the worker thread.
The worker creates its environment, cancellation event, and instruction callback.
Its child runtime uses a separate `children/<scope>` directory and inherits cancellation and tools.
Nested scopes retain the agent model and MCP descriptors beneath their parent directory.
Child scope validation rejects paths outside the task directory.
Trusted Python roles retain their existing MCP configuration.

### Playing a whole goal

The default request mode is `whole_goal`. The worker receives the player's instruction, constraints, current companion context, and a fresh body observation. Each model request uses the active gameplay priority on the persona's configured inference slots. A queued player interaction takes precedence. While the Minecraft server executes a tool call, the worker releases its inference slot.

[`workflows.minecraft.planning.PlayPlanner`][] reads the default `determine-complexity` skill and all local skill descriptions.
It resolves the current request against the last exchange, chooses the effort and names up to four skills.
The host loads those texts for the operator and, for complex work, the strategist.
Both planning roles use structured model calls. Only the operator can change the world.

| Effort | Example | Before pm-coder starts |
| --- | --- | --- |
| `adhoc` | Stay here and check the sunset | One immediate step. Familiar observations need no extra skill. |
| `short` | Patch two gaps in a roof | Up to three steps and a functional check. |
| `complex` | Build and test a covered crossing | A second call reads the chosen skills and a live observation to plan resources, milestones, a fallback and evidence. |

The host saves the current [`workflows.minecraft.planning.PlayPlan`][] in `scratch/play-plan.json`.
[`workflows.minecraft.advice.GameplayAdvice`][] checks the instruction revision before mutations. The worker can call
`actor_plan` after a discovery or redirect. It gets an updated plan and any newly selected skills.
Explicit body checks and audited project leaves follow their own contracts.

The gateway records each command and its result. For a milestone, the worker selects receipts from the current instruction revision. Cognition receives their measured facts as a workflow event. A mining receipt can show the block, its coordinates, and the inventory change. An area survey includes the number of unseen cells. After the run ends, its terminal hook reads the artifacts and commits their memories.

The player can redirect or stop the active job. An instruction change applies before the next mutation. A companion thought can guide play within the accepted goal. Changing a player-assigned goal requires a new player instruction. On restart the worker reads the current world and checks earlier commands with uncertain effects.

At completion the worker describes observable conditions for the goal. The host obtains fresh world reads and evaluates those conditions. Public speech can recheck the saved evidence. The choice of conditions comes from the worker, so coverage of a broad request such as a usable shelter still depends on the checks it selects.

The worker saves its terminal reply and same-session, same-revision body receipts in `scratch/goal-handoff-N.json`. A malformed reply for the current instruction goes to a model call with no tools. The model can describe a blocker or propose world checks. A valid reply proceeds directly to the host checks. Public speech receives the inventory and death-counter changes measured from the first observation of this revision to the final read when both belong to the same body session. The archived request can be scored against expected status and world conditions using `python -m simulation.minecraft_handoff_replay` and the editable `workflows/minecraft/goal_handoff.yaml` recipe.

### Audited project specialists

[`workflows.minecraft.schemas.MinecraftRequest`][] uses `mode: actor` for an explicitly selected project leaf. The default specialist is `gatherer`.
The other specialist values are `navigator`, `recovery`, `builder`, and `miner`.
The request contains `instruction`, `goal`, `body_id`, `allowed_tools`, `include_image`, `persona_context`, and `acceptance`.
Project children also carry `task_reference` with the selected leaf, specification revision, and actor attempt.
The supervisor supplies the current companion identity, character, affect, goals, ontology, and selected public context.
This context preserves attribution and the real imported history.
It is a scoped snapshot, not the entire history.
The actor can also read current Minecraft memories through the MCP.

[`workflows.minecraft.steps.run`][] selects the sustained path.
Explicit `action_tool` requests and the old instruction-wait fixtures select the retained W8 boundary check.
`mode: boundary_check` also selects that path.
The request has no `max_actions` field or workflow tool-call ceiling.

[`workflows.minecraft.specialist_session.run_specialist_session`][] acquires the lease, observes the body, and discovers upstream tool schemas.
It starts a temporary MCP gateway bound to `0.0.0.0` and passes its descriptor to `PmCoderDriver.run_session`.
The model comes from the supplied `agent_model` or the lazy `Default` model session.
The driver uses pm-coder's native session, serving context, history, and automatic compaction.
Its existing session deadline remains 7,200 seconds.
This deadline is independent of the number of tools or actions.

## Gameplay skills

[`workflows.minecraft.skill_catalog.SkillCatalog`][] discovers `workflows/minecraft/skills/<name>/SKILL.md`.
It uses pm-coder's skill parser on files supplied by PM. Managed sessions disable general workspace discovery.
Ordinary operators and audited specialists get a native pm-coder catalog before the first model call.
The operator gets the planner's choices as full default guides. A specialist gets its specialty.
Both can call `list_skills()` and `load_skill(name)`. The loader accepts exact catalog names only.
Each task folder also contains ordinary UTF-8 files at `.agents/skills/<name>/SKILL.md`.
Use `read` or the shell to inspect them. Edit the workflow source to change future sessions.
The next session refreshes managed copies, removes retired copies and preserves independent files.
If someone edited a managed copy directly, the conflict identifies the path to reconcile.

The [shared library](codelets.md#companion-skill-libraries) also gives the project planner
draft guidance and, when a memory service is present, the memory investigation guides.
Selecting a guide never grants an extra world operation.

To add a technique, create a directory whose lowercase name matches the skill name.
Describe when to choose it, give actionable instructions, and include a check for success.
The next planning pass sees the new description. For example, a small kitchen garden could have this file.

```markdown
---
name: kitchen-garden
description: Lay out a small vegetable patch with a reachable harvest path.
---

Walk the boundary. Keep the entrance free. Check water, light and access.
After planting, inspect the crop cell and walk the harvest path.
```

For buildings, the planner can combine `architecture`, `houses` and `materials`.
[`workflows.minecraft.house.house_layout`][] is an optional calculator. The operator chooses
dimensions, orientation, materials and origin. It returns a sketch, stock estimate and suggested coordinates.
The operator can change or ignore the suggestions. `actor_survey` measures visible support and clearance.
[`workflows.minecraft.traversal.RouteCheck`][] reads recorded feet cells in order after the last build or dig.
A round trip requires a return to the first cell. Endpoint checks leave the exact intervening path unknown.

## Survival references

[`dev.tools.compile_minecraft_skill.compile_skill`][] copies selected upstream sections into project resources.
It leaves `C:/Users/rick/.agents/skills/minecraft-survival-coach/SKILL.md` intact.
`workflows/minecraft/resources/source.json` records its digest and each compiled resource digest.
The compiler prepends the current navigator, recovery, gatherer, builder and miner skill bodies to
their matching references. The shared notes live in `workflows/minecraft/guidance/shared.md`.
Run `uv run --locked python dev/tools/compile_minecraft_skill.py --source <path-to-SKILL.md>`
after editing one of those six sources. Each source digest is recorded separately.
Other gameplay skills are read directly and need no compilation.
Git preserves LF line endings for these resources so their byte digests survive a fresh checkout.

| Resource | Upstream sections | Purpose |
| --- | --- | --- |
| `shared.md` | 1–9, 36–37, 39–42, 49–50 | Evidence, priorities, schemas, memory, and action review |
| `navigator.md` | 10–13, 26 | Geometry, travel, scouting, and return |
| `recovery.md` | 14–18, 33–35 | Hazards, health, food, sleep, and recovery |
| `gatherer.md` | 19–23, 27–29 | Resources, inventory, crafting, smelting, and mining |
| `builder.md` | 24–25 | Shelter and storage |
| `miner.md` | 30–32 | Reversible mining, caves, iron, and diamonds |

An audited specialist receives the shared resource, navigation resource, and selected specialist resource.
Whole-goal play can consult a longer topical reference with `actor_guidance`.
The specialist belongs to the same companion and sends no public reply.
The public dialogue path owns speech to the user.

## Tools and visual evidence

The gateway retains current pm-minecraft tool names, descriptions, and argument schemas.
An explicit `allowed_tools` list narrows those tools.
The default survival grant excludes `minecraft_suicide` and `minecraft_execute_typescript`.
Scripts can hide multiple actions from the current instruction boundary.
Operator test routes remain outside the actor grant.
The `actor_instructions` tool reports the latest instructions and lease owner without a world call.

[`workflows.minecraft_body.gateway.BodyGateway`][] stores original results and screenshot paths in its journal.
Image bytes never enter text observations or embeddings.
`minecraft.worker_images` defaults to true. The gateway then sends the worker actual MCP image blocks.
Set it to false for a text-only worker. The original files remain available for consolidation.
The producer labels up to three recent captures from the latest instruction with server time and viewing direction.
A redirect with no new pictures cannot inherit a picture from the previous instruction.
For the speaker's separate image allowance, see [visual observations](multimodal-records.md#visual-observations).

## Completion evidence

[`workflows.minecraft.specialist_session.ActorOutcome`][] contains `status`, `summary`, and `handoff`.
Its status is `complete`, `yield`, `blocked`, or `replan`.
This model output is a candidate, not independent proof of task completion.

The A10 `acceptance.kind: wood_return` verifier uses original tool receipts and a fresh final observation.
It requires distinct positive tree harvests, retained logs, meaningful travel, return, dimension continuity, and a living grounded body.
The default values require five trees, travel of at least 16 blocks, and return within three blocks.
[`workflows.minecraft.specialist_session.verify_wood_return`][] supplies these measured checks.
General task-tree verification belongs to A11.
Other leaves retain their candidate and artifacts without an accepted completion claim.

The final report uses `pm.minecraft-actor-report.v1`.
It includes the goal, body label, outcome, verification, session reference, revision, call count, and both observations.
It also includes the journal path, screenshot paths, and rejection reason.
The report retains its acceptance specification and independent `verified` flag.
Before public task dispatch, [`workflows.public_speech.reply_recovery.task_evidence`][] recomputes wood-return checks from the retained journal.
This check establishes recorded task effects, not a later unchanged world.
The role writes `outbox/handoff.md` and `outbox/world.yaml` beside the report.
If the native session already wrote its handoff, the host preserves that document.
The outcome's `handoff` string can reference the file and must not overwrite its contents.
The supervisor marks a rejected report as failed and retains its evidence.
Read [controls and failure recovery](minecraft-actor-controls.md) before changing ownership or dispatch.
