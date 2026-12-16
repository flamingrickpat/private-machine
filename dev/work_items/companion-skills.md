# Companion skill libraries

## Evidence and scope

In the December 16 overnight archives, eight text retries and one Minecraft retry for memory codelets cited IDs the validator could not confirm in that attempt. Search and record reads were common. Graph and source traversal were absent from the sample. A person node with 1,082 outgoing edges illustrates why the graph guide starts from a distinctive object and follows a small incoming page.

The general-purpose session now carries a library selected by the host. A fresh task sees the guide descriptions as the first tool result and receives the default guides in its instructions. A session can open any additional guide by exact name. The folder and BashMachine paths use the same content as the tools. The private assistant has only skill and MCP tools. Simulation controllers and judges have no companion library.

## Change a skill

- Edit the relevant `SKILL.md` under `workflows/shared_skills/skills` or `workflows/minecraft/skills`. The latter also feeds the gameplay planner.
- In `workflows/shared_skills/skill_library.py`, use the stable role ID to adjust the allowlist and defaults. Supply an optional role-matched learned snapshot to the resolver to try a local addition or replacement. The caller chooses whose skills to supply. Nothing is learned automatically.
- Use a new native run ID to test changed content. Check `skill-library.json` for hashes and defaults, `skill-loads.jsonl` for successful explicit reads and `messages.json` for actual decisions. The initial `pmcatalog` call is host-generated.
- Use separate task directories for simultaneous catalogs. Codelets already serialize access to their shared BashMachine. A host shell retains its previous capabilities. A skill allowlist governs catalog access only.

## Checks

The pm-coder suite passed 160 offline tests. The pm-workflows suite passed 208 tests including local inference. PM passed 50 focused checks covering the shipped libraries, gameplay, codelet rendering and tool context. The older tool-call module still imports the removed `_cognition_workflow_options` helper and cannot run as written.

Two live local Basalt codelet probes answered the same question about an earlier creative disagreement. Both cited accessible evidence on the first attempt. Only the explicit graph request led to an incoming edge traversal and a source read. The other run found the original record through lexical search. The native private assistant used its effect guide, inspected the record and distinguished a possible delivery from a confirmed one. It created no task-folder skill tree.

The probes demonstrate access and evidence handling on these examples. They do not measure an improvement in retry rate or gameplay quality.
