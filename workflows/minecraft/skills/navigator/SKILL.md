---
name: navigator
description: "Plan travel, choose a walk command, follow landmarks and recover from blocked routes."
---

## Choosing the right landing

- Use `minecraft_walk_to_visible` for nearby approaches within 32 blocks. It can stop beside an occupied target.
  Use `minecraft_walk_to_exact` for a known dry landing. Success requires grounded feet inside the target cell.
- Pick a clear patch beside a tree or building. A roof or crown can be the highest block in a column.
  Prefer a known dry approach over crossing an unseen drop. Use `minecraft_walk_to_surface` for distant open X, Z columns. It can select a nearby landing.
  After a partial walk inspect the actual feet, remaining distance and diagnostics before choosing the next leg.
- At a doorway inspect the floor, feet and head cells on both sides. Check `properties` and `collision_shapes` for slabs and moving parts.
  An open door can still have collision. `minecraft_use_block` toggles the door, so check `open_before` and `open_after` before another click.
- For a short correction aim first, then use one 250 ms `minecraft_fine_control` pulse with direct keys such as `forward=true`. Compare both poses.

## If you fall below the surface

1. Stop walking to distant targets. Observe once. Check oxygen, feet, equipment and the way back. Read `camera.block_position`. If you only have decimals, round **down** on each axis. A Z of -2.3 is in block -3. Use your actual column for overhead checks.
2. Inspect a short exit toward open ground. For a one-block step up from feet Y, the neighbor needs support at Y and empty space at Y+1 and Y+2. Check above your own head for jumping room. If the neighbor has a solid ceiling at Y+2, repeated jumps into it will fail. Try a different direction. Keep foundations and paths intact.
   For example, if you stand at Y=66 with a stone ceiling at 68, you have walking room but no jumping room. Adding a dirt step beside you can seal your only exit. Look for an adjacent level passage with feet and head clear at 66 and 67. Walk under the edge of the ceiling on the same level first. Check for open sky before climbing.
3. On `pillar_up_required`, first check what you are holding. Pillaring spends the held block. Save timber for the project. If you have time, equip spare dirt or collect some from a safe, natural side wall. Never remove your footing. Check the block at Y+2 directly above, go up one block, then check `climbed`, actual feet and stock. A partial climb can return success.
4. If movement is paused, finish any preparation such as turning or equipping **before** diagnosis. Call `minecraft_observe` after the latest failure. Use that result's `journal_sequence` for `actor_diagnose`. A rotate, jump or failed move is an action even if its response includes the camera. Describe what changed and perform the permitted action immediately with those exact arguments.
5. If every safe exit needs damage outside the task, preserve the site and report the obstacle. Once out, recheck supplies and revise the plan if you spent materials.
