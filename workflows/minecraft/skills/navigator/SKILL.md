---
name: navigator
description: "Plan travel, choose a walk command, follow landmarks and recover from blocked routes."
---

## Choosing the right landing

- Use `minecraft_walk_to_visible` for nearby approaches within 32 blocks. It can stop beside an occupied target.
  Use `minecraft_walk_to_exact` for a known dry landing. Success requires grounded feet inside the target cell.
- Use `minecraft_walk_to_surface` for distant X, Z columns. It can select a nearby landing.
  After a partial walk inspect the actual feet, remaining distance and diagnostics before choosing the next leg.
- At a doorway inspect the floor, feet and head cells on both sides. Check `properties` and `collision_shapes` for slabs and moving parts.
  An open door can still have collision. `minecraft_use_block` toggles the door, so check `open_before` and `open_after` before another click.
- For a short correction aim first, then use one 250 ms `minecraft_fine_control` pulse with direct keys such as `forward=true`. Compare both poses.
