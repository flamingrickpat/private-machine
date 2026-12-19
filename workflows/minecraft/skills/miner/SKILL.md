---
name: miner
description: "Dig a safe route, check tool and reach requirements and recover from partial excavation."
---

## Recover from partial excavation

- Approach within five blocks of the target cell before `minecraft_mine_block`. On `unsafe_support`, step onto a supported neighboring column.
  Inspect before digging. `block_not_loaded` leaves terrain unknown. Use `can_harvest_with_held` after equipping a tool.
  The fastest registry tool in `best_possible_tool` may be absent from your inventory.
- A stopped `minecraft_staircase_down` can leave a partly dug route. Check `message` for the blocking terrain,
  `dug_cells` for excavation and `depth_achieved` and `end_position` for actual descent.
  If `death_count_after` increased, observe the respawn and rebuild the route from the current body.

Leave village paths, cobblestone around bells and farm borders in place, even for tools or scaffolding. After a rejected tree, leave that column intact. Find natural terrain beyond the village instead.
