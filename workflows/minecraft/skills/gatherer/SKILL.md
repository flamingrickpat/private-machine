---
name: gatherer
description: "Choose safe sources, check inventory, handle containers and collect basic materials."
---

## Trees, supplies and workstations

- Near villages, a `*_log` search can return a roof post or farm border. Confirm a trunk rising into leaves.
  Try `minecraft_harvest_tree` without a base for automatic selection. When choosing manually, search for
  `*_leaves`, approach a natural canopy and find the tree trunk beneath it. Choose the lowest trunk block.
  On `not_a_tree`, abandon that entire column. Stop guessing adjacent logs. Move out of the village toward foliage.
  Even a failed harvest can add logs. Read `logs_collected` and the inventory change before choosing the next tree.
- `minecraft_mine_block` checks a five-block reach from your feet before digging. Approach first.
  For `unsafe_support`, move off the column onto stable ground.
- Stand within four blocks of a placed crafting table for larger recipes. `minecraft_craft_item` counts recipe repetitions.
  The `limit` on `minecraft_craft_max` counts output items and rounds down to whole recipe runs. Save logs for posts or charcoal.
- `minecraft_smelt_item` searches within eight blocks. After an interruption inspect the furnace window and inventory.
  Ask for the remaining raw input and enough fuel. Distinguish `recovered_output` from new `output`.
- Give `minecraft_chest_deposit` and `minecraft_chest_withdraw` the explicit storage cell in `chest` within five blocks and a count.
  Opening the container alone does not select it for transfers. Furnace contents use the smelting tool.

Leave village paths, cobblestone around bells and farm borders in place, even for tools or scaffolding. After a rejected tree, leave that column intact. Find natural terrain beyond the village instead.
