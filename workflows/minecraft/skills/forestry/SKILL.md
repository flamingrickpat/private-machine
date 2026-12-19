---
name: forestry
description: "Find natural trunks, avoid village timber, collect the right wood and replant where appropriate."
---

# Harvest and renew a stand of trees

**Use minecraft_harvest_tree for timber.** A horizontal line of logs beside a
field is a farm border. A rectangle of logs is a structure. Treat a "fallen trunk"
in the village as construction. Leave every log in the row in place, even if you
only need one more. A search result tells you the block type, not who put it there.
Use minecraft_mine_block on timber only for an intentional alteration or repair.
When one tree runs out, walk away from the village toward a second leafy canopy
and try automatic harvesting again.

After a failed harvest, check the inventory delta before moving. A `no_path` can occur **after** collecting logs. Keep the gain. If you already have enough, return by the known route. Choose another natural tree only if more timber is needed. Never mine village paths, `dirt_path`, cobblestone edges or building blocks for tools, steps or temporary scaffolding. Leave a difficult tree standing if the approach would damage the village.

1. Check `minecraft_count_inventory` for the requested species. Separate logs needed intact for posts or charcoal from logs available for planks. Check the yield with `minecraft_recipe_search`.
2. Look for crowns with `minecraft_find_block(pattern="*_leaves")`. Walk toward a stand away from homes and fields, then search for matching logs. A nearby oak log may be a doorway post or farm border.
3. Use `minecraft_inspect_block` to follow the trunk down to its base and up toward leaves. Prefer a freestanding tree with soil below. Avoid horizontal timbers, evenly spaced posts and trees touching buildings. Harvest can follow connected logs.
4. Approach the base. Call `minecraft_harvest_tree(base=...)` on its **lowest log cell**. In an open forest where any wood will do, omit `base` for automatic selection.
5. Check `logs_collected` and `inventory_delta` even after a partial failure. Count the remainder before selecting another tree. On `not_a_tree`, leave that column and find another canopy. On `not_found`, move toward new woodland.

Leaf drops may arrive later. Walk over needed saplings and verify the inventory gain. When renewing your stand, equip the sapling, use `minecraft_use_item_on_block` on suitable soil facing up and confirm the plant above. Leave room for its canopy.
