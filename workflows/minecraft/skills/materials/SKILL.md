---
name: materials
description: "Budget wood, stone, glass and fittings, and check placement limits for stairs, slabs, supports and directional blocks."
---

# Choosing building materials

## Count what each part consumes

Use exact block names with `minecraft_count_inventory`. A mixed stack of logs may yield several plank types. Reserve matching timber for posts and doors before converting the rest. Search `minecraft_recipe_search` by output name. In `minecraft_craft_item`, repetitions count recipe runs. Three oak logs can yield twelve planks in three runs.

## Match the material to its job

- **Wood** works for upper walls, trim and dry roofs. Leave a margin around fire or lava. Keep natural logs for posts. Avoid harvesting structural wood.
- **Stone** suits foundations and exposed supports. Check harvestability and the item collected. Mining ordinary stone often gives cobblestone. Budget a furnace and fuel if you need smooth finishes.
- **Glass** needs planned openings. For ordinary glass, smelt sand with fuel in a nearby furnace using `minecraft_smelt_item`. Check the actual yield. Full glass blocks make predictable closed windows. Inspect the connections of panes.
- **Sand and gravel** can fall. Use stable solids for lintels, ceilings, decks and unsupported spans.
- **Stairs, slabs and logs** have orientation or half states. `minecraft_build` accepts a material name without facing, rotation or half controls. Test one piece and inspect its properties and collision shape. If the orientation fails, try a stepped profile using full blocks. The `staircase` shape draws a line of blocks.

Read the placed cells and inventory changes even after a partial result. Recount missing pieces before crafting more. Check fragile fittings again after changing their support.
