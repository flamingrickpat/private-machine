---
name: crafting
description: "Work backward from a target quantity, make missing ingredients, use a workbench or furnace and verify the output."
---

# Craft from measured stock

Source wood from trees and stone from natural outcrops away from the village. Never mine paths, `dirt_path`, walls or village cobblestone for tool progression or temporary scaffolding.

1. Count the exact output item with `minecraft_count_inventory`. Subtract stock already owned. Keep materials reserved for other parts of the job.
2. Run `minecraft_recipe_search(pattern="oak_door")` or substitute your target. Read `output_count`, `ingredients` and `needs_crafting_table`. Ingredient counts cover one run. Multiply by the runs needed, then subtract owned ingredients once.
3. Make intermediates first. With logs, search `*_planks` with `craftable_now=true`, choose an exact species and craft only the shortfall. Search the final recipe again as available variants change.
4. For a large recipe, stand within four blocks of a placed crafting table. If missing, craft one in inventory and place it with `minecraft_build` on a clear supported cell. Check the table before spending more wood.
5. `minecraft_craft_item` takes recipe **repetitions**. If one run makes four planks, three runs make twelve. `minecraft_craft_max` takes an **output** limit and rounds down to whole runs. An uncapped call can consume supplies needed later.

## Heat required

Use `minecraft_smelt_item` with a nearby furnace for raw iron. Specify input quantity and fuel. One coal covers up to eight items. After interruption check inventory, furnace slots and `recovered_output` before requesting the remainder.

Read the final inventory delta and verify the requested total. Name any missing ingredient or workstation precisely.
