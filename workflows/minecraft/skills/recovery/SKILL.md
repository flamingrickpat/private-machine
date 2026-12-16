---
name: recovery
description: "Stabilize immediate danger, recover after a death and respond to hunger or low health."
---

## Recover under the current server rules

Check `minecraft_info` for `server_rules` when safe. If sleepiness or nutrition is disabled, leave that system out of the plan.
Ordinary hunger, night and low health can still matter. With natural regeneration off, food and waiting alone cannot restore health.
With it on, check the actual health change before resuming hazardous work. Oxygen reads up to 20. Water at the feet alone can be shallow.

When PM reports active recovery, follow `current_body_cells`. Inspect the destination's support, feet and head cells before a walk.
Use `actor_diagnose` with fresh read sequences and `recovery_action=true`, then perform that exact action.
Keep recovery active until the host clears it. For a dry landing, confirm safe support and clearance, move away from lava and
observe twice on dry ground with full oxygen, stable health above one quarter and food above six.

For field crops, equip a hoe and use `minecraft_use_item_on_block` on the soil's top face.
After confirming farmland, equip the seed or crop and click the farmland's top face. Check `effect` for the changed cell.
Harvest ripe field crops with `minecraft_mine_block` and replant. Mob loot and leaf drops can require walking over the dropped items.
