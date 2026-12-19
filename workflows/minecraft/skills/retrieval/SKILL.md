---
name: retrieval
description: "Recover ground stacks after death, overflow or a dropped handoff and verify which items reached inventory."
---

# Recover dropped items

## Identify what is missing

Use `minecraft_observe(include_image=false)` to check your feet, dimension, health and inventory. Compare with the last known inventory. A higher `death_count` in the same `body_session` confirms a death. Respawn coordinates describe where you are now. Use the last known position before death as a search lead.

For mining overflow, check `pickup.picked_up`, `pickup.drop_hint` and the inventory change. Babymode can put loot directly in inventory. Skip the search for items already received.

## Reach and collect

1. Make room if needed. Store surplus in your own storage with `minecraft_chest_deposit`, giving the explicit chest cell, item and count. Discarding destroys items.
2. Approach by a safe route. If a hazard caused the loss, find another approach. Keep an exit.
3. Observe nearby entities. Look for `entity_type="item"` and check `dropped_item.name`, count and position. Leave other players' property alone. Search nearby ledges and downstream if the stack moved.
4. Walk over the stack. If you stopped short, use `minecraft_walk_to_exact` on its safe, standable cell. Observe again.

Compare `minecraft_count_inventory` with the starting count. A vanished entity alone proves nothing about pickup. Report recovered quantities and any remaining losses separately. Stop searching when the relevant ground is covered or unsafe.
