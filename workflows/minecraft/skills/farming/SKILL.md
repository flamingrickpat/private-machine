---
name: farming
description: "Prepare irrigated soil, plant on the correct support, harvest ripe crops and restore each row."
---

# Tend a garden

Work on your plot or the rows the player assigned. Leave other crops, irrigation and borders intact.

## Plant one square first

1. Locate existing water with `minecraft_find_block`. Pick level dirt beside it. Leave a dry path to tend the row without jumping on farmland. Check soil and space above with `minecraft_inspect_block`.
2. Use `minecraft_equip` for the hoe. Call `minecraft_use_item_on_block` with the soil position and `face="up"`. Confirm `farmland`. Coarse dirt can become plain dirt first.
3. Equip `wheat_seeds`, `beetroot_seeds`, `carrot` or `potato`. Click the **same farmland cell** with the same tool. Check `effect` for the crop one block higher. A carrot produces `carrots`, wheat seeds produce `wheat`.
4. Repeat only on empty planting cells. For `not_usable`, check the held item, face and support. For `activation_unconfirmed`, inspect both cells before trying again.

## Harvest and renew

Inspect the crop's `properties.age`. Ripe wheat, carrots and potatoes reach 7, beetroots 3. Leave immature plants standing. Use `minecraft_mine_block` on each ripe crop, reserve enough produce or seed to replant, then confirm the new plant. For ripe sweet berries use `minecraft_use_item_on_block` on the bush itself.

Count the planted cells separately from the harvest in inventory. Report any gaps or dry soil still needing attention.
