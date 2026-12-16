---
name: houses
description: "Plan an entrance and usable rooms, fit furniture around movement, and diagnose a doorway that looks open but blocks travel."
---

# A house you can live in

## Work from the inside out

Decide what the player will do after walking in. Reserve two clear blocks vertically along the entry, inside landing and walking aisle. A 3×3 outside footprint leaves one floor tile inside ordinary walls. A 5×7 gives fifteen. Leave a place to stand beside the promised feature.

For a rectangular home, start with `actor_house_layout` to estimate stock and dimensions. Give the northwest **feet** cell, outside width and depth, wall height, door side and roof shape. Adapt the sketch. Recount any windows, porch or new floor.

## Build on a budget

For a requested room size, **add two to each dimension** for the outer footprint.
Feed the outer size to actor_house_layout. A 5×5 room needs 7×7 outside. A 4×4 footprint gives just
2×2 inside. A 3×3 has no space for a nook. For a starter home with spare space
try 5×5 on dry ground, a 3×3 interior. Two courses with a two-block door gap cost
30 blocks. A flat roof adds 25. Reserve 4 planks for a table and 6 for doors if
needed. Gather the shortfall from natural trees before starting. Load forestry
before gathering. Use minecraft_harvest_tree for wood. A "fallen trunk" in a
village often borders a field. Never source material or decoration from the village.

Use a smaller design when it can still fit the promised activity. If stock is fixed,
consider a room set into a natural hillside with a plank front and an existing roof.
Avoid a roof without supporting walls. If time runs out, report the unfinished work.

## Check the shell

1. Survey through the roof. Leaves in the way are temporary. Move the site
   or clear the obstructing leaves and complete the roof with real blocks.
   Require solid support under the whole footprint for
   a ground-level room. Shift toward higher ground or fill and recheck holes first.
   Never assume the surrounding soil supports the last row.
2. Track each numbered fill and its placed count. Close the triangular ends of
   a pitched roof from the lowest row up. Inspect from the front and back.
3. Before furnishing, compare the total against the calculator. Ten surplus planks
   can mean two missed five-block strips. Recheck the missing row instead of
   declaring it hidden. Count intentional changes separately.

## Fit the room

Use what you have. Leave a future nook empty if the player just asked for space.
Keep the kitchen or workbench close to storage. Leave clearance above the chest.
Put any bed against a quiet wall and inspect both actual halves before placing the
next item. Clear tall grass inside. Add light when available.

## Test after the last edit

1. Approach the doorway squarely. Inspect the threshold support, lower and upper door blocks. Use `minecraft_use_block` once if closed. Check the returned state.
2. Stand one tile outside, walk one tile **beyond** the doorway inside, then return outside. Observe feet at all three stops. The threshold never counts as a landing. For both directions use `actor_check_route(first=outside, second=inside, round_trip=true)` with actual feet cells. A single leg proves only that leg. Repeat after further building or digging.
3. If walking fails, inspect the frame, door orientation, floor height and overhead clearance. Center on the opening. The center of block X=-8 is -7.5. Aim squarely and use one short forward pulse at a time. Compare poses and recheck the route after reaching each landing.
4. Close the door if appropriate. Report any remaining obstruction or unfinished furnishing accurately.
