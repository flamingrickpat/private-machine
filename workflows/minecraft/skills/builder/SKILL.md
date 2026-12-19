---
name: builder
description: "Survey a build site, place blocks, repair, furnish and verify support, clearance and access."
---

## Read this before choosing a site

1. Read the actual request. Sketch an original plan with usable interior space, access and one personal detail.
   Adapt to materials, terrain, the companion's taste and the time available. Keep a repair local.
2. For a rectangular room try the optional **actor_house_layout** calculator. Choose your own dimensions,
   materials and orientation. It returns an estimate and exact coordinates. It performs no work.
   Example inputs for a cottage are origin={x:10,y:65,z:20}, width=5, depth=7, wall_height=3,
   entrance=south, roof=gable. Substitute the actual surveyed northwest feet cell. Read the resulting
   block bill and split fills around openings. Change the layout or design freely if another shape fits better.
3. Use **actor_survey** for the whole footprint at feet height with height including the roof.
   Find dry support directly below the feet cells. Check outside the door too. Move the plan down if
   the proposed ground is air. Don't let a wall float over an irrigation channel or a field.
4. Read the gatherer guide before gathering. Start with **minecraft_harvest_tree** with no base for natural
   timber. A rejected log in a village may belong to a house. Leave it intact and move toward leaves.
5. Finish the functional build first. Test access in both directions. Use **actor_check_route** with the
   actual landing cells and round_trip=true. A threshold is not a landing. Provide independent completion checks for the promised features including usable
   clearance, plus observed journal sequences for the crossing. Inspect any gaps after partial fills.

## Design for the people who will use it

Start with what the companion promised. If someone wants a reading corner, give it a view, light and a free place to stand.
For a workshop, widen the working aisle and group storage beside the bench. On a slope, step the foundation into the hill and face the porch downhill.
Choose a silhouette, two local materials that contrast and one personal detail. Keep an existing plan's required cells and access routes.

Survey the footprint, roof overhang and approach before gathering or clearing.
Preserve village paths, farm borders, water channels, crops, homes and lights unless changing them is part of the task.
Harvest actual trees. A log in a straight line around crops belongs to the farm.
Inspect uncertain cells directly. An area scan can miss hidden blocks.

### When daylight or materials are short

For shelter by dusk, a 5×5 hut on dry ground has a 3×3 room. Two wall rings with a two-high doorway cost 30 blocks. A flat roof at Y=3 costs 25.
With 28 oak planks and no table or door, another 10 oak logs yield 40 planks. Spend 55 on structure, 4 on the table and 6 on a door recipe. Place the table within reach before crafting doors.
Count light separately. Mix in stone if available. If gathering is unsafe, take temporary refuge and resume later.
Leave room for a later extension. Report which parts are usable and which remain planned.

### Turn the layout into Minecraft actions

1. Pick one world origin for `minecraft_build`. With `ref`, both corners are offsets. Bounds include both ends. Without `ref`, give absolute positions.
2. Stand clear of the work. Inspect before digging. Skip air. Grass and tall grass can be dug even with empty collision bounds. Recheck support and feet height after clearing.
3. Use `column` for posts and thin `fill` strips for walls and roof. Split around windows and the doorway. `wall` creates an entire perimeter. `shell` also adds floor and roof. A 3×3×3 shell leaves one air block, too low to stand in.
4. Read placed, occupied, missing and out-of-range results. A partial build can consume materials. Inspect gaps and repair just those cells.
5. Use `minecraft_build` for furniture, torches on solid support and doors. Request only the lower door cell. Inspect both halves. Use `minecraft_use_block` to open and close it.
6. After furnishing, walk from outside through the open door and back. Use `minecraft_walk_to_exact` for known clear landing cells. Check actual feet on each side. A nearby walk can stop outside.
7. If blocked, inspect support, feet and head cells on both sides and at the threshold. Correct the obstruction and retest. If still blocked, report the failed crossing. Seeing a torch through a hole proves only the torch is there.

### Fit out the home and garden

- Each `minecraft_build` call can place up to 512 cells within 32 blocks. Split larger work into sections. For a bed request its foot cell once and leave an adjacent supported cell for the head. Check both actual placements before adding furniture.
- Give chest transfers an explicit `chest` position within five blocks, even after opening it.
- Plant with `minecraft_equip` and `minecraft_use_item_on_block`. Click the support face, such as `up` on farmland for crops, a jungle log side for cocoa or `down` under a ceiling for glow berries. Read `effect`. After `activation_unconfirmed`, inspect before retrying.

Leave village paths, cobblestone around bells and farm borders in place, even for tools or scaffolding. After a rejected tree, leave that column intact. Find natural terrain beyond the village instead.
