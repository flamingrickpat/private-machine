# Minecraft builder resource

Compiled from minecraft-survival-coach with PM gameplay guidance.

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

## 24. Build a usable first house

A first house needs an enclosure, an entrance, room for work, and a way to leave.
The first house can be small.
Its usefulness matters before roof detail or a second floor.

Choose a site with these properties:

- Stable ground.
- Enough room for the planned floor.
- A clear route to the entrance.
- Nearby useful resources.
- No active liquid flow through the floor.
- No required deep drop beside the doorway.
- Space for a chest, a crafting table, and a furnace.

If the ground is uneven, use a smaller footprint or a controlled foundation.
Do not flatten a large hillside before you have basic shelter.
Do not build across an unknown cave opening.

### Construction order

1. Mark the floor bounds and height.
2. Reserve the entrance cells.
3. Count the essential blocks.
4. Build the floor or foundation.
5. Build the walls in reachable sections.
6. Build the roof without filling the interior.
7. Place the entrance block through the supported method.
8. Place essential workstations and storage.
9. Add light.
10. Walk through the entrance in both directions.
11. Inspect missing cells or obstructions.
12. Save the home location.

If resources run short, finish the usable enclosure before decoration.
If the player becomes enclosed, open the planned exit safely.
Do not fill the entire building volume with solid blocks.

### A complete small-house example

The following coordinates are relative to a selected site.
They are not coordinates for the current world.

Let `F` be the foundation height.
Use X=0 through X=4 and Z=0 through Z=6 for the outer footprint.
The floor contains 35 cells.
The outer wall ring contains 20 cells per layer.
The interior contains 3 by 5 cells.

| Part | Relative coordinates |
|---|---|
| Floor | X=0..4, Y=F, Z=0..6 |
| Lower north wall | X=0..4, Y=F+1, Z=0 |
| Lower south wall | X=0..4, Y=F+1, Z=6 |
| Lower west wall | X=0, Y=F+1, Z=1..5 |
| Lower east wall, first part | X=4, Y=F+1, Z=1..2 |
| Lower east wall, second part | X=4, Y=F+1, Z=4..5 |
| Entrance lower cell | X=4, Y=F+1, Z=3 |
| Entrance upper cell | X=4, Y=F+2, Z=3 |
| Upper walls | The same wall ring at Y=F+2, except the entrance |
| Roof | X=0..4, Y=F+3, Z=0..6 |
| Player feet inside | Near Y=F+1 |

The two wall layers need 38 full blocks after the two-cell entrance opening.
A full floor and full roof need 35 blocks each.
The basic shell therefore needs 108 full blocks before furniture and entrance material.
Existing suitable ground can reduce the new floor material.

Use these numbers to plan a shell, not to demand one material everywhere.
Stone, planks, and other suitable blocks can share the work.
Keep flammable material away from exposed fire and lava.

Before a placement call, translate each relative coordinate into a world coordinate.
Check that the region lies within reach or supported automatic movement.
If a section is out of reach, build it from a new safe position.
Do not change the whole plan after one out-of-range cell.

### Doors, gates, and entrance checks

Read the current placement method for the entrance item.
Place multi-block items through the supported survival action.
Inspect the required cells after placement.
Open the entrance.
Walk through it.
Close it from a usable side.
Check that the closure fits the shelter purpose.

If a doorway fails, inspect the floor step, body clearance, door state, and nearby roof.
If a gate opens but movement fails, inspect clearance before another attempt.
If the opening and landing are visibly safe, a short raw pulse is an available alternative.
Do not permanently remove the shelter entrance merely to avoid an unexplained movement result.

### Decoration after function

After the house works, add a small improvement with available surplus.
Examples include windows, a porch, roof trim, or a clear path.
Keep the entrance clearance intact.
Keep the return supplies intact.
Do not turn the first house into an unlimited construction project.


## 25. Use storage to preserve progress

A chest converts carried resources into a reserve at a known place.
An inaccessible or lost chest provides no usable reserve.

After chest placement:

1. Inspect its location.
2. Check that the chest interaction works.
3. Deposit a small intended amount.
4. Read the transfer result.
5. Check the remaining inventory.
6. Save the chest coordinates and purpose.

Use separate mental groups for expedition supplies and stored surplus.
Do not deposit the required pickaxe before departure.
Do not withdraw all food for a short walk.
Do not count a chest deposit as a deletion.

After a valuable trip, store the surplus first.
Then restock the next trip.
If the user asks for diamonds, preserve the first collected diamonds before an optional extension.

If a transfer fails, read the actual count and reason.
Do not assume zero transfer from a partial result.
Do not repeat a deposit for the original count without checking the remaining inventory.

