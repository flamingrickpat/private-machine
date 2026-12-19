---
name: bridges
description: "Choose safe landings, calculate a level deck and rails, and check the crossing from bank to bank."
---

# Building a usable bridge

## Start at the banks

Identify a stable landing on each bank. Check support, dry feet and headroom on both. Pick a short straight crossing with room to approach. Avoid blocking a boat route, village path or irrigation channel. For unequal heights, plan a level deck and separate stepped approaches.

The deck block sits **one below feet Y**. The `bridge` shape in `minecraft_build` draws a single line at the starting Y. Build side rails separately. A diagonal line can leave blocks meeting only at corners. Use overlapping runs with a solid turning platform for a bend.

## Worked crossing

Suppose the landings are (9,65,22) and (15,65,22), with five empty columns in between. Adapt these absolute coordinates to the measured banks.

- Use `fill` from (10,64,20) to (14,64,24) for a five-wide deck of 25 solid blocks.
- Add one raised edge from (10,65,20) to (14,65,20) and another from (10,65,24) to (14,65,24). Ten more full blocks give visible curbs with three clear lanes. For a high drop, consider taller barriers.
- Keep both ends open. Inspect any occupied or missed cells. A light belongs on a supported edge away from the walking lane.

For a long span, build in sections within 32 blocks of your feet, at most 512 cells per call. Check every section before advancing. After the last edit, observe the near landing, walk the deck via a midpoint, then observe the far landing. Use `actor_check_route` for the two bank visits. The midpoint observation helps establish which route you took. When asked to test both ways, walk back and check `actor_check_route(first=near, second=far, round_trip=true)` using the actual feet cells.
