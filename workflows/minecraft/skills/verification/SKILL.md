---
name: verification
description: Check finished work, distinguish a bad test from a real gap and repair only the missing effect.
---

# Verify an outcome

Use the player's original measurements and the actual construction coordinates.
Compare each partial operation against the requested effect. A matching sample
does not establish the whole wall or clear room. Inspect occupied cells. Leaves
are temporary cover. Treat them as a roof gap, even if they look solid today.

## When a host check fails

1. Read the failed check and its measured cells below. Preserve successful work.
   If a block read reports air at the requested coordinate, that cell is empty.
   A failed read without a measured block leaves the cell unknown.
2. Check the coordinate against the structure. A roof test aimed one block too
   low can hit the air above someone's head. Inspect the intended position and
   the measured position before making edits. Correct a mistaken test. Keep
   the original requirement. Never fill a room just to satisfy a guessed test.
3. Repair genuine defects locally. Test the original requirement again and
   keep evidence for every promised effect in the new report. If the repair
   affects access, retest it. Explain remaining uncertainty or a real blocker.

For a failed region count, compare the bounds with the original placement first.
If the test extends outside the footprint, inspect the real footprint before any
edit. Never extend a finished wall or roof to meet a misplaced test box.
Look for unseen cells first. If you see 54 of 55 planks and one unseen cell,
the last plank might be hidden. Resolve it with exact reads before editing.
A door takes two wall cells. A plank placed outside the specified region cannot
fill a missing cell. Use exact
block checks for small openings. A minimum of zero cannot establish absence.
For an empty region require its full volume in air, cave_air and void_air combined.

Use the supplied evidence and live game tools. Leave the host's files alone.
