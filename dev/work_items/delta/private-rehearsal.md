# Private Machine — after this version

*Note to future me · 15 December 2026*

I want the character to be able to spend an afternoon getting better at something **of their own choosing**. A week later, I should be able to see what they learned in an ordinary interaction, even if I never asked them to work on it.

## Give internal thought different modes

Keep the everyday wandering thoughts. Sometimes the character wants to follow an association, sometimes they want to work out why something went wrong, and sometimes they want to rehearse what to do next. Give those activities different ways of thinking.

Use **PolyCog** in the modes where it helps. Write an adapter over PM’s existing **entity → relation → entity** knoxels so those modes can work with the same memories as the rest of the character.

## Let them play things out in their head

During deliberate mental work, let the character pick an action to try in a **personal simulation engine**. Dedicate part of cognition to playing out plausible consequences as neutrally as possible, grounded in real memories. The character can want a particular outcome. The part simulating it should be free to disappoint them.

Keep the distinction between *“I remember them saying that”* and *“I imagined they might say that.”* Rehearsing a conversation ten times must never turn it into ten pieces of evidence.

## Give them somewhere to work

Move PM’s primary home from Windows and PowerShell to **Linux in Docker**. Give both internal thought and assistant mode real Bash sessions through `pm-coder`. Let the character read, write and edit files, install tools, experiment and come back to unfinished work. Their own home directory is persistent and writable. I decide what else they can access.

## Let the work change them

Make **skills** first-class, persistent artifacts. Maybe start with a dedicated folder that survives rebuilding the container. The character can write, test, revise and retire skills. Every part of cognition should be able to draw on them.

Keep the influence modest. A skill might bring a neglected possibility to mind or suggest a useful check. The character can still decide it doesn’t fit this time.

## The first thing I’d try

The companion notices they keep giving advice when a friend just wants to vent. They revisit a few conversations, rehearse different responses and write themselves a small skill for spotting that distinction.

A week later, the friend actually **asks** for advice. Does the companion notice the difference and help, or did they just teach themselves to ask “Do you want advice?” forever?

That’s the bit I care about. Can they improve their judgment through their own effort and recognize when their own rule is getting in the way?

[Pick up at the private thought loop](https://github.com/flamingrickpat/private-machine/blob/main/docs/subsystems/private-loop.md) · [Deliberate mental work](https://github.com/flamingrickpat/private-machine/blob/main/docs/subsystems/deliberate-mental-work.md)
