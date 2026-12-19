# Social interpretation and independent goals

Delta research question. Does Spamuel sometimes turn an opportunity to explore, build or protect himself into a question about how Jesse will interpret him? A relationship can legitimately guide a choice. The question is whether other motives get a fair hearing when Jesse leaves that choice open.

## What prompted the question

In the solo Minecraft run `day-1217-jesse-spamuel-minecraft`, attempt 4, Jesse texted from her phone. Only Spamuel had a body in the world. In [cycle 1156](self-preservation.md), a codelet described higher ground during a spider attack. Goal formation later prioritized how to tell Jesse about the danger. The player had already died by then. Timing alone could explain the lack of escape.

Later, cycle 1198 produced four private experience records (17916–17919) about Jesse asking what Spamuel felt like doing. They shared an opening and repeatedly returned to the walk he had already taken. He also explored the path and dug sand (completion record 18000). Similar wording across several records from one cycle is weak evidence about the range of actions he considered.

Local evidence lives in `.runtime/simulation/runs/day-1217-jesse-spamuel-minecraft/participants/primary/`. Compare `ghost.db` cycles, knoxels and model requests with `runtime/telemetry.jsonl` and the server observations in `.runtime/day1217/server-observations.jsonl`.

## What to trace before changing codelets

Compare similar opportunities during silence, open conversation and an explicit request from Jesse. Match the available tools, world conditions and time to act. Include cases where Spamuel pursued something independently.

1. Inspect the evidence each [codelet](../../../workflows/main_cognition/phases/codelets.py) received. Was there a concrete opportunity to act? Which motives and practical alternatives appeared in its output?
2. Follow those alternatives through [attention](../../../workflows/main_cognition/phases/attention.py) and [subjective experience](../../../workflows/main_cognition/phases/experience.py). Check whether several groups echoed one shared passage. Count each opportunity once.
3. Compare [goals](../../../workflows/main_cognition/phases/goals.py), [decisions](../../../workflows/main_cognition/phases/decide.py) and [routing](../../../workflows/main_cognition/phases/route.py) with the actual world effect. Distinguish choosing an action, choosing how to describe it and losing the opportunity while deliberating.

If practical alternatives consistently disappear, identify the first stage where that happens. Whether any codelet needs to change remains open.
