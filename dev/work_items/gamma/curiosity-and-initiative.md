# Curiosity and initiative in the December 15 regressions

Investigations 5 and 6 in the [regression handoff](regression-1215.md) asked why Spamuel kept returning to social concerns and how much learning credit he got for thinking things over. The clearest gain was in noticing a chance to resume something he wanted to do. Whether he follows through is still open.

## What changed

- The [selector](../../../workflows/main_cognition/phases/prompts/codelets.yaml) considers changes in an activity or the surroundings separately from social cues. A pause or someone else's wish alone supplies no personal interest.
- Three [codelets](../../../workflows/main_cognition/codelets.yaml) can now suggest a closer look at an open question, a small next step on a personal interest that became possible again, or a game invented on the spot. Suggestions stay hypothetical. A partner can decline.
- The [needs appraisal](../../../workflows/main_cognition/needs_appraisal.yaml) looks first for a discovery, a correction or a substantive answer. It asks for at most one small easing of learning pressure when private reasoning rules something out or explains a concrete error. A new important gap can raise pressure. The model still decides whether the evidence qualifies.

The existing scheduler, EMA, pathways, budgets, need formulas and route to action are unchanged. No extra inference step runs per cycle. [Attractors, repulsors and learned habits](../delta/attractors-and-repulsors.md) remain future work.

## Did an opportunity win time to think?

The comparison used PM at `53aef3bd`, OpenRouter Qwen4 35B A3B and the configured Perplexity embeddings. It used the synthetic December 15 Jesse and Spamuel runs. The scheduler reproduced the 62 recorded picks and all 48 original similarities for the three roles. For each of seven text and nine Minecraft cycles, three fresh draws per version used the corresponding menu order and the same incoming state. Each cycle starts from the archive again. The controls were used during prompt development.

| Observation | Before | Shipped |
|---|---:|---:|
| Intended role rated on six clear openings, three draws each | 11/18 | 17/18 |
| Any of the three rated on six negative controls, three draws each | 1/18 | 0/18 |
| Extra attempts for 48 accepted selector draws | 8 | 2 |
| Mean number of roles rated per archived draw | 7.9 | 11.7 |
| Minecraft slots won by the three roles | 0/108 | 6/108 |
| Text slots won by the three roles | 0/78 | 1/78 |

All seven picks went to `ReturningInterest`. The Minecraft picks came from only three cycles (808, 844 and 846). The text pick had a zero current rating. Varying which first-wave codelets contribute percepts gives 0–2 versus 4–8 Minecraft slots and 0 versus 0–1 text slots. These ranges reflect assumptions about the second wave. They do not measure statistical confidence.

`ExperimentSketcher` and `MakeBelievePlay` received ratings but won no slots. `VulnerabilityCostAppraisal` still won 21 of 108 Minecraft slots. The broader selector may overrate marginal cues. On eight additional controls through the current prompt renderer, it caught three of three openings but mistook an offer to try calligraphy for an existing interest once in five negatives. Another variant won 12 Minecraft slots but left 19 of 108 picks without a current rating. We preferred the version with fewer such picks and stronger control results.

### What happened when the codelet actually ran?

Separate probes gave each job the first slot and ran production execution and integration into a disposable current situational model. The revised jobs stayed quiet on six of six negatives, up from three. Five of six positives were active, down from six. Four produced a useful idea. One repeated the invitation to play and one went quiet on a folded map. In eight archived probes, the tree comparison suggested an “angry cloud on a stick.” At Minecraft tick 846 an experiment suggested looking back by turning south after traveling east. That wrong direction reached the situational model. These probes stopped before attention and action.

## Did the companion earn the learning credit?

Fifteen archived requests had eligible evidence. Five were repeated at two extra seeds. Both prompts eventually passed all 25 draws with seven rejected attempts each. For the house inspection, citation of the direct evidence (#11431) rose from one to two of three draws. Neither fresh version repeated the original credit for speculating about silence (#11624). All three ratings of the private deduction (#11765) shifted from clear to small, halving the immediate sample from +0.10 to +0.05. The text correction (#11350) still received credit twice in three draws. Private reframing (#11501) still earned small relief on all three revised draws.

| Learning checks | Before | Shipped |
|---|---:|---:|
| Existing eligible controls, expected learning direction | 33/33 | 33/33 |
| Same controls, all need directions correct | 31/33 | 29/33 |
| Six new contrasts, four seeds, including deduction strength | 15/24 | 18/24 |
| Older Minecraft cases, required learning changes found | 4/5 | 5/5 |
| Older cases including those that should stay quiet | 13/15 | 12/15 |

The older cases had three extra learning changes, up from one. The new wording helps distinguish direct evidence from some deductions but still overcredits reflection. Another version scored 21/24 on the contrasts and missed the real text correction on every draw.

## Check in the next simulation

For each plausible opening, follow the evidence from the original cue through the rating, rank, active or quiet job, percept in the situational model, shard attention, authorized decision and observed outcome. Count useful self-initiated actions, repeated unproductive attempts and unwelcome interruptions separately. Check whether learning pressure changes when a question actually gets answered. The replays cannot demonstrate a change in public behavior.

Local evidence is under `.runtime/initiative1215/`. See `selector/summary.log` and `selector/ninth/`, `schedule/paired-ninth/`, `impulses/fourth.csv` (same catalogue), and `needs/v5.yaml` with `needs/results.csv`. The schedule, impulses and needs folders contain reproduction notes. The final focused suite passed 64 tests in `selector/final64.log`.
