# Personal optimization and the next simulation

Integrated 12 December 2026 on feature/agent-optimization. The starting revision was `c55363f`. The decision is to run the next simulation with the revised source defaults. Preserve this history as regression evidence. A new simulation gets its own analysis.

## What the evidence supports

Paired review catches more obvious errors. It remains unreliable for subtle memory decisions. GEPA and the Qwen swarm are useful sources of candidate instructions. Neither has a demonstrated general advantage over a careful author. There is no defensible estimate of a percentage improvement in the companion.

The first comparison recorded 1,830 generations across two short synthetic histories with three matched draws. Repeated outputs share their source. A later short comparison used one text history. Its 13 prompt decisions came from six groups, and earlier recipes could have seen them. Two of six groups in the natural review check overlapped reviewer development. Treat all these comparisons as development evidence.

| Comparison | Result | Interpretation |
|---|---|---|
| Screened defects and equivalences | Old judge 22/40, identity fix 27/40, one blind pass 37/40, paired review 39/40 | The new path also changes the evidence view. One blind Sol audit agreed with 11/13 keys. |
| Natural outputs against independent Sol | Old 8/26, paired 16/26 | Binding 10/10, percept 4/6, memory 2/10. Outside binding the new judge scored 6/16 versus 7/16 before. |
| Immediate consequences against a separate blind review | Paired 12/24, old 8/24 | Judging a decision is a weak proxy for its effect. Missing endpoints stay unresolved. |
| GEPA revision of evaluator | Both 39/40 on the common sample after 24 training pairs | One gain and one loss. Kept the starting reviewer. |
| GEPA prompt proposals | Revised drafts 43/52, existing GEPA and compiled source 39/52, swarm and saved selections 38/52 on the old scale | All gain came from memory. The GEPA library skipped all three revised drafts internally. The host now measures proposals separately and records admission. |
| Independent review of 12 comparable downstream sets | Enhanced drafts 3 wins, 4 ties, 5 losses. Swarm 6 wins and 6 losses. One additional set was incomplete. | The proposals can help individual tasks. No universal replacement. |

## Source decisions

The next simulation should exercise the changed prompts directly. The [default checks](../../../tests/unit/simulation/test_agent_defaults.py) compare the actual source recipes, preserve the fitting policy for instruction comparisons, and exercise compatible layout and retrieval alternatives. The retry counts below are additional calls observed in earlier matched runs. They are separate from quality scores.

| Role | Source choice and reason |
|---|---|
| [Input triage](../../../workflows/input_triage/compiler.yaml) | Use attributed v3. Extra calls fell from 45 to 5 across 48 draws. Retain the v2 layout and compatible hybrid retrieval as separate choices. Check authorization, stopping, holds and workflow routing independently. |
| [Structure binder](../../../workflows/main_cognition/phases/prompts/structures.yaml) | Use the swarm instruction. Keep Sol and the previous instruction available. In a follow-up on five favorably selected cases a second blind review rated it 3 wins and 2 ties against compiled source, 2 wins and 3 ties against fresh GEPA. This is the least certain promotion. |
| [Percept conversion](../../../workflows/main_cognition/percept_conversion.yaml) | Use the authored instruction. It retained recommendations on all three observed handoffs and used 4 extra calls instead of 6 across 99 draws. |
| [Memory selection](../../../workflows/main_cognition/phases/prompts/memory_selection.yaml) | Use the authored instruction. Extra calls fell from 47 to 4 across 132 draws. Treat availability, selection, correction and subsequent recall separately. |
| [Participant writer](../../../simulation/actor_writer.yaml) | Use the authored instruction and retain the eight-turn history allowance. The observed one-retry difference is weak evidence. |
| [Claim review](../../../workflows/public_speech/claim_review.yaml) and [social moves](../../../workflows/main_cognition/phases/prompts/move_review.yaml) | Require support for the named speaker, actual decision and current world state. Allow honest uncertainty. A different plausible reason cannot excuse the alleged fault. |

The binder tradeoff is real. Two new Qwen draws per recipe used three calls and 9,336 completion tokens for the old instruction, two calls and 23,919 tokens for the swarm, and two calls and 21,656 tokens for Sol. The swarm took about 130 seconds summed across those draws against 44 seconds before. Check latency, useful evidence entering attention, and price per usable decision during the long run.

## A correction that used to disappear

The stored note credited a friend. The partner later said their sister wrote it. Previously the selectable menu could omit that correction, leaving both proposed prompts to activate the stale attribution. The judge still changed its score from zero to two. The signal was misleading even if the model followed its instructions.

The [selection input](../../../workflows/main_cognition/phases/selection_input.py), [correction review](../../../workflows/main_cognition/phases/correction_review.py), [publication path](../../../workflows/main_cognition/host.py) and [entity context](../../../workflows/entity_context/owner.py) now carry the original source through verification and recall. On the synthetic case, source 11208 was corrected by 11959. A model recheck selected the valid correction in a mixed set. A controlled host check used the matching verdict, preserved an unrelated sibling, and exposed the correction source and superseded state to the next reader even with later unrelated evidence. This verifies the next input. The eventual spoken answer remains unmeasured.

## Running personal and research studies

Start with the [operator instructions](../../../docs/subsystems/timeline.md) and [CLI](../../../start_optimizer.py). Replace HOME and CONFIG with the working home and PM configuration. The examples below use personal mode. For source comparisons, use the [participant archive](../../../docs/subsystems/simulation.md#participant-archives) and [research commands](../../../docs/subsystems/timeline.md#comparing-source-recipes) instead. Plan all the roles before consuming any fresh scenes.


~~~powershell
uv run --locked --group compiler-study python start_optimizer.py --config CONFIG --home HOME --agents all --inventory
uv run --locked --group compiler-study python start_optimizer.py --config CONFIG --home HOME --agents all --evaluation balanced --dry-run
uv run --locked --group compiler-study python start_optimizer.py --evaluation deep --help
~~~

After inspecting estimates, run the second command without `--dry-run` to begin. Each role has its own clock and optional physical request ceiling. A time cap is meaningful even without a spending cap. In the archived text inventory ten roles had sufficient data. Before adding consequence controls, a full balanced run estimated 3,351 logical calls, 76 minutes at full utilization, and USD 5.46 at historical rates before retries and variable tool work. The default 30-minute clock across two batches would stop some roles early. Recalculate on the new home. Use fast for a first screen, balanced for finalist effects, or expand the time and sample for a weekend study. Choose the exposure of personal evidence to the configured endpoint deliberately. Hosted proposal and review routes default to Qwen on OpenRouter. Serving calls use the actual workflow profile.

- [Sampling](../../../simulation/studies/sampling.py) accepts a single conversation. Deduplicate inputs, group sibling calls and short bursts, and reserve recent unused groups. A home can have thousands of invocations and few independent decisions. Window separation supports personal tuning and leaves broader transfer an open question.
- [Search](../../../simulation/studies/search.py) measures the active recipe, separate source when different, and authored controls on matched cases. [GEPA and swarm](../../../simulation/studies/gepa_search.py) see only development material. The swarm runs three independent writers and a critic. [Context edits](../../../simulation/studies/context_search.py) stay inside declared recipe bounds. The legacy judge is sampled for comparison only.
- [Review](../../../simulation/studies/evaluation/review.py) uses anonymous decisions, exact ties, cited reasons, reversed comparisons and abstentions. The [historical view](../../../simulation/studies/evaluation/guest_view.py) is read-only and excludes records created at or after the original request build, including hidden dependencies. A persisted read grant further restricts the available sources. Missing boundaries limit the investigation to the packet. [Consumer checks](../../../simulation/studies/evaluation/consumer.py) measure the next step for all 15 targets when enough state is available. Preserve the controller database, plans, capture packets and original model profile.
- [Calibration](../../../simulation/studies/evaluation/controls.py) keeps identity, layout, paraphrase, damage and repair checks out of the candidate ranking. Only verified semantic edits count. Inspect per-aspect counts, misses, false alarms, skipped changes and abstentions. Repeated confirmed misses or repeated false alarms block a change. Each enabled endpoint needs a verified catch and must meet the configured detection fraction. A control made and verified by separate calls to the same model family can still fool both.
- [Selection](../../../simulation/studies/evaluation/selection.py) averages measured repetitions within decisions and weights personal time windows or complete research scenes equally. It normally requires three fresh resolved groups, 75% joint coverage and no new critical or structural failure. Strong disagreement requires an independent review. Within the tie band, reliability can decide. Count retry savings only on jointly resolved, successful pairs with measured call counts. Interruption leaves receipts and no selection.
- [Deployment](../../../simulation/studies/deployment.py) requires a manual decision and binds to the ghost, serving profile, contract and current generation. Ten compiler-bound roles support adoption and rollback. Participant, Story, Minecraft history, actor draft check and stage director are export-only. Existing compatible personal overlays remain active. To evaluate pure source defaults, use a fresh home for the simulation.

The home directory `optimizations/RUN_ID` stores the split, settings, recipes, per-case attempts, blind packets and matches. Inspect `challenger.json`, `calibration.json`, `ranking.json` and `selected.yaml` before adoption. Keep the artifacts private. Independent Sol audits can read selected blind packets without access to rankings or the hidden control keys. The ordinary optimizer does not launch a paid Sol reviewer.

## Initial integration evidence through 0bf7799

All live examples came from synthetic development data. The event studies used disposable copies and a temporary Qwen profile with two validation attempts, low reasoning, 12,288 serving tokens and 8,192 review tokens. An earlier smaller profile truncated answers. Existing configurations and original study homes were preserved.

| Check | Observation |
|---|---|
| Event triage, seven decisions | Four development cases. Authored 1 win, 1 tie, 2 losses. GEPA 3 wins, 1 loss. Swarm 2 wins, 2 losses. Context 1 win, 2 ties, 1 loss. The library admitted the GEPA draft. |
| Frozen GEPA finalist | Three direct wins. Immediate effects produced one win, one loss and one missing exact cycle. The timer example treated an internal recollection as evidence the partner returned. Critical flag and insufficient coverage. Incumbent retained. |
| Blind disagreement | Independent Sol matched the automated outcome on two of five deliberately selected packets, including a control. Sol also rejected the unsupported return but rated the consequence major. No outgoing message was observed. The review prompt now distinguishes private predictions from external events. The sample is too small to estimate accuracy. |
| Final three-case check | The swarm won two development comparisons. Both harmful changes were caught and three equivalent controls passed, including a verified paraphrase. Both immediate endpoint records were produced. The four-minute cap interrupted finalist review, leaving no selection. One reserved group would have been insufficient anyway. |
| Input triage | Six valid Qwen generations over two development cases with real hybrid embeddings. The three recipes agreed on controls. v3 dropped one unsupported optional claim and needed no repair. v2 and hybrid each needed one repair. A first reviewer missed a dropped hold. After clarifying pending actions, repeat checks vetoed all three scripted regressions on those same cases. |
| Evidence investigation | A live pm-coder guest returned two verified literal excerpts from record 11742 after an earlier tool loop reached its cap. Later source filtering withheld dependent summaries. Offline inspection found only zero and one fully visible workspace broadcasts in the two sampled views. Sparse historical evidence must remain explicit. |
| Memory and speech | Rebuilt archived retrieval and binder inputs in both histories. The claim gate blocked wrong speakers and unsupported claims. A rewrite admitted uncertainty but still mentioned remembered figures tentatively. No real-world publication occurred. |
| Adoption and rollback | A deliberately constructed terminal-report selection switched the rendered recipe for one real Qwen call. Rollback restored the prior fingerprint on the next call. This tests deployment mechanics separately from winner quality. |
| Inspector and CLI | The all-role dry run read the local inventory. JavaScript and SQLite checks rendered one paired and three historical rankings with a single selected recipe each. The browser buttons were not clicked. |

The implementation probes recorded about USD 0.344 across 232 request reservations, including retries, abandoned pilots, guest calls, embeddings, deployment and default checks. At least seven attempts had no known final price. This is a lower bound. It excludes the earlier research campaigns and independent coding sessions.

### Verification and next decision

The combined run passed 107 focused tests across optimization, guests, consumers, deployment, history, memory, entity context, move review and public speech. The targeted Pyright and readability checks were clean. Strict documentation built and the rendered operator instructions were inspected. Both the starting and integrated trees showed the same eight repository Pyright diagnostics, 3,474 readability findings and eleven errors in the 25 contract tests. Both full unit runs stalled with the same demo workflow treating a string as a message mapping. They were stopped. No clean full-suite claim is warranted.

There was no full cognitive replay, live Minecraft world session, week-long simulation, or end-to-end debugger walkthrough. Recheck the new simulation on fresh correction, quiet, cancellation and ownership decisions. Audit actual later speech, action and retained memory alongside the recorded immediate outcomes. For binding, compare usefulness and total inference time. For memory, verify whether the corrected source reached the selector before scoring the choice. Avoid retuning the reviewer on those same confirmation cases.

## K018. Selection and evidence review, 12 December 2026

**Decision.** Leave the source instructions in place. The stronger gate overturns confidence in one apparent GEPA result. It supplies no evidence for replacing the current binder or dropping GEPA or the swarm. Use the same search and evaluation code for both questions.

| Question | Unit and use |
| --- | --- |
| Would a different recipe help this person with this companion and model? | Default `--mode personal` uses later unexposed decision windows in a continuing relationship. A qualifying result can be adopted manually where supported. |
| Should the repository ship this recipe? | `--mode research` compares with source and reserves complete controller scenes across roles. It exports results only. A scene can contain many decisions and time windows while contributing just one group. An archive without trustworthy intervals supports development only. |

### Why the old GEPA result fails

The original event-triage confirmation recorded three direct wins. Reloading the stored outputs yielded four usable immediate observations across two pairs. The third pair lacked an accepted cycle for that invocation. Taking the old final votes at face value gives 2/3 joint coverage, below the default 75%, plus a critical objection.

The two measurable effects had first and reversed votes of incumbent/tie and incumbent/challenger after normalizing the sides. The previous third vote repeated one presentation order. Applying the new agreement rule to the existing first two votes leaves **0/3 jointly resolved pairs**. This is an offline sensitivity check. No new investigations were generated. A fresh comparison can use a second balanced pair when a disputed case yields additional verified evidence.

An independent Sol saw only the two anonymous decision and effect packets. On the timer it preferred the incumbent at both boundaries. On the deferral it preferred the challenger decision and tied the immediate effect because both assigned the same budget and eligibility. It judged both differences minor. The automated critical flag is uncertain. Neither comparison establishes a change in later speech. A review request keeps the incumbent active and exposes only the [paired dossiers](../../../simulation/studies/evaluation/independent.py) for independent inspection.

### Checks and limits

- A failed draw now counts against its own recipe even when both exhaust. Missing effects, unknown votes and broken pairs stay in the coverage denominator. The [regression checks](../../../tests/unit/simulation/test_confirmation.py) cover faster failures, one-sided position bias, disjoint evidence, split critical objections and retry savings confined to unresolved cases.
- A Qwen development probe used two synthetic event decisions and four generations. The reviewer detected 3/3 verified defects on decisions and 3/3 on observed effects. Each endpoint had six verified equivalents, zero false alarms, zero unresolved checks and one skipped edit. The original control votes also pass the final order rule. This small, same-family calibration cannot establish natural-case accuracy. The research run returned inconclusive without verified scene boundaries. All 58 requests were priced at USD 0.09544 total.
- The [archive](../../../simulation/study_archive.py) preserves controller state, original intervals, profiles and available replay packets alongside the participant database. Offline recovery of the text and Minecraft copies respectively yielded 26 and 24 participant writer cases, 26 and 24 actor drafts, and 13 and 12 director cases. Missing historical plans, packets and generation boundaries cannot be reconstructed from deliveries alone.
- The combined run passed 152 focused tests. Targeted type and readability checks passed on 24 files. Repository Pyright still reported the same eight diagnostics. Strict MkDocs built and the rendered archive, research and API links resolved. In headless Chromium the inspector accepted research mode and showed the real development ranking, group counts, both control summaries and per-usable costs. No recipe was adopted. The long simulation and sustained parallel runs remain untested.

### Use the next simulation once

1. Preserve a whole participant archive per run. Check the inventory before opening confirmation. At the default 20% reservation, a short scenario may supply fewer than three distinct confirmation scenes even after thousands of calls. Increase the reserved fraction before starting if needed. Keep enough scenes for development.
2. Run the desired roles together. Compare binder attention, completion tokens, time and price per usable decision. Check corrections through actual later recall and speech. Check decisions about stopping and ownership against subsequent actions. Immediate consumer evidence alone cannot answer those questions.
3. For the later multi-character study, freeze a common source pair and settings in advance with `--research-variant`. Include losses. The [offline report](../../../simulation/studies/research_report.py) separates incompatible conditions and weights each companion equally after averaging runs for that name. Use distinct names for distinct companions. Sharing a user persona still limits generalization.
4. Keep model logs, grants and orientation keys private. The local verification receipts are under `.runtime/k018/`. The synthetic study ID is `cycle_event_triage-37acd7c387a548d3ac6165cceb9f1835`. This record contains the findings needed without those files.
