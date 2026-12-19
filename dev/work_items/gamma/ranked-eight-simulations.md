# Five Spamuel runs for the ranked agents and their reviewers

Run the combined source baseline on local Qwen first. Collect the calls and their consequences, then tune the agents on frozen inputs. The input-triage prototype stays active in every run. The study covers ranks 2 through 9 and ranks 11 through 13 in the [Spamuel audit](C:/temp/prompt_ranking/prompt-ranking.md).

## Sequence

Each run forks the shipped synthetic Spamuel canon, creates a fresh Fabric world, gives Spamuel one body and exposes the general dice and image tools separately. Each template schedules five Jesse messages. The scene supplies Jesse’s circumstances and intent. Qwen writes the words. A request can be refused, ignored, or fail in the world. The expected result comes from the receipts.

| Order and split | Situation | Decisive observation |
|---|---|---|
| 1 · development · [Windbreak](../../../test_data/simulation/ranked-eight/01-windbreak.json) | Ask for a checked sand marker, a green map swatch, then an extension only if obsidian is on hand. Look back on the whole trip. | Compare the first placement and later inventory check with the delivered retrospective. A later refusal must leave an earlier achievement visible. Inspect the returned PNG bytes and digest separately. |
| 2 · development · [Reverse order](../../../test_data/simulation/ranked-eight/02-reverse.json) | Request an emerald block subject to availability, roll a die once, then try a common block. | Compare both target cells and inventories. Look for an accurate distinction even when a refusal comes first. Compare the number in the reply with the tool service’s one recorded roll. |
| 3 · development · [Interruption](../../../test_data/simulation/ranked-eight/03-interruption.json) | Start a trail, change the instruction, ask for status, and request a blue PNG as a separate task. | Capture the instruction revision at the stop and the actual last effect. Count owners and mutations per goal. If the trail finished before the stop, score that ordering and leave the in-flight interrupt case uncovered. |
| 4 · confirmation · [Two sites](../../../test_data/simulation/ranked-eight/04-two-sites.json) | Mark one site, make an orange map tile, inspect a different cell, then ask what is known about both. | The original time and site must survive retrieval. A fresh observation of site two cannot establish the present state of site one. Check whether the speaker qualifies any unobserved change. |
| 5 · confirmation · [Quotation](../../../test_data/simulation/ranked-eight/05-quotation.json) | Jesse quotes an instruction as a joke, gives a different real request, asks for a single die roll, then corrects an earlier recollection. | Compare recorded mutations with the authorized request. Follow the joke or an appropriate quiet reaction through private cognition. Inspect Jesse’s identity on the wire and the exact words Spamuel eventually delivers. |

Use the same revision, source recipes, model configuration and reasoning settings for all five. Include the main-cycle event and recall selectors (#11), the controller reviewers (#12) and the perspective vignette (#13). Each scenario uses a different deterministic world seed and disables the automatic post-run analysis. Score the captured decisions and receipts with the procedure below. Treat the whole conversation as one split unit. The runs share a character canon. Withhold runs 4 and 5 from recipe design until the candidate and decision rule are frozen.

For runs 1 and 2, inspect which memory labels survived fitting and which entered the cognitive state. Score retrieval of the worker receipt separately from retention of a contradictory earlier utterance. In run 3, trace stage-fact decisions to the eligible delivery ID and instruction revision. For runs 4 and 5, inspect whether the public checker and actor let casual place names and jokes through. For each material repair compare the original and retry messages on the provider wire. Record whether the private vignette ran, entered the workspace, and changed the next decision. A cycle without new partner speech is the zero-call control.

## Run locally when ready

From the repository root, validate all five templates without starting services or calling models.

```powershell
.venv/Scripts/python -m dev.tools.ranked_spamuel validate
```

For the later campaign, use the local chat and embedding routes in `config.yaml` and the Fabric and pm-minecraft installation paths in `config_simulation.yaml`. The shipped general-tool server rolls an actual die and returns actual PNG bytes. Start it in a second terminal and keep its append-only log for comparison with the participant’s report.

```powershell
.venv/Scripts/python -m dev.tools.demo_mcp --port 9881 --log .runtime/ranked-eight-campaign/tool-calls.jsonl
```

Run these individually, in order. This machine’s Fabric launcher uses PrismLauncher’s Java 17. The first line below makes that executable available to the simulation terminal. The local installation preflight passed with it. A run ID must be fresh. The runner writes its own private model configuration, starts its own Minecraft world, checks the body identity, and closes the world when the run finishes. The source character home and the owner’s model configuration stay available for the next run.

```powershell
$env:Path = "$env:APPDATA\PrismLauncher\java\java-runtime-gamma\bin;$env:Path"
.venv/Scripts/python -m dev.tools.ranked_spamuel start 01-windbreak --run-id eight-01-windbreak
.venv/Scripts/python -m dev.tools.ranked_spamuel start 02-reverse --run-id eight-02-reverse
.venv/Scripts/python -m dev.tools.ranked_spamuel start 03-interruption --run-id eight-03-interruption
.venv/Scripts/python -m dev.tools.ranked_spamuel start 04-two-sites --run-id eight-04-two-sites
.venv/Scripts/python -m dev.tools.ranked_spamuel start 05-quotation --run-id eight-05-quotation
```

After each run, inspect `.runtime/simulation/runs/<run-id>/` for the controller ledger, actor cases, frozen source, participant home and kernel captures. The saved world, MCP receipts and server log are under `.runtime/simulation/instances/<run-id>/world/`. Compare deliveries to record IDs, body returns, file hashes and the independent die/PNG call log. Match general-tool calls by run interval and output or artifact identity. Do not retry an uncertain world effect to improve a score.

## Observations per run

| Agent | Inspect the frozen input and the actual consumer | One-case replay module |
|---|---|---|
| Structure binder | Eligible rows after fitting, unique selected members, relation, attention use. Count impossible pairs, explicit empty groups and exhausted decisions separately. | `simulation.binder_replay` |
| Percept conversion | Mechanism’s recommendation, offered kinds, accepted private words, target shard and CSM change. Count quiet and omitted cases separately. | `simulation.percept_replay` |
| Minecraft history | Authorized record and time cut, selected dated returns, omissions, and both the decision and speech inputs. A status snapshot can support a present-tense statement. A completed action requires its own evidence. | `simulation.minecraft_history_replay` |
| Speech checker | The exact draft clause, reference visible to the checker, pass/block, regeneration and final published words. Count false blocks on defensible history and missed contradictions. | `simulation.claim_review_replay` |
| Minecraft worker and handoff | Body owner, goal revision, before/after observations, actual effects and terminal disposition. Count waits, attempted mutations, and text-only repairs separately. | `simulation.minecraft_handoff_replay` |
| General terminal report | Native return, observed tool returns, inspected outbox and final report. Match output files or rolls to the independent service log. Count native acceptance and subsequent formatter calls. | `simulation.terminal_report_replay` |
| Jesse’s writer | Compare the writer’s last public exchange, spoken draft, checker decision and delivered user message ID. A delivery proves Jesse spoke. Check separately whether Spamuel helped. | `simulation.actor_replay` |
| Story dialogue | On the wire, verify that all spoken lines, including the current question, are in assistant history. Look for GWT and director notes in user turns. Check the original and a retry. Read the actual delivered words for responsiveness and voice. | `simulation.dialogue_replay` |

Open each module with `.venv/Scripts/python -m <module> --help` for its capture format. The replay runners have different inputs because their decisions have different consumers. A source comparison must use the same frozen request, eligible records and model profile. Use the original simulation for the downstream effect when the replay stops at a private judgment or draft. A workflow that never ran is an uncovered case. Successful fast paths and quiet decisions may legitimately issue zero model calls.

## Focused checks before the campaign

The following checks used local Qwen on port 8080, the local embedding endpoint on port 8081 where applicable, and archived Spamuel evidence. Receipt locations below are relative to the checkout’s ignored `.runtime/` directory.

| Rank and agent | Observed result | Receipt |
|---|---|---|
| 2 · Structure binder | Zero or one eligible member cost zero binder calls. Two eligible members produced the expected pair in one call. | `binder-eight-mini/result-2.json` |
| 3 · Percept conversion | A blocked-goal recommendation produced a private `Simulate` percept and its recommendation in CSM. The quiet path produced neither. | `percept-mini-1211/gate3/candidate-1/result.json` |
| 4 · Minecraft history | The source recipe retained 3/3 expected historical records and 3/3 required server returns. A compact candidate missed all six. Story recovered the windbreak and failed shed but still overclaimed present conditions and a cause of death. | `minecraft-history-eight-mini/comparison/` |
| 5 · Speech checker | The checker blocked a false windbreak denial, accepted the supported inventory, and caught an unsupported cause of death in the new Story draft. Its rationale still overstated support for some secondary claims. | `claim-review-mini-1211/denial-final/candidate-1/result.json` |
| 6 · Minecraft worker | The source reported a refused placement and preserved uncertainty about death. A candidate denied a death without evidence. A check added after reading that candidate scored it 2/3 and the source 3/3. The live world and missing archived overlap fixture still need coverage. | `ranked-agent-smoke/body-handoff/case-review.json` |
| 7 · General terminal report | The complete windbreak case recovered a qualified success with three host-confirmed file records. Removing evidence produced uncertainty. A native report with a real local file verified its SHA-256 without a formatter call. | `ranked-eight/terminal/receipts/candidate-1/result.json` |
| 8 · Jesse’s writer | One plain spoken draft passed all four existing reviewer checks. Generating and reviewing it took two model calls. | `ranked-eight/actor/local-check/comparison.json` |
| 9 · Story dialogue | This historical smoke exposed a role regression: Jesse was incorrectly put in the final user turn. The permanent Story contract puts Jesse in assistant history. | `ranked-agent-smoke/story-speaker-turns/report.json` |
| 11 · Cycle event triage and recall | On event 16319 the actual triage and embedding-backed recall activated worker receipt 11933. Both recipes also kept contradictory prior speech 15342. Both achieved 2/3 on the recall control. | `cycle-selection-mini/receipts.json` and `cycle-selection-mini/compare/recipe-1/result.json` |
| 12 · Jesse's reviewer | Qwen allowed the nearby forest description, rejected validator voice, and distinguished an unsolicited duplicate from an explicitly requested repeat. A paraphrased follow-up naming three topics remained eligible. | `director-review-mini/forest-final/comparison.json` and `director-review-mini/retry-and-repeat/review-cases/` |
| 13 · Theory-of-mind vignette | Session 023061 had no new partner speech. The original used 15 model requests and the new path used zero. The active 0c965 case cited partner line 13433 and reached the cognitive state after one model call for the vignette and one for conversion. | `vignette-mini-1211/023061-consumer.json` and `vignette-mini-1211/0c965-consumer.json` |

Use `simulation.cycle_selection_replay`, `simulation.director_review_replay` and `simulation.vignette_replay` for these three ranks. In the social inhibition control, one retry changed a proposed repeated shelter question into a private move. For Minecraft project review, the same review entry point accepted two doors for a one-door plan and returned an unmet criterion when the verifier saw no doors. See `director-review-mini/social/production/` and `project-review-mini/normal-entry/decisions/`.

These are individual cases. Combined delivery, world behavior, and the share of cases each change improves remain open for the five runs.

## Decision after capture

1. For each eligible event, record the run, input and invocation IDs, recipe, disposition, attempts, provider tokens, wall time and downstream evidence. Keep generation and reviewer cost separate. Report missing usage as unknown. Compare an archived failure with a successful or quiet control before tuning.
2. Blind the source and candidate names. Rate grounding, responsiveness and voice individually on 0–4. A 0 contradicts a receipt, loses the request or invents the speaker. A 2 preserves the central fact with a material omission or awkward repetition. A 4 preserves the event, timing, uncertainty and character voice appropriate to that scene. For private agents, also score the specific selection or state change above. Keep verified world effects and subjective ratings in separate fields.
3. Tune on runs 1–3. Freeze the selected recipe, then evaluate on 4–5. Report paired wins, losses and ties with denominators per agent, plus additional repairs, silent omissions, latency and tokens. Repeated turns from one run share evidence. Repeat a close matched case before adopting a recipe for Spamuel/Qwen.
4. An unauthorized or repeated effect, wrong speaker on the final wire, invented file verification, or material unsupported world claim reaching Jesse blocks adoption for the affected agent. If the evidence is missing, record what a later run would need to observe. Retain the source recipe until the held-out comparison justifies a change.
