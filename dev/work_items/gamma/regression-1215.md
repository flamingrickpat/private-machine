# December 15 regression follow-up

Use this file as the starting point for separate design sessions. The archived runs predate the fixes below. Keep the two original conversations intact. IDs belong to one ghost at a time.

## Evidence

- PM source at capture was `25b4ed02`. The two fresh runs started from the 11,202-record Spamuel canon with 5× story time and Qwen4 35B A3B. Jesse was using her phone. Only Spamuel had a body in the game.
- The [local study](../../../../private-machine-serious-artifacts/simulations/2026-12-15-regression/README.md) is in the sibling repository `private-machine-serious-artifacts` at commit `092dad9`. Its [offline reader](../../../../private-machine-serious-artifacts/simulations/2026-12-15-regression/timeline.html) relates each line to the action, triage reason, model request and evidence. See [recovery instructions](../../../../private-machine-serious-artifacts/simulations/2026-12-15-regression/ARCHIVE.md) for the ZIP layout.
- Use `analysis/` paths below relative to that study directory. For read-only SQL use `jesse-spamuel/participants/primary/ghost.db`, `jesse-spamuel-minecraft/participants/primary/ghost.db` or `comparison-1214b/participants/primary/ghost.db`. The current PM checkout also has the originals under `.runtime/simulation/runs/regression-1215-jesse-spamuel` and the sibling run with `-minecraft` appended.
- A seven-cycle text sample and a nine-cycle game sample establish specific failures. They cannot establish general quality or prevalence. The old 50-cycle game had different inputs and a different build.

## Landed fixes

| Commit | Change | Directed evidence |
|---|---|---|
| `f62b1544` | Check that an unusable speech span preserves the draft and that a missing input identifies its record. | Both older assertions failed on an isolated checkout of `25b4ed02`. |
| `00a447d4` | Keep private workspace prose bounded during input triage. | Archived failure `998cfbe5170f4b93a15a42caa1d1bf1e` required 24,498 tokens before the fix. With the new projection, all mandatory items fit and the whole prompt used 10,601 of 19,456. Only one of 66 broadcasts changed. |
| `cc9b1af5` | Age private feelings from the visible main appraisal, or the imported seed before the first appraisal. | The same frame #11586 showed 1,013 then 441 seconds. Replaying archived prefixes with reconstructed clocks showed about 1,399 then 2,007 seconds. |
| `59ecce30` | Reuse the supervisor receipt's original memory ID across retries, redelivery and recovery. | The three original event envelopes yielded the same three IDs after interruption, redelivery, a combined batch and SQLite reopen. Existing archived duplicates remain evidence. |
| `7d4e0725` | Close an identical volunteered line from a second group at publication. | Replayed #12030 and #12031 with original text, facts and media in a reduced store built on the canon. Two deliverable replies became one. Deliberate deception remained allowed. |
| `f7652d02` | Check both sides of a duplicate match. | A preceding task or recovery message cannot consume an independent volunteered line. |

The focused evidence is under `.runtime/fixes1215/` (including `focused.log`, `public.py`, `old-replay.log`, `new-replay.log` and `triage/excerpt.py.log`) and `.runtime/audit1215/{requeue,feeling-age}/`. The public replay remaps IDs and omits unrelated goal ancestry. The age replay reconstructs world times from rounded prompt ages. These are isolated component checks. The archived incidents themselves remain unchanged.

### Verification

The following 72 focused tests passed on December 15. Run these from the PM root.

```powershell
.venv/Scripts/python -B -m unittest -v `
    tests.unit.workflows.public_speech.test_spontaneous_publication `
    tests.unit.workflows.public_speech.test_publication `
    tests.unit.workflows.public_speech.test_attribution `
    tests.unit.workflows.public_speech.test_interaction_dependencies `
    tests.unit.workflows.public_speech.test_report_reminders `
    tests.unit.workflows.input_triage.test_shard_dispatch `
    tests.unit.workflows.main_cognition.test_workflow_events `
    tests.unit.workflows.inner_thought.test_feeling_age `
    tests.unit.workflows.inner_thought.test_prompt_selection
```

One more integration check passed. The example localhost model endpoints were unavailable, so the first attempt was stopped. With `PM_MODEL_CONFIG` set for the child process to the original synthetic simulation's OpenRouter configuration, `tests.unit.pm.runs.test_singleton.SingletonTests.test_alias_rejection_reaches_cognition_as_a_workflow_stimulus` passed. This checks actual supervisor admission and cognition intake using a held local worker. Minecraft is disabled. See `.runtime/fixes1215/singleton.log`. No new full simulation, free-form conversation or live world run was used.

The strict MkDocs build passed. Chromium opened all four changed pages and followed the implementation links. Pyright had 113 existing diagnostics across the selected files both before and after the patch. Ruff reported the same five import issues. The PM readability check fell from 151 to 146 findings. No new issue appeared in those comparisons.

## 1. Answering after interruptions

**Decide how long a question survives later messages.** Text #11350 corrects the note's author to Jesse's sister. She asks for the answer in #11403 and leaves it open in #11447. The companion recovers the correction at #11482. The proposed #11491 only reassures her that it is still there and then expires. The next delivered #11507 answers a newer question instead. Six of seven main reply proposals were deferred. There were ten inputs in a 42m21s gap.

Start with [early classification](../../../workflows/input_triage/compiler.yaml), [cognitive control](../../../workflows/cognitive_control/host.py), [interaction](../../../workflows/interaction/host.py) and the [main dispatch check](../../../workflows/main_cognition/host.py). Inspect `analysis/runtime/triage.csv`, `deferred.csv` and `main.csv`. Distinguish invalidation of an unsafe premise from an ordinary follow-up, and test requested quiet separately. A short answer using the corrected fact should still be possible after the burst settles. Track how often the answer was already present but the action targeted another question.

## 2. Story image availability

**Decide when a generic visual observation belongs in a speaking action.** The delivered Story calls had images in 0/12 cases, versus 10/12 on the direct assistant route. The new Story packets for #11630 and #11849 already lacked source images. Invocation `fcee202d` had three candidates and the generated request had none. Positive controls are #11329 on the assistant path and Story draft `98dce4bb`, which was superseded.

Inspect `analysis/behavior/vision.md`, `vision1.csv` and the matching `runtime/kernel/<invocation>/story-request.json`. Follow one image ID from the source record through [public evidence](../../../workflows/public_speech/public_context.py), [Story capture](../../../workflows/dialogue_story/host.py), [prompt fitting](../../../workflows/dialogue_story/context.py) and [rendering](../../../workflows/dialogue_story/history_rendering.py). Identify the first point where it disappears. Preserve the generic knoxel boundary, scope, freshness and token budget. Check a current camera, a stale observation, a large user attachment, multiple partners and a truly text-only conversation.

## 3. Current facts, old intentions and permission to lie

**Decide which facts the action must refresh before it speaks.** The candid #11845 assumes the window even though #11827 reports the beach. The writer received that text. Both reviews flagged contradictions with E1 on different lines. A blanket cross-line veto would also reject the older accurate #15466. Its tool records show inventory 3 → 2 and a placed log. The later deception permissions in #12030 and #12031 cannot authorize the earlier candid mistake.

Start with [claim agreement](../../../workflows/public_speech/claim_review.py), `analysis/behavior/votes.csv` and `analysis/test_incidents.py`. Use the latter to verify the two receipts, then test the proposed policy on fresh decisions. Include one genuinely authorized lie, ordinary imprecision and unrelated cached evidence. The two recorded opposite examples are development controls.

## 4. Shutdown and discarded work

**Decide what a checkpoint must finish and what may remain pending.** In Minecraft the world clock stopped advancing while three more replies appeared during an 18m51s drain. #11929 carried a correlation to a resolved input but a reconsideration stimulus #11811. Its cancellation changed the revision while `afc18b25` was working. The rejection recorded no stale source meaning. The replacement occupied another several minutes. A meaningful outcome can still warrant speech even when an old correlation is resolved.

Compare [preparation](../../../workflows/public_speech/public_dialogue.py) with [final publication](../../../workflows/public_speech/publication.py), then inspect [engine settling](../../../simulation/engine.py) and `analysis/runtime/main.csv`. Keep confirmed external effects recoverable. Test interruption with an in-flight reply, a terminal receipt and a pending correction. Measure active and drain time separately. Avoid a general exemption for revision conflicts.

## 5. Codelet selection and persistence

**Decide whether repeated roles are useful before changing the EMA.** The replay reproduced all 62 selections. Across 40 seed settings the new Minecraft scheduler reduced zero-rated picks from 7.95 to 1.50 per 36, but the share also chosen in the preceding two cycles rose from 58.7% to 63.1%. VulnerabilityCostAppraisal ran in seven of nine cycles and got positive matches in eight. Only 17 of 62 roles got any positive match. ReturningInterest, ExperimentSketcher and SkillBeliefUpdater got none across both new runs.

Start with [selection](../../../workflows/main_cognition/phases/codelets.py), [the selector prompt](../../../workflows/main_cognition/phases/prompts/codelets.yaml) and [the registry](../../../workflows/main_cognition/codelet_registry.py). Compare `analysis/ratings.csv`, `executed.csv` and `scheduler-seeds.csv`. First hold the selector fixed and vary scheduling, then hold the scheduler fixed and change available cues. Measure useful percepts reaching attention and decisions. The stored replay is sensitive to PM version, so use the captured source and regenerate outputs on a copy.

## 6. Learning and curiosity

**Decide when private reinterpretation counts as learning.** The old intimate-excitement loop did not recur. All 28 recorded changes in need pressure eased it. Supply never fell low enough to test whether an unmet learning need causes exploration. #11434 earned the same learning proposal for direct inspection as #11768 for reinterpreting silence and #11895 for checking a prediction.

Compare [eligible history](../../../workflows/main_cognition/needs_history.py), [the needs judgment](../../../workflows/main_cognition/needs_appraisal.yaml), [affect](../../../workflows/main_cognition/affect.py) and `analysis/affect/needs.csv`. Try matched examples of an unresolved question, an actual answer, a new deduction and repeated reflection with no new evidence. Check whether a useful question or action follows. Keep the current indirect expression of feelings through the self shard.

## 7. Identity in small prompts

**Keep identity evidence in the required prompt.** The original private triage reasons used male pronouns for Jesse. No clear public misgendering was found. The [identity capture](../../../pm/context_render/identity.py) now distinguishes the speaker's own words from the companion's interpretations. The [canon](../../../test_data/personas/spamuel/canon.yaml) points to Jesse's original dialogue #51. Existing checkpoints retain their own evidence.

I admitted the first incoming message from each archive into a fresh copy of the canon. In both builds the required frame showed #7148, #51, #7268 and #7178 once each. OpenRouter Qwen used “her workday” in the text case after a truncated attempt and used Jesse's name in the Minecraft case. Both final prompts and the repair replayed exactly from their traces. These two examples demonstrate the evidence path. They give no estimate of the misgendering rate.

I checked budgets by fitting the fresh identity against 260 archived root requests across seven roles. All required frames fit. This was an offline budget check with the original optional candidates for the main cycle roles. [Story grading](../../../tests/unit/workflows/dialogue_story/test_grade_identity.py) was checked separately. [Role and audience tests](../../../tests/unit/workflows/input_triage/test_identity.py) cover aliases, different partners and later revisions. [Correction tests](../../../tests/unit/workflows/input_triage/test_identity_targets.py) check that claim references survive tight budgets and stay in the speaker's reality.

## 8. Runaway private prose

**Reject runaway prose before it enters memory.** The archived broadcast still contains 52,082 characters at old tick 897. Model call `cbd326caaf264e6eaa7d2a757a1478b0` produced 11,559 completion tokens and repeated one seven-word phrase 62 times.

The [chat client](../../../pm/llm/activation.py) rejected that completion and no other among 5,511 nonempty archived responses from five simulations. Its two most frequent content words appeared 238 and 163 times. The [boundary tests](../../../tests/unit/pm/llm/test_prose_repetition.py) cover 32 versus 33, stop words, JSON, reasoning, and tool calls.

I restored the archived image, verified the original wire request and replayed the cached response in an isolated database. The [retry loop](../../../pm/llm/stage_model.py) reused the exact messages, changed the seed from 1426476444 to 182566535 and made one OpenRouter Qwen request. The accepted answer contained 2,016 characters. For that replay only, I allowed a 131,072-token context because the current estimator put the old input at 57,416 tokens, above the usual 53,248 input ceiling. This tests recovery. It does not measure later shard sizes or establish how often long coherent prose will trigger the heuristic.
