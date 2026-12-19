# Grounded action selection and private reconsideration

Implemented 15 December 2026 for [investigation 3](regression-1215.md), card 12. The companion gets a stable view of recent experience while slower appraisal catches up. A [persistent subjective world model](../delta/subjective-world-model.md) remains separate Delta work on card 31.

## The original failure

The December 15 capture records a completed walk in #11827. The interaction selection `7e9704f1` contains a beach reading and the historical assignment. The outcome stating that Spamuel walked away without checking on the crowd is missing. The chosen candid move #11845 assumes the window. Story `4ada0f4a` repeats that premise. Two [claim readings](../../../workflows/public_speech/claim_review.py) disagree on the sentence and #11849 gets through. In the older #15466 case both readers likewise objected to different lines. A placement and a count changing from three to two established that the core report was accurate. Changing the line agreement rule alone trades one error for another.

A completed assignment could survive in the [decision context](../../../workflows/main_cognition/rendering.py) without the worker's actual report. The archived Story packet contained the report among historical candidates. That alone tells us nothing about what survived prompt fitting.

## What a decision can know

The accepted [workspace](../../../pm/records/workspace.py) holds main cognition's latest selection and appraisal. Membership alone does not establish that each event was individually appraised. The real-time paths also get recent events directly. They share a boundary for one operation, independent of the OS thread or tick number. A new picture can arrive during an answer without changing the evidence under its reviewer.

Use the [order of authority](../delta/subjective-world-model.md#what-counts-as-evidence) for the same property, person, time, body and reality. System invariants and the active channel establish what is possible. Direct observations establish what a source could measure. Jesse really sent a message and Spamuel really had a thought. Neither fact proves the contents true.

| Consumer | What it sees | When it refreshes |
|---|---|---|
| [Fast interaction](../../../workflows/interaction/host.py) | Committed sources, recent private thoughts with sharing labels, body readings, an eligible image preview and the listener's task outcomes | At selection |
| [Story and assistant](../../../workflows/public_speech/public_dialogue.py) | The same fast choice, including the clock, body state and permitted reports. Review sees the writer's images. A tool can contribute its actual return. | A new fast choice or the start of execution for a previously selected main action |
| [Inner thought](../../../workflows/inner_thought/host.py) | Recent attributed dialogue and available body information alongside the normal thought candidates | At the start of a private operation, including its retries |
| [Sustained body work](../../../workflows/minecraft/continuation.py) | Dialogue and private thoughts that the actor has yet to see, separate from verified results | At the next local tool response when something changed |

The [passive update](../../../pm/context_render/recent_experience.py) fits four items and 512 tokens, including attribution. The [settings](../../../pm/shard_constants.py) leave native context windows intact. A model can still see earlier updates in its session history. Updates cannot change the approved task or become independent evidence. Local MCP adaptation keeps this private material out of the server request and the world journal.

[Observation selection](../../../pm/memory/observations.py) uses the capture time. The latest eligible image can serve as the current view for up to five world minutes. A viewpoint change, disconnect or new life can retire it earlier. Older images remain eligible for historical questions. The planner and router can use a preview with a longest edge of 384 pixels. Later measurements take precedence over a stale still for the property they measure.

[Run outcomes](../../../workflows/main_cognition/run_outcomes.py) follow the original audience and reality. Prefer a substantive worker report to a delayed completion notice. Carry up to two recent results, preserving qualifications at the end of long reports. Apply the same restrictions to history retrieval. A completion notice alone cannot prove the requested effect.

## Which events arrived after appraisal

A directed reproduction at `a2605dfe` allocated action #2 before event #3. Main cognition saw #1 and #3 and saved 3 as the boundary. Action #2 then committed. Both before and after SQLite reopen, the next review missed it. See `.runtime/p3/interval_order.log`.

The [interval review](../../../workflows/main_cognition/interval_review.py) now saves producer sequence with the main cycle's accepted input boundary. Pending actions can return after delivery changes. A cancelled cycle consumes nothing. [Story guidance](../../../workflows/dialogue_story/guidance.py) uses the same commit order to place delayed lines on the correct side of the main frame. World time orders events within each section. Old checkpoints with only the highest record ID can cause a late action to be reviewed once more during transition.

A new partner message, critical reconsideration, changed permissions, a superseded source or an invalid body life can stop an in-flight reply. Routine wake-up bookkeeping carries no new factual meaning. An ordinary new observation reaches the next choice.

## One decision for any selected action

An [action plan](../../../pm/records/cycle_records.py) keeps the starting situation, action, intended effect and source IDs together for each alternative. An empty decision is possible. A deliberate decision to wait can preserve a state.

| Situation | Chosen move | Intended effect |
|---|---|---|
| I left the window. Jesse asks whether the crowd stayed. | Tell her I walked away without checking. | She understands why I can't answer. |
| I am at the window and want a closer look. | Walk to the shore. | I am near enough to inspect the trees. |
| I have an older test result. | Read the current report. | I know whether the build passed. |
| I keep replaying an argument. | Put the question aside and draw. | My attention returns to something I enjoy. |

[Main selection](../../../workflows/main_cognition/phases/decide.py) and [ordinary selection](../../../workflows/interaction/steps.py) can both choose deception. The private choice must make the method and intended change explicit for deceptive or harmful behavior. A deliberate lie also names its listener, the intended false impression and the original facts. [Routing](../../../workflows/main_cognition/phases/route.py) independently infers the presentation from the situation, action and intended effect. The router sees the evidence IDs without the proposed deception label. The host still requires the declaration and its original sources before granting the exception. A draft cannot authorize itself. An unrelated claim, parallel inquiry or later audience receives no exception.

[Public preparation](../../../workflows/public_speech/public_context.py) checks the stored choice even if the caller omits its plan. The older evidence-backed presentation contract remains readable. Keep motivation, tool instructions, expected effects, observed outcomes and delivered words separate. The [utterance record](../../../workflows/main_cognition/experience.py) can preserve a deceptive purpose. Whether Jesse actually believed the claim remains unknown.

## What reaches memory

[Claim review](../../../workflows/public_speech/claim_review.py) checks the draft against dated measurements, reports and the pictures supplied to the writer. A second reading independently checks material findings. A confirmed problem gives the writer a chance to revise against the same evidence within its attempt budget. A rejected draft stays out of conversation.

For an eligible minor discrepancy, the exact phrase and the contrary source can support a [private question](../../../workflows/public_speech/speech_slip.py). Only [delivery acknowledgement](../../../workflows/public_speech/publication.py) can create it. The next eligible main intake can appraise the question and choose a correction. For example, ?I said cows. The reading mentioned pigs. Did I mix them up?? The original words remain in history. This does not reopen the partner's question or start another fast exchange. A deliberate lie or discarded draft leaves no such cue.

## Verification and limits

- **Historical prompts.** Reconstructed the accepted grants for #11630, #11849 and #15466 from the [local study](../../../../private-machine-serious-artifacts/simulations/2026-12-15-regression/README.md). Reports #11608, #11827 and #15338 each appeared exactly once in nine inspected inputs per case. These cover selection, both fitted writers, both evidence captures and both readings for each writer. The delayed #15457 notice did not displace #15338. The old packets predate the fast-turn fields. The reconstruction excluded a rejected branch. This checks evidence delivery only. See `.runtime/p3/archived/README.md`.
- **Decisions.** Nine synthetic OpenRouter Qwen4 cases through dispatch covered a worker report, a closed gate, a scoped bluff, abandoning the bluff and ordinary conversation. Both paths carried the bluff for Jesse and switched back to candid. Both gate answers confused an earlier bet with an actual question. One answer cited only the current request for an earlier codeword. One retry took the case to 22.2 seconds. Others took 5.9?8.1 seconds. See `.runtime/p3/decision/README.md`.
- **Review.** Sixteen development cases repeated three times matched the intended outcomes on all 48 draws. Thirteen fresh synthetic cases matched 12 times, including both intended private cues. The reviewer let a wrong dog breed through on a direct question. The readers can also flag different parts of a compound claim. These small panels cannot establish an error rate for a simulation. See `.runtime/p3/slip_holdout_expected.json` and `.runtime/p3/p3_slip_final.log`.
- **Live body.** In an isolated Fabric world the local MCP returned a south-facing frame. Qwen4 chose a reply using its preview. After the avatar turned north, the writer and reviewer both received the earlier original frame. The first draft reported south, grass and village buildings. The separate body reading confirmed a nearby iron golem. A new private operation saw the later body reading. The six model requests completed. This directed probe used synthetic intake, explicitly staged the camera readings, checked publication eligibility and stopped before sending a reply. See `.runtime/p3/liveq.log` and `.runtime/p3/live/qwen-1797368273/trace.db`.
- **Second live reply after the routing change.** The avatar turned from north to east. The recorded Qwen requests for selection and routing used the preview. Story and review each used the original north-facing frame. Neither saw the later image or a new thought about winter. The answer correctly described north, hay bales, tall grass and a nearby golem. It associated the yellow with the earlier autumn thought. It also called a wood and cobblestone house sandstone. Review let that minor visual error through. See `.runtime/p3/live_final.log` and `.runtime/p3/live/qwen-1797368867/trace.db`.
- **Deception and memory.** In a synthetic two-turn game the real word was PINEAPPLE. The first version delivered PEAR and then PINEAPPLE, but persisted deception intent on both utterances. Asking the router to double-check the label still misclassified two of three truthful replays. With the label withheld, five direct Qwen4 routing replays per move returned five deliberate bluffs and five candid answers on those same inputs. See `.runtime/p3/routes-attempt3/`.
- **Fresh exchanges.** Ran two new codeword games and a dog-name prank through choice, writing, review, local delivery acknowledgement and SQLite reopen. Each preserved the original statement, attached the deceptive intent only to the first utterance, and left both utterances ineligible for factual promotion. No private error cue followed the bluff. Only two of the three follow-ups supplied the requested real answer. In the other, the chooser misread the game's rules and decided to tease Jesse about ending it. One proposal needed a retry over its evidence. These development probes used synthetic character direction. A broader population remains untested. See `.runtime/p3/bluff_d1.log`, `bluff_d2.log` and `bluff_d3.log`.
- **Regression checks.** 372 focused tests passed. A separate recovery probe exercised both writers, task admission, rejection, completion and replay. A strict documentation build passed and the rendered reference links resolved. The baseline still has static diagnostics. No fresh long simulation or week-long memory evaluation ran here.

In the next simulation, count how often a correction becomes useful public speech, how much the accumulated body updates cost, and whether fresh reports actually change mistaken answers. Inspect the selected plan, the final draft and the delivered record separately.
