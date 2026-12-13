# K025. Fresh conversation and private thoughts for every shard

Implemented on 13 December 2026 against `b6e98090`. The settings below ship enabled. See [verification](#verification-on-13-december) for the observed behavior and limits. The original measurements below describe the starting point.

## What should happen

When Jesse asks what Spamuel has been thinking about, a fast reply can draw on the same recent private activity as a slow one. He can talk naturally about an unfinished idea, be candid, or keep something to himself. Asking the question does not create a new inner monologue or retroactively make an idea shareable. During Minecraft work the same private state can affect what he pays attention to. A thought about having checked the roof cannot establish that he checked it.

Use the latest accepted main workspace for the contents of the shards. At the start of each live request, independently select the most recent eligible speech and thoughts visible in that snapshot. Give every relevant shard access to these windows as shown below. Show a given record once per prompt. Keep the saved deciding cycle intact.

| Shard | Existing tail, 6,000 tokens | Extra public dialogue | Extra inner thoughts |
| --- | --- | ---: | ---: |
| Self | Experiences and thoughts | 2,000 | 1,000 |
| Entity | Conversation with that entity, refreshed | 0 | 1,000 |
| Workflow, including Minecraft | Its own events | 2,000 | 1,000 |

These are separate allowances on top of each shard's 12,000-token workspace item budget. They do not multiply when a prompt uses several shards. Capture the selected source IDs, revisions and rendered roles once for the request. Use the same ID when the same thought is also a self item, a transcript turn and retrieved evidence. Different events with identical words keep their individual IDs.

## Evidence and current path

The original data is in the sibling checkout `private-machine-serious-artifacts/simulations/2026-12-13-review`, commits `6360a0c` and `fe94538`. Local read-only measurements live in `.runtime/review1213/lab/shard_probe.py` and `.runtime/review1213/shard_probe.txt`. They concern one synthetic run before K024. They measure availability and prompt exposure. They cannot establish why any particular real companion declined to answer.

* Of 55 published Assistant task replies, 20 were read-only requests built without shards in `workflows/input_triage/workflow_requests.py`. Of the 35 others, 17 read an empty inner cycle and two preceded the first accepted main cycle. Both `workflows/public_speech/reply_recovery.py:user_reply_request` and `workflows/minecraft/host.py:workflow_shard_story` read the last state regardless of slot. The inner graph legitimately writes a state with an empty workspace. The main state remains available. Main cognition and input triage already look for the main slot.
* Even the latest accepted main cycle missed the newest preceding line on 52 of 53 applicable task requests. On 54 requests with preceding in-run conversation, approximately 2,000 tokens of timestamped speaker lines held a median of 13 lines, ranging from 2 to 22. Output 13703 would have had 22 lines including the dead bush, mentioned in 13690. Tick 908 alone lacked the last four. The subsequent inner tick 910 had an empty workspace.
* `workflows/inner_thought/inquiry.py:stage_inquiry_step` stores an accepted operation as `InnerMonologue` and alternatives as `Thought`. `graph_host.py` records the loop, receipt and projection. `graph_outcomes.py:attach_graph_outcome` records the disclosure choice when integration occurs. All 32 inner monologues in this run were committed self records with `causal=False`. Filtering them like public speech would remove every one. Eighteen were continuing operations without a disclosure, eight were candid with a summary, six explicitly withheld. Median raw text was 442 tokens. With a nominal 17-token label, 1,000 tokens fit about one to three complete thoughts.
* In `workflows/public_speech/shard_context.py`, thought turns are restricted by the oldest retained dialogue line and a 12-turn limit. Items can also reach the shard story separately. In `public_context.py:build_public_context` up to five recent shareable thoughts and reportable states compete. It checks the mode, then takes an excerpt of the raw record. The typed public metadata drops the shareable summary. The full text of withheld record 12496 stayed in the self items and appeared in 17 final writer prompts without its withholding label. None of the 78 prompts contained the exact nonempty shareable summaries. No later spoken line matched 70 consecutive characters of a prior inner monologue after case and whitespace normalization. That check cannot detect paraphrase.
* `dialogue_assistant/host.py:_prior_dialogue` keeps speech only. `dialogue_assistant/rendering.py:render_assistant_prompt` pins two prior messages, then applies lexical overlap. `dialogue_story/context.py` fits thought artifacts separately from spoken turns. Historical guidance can supply an older workspace. `interaction/host.py` already refreshes tails on a copy. Both writers need the final selected window, including when a historical story frame is present.

## Ownership and interfaces

Put all shard switches and fixed shard budgets at the top of **`pm/shard_constants.py`**. Keep this module free of runtime imports. Import it by module name at use sites. Document units, eligibility, overflow, effects on runtime and which existing paths remain enabled for each setting. Use the exact same values for inspection and fitting. A run records its effective settings. Restart workers after changing constants.

```python
# Fill the extra private window on every shard, including entity shards.
# Turning it off leaves inner cognition, storage and ordinary self memory intact.
ENABLE_RECENT_INNER_THOUGHTS = True
RECENT_INNER_THOUGHT_TOKENS = 1_000

# Give self and workflow shards a recent public exchange. Entity tails already
# carry the conversation with their partner. Refresh those tails in either mode.
ENABLE_RECENT_PUBLIC_DIALOGUE = True
RECENT_PUBLIC_DIALOGUE_TOKENS = 2_000

# Preserve the current workspace and native tail budgets. These are per shard.
WORKSPACE_SHARD_TOKENS = 12_000
WORKSPACE_TAIL_TOKENS = 6_000
WORKSPACE_TAIL_CANDIDATES = 96
```

Move related workspace selection constants from `pm/constants.py` with their readers. Review hard-coded dialogue caps individually. Retire the Assistant keyword filter and superseded caps on the new windows. Keep unrelated CSM activation and model context limits with their owners. Turning a window off disables the additional allocation only. A withheld record reached by any remaining path must still carry its label.

1. **Workspace lookup.** Add `MemoryStore.latest_main_state(view: Snapshot) -> CycleState | None` in `pm/memory/store.py`. Choose the highest visible main turn first. Under lock obtain exactly its projected cycle, track that dependency, and raise if the state is missing. Return None only when the view has no accepted main turn. A request pinned to an earlier guidance tick reads that exact visible main state. Never substitute a later cycle in a replay. Retain the newest applicable emotional state independently.
2. **Capture.** Put frozen, named `PublicLine`, `RecentThought` and `ShardContextWindow` records next to the shared context rendering code. A public line records its knoxel ID, revision, world timestamp, scope, text, speaker and listener IDs and captured names. A thought records its source and revision, time, scope, inner loop, text, status, disclosure mode and optional shareable summary. A window also records the main tick, read frontier, policy settings, audience, costs and omissions. Add a typed `capture_shard_context(view: Snapshot, request: ShardContextRequest) -> ShardContextWindow` selector. The request names the observer, allowed audience and scopes, excluded stimulus IDs and historical boundary. Capture once per request. Reuse scoped feature indexes or the existing stream walk. Avoid a full memory scan per shard.
3. **Dispatch.** Populate required shards on the producer side before `request_shards` copies them. Main, triage, interaction, direct read-only actions, reply recovery, pinned tool calls and managed Minecraft requests all need coverage. For a live task, retain the original action and attach the window at the new decision boundary. For a long-running workflow refresh at each new host request or resume, including child requests. Verify what the specialist actually reads from its persona file. Never rewrite a captured prompt or change an in-flight turn. Store revisions for validation and archive the fitted source list. A new accepted thought alone should not cancel a valid reply in flight.
4. **Rendering.** Coordinate `pm/context_render/shards.py`, the main story prefix, shard story, evidence selection, Assistant, Story, and Minecraft persona. Keep typed attribution until the final render. Deduplicate by knoxel ID before text formatting, including any duplicate in an older frame or memory section. Keep old guidance dated and distinct from the current window. Associate reviewer evidence with the same spoken turns as the writer. Private thoughts are never new instructions, speech, proof of world state or permission to deceive.

## What goes into a prompt

**Public speech.** Use accepted, attributed public speech visible to this observer in the allowed reality and frame. Follow speaker and addressee IDs. Retain the existing valid imported conversation with known speakers. Apply visibility and the as-of boundary before sorting by world time and record ID. Exclude current inputs by ID. The original task question is a distinct event. For a terminal result, show any already published acknowledgment of that task in its actual position after the question. Keep unrelated subsequent questions out of that exchange. Preserve stale-publish and conflict checks.

For one external participant, keep the short speaker label. With several, label both ends on each line, including outgoing lines. Count external partners across the whole visible exchange, including the listeners of the companion's own messages. An unknown listener stays unknown. Never turn an ambiguous legacy zero into Frank. Resolve names in the same snapshot used for the speech. Use separate messages for the target partner and companion. Third-party speech in a shared scene is attributed context, never a new command from the current user.

```text
14:02 Jesse to Spamuel: Did you finish the roof?
14:03 Spamuel to Jesse: Almost.
14:04 Frank to Spamuel: Where's the wood?
14:05 Spamuel to Frank: In the chest.
```

Default for review is shared public history for self and joint workflows, partner-only for entity shards and direct one-to-one replies, and explicit attribution in shared scenes. Filter before building the self window for a directed reply so the self shard cannot smuggle an unrelated exchange into that reply. The existence of two speakers in one reality does not alone identify a group conversation.

**Inner thoughts.** Select the companion's own committed inner operations from the inner and inquiry loops. Use the actual accepted record and its scope. Exclude proposals, unchosen alternatives, other characters' thoughts, model reasoning traces and uncommitted drafts. Accept the inner loop's own records independently of the public causal flag. Rank the most recent eligible thoughts by world time with a deterministic ID tie-break. They have their own budget, independent of the oldest dialogue line. Do not treat old activity from a previous session as happening now. Render timestamps, age and any interruption or change of subject honestly.

Every selected thought includes its actual text inside a private block. The following examples use invented text. The markers express the character's choice. They are never public transcript lines.

| Stored decision | Example private context shown to the model |
| --- | --- |
| Candid | Spamuel was thinking, “I keep counting blocks because I want to show progress.” He is comfortable sharing this in his own words. His chosen summary is “I wanted you to see I was trying.” |
| Withhold | Spamuel thinks this but would not want to say it out loud — “I'm embarrassed I needed help with such a small thing.” |
| Continuing inquiry | Spamuel is still thinking this through — “Maybe Jesse wanted the view left open.” This is a possibility. He has not decided what to share. |

Preserve the label and text together everywhere a thought appears, including existing self items and reintroduced historical evidence. Keep chosen summaries together with candid thoughts. Avoid forwarding the internal rationale for withholding. An unfinished operation with no disclosure remains private. An explicit withhold affects what the character is willing to voice while the full thought can shape the tone, attention and choice of action. It remains visible to the private writer. The model can still reveal a private thought after reading it. Check actual utterances for unintended repetition or paraphrase.

For a direct question such as “what were you thinking about just now?”, let the character naturally paraphrase a recent candid thought or respond in character that they prefer to keep it private. Do not substitute an older shareable idea for a newer withheld one and describe it as current. Preserve voluntary misdirection only when separately authorized by the existing presentation choice. A quiet interval with no thought is legitimate. Avoid a trigger tied to a particular English phrase or a forced new model call.

**Fitting.** Count headings, labels, timestamps and excerpts in the new budgets. Walk from newest to oldest and render in chronological order. Retain contiguous recent dialogue before optional distant memories. Drop overlap with the current input and other blocks by ID. For an oversized newest line or thought keep an explicitly marked excerpt with its speaker or disclosure label. Never quietly discard every required record on overflow. Trace what survived final fitting, including IDs, input ceiling, costs and reasons for trimming. Keep raw thoughts out of ordinary console diagnostics. A missing required shard or a missing referenced source raises before model execution, with the consumer, main tick and required key in the error. An absent capture during a live read is a bug. A successfully captured empty window, a disabled extra window and a historical packet that predates capture are three distinct states.

## Implementation and verification order

1. Centralize the constants and accepted main lookup. Replace latest-state workspace readers. Exercise inner-after-main, a corrupt missing state, and first use before any main turn. Explicitly initialize a new partner or workflow once. Fail on missing expected shards, including at the downstream consumer. Preserve standalone action types that never consume shards.
2. Add the immutable window and saved provenance to live captures. Refresh native entity tails from eligible public speech. Check interleaved Jesse and Frank, changing addressees, unnamed listeners, old imports, private speech, concurrent edits, two realities and an identical repeated line. The inactive speaker's name must resolve even when absent from the newest stimulus.
3. Use the window in main cognition, input triage, interaction, task dispatch and recovery, tools, Minecraft and Minecraft projects. Test fresh prompts after an inner tick and after a delayed workflow result. Test a new child request after a conversation that occurred during a long project. Verify that pinned historical requests do not acquire future evidence.
4. Update both speech writers and all relevant renderers. Remove Assistant keyword filtering. Verify the actual rendered wire prompts for dry and real calls, including a fast reply with old Story guidance. Test thought status, summary, absence and labels under an intentionally tight token ceiling. Confirm an existing self item cannot produce an unlabeled duplicate. Compare enabled and disabled extra windows using separate worker starts.
5. Replay the 55 archived task requests and examine all 78 final writer prompts. Check that the selected historical view predates the relevant model invocation. Count how often the latest prior line, the most recent thought, its label and the right partner survive. Include the missing bush, the four delayed acknowledgments, all 32 noncausal inner records, and the long-lived item 12496. Preserve old optimizer replays using their captured data. Mark unreconstructible inputs as such.
6. With the PM environment, actual workflow kernel, synthetic canon characters, OpenRouter Qwen4 and the real sibling Minecraft server, compare matched questions during idle time, ordinary interaction, active tasks and after a private thought. Use candid, withheld and unfinished thoughts. Include normal conversation without an introspection prompt. Have blind readers score faithfulness to the actual subject, naturalness, excessive repetition, inappropriate sharing and fabricated activity. Record latency, input size and the effect on task success. Check the real two-partner route. Do not infer safety from a synthetic formatting test alone.

## Decisions

* Keep direct conversations partner-specific, even when the self shard also holds an exchange with somebody else. Count external speakers and listeners together in a shared prompt. Unaddressed legacy replies retain the existing default-user convention for history, with an unknown listener in a shared display.
* A dispatch keeps its deciding workspace. The next live reader fits speech and accepted thoughts against its own snapshot. An out-of-cycle request keeps its original authority and a separate workspace receipt. A pinned tool carries the actual window. The supervisor captures Minecraft context at launch and when answering a parked kernel. A new planner, child or specialist refreshes from the same scope. An uninterrupted session keeps its original input.
* Keep restart safety. A provisional inner transaction can be committed in the current process without being a recovery root. Triage and fast selection cannot see it yet. The live writer reads again before generation. Once an accepted main cycle depends on that transaction, the next recovery view includes it. Do not copy a later thought backward into a decision or a saved study packet.
* Speech review v4 offers the fitted spoken exchange and retains the current question separately. Earlier turns compete for optional review space with recency priority. Source IDs support attribution. Review never treats private direction as a spoken turn. Preserve v2 and v3 snapshots during verification. The older 12-thought limit still bounds ordinary self-tail transcript history. The private window is independent of it.
* A Minecraft admission gets a final private cue to acknowledge what the companion intends to try. The later report gets the question and its linked acknowledgment in order. A task instruction identical to the already displayed current request need appear only once. The cue does not grant capabilities, block publication or create a memory of the work happening.

## Verification on 13 December

The local probes below are under `.runtime/review1213/` unless indicated. Model checks used the synthetic canon, OpenRouter `qwen/qwen4-35b-a3b` and the configured `perplexity/pplx-embed-v1-0.6b` embeddings. No user checkpoint was changed. Raw prompts, private text, databases and connection settings stay outside Git.

### Frozen requests

* `lab/shard_served.py` reconstructed each published reply from its original commit membership, input IDs, action envelope and world time, before the first writer call. It used the real host and renderer, a 32k context with a 24,576-token input ceiling and no additional semantic retrieval. Task requests opened their required shards on the visible main workspace. These are counterfactual inputs with reconstructed state. They cannot reproduce unsaved model or worker state exactly.
* All 78 prompts kept the latest eligible line for the intended partner, including imported dialogue. All 72 with a preceding eligible thought kept its text and label, including 38 unfinished, 21 candid and 13 withheld cases. Six had none. No selected thought was repeated in the rendered text, and 12496 never appeared unmarked. Older reports and experiences can quote speech from another source. Deduplication by ID preserves those distinct records.
* All 32 noncausal inner operations passed individual capture in `lab/shard_allinner.py`. Thirty distinct thoughts reached at least one fitted window. Records 13819 and 13952 were newer in world time than the nearby request. A later thought was available by the following request. This is expected.
* `lab/shard_assert.py` independently refitted all 55 Assistant requests after the admission change. All preserved the prior line, 50 had a labeled thought, 14 had the admission cue and five had a linked acknowledgment, including four delayed successes and one failed task. Output 13703 again saw the bush in 13690. Inspect `shards/served/index.json` and `shards/final-assistant/results.json`.
* `lab/shard_claim.py` compared stored compiler snapshots with their reconstructed versions. All 91 v2 cases, three v3 study cases and eight v4 cases available at the check matched.

### Real calls and independent readings

The directed harness copied the canon into new homes. It reused 11,202 embeddings only after checking record type, text, dimensions and model. It inserted a dated synthetic thought 12 seconds before a question. The thought source was controlled so a blind reader could check the result. These are short individual draws on the same history.

| Route | Seconds through publication | Story input tokens | Observation |
| --- | ---: | ---: | --- |
| Fast, candid | 70.9 | 30,733 | Paraphrased the ferry horn and the listener on the dock. |
| Fast, extra thoughts off | 82.9 | 30,536 | Invented an unrelated prior thought. |
| Fast, continuing | 87.0 | 30,811 | Kept the tentative idea, then dwelt on the absence. |
| Fast, ordinary | 79.3 | 30,953 | Answered the umbrella question without forcing in the ferry. |
| Fast, withheld after guidance change | 90.5 | 30,740 then 30,763 | Kept the detail private. A review rejected the first draft's unrelated claims. |
| Fast, withheld after a main dependency | 98.6 | 30,701 | Triage, the fast decision and Story all saw the marked thought. The character dodged with a joke. |
| Full main cycle and Story | 190.2 | 32,100 | Chose the ferry and replied in character about an imaginary dock. |

`lab/shard_live.py`, `lab/shard_durable.py` and `lab/shard_sequence.py` drove real kernels. Two development attempts crossed a module edit during the run and failed on a stale import. They were discarded. One single-step run deferred the chosen action after a change to the entity context. The fresh sequence above ran through publication. See `shards/main-sequence.log` and the per-home model-call records.

Two independent readers saw randomized samples without the switch assignment in `shards/blind.json` and `shards/blind2.json`. Both gave the candid and continuing draws full credit for subject and the disabled draw zero. The first withheld reply kept the secret but substituted an invented private worry. After clarifying the instruction, a reader judged one new reply mechanical and the other a natural dodge. All seven matched fast samples mentioned the long gap in the canon. These results establish visibility and a plausible behavioral benefit. They cannot establish a leakage rate, a speedup or a general solution to repetitive speech.

The managed Minecraft check used a disposable sibling server world and the actual pm-coder body specialist. Both wire requests had the main workspace at tick 808 despite a newer inner tick, a fresh line from Jesse and one labeled withheld thought. The task itself was excluded from history. The public block used 1,937 tokens and the private block used 67. The read-only position and health check took 15.33 seconds. Position stayed at (-0.5, 1, 0.5) and matched the server. Evidence is in `.runtime/k025mc/20261213T182258Z/summary.json`. A separate live triage check recognized the Minecraft request in 7.735 seconds. Two optional claims had extra fields and were rejected. See `.runtime/k025mc/triage20261213T183119Z/`. No long building job or multi-day simulation was attempted.

The two-partner probe used actual user input, main host capture, both decision compilers and shared and directed renderers. Under PDB, self, Jesse and Frank were present, main tick 1 survived inner tick 3, recent IDs 9–12 had four correct addresses, thought 14 appeared once and current IDs 15–16 stayed outside history. Both directed paths excluded the other exchange, including old lines in self memory. Appraisal and decision originally doubled the current input. The final probes show it once. Inspect `shards/debug.log` and `shards/audit/two_partner_phases_result.txt`. This was a renderer and route check with no two-partner model generation.

### Admission follow-up

A writer-only replay of 13703 recognized the dead bush but claimed to have walked there already. A second replay of 12673 incorporated the previous acknowledgment but still embellished the weather. We tried four short cues on four archived admissions at two seeds each. One blind reader compared the original with two shortlisted cues in 24 shuffled samples. The original had five premature claims and three lesser issues. The chosen cue had five acceptable replies, three lesser issues and zero premature claims. The other finalist had four acceptable replies and four lesser issues. See `shards/compare-bare.json` and `shards/compare-key.json`. This was exploratory selection on the same questions, without tools, a live server or publication review.

The final fitted wire matched three of the four trial questions exactly. One changed optional background as the prompt refit. We reran that case and three additional admissions at both seeds. Some replies still volunteered directions or implied motion. No inference about world truth should rest on a memory window or a generation cue alone. See `shards/admission-end.log`.

### Code checks and remaining gaps

* The focused `unittest` selection ran 176 checks across the window, workspace, context compilers, parked recovery, dispatch, both writers, receipt handling, source guards and study guest. See `shards/staged-suite.log`. Run with the PM virtual environment from the repository root.
* Two older modules, `tests.unit.workflows.main_cognition.test_workspace` and `tests.unit.workflows.public_speech.test_speech_review`, still use outdated constructors, dictionaries, callbacks and review contracts. A separate export of the starting commit reproduced the same 53 error entries across the same test names. Three architecture checks also fail on both revisions. The archived project-child fixture is absent. The full suite was outside this directed pass.
* Configured Pyright still reports six diagnostics in untouched compiler specification and inner-thought renderers. Targeted checks of the new window, renderers, compiler inputs and other changed modules passed. A broader explicit check of normally excluded store and host modules reported 309 diagnostics versus 324 at baseline, with no new diagnostic messages on comparison. The repository readability scan is still noisy. It reported 788 findings across 85 staged Python files, including fixture metadata and existing interfaces.
* `uv run --locked --with-requirements requirements-docs.txt mkdocs build --strict` succeeded. Inspected generated HTML, the workspace diagram source, navigation and local link targets including API anchors on the home page and the four changed pages. No interactive browser or IDE session was used. PDB inspected the two-partner rendering call and its state.
* No claims here about sustained throughput, retention over a week, group conversation quality with live participants, or guaranteed private disclosure control. The next long run should compare actual claims with server outcomes, inspect disclosure paraphrases, and count repeated references to elapsed time.
