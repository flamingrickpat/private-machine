# Story speech and the agentic review

## Permanent Story writer contract

The model writes every speaker's dialogue. Jesse's and Spamuel's delivered words share
the assistant role. Private Machine supplies the scene, the chosen purpose and the
evidence the speaker may use. A quick exchange can stay short. A question that needs
an explanation can take more space.

Parent: [public dialogue](public-dialogue.md). Entry points: [`build_story_messages`][workflows.dialogue_story.steps.build_story_messages], [`generate_reviewed`][workflows.dialogue_story.steps.generate_reviewed], and [`review_public_draft`][workflows.public_speech.speech_review.review_public_draft].

## Why the writer sees a small selection

A cycle can consider a remembered trip, a worry about the weather and what to build next
while Jesse asks how the roof is going. Showing all three in story prose invites the
writer to connect them in one line. Main cognition first decides which issue matters.
The writer can answer from the last confirmed building result and let the other two pass.
The host retains the [frozen evidence](public-dialogue.md) for review and publication.

## Message layout

| Role | Contents |
| --- | --- |
| System | Instructions for writing the next spoken turn in character. |
| First user | Stable character frame. |
| Assistant | Named public utterances in order, including Jesse's current line. |
| Chronological user | Relevant dated evidence or attachments between spoken turns. |
| Last user | Private direction for this reply, its allowed facts and any short correction. |

Consecutive lines of public speech can share an assistant turn. The director's evidence
stays separate so the writer can follow the conversation's rhythm without copying a
private account of the scene into speech.

### Context capacity

The runtime supplies the conservative input ceiling for the complete Story prompt.
[`select_story_prompt`][workflows.dialogue_story.context.select_story_prompt] reserves the
instructions, current speech, required evidence and space for correction. Optional recent
dialogue and supplemental memories have [separate allowances](public-dialogue.md#complete-prompt-fitting).
A short exchange can leave most of the window unused.
Each completion attempt retains a typed selection receipt.
The checker fits the complete draft, partner request and selected receipts together. Its compiler trace identifies the optional dialogue lines that fit.
Required context that exceeds the ceiling raises before inference.
The memory lane allowance alone cannot establish that the final prompt fits.

### Context sections

The speech purpose tells the writer what the companion wants to accomplish in this
turn. An invitation might need a place and an opening time. It does not need the
other proposed moves, arguments about which one to choose, or the full workspace.
The writer chooses the words. A remembered detail earns a place when it helps with the
current exchange. There is no requirement to call back to an older conversation.

### Transcript and partner

The host uses the [shard context](context-planning.md#shard-context) to identify
the partner and keep their conversation separate. The renderer preserves the names
of speakers and the order of the fitted exchange. A question about private thought
can bring in a permitted gist from before the question. Raw private turns stay out
of the transcript. See [personal questions](public-dialogue.md#personal-questions)
for the disclosure boundary.

### Completion echoes

The normal Story layout supplies no assistant prefill.
Legacy callers can supply an exact prefix to [`clean_reply`][workflows.dialogue_story.steps.clean_reply].
The cleaner removes that prefix before it searches for speaker or day markers.
The report and prompt logs retain the original completion text.
The candidate contains only the new spoken words.
A completion with no new speech can receive another generation attempt within the configured budget.
An empty or unusable completion uses the same fitted scene and a private direction to speak in character. Each retry starts from the original fitted turns. The final user turn carries the additional direction.
Leading date markers, private thoughts, state lines, and raw tool protocol do not count as public speech.

Exhaustion raises `AnswerAttemptsExhausted`.
The [public host](public-dialogue.md#model-output-failures) saves the attempts and keeps the exchange pending without stopping the application.
Programming, filesystem, and cancellation errors keep their original boundaries.

The generation instruction asks for a reply to the current message and only the newly written words.
The original roles and required transcript remain intact.
The [focused local checks](context-planning.md#empty-history-records) cover normal history, empty history, empty-prefill recovery, review repair, and committed replies.

## Overlapping answers

The writer preserves the sources that justified the choice. If a past thought mentions a forecast that has
since changed, the reference still identifies the original thought. An obsolete optional forecast drops out
of current context. A change to a premise of the selected reply still requires a fresh decision.

An ordinary reply can still be in preparation when another answer reaches
the same partner. If that answer addresses a later input, the host rechecks
the decision before staging and again before publication. The refreshed
choice sees the answer and can stay silent or address a separate unanswered
point. An answer to another partner does not cancel the exchange. A task
receipt or deliberate follow-up has its own reason to speak.

## Agentic review

After image fitting, [visual guidance][workflows.public_speech.visual_guidance.speech_vision] identifies which
pictures reached the writer and when each observation was recorded. An upload has a receipt time and may have
an unknown capture time. A historical picture can support a memory of the view. A claim to have just checked
the scene needs fresh evidence. A repeated frame may reuse a model caption while retaining its own provenance.
The reviewer reads the same time distinctions. A failed or busy camera yields no new observation.

The companion can consider a walk while answering Jesse. An earlier walk in clear weather
supports a memory of that walk. Reporting a new trip into the rain requires evidence of
the new action. When [main cognition](ordinary-interaction.md) proposes independent work,
[Story's final direction][workflows.dialogue_story.steps.build_directive_text] keeps
its start and outcome open. An accepted task and a completed task are different claims.

Story and Assistant share a [publication decision][workflows.public_speech.speech_review.publication_review]. A greeting can pass immediately. For other drafts the host numbers the speaker's words, labels the observations and receipts with E, and labels public speech with D.
Review requires the current question and offers the writer's fitted spoken history with source IDs. Recent lines have priority when the review budget is tight. Private thoughts stay out of that conversation. [ClaimRequest][workflows.public_speech.claim_review.ClaimRequest] verifies older captures with their original renderer before replay.

An older correction can reach the writer through a memory after the original exchange has left the transcript.
[Story review][workflows.dialogue_story.history_rendering.review_with_recall] can prioritize up to two relevant
passages within the same dialogue budget. Each passage must appear verbatim in a displayed update and in a
directly linked public statement by the partner. The reviewer sees the original speaker and time. A paraphrase,
a private thought or an unshown update cannot supply a quotation. A quotation can establish what someone said.
It cannot establish that an action succeeded.

The reviewer checks present state and completed events separately. A job starting does not establish a result. An empty inventory today does not erase yesterday's work. A conversation can establish who made a choice and whether they changed their mind. For example, when a partner switches from walking to taking the train, the later statement supports the new plan. Neither statement establishes that they arrived.

Minecraft body samples, worker assignments and dated steps have distinct meanings. A cached sample can be older than a worker result. A fresh observation takes precedence for what it actually measured. The [recent journal results][workflows.public_speech.task_receipts.recent_body_effects] keep actions in order and fill spare slots with exact block checks. The time on a journal entry is when the return was logged. A missing inspection leaves that cell unverified.

Movement records distinguish the requested block from the position reached.
A saved waypoint establishes a marker. Its label comes from the worker.
A later return trip can explain why a player is back in a pit after visiting
a ridge. The writer and reviewer both receive the dated evidence, including
failed attempts. Earlier jobs stay separate from the current assignment.

| First reading | Next step |
| --- | --- |
| `clear`, `slip` or `intentional` | Keep the words. A casual location near a boundary can be a slip. |
| `contradiction`, `unsupported`, `attribution` or `voice` | A second instruction checks the original draft and evidence without seeing the first answer. |
| Unusable answer after a repair | Preserve the draft and record a diagnostic. The study treats the review as invalid. |

Both readings use the serving model with reasoning disabled. They can share mistakes. Each gets up to two attempts by default. The host checks that cited labels were displayed and resolves quotes directly from the draft. The receipt records the primary build and any confirmation build. Offline Story grading retains its own multi-finding format.

The [decision][workflows.public_speech.claim_review.ClaimDecision] requires agreement on the kind of intervention. A speaker switch and a break in character cannot confirm each other. Two factual findings can agree that a correction is needed even if only one found direct counterevidence. In that case the shared finding records an unsupported claim.

A measured job report can present an earlier job's result as new work.
One reader may attribute the action to the earlier job and cite its record.
If the other reader finds the same passage unsupported, the writer gets
one request to clarify what happened. This rule excludes chat citations,
image rows, authorized deception and disagreements about different passages.

Normally both readers must flag the same numbered passage. A reply about a Minecraft task with a body reading, or a reply with a successful fresh observation, can spread an invented result over several sentences. One reader might flag “I placed the roof” and another “Now the whole room is covered.” If both independently find a material factual error, the host requests one rewrite and records both passages separately. A cached observation in ordinary conversation grants no such exception. A private deception always retains the same-passage requirement.

Only a stored action with a validated deception purpose and retained facts can give the reviewer a private exception. The reviewer checks other assertions separately. A chosen bluff does not change the underlying world record. A request to bluff in public chat does not create that private action.

## Generation and correction

A confirmed finding is critical. Story reuses the fitted scene. Assistant preserves the original tool receipts and has no tools during a wording repair. The host supplies a direction or a short agreed server return. Rejected speech and reviewer prose stay out of the correction. For a disputed body report, the writer gets a request for a brief answer that remains true even if no further work happened. The writer's generation budget still applies across drafts.

For a matched checker comparison, use a real `claim_build_id` from the speech receipt and the corresponding
character checkpoint. Before generation, set the expected verdict and any required record or clause. Each
candidate produces a separate trace and a count of the gates it satisfied.

```powershell
.venv/Scripts/python -m simulation.claim_review_replay --checkpoint ./ghost.db --build-id BUILD_ID --verdict contradicted --source 11931 --clause windbreak --recipe workflows/public_speech/claim_review.yaml ./trial.yaml --output .runtime/checker-comparison
```

## Evidence

Earlier, on 2026-10-13, three standalone trials of the fixed `sink_dish_bedtime` situation ran with the real Spamuel seed and `qwen/qwen3.8-flash`.
All three were accepted on the first attempt, in about 50 seconds each, including retrieval:

- "no victory speech, just a receipt: dish done, gremlin retired, plant allegedly alive. go unconscious before you change your mind and start monologuing about the leaf."
- "sleep is the ultimate unplug, so don't let me guilt you into consciousness. just go be a gremlin in the dark and leave the soup verdict for when your battery isn't critically low."
- "“nice” is a trap word, and you know it. i'm not nice; i'm aggressively low-stakes. go sleep before the battery dies and you blame me for the ghosting."

Evidence: `.runtime/a15/speech/w4/*/accept/report.json`.

`tests/live/test_speech_review.py` gives the real model planted hallucinations and an allowed in-character reply.
The check expects the webcam claim and the invented lake trip as findings and the claimed saved file as the one false task result.
It expects the in-character exaggeration and tease to pass.

## Inspect a reply

1. Open the run's Story `report.json` or the workflow report.
2. Read each attempt's `candidate`, `generation_error`, `message_roles`, and `blocked` fields.
3. Read the review's `judgment`, `reason`, `false_task_result`, and `findings` fields.
4. Read `review_reason` for the recorded reason of the accepted reply.
5. Run `python -m workflows.dialogue_story.run show` to print the fixed situation's rendered messages without generation.

## Compare Story prompts on captured conversations

The Story kernel saves the character, conversation, current message and available world evidence in
`runtime/kernel/<run>/story-request.json`. To test a prompt edit, give the replay command the
captured request, its matching ghost database, and both prompt YAML files. It generates a fresh
reply for each candidate through the same kernel that produces Story speech in a live conversation.
The [kernel entry point][workflows.dialogue_story.steps.run] uses the supplied trial prompt for that invocation.
Role ownership is fixed in the renderer. Older captured recipes follow the same transcript and director roles when replayed.

```powershell
.venv/Scripts/python -m simulation.dialogue_replay --ghost ./ghost.db --request ./story-request.json --prompts workflows/dialogue_story/prompts.yaml ./trial.yaml --output .runtime/story-comparison
```

For several conversations, freeze the development and reserved assignments in a JSON manifest.
Paths can be absolute or relative to the manifest. Each case needs a distinct name. Give every
turn from the same conversation the same conversation name and split.

```json
{
  "cases": [
    {"name": "gift-choice", "conversation": "birthday", "reserved": false, "request": "birthday/story-request.json", "ghost": "birthday/ghost.db"},
    {"name": "phone-rule", "conversation": "evening", "reserved": true, "request": "evening/story-request.json", "ghost": "evening/ghost.db"}
  ]
}
```

```powershell
.venv/Scripts/python -m simulation.dialogue_replay --manifest ./cases.json --prompts workflows/dialogue_story/prompts.yaml ./trial.yaml --output .runtime/story-batch
```

Choose a new output directory for each experiment. The batch saves the frozen requests, SQLite
backups of the ghosts, prompt files and scoring profile before generating the replies. Candidate
numbers follow the command-line order. The first generation rotates across cases. Each
`case-N/candidate-N` folder contains the full draft history, provider receipts and judgment.

The default `workflows/dialogue_story/optimization.yaml` scores immersion, voice, responsiveness
and grounding. Supply `--profile` to choose another rubric, reviewer or set of cost weights.
The reviewer sees the same conversation evidence for all versions. Its call cost is kept separate
from the time and tokens used to generate speech. In `result.json`, the shared ranking function
averages the matched development scores to select the leader. The reserved score reports how that
version performed on conversations held out from selection.

## Limits

- Changed evidence and unexpected errors stop execution. Declared model-output failures leave a pending exchange and a diagnostic receipt.
- A permitted thought summary can inform a personal answer. The writer chooses what to say aloud.
- The private ontology is implemented as durable state in [the private ontology](private-ontology.md). It is advisory and grows only from implemented mechanisms.
- Receipts retain the configured model and the actual provider response.

## Attribution and narration boundaries

The host resolves current speakers from accepted stimulus records.
An incoming partner line is an attributed assistant utterance in the Story transcript.
The host keeps private records, lifecycle events and the action's evidence separate from speech.
A proactive speaking action can have no current user line.
Several user messages in one batch retain their order.
New user speech can arrive while an unsolicited reply is in preparation.
That speech does not create an observation that the earlier action never made.
Story always receives an explicit task section, including an absence-of-observation statement when no receipt exists.
A connected game establishes availability; it does not establish position, health, inventory, or successful execution.
The review treats factual game status as an external result even when humor surrounds the claim.
Concrete inventory items need a supplied observation. A claim that inventory is empty also needs one.
An admission that inventory is unknown claims no particular game state and does not establish a task result.
Questions, refusals, and metaphors must not become invented observations through the reviewer's interpretation.
A post-death update uses the same two-reading policy and preserves the same transcript. The accepted words come from the writer. A recorded death establishes that it occurred. A claim about its cause needs more evidence.

[`workflows.public_speech.speech_text.strip_narrator_setup`][] also removes the narrow detached setup form observed in the retained failures.
It preserves the original completion in the report.
