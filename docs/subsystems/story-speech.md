# Story speech and the agentic review

## Permanent Story writer contract

The model is the writer of **all** the dialogue. Jesse's and Spamuel's delivered words share the assistant role. Private Machine is the director. It puts the character card, perceptions, memories, feelings, intentions, GWT shards and scene directions in the user role. This lets the model learn the public voice from the conversation and use cognition to decide what the character says next. The contract applies to ordinary generation, regeneration, and every prompt recipe used in replay.

Parent: [public dialogue](public-dialogue.md). Entry points: [`build_story_messages`][workflows.dialogue_story.steps.build_story_messages], [`generate_reviewed`][workflows.dialogue_story.steps.generate_reviewed], and [`review_public_draft`][workflows.public_speech.speech_review.review_public_draft].

## Why the design changed

The A09 path checked every sentence of a reply as a factual claim against record IDs.
In-character speech is full of inference, metaphor, and exaggeration, so most drafts failed.
A rejected draft went to a recovery prompt that told the model to "say the user reported" and to quote dated sources.
That produced replies such as "Jesse, you reported on October 13, 2026, that…".
When the recovery also failed, the user saw "I could not ground that reply in the available evidence. Please ask again."
In the A15 live gate, three of five turns ended in that text, and each turn spent 8 to 15 minutes in review.

The Story prompt also contained a JSON dump of the whole public context and a second block of evidence rules.
The voice therefore read like a careful witness instead of the character.

## Message layout

The wire roles have these meanings.

| Role | What goes there |
| --- | --- |
| System | Instructions for writing the companion's next spoken line in character. |
| First user | Stable character frame, including the character card, selected enduring facts and self-narratives. |
| Chronological assistant | Verbatim, attributed public speech by any entity, including Jesse's current question. Consecutive utterances by different speakers can occupy the same message. |
| Chronological user | Dated events, attachments, summaries, thoughts and the GWT frame at its snapshot frontier. An intervention from the director changes the role back to user. |
| Last user | Private direction for the next utterance. A correction adds a short director's note at the end of this message. The next assistant turn is generated. |

For example, the director describes the skeleton fight in a user message. The next assistant message contains Jesse and Spamuel's actual exchange. Another user message supplies Spamuel's recollection of the safehouse and his current GWT state. The writer now speaks as Spamuel. The same role boundaries apply when the partner is another companion or when a proactive utterance has no incoming question.

### Context capacity

The runtime supplies the conservative input ceiling for the complete Story prompt.
[`select_story_prompt`][workflows.dialogue_story.context.select_story_prompt] reserves instructions, current speech, dialogue, shard evidence, and correction feedback first.
The shared selector then admits optional memory by its recorded relevance score.
Selected memories retain their supplied source records. An omission notice identifies excluded optional groups.
Each completion attempt retains a typed selection receipt.
The checker fits the complete draft, partner request and selected receipts together. Its compiler trace identifies the optional dialogue lines that fit.
Required context that exceeds the ceiling raises before inference.
The memory lane allowance alone cannot establish that the final prompt fits.

### Context sections

| Section | Content |
| --- | --- |
| Character card | The persona's story card, unchanged. |
| How the companion works on the inside | A plain description of the cognitive cycle, memory, and time away. It is adapted from the `pm_next` architecture text. |
| Abilities | Configured abilities, unavailable abilities, notes, and "no human body and no human senses". |
| Words for inner state | The private ontology terms, from [`term_lines`][workflows.public_speech.ontology.term_lines]. Each word comes from an implemented mechanism. The companion may use these words and should not invent a state word that is not here. |
| Time | The current time and the gap since the last prior turn, in words ("about 4 months ago, on 30 May 2026, 21:03"). |
| Awareness | The workspace shards of the cycle that chose the reply: the self shard and the partner's shard, in the words of the cycle's story prefix (`PublicContext.shard_story`). The verbatim lines of the tails are in the transcript instead. |
| Memories | Retrieved records and disclosed private state enter artifact blocks in recorded time order. Transcript duplicates stay outside these blocks. |
| Goals | The active goals. |
| Task and tool results | Worker state, effect verification, and the full durable task receipt. |
| Inside the companion | Feelings in words from [`feelings_in_words`][workflows.public_speech.public_context.feelings_in_words], the regulation mode, the subjective experience of the cycle, the in-character decision text as the intent, and the presentation (candid, withhold, or deceive). |

### Transcript and partner

The reply addresses the partner of the action request. All `{partner_name}` texts of the prompt name that entity.
A reply to a second companion therefore reads "<that companion> says: …" lines and is cut at that companion's next line.
The [shard context](context-planning.md#shard-context) refreshes the partner's dialogue and the companion's private thoughts independently.
The newest private direction appears near the continuation request, with age and disclosure labels preserved even when the scene is older.
Consecutive spoken lines retain their names within an assistant turn. Private thoughts enter user artifact blocks.
Thoughts and day markers are private director material.
A standalone situation has no shards. Its context plan fills the transcript and the memory sections.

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

An ordinary conversation can prompt the companion to consider doing something while it answers.
For example, someone might ask whether the companion ever walks outside in the rain.
An earlier walk in clear weather supports a memory of that walk. Reporting a new trip into the rain
requires evidence of the new action. When [ordinary interaction](ordinary-interaction.md) defers the work,
[Story's final private direction][workflows.dialogue_story.steps.build_directive_text] names the proposal
and keeps the speaker at the last confirmed situation. Both reviewers see the proposal beside the draft.
It supplies no factual citation or permission to deceive. A habit, a possible plan or an earlier confirmed
result can still be described. The normal agreement rule applies to any requested rewrite.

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
- Private thoughts in the director turns guide the voice. The writer chooses what the companion says aloud.
- The private ontology is implemented as durable state in [the private ontology](private-ontology.md). It is advisory and grows only from implemented mechanisms.
- Receipts retain the configured model and the actual provider response.

## Attribution and narration boundaries

The host resolves current speakers from accepted stimulus records.
An incoming partner line is an attributed assistant utterance in the Story transcript.
Private thoughts, lifecycle events, and action intent remain context.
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
