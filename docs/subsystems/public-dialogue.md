# Public dialogue

## Summary

Story and Assistant share one accepted identity, affect, goals, evidence, and disclosure contract.
Each candidate receives time interpretation and evidence review before publication.
The Ghost commits public speech and exchange resolution together.
Exhausted model-output repair retains its evidence and leaves the exchange pending.
Programming and filesystem errors still reach application error handling.

[Situational guidance](situational-guidance.md) adds current partner evidence, accepted intentions, and previous actions to the frozen context.
It supplies evidence for generic reasoning about the partner's ability to receive and respond.

Parent: [cognition](cognition.md).

## Context and entry points

[`workflows.public_speech.public_context.PublicContext`][] defines the common contract in the root repository.
[`workflows.public_speech.public_context.build_public_context`][] freezes accepted state before generation.
[`workflows.dialogue_story.host.StoryDialogue`][] and [`workflows.dialogue_assistant.host.AssistantDialogue`][] use this same builder.
The standalone Story planner also uses this contract.

The context contains character identity, accepted affect, regulation, active goals, attributed memories, and the selected workspace.
It retains the selected action, source IDs, source revisions, UTC timestamps, scope, and provenance.
Current stimuli and original records from selected source chains accompany the selected summaries.
The three latest original startup events supply restart chronology beside retained facts.
They carry `lifecycle_event=startup` and source revision guards.
The context also contains domain capabilities, applicable ontology records, presentation intent, and an optional durable task receipt.
Every evidence record has an `evidence_role`.
Original user reports and actual runtime events can support event claims.
Companion utterances support claims about speech.
Derived summaries require their original source records.
Action intent cannot establish execution.

The main loop rewrites a user message into a short memory search query through the normal chat model.
The rewrite removes recall boilerplate and retains concrete topics and outcomes.
The retrieval trace retains both the original message and the search query.
The rewrite also selects `event`, `utterance`, or `general` evidence use.
Event retrieval excludes companion utterances, intentions, imagined events, and interpretations.
For event recall, the public builder also omits unselected companion utterances from expanded source chains.
Their source IDs and revision guards remain available, but their prose cannot compete with the selected original reports.
Explicit utterance recall can still select that speech and retain its attribution.
Derived event memories need original user reports, runtime events, or world observations.
The trace retains excluded IDs under `speech_only_excluded_ids`.
Retrieval reserves eight of 24 slots for imported episodes and original user reports.
This reserve prevents recent recall questions and generated answers from consuming the whole older-history pool.

A reply that main cognition chose reads the workspace shards of its cycle ([shard context](context-planning.md#shard-context)).
The reply addresses the partner of the action request: the user, or another entity such as a second companion.
The prompt names the partner, and the transcript is the dialogue with that partner.
The [context planner](context-planning.md) can add scoped memories to a runtime reply. A standalone Story situation can use the planner on its own.
The canonical records remain complete.
Current input IDs are excluded from that prior transcript.
Only actual dialogue of the user or another agent appears as the current message ([`partner_stimuli`][workflows.public_speech.public_dialogue.PublicDialogue.partner_stimuli]). Private and system events keep their attribution.
Both builders repeat original reports at the answer boundary after the voice context.
The block includes each record's timestamp and the actual current clock.
Selected reports form a partial snapshot, rather than an exhaustive record of every event.
That block preserves exact report text, actor attribution, timestamps, and uncertainty.
Imported history carries an explicit historical flag, even when its record status is active.
A past report of a plant, room, or game condition does not establish its condition today.
Current physical claims require a current user report or observation.
Stable names, preferences, and plans remain usable until later evidence changes them.
For technical advice, missing object details or verified sources require an uncertainty statement or a question.
The selected action cannot supply missing treatment evidence.

The evidence holds the shard records or the planned lane records.
Without either, it holds the stimuli, the startup events, and the disclosed private state.
Current stimuli, known deception facts, and startup events always precede the shard or planned records.
The revisions of planned records and of their sources guard the commit.

Raw recent thoughts no longer become Story's `feelings` field.
Accepted affect values supply that field.
The selected workspace guides speech but does not grant raw thought disclosure.

## Two generation paths

Story is directed fiction. Every entity's public utterance goes into assistant history. The opening user turn gives a stable character frame. Later user turns supply the dated features, GWT and private direction. Read [Story speech](story-speech.md) for the role contract and retry example.
Earlier generated speech cannot independently establish its described event.

Assistant preserves normal user, assistant, and tool messages.
The action selection set does not offer it, so it answers direct requests and recovered task replies.
Its derived context has a separate turn. The current partner message stays verbatim.
For task replies, [the frozen exchange][workflows.dialogue_assistant.host.task_reply_history] keeps the partner's speech before the original question.
If the companion has already acknowledged that exact task, the acknowledgment follows the question in its original place.
Later unrelated requests stay out. Assistant keeps a contiguous recent exchange without a keyword filter.
Direct and recovered replies require the same workspace sources as other live replies.
The review receives the partner message and spoken history separately from tool results.
After a successful automatic Minecraft state read, a private turn asks for a direct spoken answer. It does not become a new partner message or evidence for review.
An automatic terminal reply reports existing work and receives only tools marked `read_only`.
It can inspect status or fresh game state, but it cannot repeat the original task through a new management call.
New user actions retain the full management grant.
[`reply_tools`][workflows.dialogue_assistant.tools.reply_tools] selects that grant before generation.
Its tool loop retains execution results, denied calls, errors, and transport attribution.
The common context supplies the selected action and accepted emotional state beside those receipts.
The [direct Minecraft inventory route](minecraft-actor-controls.md#direct-inventory-dialogue) uses one coordinated observation and starts no managed task.
The existing management guard still rejects an operation claim without execution support.

Both prompt resources require public speech.
Both public generators disable hidden reasoning for their direct speaking turn.
The cognitive stages retain their configured reasoning behavior.
They exclude narrator lines, stage directions, and raw thought transcripts.
The companion can disagree, refuse, tease, express affection, or choose privacy.
The prompts do not require a repeated disclaimer about the companion's nature.

## Complete prompt fitting

Generation and review use the serving-window input budget.
Optional retrieval and older dialogue use the shared 40% recency, 40% salience, and 20% randomness ranking.
The current message, newest four dialogue lines, required purpose, and mandatory evidence remain intact.
The review retains every evidence record supplied to the generated reply, including its supplied source support.
Correction requests can displace optional conversation history; they do not erase the review's factual evidence.
Original dialogue and full source records remain in the Ghost.

## Domain capabilities and private ontology

[`workflows.minecraft_body.capabilities.capability_snapshot`][] reads configured workflows and current Minecraft transport availability.
It discovers MCP tools with a five-second deadline and probes the game socket with a two-second deadline.
This operation does not move the character or reset the world.

`minecraft.status` is `connected`, `disconnected`, or `unknown`.
`unknown` applies to callers that supply no live provider.
Tool discovery proves availability, rather than a successful world action.
Game movement differs from a human body.
The current public contract declares no human smell, taste, hearing, touch, or sight.
`persistent_memory=true` describes the actual retained Ghost store.
Missing human senses do not imply missing memory.
The [visual instruction](multimodal-records.md#story-and-assistant-allowances) follows the pictures actually present in each fitted call. An image path or a connection alone gives the speaker no visual evidence.

Implemented emotion names come from `StateEmotions`.
[The private ontology](private-ontology.md) writes durable terms and bindings for those implemented states.
The host observes the ontology before it freezes the public context.
Accepted values and the active ontology terms and bindings accompany the prompt.
The host retains at most 24 ontology records in this context.
An imported term cannot establish a new sensory mechanism.
Metaphor and compound emotion descriptions remain permitted with clear attribution.

The generating cognitive stages receive the same domain and ontology boundary. The codelets and attention scoring calls omit it; see [codelets](codelets.md).
The cognitive affect projection still supplies each stage's prospective state separately.
The production action path uses domain evidence instead of the older global physical-verb guard.
Legacy direct requests retain their compatibility guard until callers supply the common contract.

## Disclosure and deception

[`workflows.public_speech.public_context.Presentation`][] accepts `candid`, `withhold`, and `deceive`.
The cognitive action commits this choice before dialogue starts.
Each choice applies to its selected public action.
An older request for one teasing answer does not become an ongoing preference to falsify later recall.
Context selection, goal management, and action selection retain the exact scope of the original request.
`withhold` retains the companion's purpose and permitted summary.
It differs from failed generation or rejected publication.

`deceive` requires a prior purpose and retained `known_fact_ids`.
The runtime rejects an incomplete deception intent before generation.
[`workflows.main_cognition.experience.utterance_metadata`][] links the resulting utterance to that prior action.
Adding an intent after generation cannot justify the earlier prose.
Deception cannot waive capability, task verification, or private-disclosure checks.
Public speech remains an attributed communicative event and cannot automatically establish a factual belief.

## Agentic review

Story and Assistant share a reviewer for speech quality and material claims. Ordinary slips leave the spoken words intact. Two compatible material judgments supply a private factual or voice direction for another sample. Story preserves the original scene and adds that direction only at the end of the last user turn. The diagnostic receipt retains each flagged passage separately. See the [review policy and replay instructions](story-speech.md#agentic-review).

## Model-output failures

The LLM boundary distinguishes unusable external output from faults in the application.
[`EmptyCompletionError`][pm.llm.http_client.EmptyCompletionError] means that the provider returned no usable text or tool call.
Whitespace-only content also counts as empty.
A completion with tool calls remains valid even when it has no text.
The shared completion client retries empty, truncated, and other recoverable generations until it gets usable output or receives cancellation.
It retries only the completion. Any tool effects from earlier turns remain in the transcript.
HTTP transport retries keep their existing client policy.

Story can retry [empty output](story-speech.md#completion-echoes) with the original context and remaining generation budget.
The checker repairs invalid output against the same frozen draft and observations. It preserves the
full draft, latest partner message and selected task and tool receipts, then fits optional earlier dialogue.
A mandatory input that exceeds the model window raises a context error with the required size and ceiling.
Assistant stores its completed tool receipts before generating any correction. Regeneration changes only speech.

When the configured validation attempts run out, the
[public dialogue host][workflows.public_speech.public_dialogue.PublicDialogue] records
`speech_validation_exhausted`, rejects the action and leaves the exchange without a public utterance.
Story's per-attempt receipts preserve the drafts and verdicts. The checker build contains the rendered input,
samples and generation costs. [Task reply recovery][workflows.public_speech.reply_recovery.ReplyRecovery]
uses durable action and task receipts to resume work that still owes a public reply.

Focused checks:

```powershell
uv run --locked python -m unittest tests.unit.pm.llm.test_empty_completions tests.unit.workflows.public_speech.test_speech_recovery tests.unit.workflows.public_speech.test_speech_review -b
uv run --locked python -m unittest tests.live.test_runtime_stability -v -b
```

The live checks use the synthetic Spamuel corpus and the explicit local model connection.
They read no private character home or user configuration.
They keep their prompts under their own fresh `.runtime/stability/` directory.

## Inspect a real exchange

Read the correlated public request and the workflow report.
For Story, read `attempts` and `speech_review`: the attempt holds the draft and its one review.
Inspect the public Feature's `review_reason`, `review_judgment`, `factual_promotion`, `action_schema_id`, and presentation attribution.
For publication failures, inspect the recovery receipt and durable exchange marker.

Go deeper: [publication and recovery](public-publication.md), [managed work](managed-work.md), and [memory consolidation](memory-consolidation.md).
