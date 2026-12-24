# Ordinary interaction and background cognition

## Purpose and ownership

A message from Jesse, a Minecraft task result and an observation can all arrive while the
companion is busy. Each enters [main cognition](cognition.md). Early triage records an
assessment and the main cycle spends more or less effort according to the stimulus.
There is no direct handoff from triage to a reply or body workflow.

## Information flow

1. The input keeps its author, scope, arrival order and evidence. A critical interruption
   can invalidate work that began under an earlier epoch.
2. Main cognition appraises the input, assembles the workspace and compares
   [possible moves for each group](decisions-and-routing.md#decide). Even a small reaction
   has the current goals and [situational guidance](situational-guidance.md) available.
3. Routing checks capabilities and conflicts. The companion can speak, act or remain quiet.
   A proposed activity needs its own accepted dispatch before work begins.
4. [Public dialogue](public-dialogue.md) realizes the chosen speech purpose. An independent
   Minecraft task can run while the reply is being written. The task gets its own instructions
   and correlation. Jesse's conversation stays separate from the task description.
5. The task reports what actually happened. A later cycle can respond to the result or
   leave it unspoken. The choice to start building proves nothing about the finished wall.

## Open questions and quiet

Jesse might ask who wrote a note, give the companion time to think, then ask about something else.
Answering the newer question leaves the earlier one available. Jesse can withdraw it, or the companion
can return to it later. The companion may also remain silent.

Early triage records a proposed topic, the opening message and later changes with the accepted assessment.
The original speaker's words remain authoritative. [`pm.memory.conversation.conversation_context`][]
reconstructs [`pm.records.conversation.ConversationContext`][] from visible records in commit order.
The projection keeps a request for quiet separate from permission to wait. It retains up to eight
active matters and references the latest 16 visible public turns. Adjust those bounds in `pm/shard_constants.py`.
Opening one turn with several questions gives that turn one topic. Triage relevance supplies a weight.
The weight conveys the classifier's estimate, with no deadline or automatic requirement to speak.

Each entity shard can carry one such projection. A mixed-scope batch leaves that optional field empty
for an ambiguous partner. Triage can limit optional history to the recent IDs. Existing required evidence
and token budgets still govern what fits. Main cognition sees the active topics during the choice.
The actual utterance and its explicit answer IDs provide the [publication evidence](public-publication.md).

## Explicit limits on actions

When the partner declines an offer to save a line, that choice can outlive
both the question and the visible dialogue. Triage records the exact clause,
the affected action, the subject and the source of the refusal. A later
explicit release identifies the earlier restriction. Answering a question
or changing the subject leaves the restriction in place.

The [conversation projection][pm.memory.conversation.conversation_context]
rebuilds these limits from accepted receipts for that partner and reality.
Self and workflow events can trigger a choice for the same partner. They
carry the same limits into [routing](decisions-and-routing.md#conflict-check).
This also applies after a restart. It depends on recognizing the original
instruction during triage. A pre-existing receipt with no limit cannot
recover one from the classifier's private reasoning.

## Concurrent execution

Private thought, body work and speech can overlap. Sharing an endpoint limits the
number of simultaneous generations. It does not merge their conversation histories.

[`pm.llm.concurrency.InferenceAdmission`][] schedules individual calls for each endpoint.
Stage clients and native pm-coder sessions share the configured endpoint slots. Each planner turn, tool-use generation, and conversation summary acquires a slot for its own model request.
Queued triage and critical cognition receive priority when slots are scarce.
The active generation can finish. A waiting reply can take the slot before the planner starts its next generation.
MCP tool execution and local draft checks take place outside the slot.
Admission logs include the role, queue time, and active time for each admitted request.

## Logical turns and observed inputs

Private steps advance a subtick counter on their accepted main basis.
The first step on new main guidance is 1. Its public delivery or private projection carries the
same number. The GWT keeps its distinct physical tick IDs. The transaction records the basis and
step together, so a delayed result can finish after the next main cycle without changing its origin.

Use [the record's logical position][pm.records.base.RecordBase.logical_position] to order work by
main tick, then subtick. For example, an old thought might finish at step 4 of tick 10 when the
workspace has already reached tick 11. Its logical position stays `(10, 4)`. New input on tick 11
still starts at `(11, 0)` until the first auxiliary turn on that basis.

[`pm.memory.snapshot.Snapshot.commit_order`][] uses the sequence of the transaction that created
a visible record. A late commit can have a lower knoxel ID than an earlier one. Two messages can
also have the same logical tick and subtick. The original snapshot determines what was available.
Main recall uses the last stimulus transaction as its upper bound within that snapshot. All records
in that transaction arrived together. A delayed result can belong to an earlier logical turn and
still have arrived too late to recall.
[`workflows.public_speech.dependencies.ConversationFrontier`][] preserves the last input and
a digest of the visible input sequence for this partner and scope. The action carries this boundary
through generation. Checks before speech and under the publication lock detect later input even
when many private records appeared in between.
If the conversation has moved on, the host can defer a stale reply for a new main decision.

## Evidence and acceptance

[`workflows.public_speech.dependencies.WorkDependencies`][] keeps the source meanings,
partner input, scope and governing tick used to decide. A check at release protects work
even when the world changed while the model was generating.

[`pm.memory.dependencies.SourceDependency`][] distinguishes source meaning from operational revision changes.
Exchange resolution, delivery, and execution bookkeeping can change a revision without changing the supplied evidence.
An actual correction, scope change, or replacement of required current authority still rejects the proposal.
Historical evidence can remain historical without becoming current authority.
Exact status-dependent operations retain strict guards.

Intention and focus changes still require their owning workflow's acceptance checks.
An inner-workspace turn does not replace the accepted main guidance parent.

## Durable selection and publication

[`workflows.public_speech.publication.commit_public_reply`][] checks the evidence again under
the publication lock. [Publication](public-publication.md) records the delivered utterance and
its effects. [Reply recovery][workflows.public_speech.reply_recovery.ReplyRecovery] can inspect
a pending exchange without treating a draft as delivered.

To trace a reply, follow the stimulus IDs through the main cycle's decisions, accepted dispatch,
writer input, review and publication receipt. For a side activity, follow its task correlation
to the result separately. A queued task, a completed task and a spoken report have distinct records.
