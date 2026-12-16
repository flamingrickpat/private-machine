# Ordinary interaction and background cognition

## Purpose and ownership

Ordinary conversation can use accepted character guidance while a full cognitive cycle calculates deeper changes.
The local choice still comes from the character's decision and routing mechanisms.
It can speak, wait, decline a direction, or ask for reconsideration.
Main cognition retains authority over intentions, appraisal, and consequential actions.
Critical input holds ordinary interaction until the required reconsideration is accepted.

Parent: [cognitive pipeline](cognition.md).
Related: [situational guidance](situational-guidance.md), [public dialogue](public-dialogue.md), and [publication](public-publication.md).

## Information flow

| Producer | Consumer | Information |
| --- | --- | --- |
| Early triage | Cognitive control and selection | Attributed input, significance, and critical epoch |
| Early triage | SelfManagement | Committed task dispatch with the original request and its constraints |
| Accepted main state | Ordinary selection | Intentions, feeling, workspace, and prior experience |
| Current records | Situation projection | Partner evidence, new input, capabilities, and previous moves |
| Ordinary selection | Public speech | Durable local decision and selected action |
| Ordinary selection | Main cognition | Proposed workflow action, consequential proposal, or guidance mismatch |
| Main cognition | Future interaction | Accepted direction and appraisal |

[`workflows.interaction.host.Interaction`][] runs the ordinary selection workflow.
Its request combines accepted main guidance with current partner input and the shared situation projection.
The kernel reuses decision and routing without running appraisal, retrieval, attention, or goal revision for that local choice.
Prior experience remains labeled as prior context; an unexecuted phase supplies no fabricated result.
Before any accepted main guidance exists, the full main path handles ordinary conversation.
If a wait lasts ten seconds, the runtime logs the blocking stage and source IDs once for that wait.
The stages distinguish early input classification, reconsideration, and the first accepted main guidance.
The input stays pending while its owner works.

The route sees the available action space.
A reply uses the existing speech owner.
The writer receives the selected conversational purpose and constraints.
An earlier detail can matter again when a partner asks about it, corrects it or shares a joke.
For silence, the selector can return an empty list of variants. Writing a direction to stay
quiet would instead send text on for routing.
A quiet choice records a local outcome for its input.
Each managed workflow can opt into routine admission.
When a partner directly requests an opted-in task, main cognition can check and accept the selected route at the ordinary interaction commit.
The acceptance retains the source exchange, chosen workflow, and action identity.
For a combined work-and-reply route that needs reconsideration, the same commit creates a Story reply and records the pending work. Story can answer the partner while main cognition considers the work. An admitted task can answer an independent question in its admission reply and report verified results later.
The [interaction host][workflows.interaction.host.Interaction.accept_selection] retains the exact proposed
move in the speech dispatch. The [public context][workflows.public_speech.public_context.build_public_context]
checks it against the stored choice on delivery. The proposal stays separate from both the chosen reply and
any evidence that a worker acted. [Story and its reviewers](story-speech.md) see the same distinction.
Quiet selection creates no permanent silence rule or replacement intention.
Partner availability remains an inference from evidence, without a conversational permission agent.

When a single plan explains why the companion wants to set aside prior guidance, the decision retains that choice and its reason even if the model put them inside the plan.
Main cognition can then reconsider the guidance after the reply.
Conflicting choices require a correction. Only a decision-level request or an independently classified start can establish that the partner asked for a task.

Ordinary interaction can read the requesting partner's existing runs and direct a status, update, or stop request to that run.
Managed-run events contribute to the named workflow's shard. Detailed worker evidence stays with the run.

## Explicit background task requests

When Jesse asks Spamuel to gather three logs and return to a landmark, the worker needs those requirements even if Spamuel jokes about them.
Early triage can identify a concrete request for a workflow that accepts the speaker's original text.
The model identifies the workflow and copies explicit constraints from the message.
Cognitive control checks the current input and Critical barrier, then commits the dispatch with the triage assessment.
This path works before the first accepted main cycle. Main cognition can appraise the exchange while the worker runs.

SelfManagement sends the committed request to the supervisor.
The supervisor uses the action ID to admit the run once and checks whether another run owns the resource.
A start receipt can trigger a short acknowledgment in the companion's voice.
A separate terminal receipt supplies evidence for the result.
Both replies use the receipt and accepted context. They need no new retrieval or tool calls.

The assessment links the request knoxel to the action knoxel. Both the start and terminal receipts use this action as their cause.
The debugger can follow that link from conversation to workflow and back to each public reply.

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
and token budgets still govern what fits. Both selectors see the active topics during the choice.
The actual utterance and its explicit answer IDs provide the [publication evidence](public-publication.md).

## Concurrent execution

Main cognition continues to appraise ordinary input while interaction selects its local move.
Queued ordinary inputs can join the next main batch.
A new ordinary message does not restart the current calculation merely because it arrived later.
Selection ownership prevents the full cycle from also choosing a reply for the same ordinary group.
Acceptance checks that ownership again under the store lock, including receipts that arrived after the cycle snapshot.

Critical triage keeps priority over this overlap.
It interrupts obsolete calculation and speech through cooperative cancellation.
The atomic critical epoch and source guards still reject a late result if cancellation loses the race.
An already committed utterance remains an event.

[`pm.llm.concurrency.InferenceAdmission`][] schedules individual calls for each endpoint.
Stage clients and native pm-coder sessions share the configured endpoint slots. Each planner turn, tool-use generation, and conversation summary acquires a slot for its own model request.
When one slot is available, queued triage, critical cognition, and ordinary interaction have priority in that order.
The active generation can finish. A waiting reply can take the slot before the planner starts its next generation.
MCP tool execution and local draft checks take place outside the slot.
Admission logs include the role, queue time, and active time for each admitted request.

## Logical turns and observed inputs

Fast selections and private steps advance a shared subtick counter on their accepted main basis.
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

When an ordinary follow-up overtakes a main reply, the newer input's selector can consider the
open questions under fresh guidance. The discarded move stays in the deferred action's evidence.
The wake-up targets interaction only. Existing speech, deliberate silence, Critical input and
worker-owned turns retain their own selection rules. A changed premise or terminal receipt can
still require main reconsideration.

## Evidence and acceptance

[`workflows.public_speech.dependencies.WorkDependencies`][] records source meanings, observed partner input, scopes, governing tick, and critical epoch.
The governing tick records provenance; it is not a global freshness veto.
A new message from another partner does not invalidate this exchange.
New input from the same partner refreshes the interaction context.
Older selected input whose reply never committed remains part of that refreshed conversation.

A writer can finish while interaction is considering its question together with a follow-up.
At acceptance, [interaction][workflows.interaction.host.Interaction.accept_selection] checks
the original inputs under the memory lock. If one already has an answer, the selector starts
again with the inputs still waiting. The fresh view can show what the companion just said.
The original choice keeps its earlier evidence cutoff.

[`pm.memory.dependencies.SourceDependency`][] distinguishes source meaning from operational revision changes.
Exchange resolution, delivery, and execution bookkeeping can change a revision without changing the supplied evidence.
An actual correction, scope change, or replacement of required current authority still rejects the proposal.
Historical evidence can remain historical without becoming current authority.
Exact status-dependent operations retain strict guards.

Intention and focus changes still require their owning workflow's acceptance checks.
An inner-workspace turn does not replace the accepted main guidance parent.
The first ordinary-interaction slice leaves private episode continuation conservative after new external input.
The background main cycle and sustained private inquiry therefore have different continuation limits.

## Durable selection and publication

An ordinary selection receipt and its selected reply action are append-only recovery records.
They create no main GWT turn and claim no new appraisal.
The canonical memory store retains their exact input and accepted guidance dependencies.
Restart can replay selected speech without paying for another decision.
A quiet receipt prevents restart from manufacturing a reply.

The speech owner freezes current evidence and checks the original input boundary.
It commits the utterance and covered exchange resolution atomically.
Competing actions cannot both answer the same resolved input.
An explicit terminal-task reply can follow an interim answer because the actual task outcome is new evidence.
Generic recovery text does not grant that exception.

The existing record packages expose conversation, selected moves, accepted cycles, and their supporting sources.
The owner can inspect the guidance and critical epoch used for a reply beside its actual delivery.
Model and human quality ratings remain separate from these engineering records.

## Source map

- [`Interaction`][workflows.interaction.host.Interaction] owns ordinary selection and replay.
- [`select_interaction`][workflows.interaction.steps.select_interaction] reuses the character decision and route.
- [`stage_workflow_requests`][workflows.input_triage.workflow_requests.stage_workflow_requests] commits an explicit request with its original exchange.
- [`ReplyRecovery`][workflows.public_speech.reply_recovery.ReplyRecovery] turns run receipts into requests for public speech.
- [`WorkDependencies`][workflows.public_speech.dependencies.WorkDependencies] carries the observed frontier.
- [`SourceDependency`][pm.memory.dependencies.SourceDependency] defines source meaning and current-authority requirements.
- [`InferenceAdmission`][pm.llm.concurrency.InferenceAdmission] owns per-call scheduling.
- [`commit_public_reply`][workflows.public_speech.publication.commit_public_reply] owns durable speech acceptance.
