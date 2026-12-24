# Decisions, routing, and expectations

## Summary

Main cognition decides in character and routes in a separate step (decision D28).

1. The intake phase puts each stimulus into one stimulus group: an entity, a workflow, or the self.
2. Triage sets a shared codelet budget and a number of alternatives for each group.
3. Main cognition compares concrete moves for each group that still needs a decision.
4. Routing maps the chosen move to an action type, workflow, arguments and presentation.
5. Conflict checks prevent competing claims on the same body and limit accompanying work.
6. Each released action records the reaction that the companion expects. A later appraisal checks that expectation against new observed stimuli, once per observation.
7. Appraisal and goals also read an interval review: what the companion did since its last accepted cycle, under the goal versions that held then (see [interval review](cognition-state.md#interval-review)).

The selector decides what to do and why. The writer needs the purpose of the reply and
the few facts that support it. The alternatives and their arguments stay in the cycle record.

Parent: [cognitive pipeline](cognition.md).
Related: [structures, attention, and the workspace](workspace.md), [story speech](story-speech.md), [wait for a stimulus](inference-wait.md).

## Flow

```mermaid
flowchart LR
    I[intake: groups] --> T[triage: category per group]
    T --> A[appraise: expectation check]
    A --> X[... attention ...] --> E[experience] --> G[goals]
    G --> D[decide: compare moves for each unclaimed group]
    D --> R[route: one call per decision]
    R --> C[conflict check]
    C --> P[anticipation: one call per released action]
    P --> M[commit: actions, expectations, decisions]
```

## Stimulus groups

[`group_key`][workflows.main_cognition.phases.intake.group_key] puts every stimulus into exactly one [`StimulusGroup`][pm.records.cycle_records.StimulusGroup]:

| Stimulus | Group |
| --- | --- |
| A dialogue line of a known entity other than the companion | The entity of the speaker. The host sets `Stimulus.entity_id`. A second companion is an entity like the user. |
| A user message | The entity of the user. Without an entity record for the user, the self group. |
| A Minecraft observation | The `minecraft` workflow group. |
| A workflow event or question | The workflow group of the module that reported it. |
| An own thought or a system event | The self group. |

The correlation of a group is the correlation of its newest stimulus.
The host supplies the names of the group entities in `CycleRequest.entity_names`.

[`rate_groups`][workflows.main_cognition.phases.triage.rate_groups] gives each group the highest triage category of its stimuli.
The group's `option_count` is one for Insignificant, two for Moderate or an unrated group,
and three for Significant or Critical. Even the smallest choice goes through main cognition.
A category outside the four names is invalid model output. The repair turn asks for a valid name. A silent fallback could drop a decision.

## Decide

[`workflows.main_cognition.phases.decide.run`][] considers each group that still needs a choice.

Each call reads the story prefix of its group and then the instruction of `phases/prompts/decide.yaml`.
The prefix of a group shows the self shard and the group's shard only, not the shards of the other groups ([structures, attention, and the workspace](workspace.md#the-shared-story-prefix)).
The instruction includes the new stimuli, the companion's feeling and regulation,
the group's subjective experience, the [codelet findings][workflows.main_cognition.phases.decide.group_percepts]
and the active and newly proposed goals. A single group uses the whole cycle's experience.

The [decision answer][workflows.main_cognition.schemas.DecisionAnswer] can be empty.
Silence and waiting are also possible choices. An explicit quiet choice gives routing
a reason for the pause.

For a concrete move, compare different effects. If Jesse says she has a spare minute,
the companion might send directions, ask what she wants to see, or leave her time free.
Three phrasings of the same invitation offer little choice.

Each `ActionPlan` names the situation, action, intended effect and supporting evidence IDs.
It argues why the move matters now and gives an objection. A speaking move also supplies
a speech purpose, shareable facts and any requested self-expression. The
[situational guidance](situational-guidance.md) identifies what the companion can actually do.
The plan describes the move in character and leaves the tool or workflow choice to routing.

An [`ActionDecision`][pm.records.cycle_records.ActionDecision] keeps the plans and the
one-based number of the selected plan. Inspect the reviewed move alongside the alternatives
to understand the choice. Neither the rejected plans nor the selected plan's sales pitch
belong in the [writer's prompt](public-dialogue.md).

## Route

[`workflows.main_cognition.phases.route.run`][] makes one story-framed call for each decision. The calls run in parallel.

Each call reads the story prefix of the decision's group and then the instruction of `phases/prompts/route.yaml`:
the decision, the group's stimuli with their ids, the selected memories, the goal changes, the managed-run receipts, the capabilities, and the available workflows.
Only this call gets the capability section of the private grounding turn.

Routing preserves the purpose and attitude of the reviewed move.
A tool workflow reads its task from `arguments.instructions`, so the route writes the task there.
The [`tool_call`](../workflows/tool-call.md) workflow is the exception: its goal is the decision text itself.

For a workflow in `DECISION_GOAL_WORKFLOWS` of the route phase, [`decision_goal_arguments`][workflows.main_cognition.phases.route.decision_goal_arguments] removes routed `instructions`.
Other arguments, such as a short `tool_goal`, stay.
The MCP tool list is in the `tool_call` workflow description. Only the route prompt shows that description.
The decide prompt never names a tool.

When a management action specifies a run revision or the source of a change, a JSON boolean cannot stand in for either identifier. This check also applies when the router revisits earlier answers after exhausting its retries.
When Minecraft's own events prompt a fresh independent task, both a direct start and a start through SelfManagement keep the reply correlation while dropping the previous task's request and source ID.

The answer is a [`RouteAnswer`][workflows.main_cognition.schemas.RouteAnswer].
Validation rejects an unknown action type, an unavailable workflow, and an invalid Sleep duration.
The cycle stores the validated answer as a [`RouteChoice`][workflows.main_cognition.schemas.RouteChoice] in a [`RoutedDecision`][workflows.main_cognition.schemas.RoutedDecision].

[`action_dispatches`][workflows.main_cognition.phases.route.action_dispatches] turns each route that is not quiet into an [`ActionDispatch`][workflows.main_cognition.schemas.ActionDispatch]:

| Field | Value |
| --- | --- |
| `content` | The chosen move, or the task for accompanying work. |
| `group`, `stimulus_ids`, `correlation_id` | The originating group and its evidence. Independent work gets a separate correlation. |
| `action_id` | [`stable_action_id`][workflows.main_cognition.phases.route.stable_action_id] of the workflow, the action type, the content, and the arguments. |
| `expectations` | The expected reactions (see below). |

Quiet routes (`Ignore`, `Idle`, `Sleep`) make no dispatch. A Sleep route sets the wait of the cycle, with the decision text as its reason ([`wait_request`][workflows.main_cognition.phases.commit.wait_request]).

### Workflow arguments

The router validates the proposed operation and target before dispatch.
Direct and self-management starts share the worker's argument rules. A
malformed model proposal goes through correction before any worker starts.
The same checks apply to retained candidates after unsuccessful corrections.

For example, a note must name a file below the task's `outbox/`. The
verification report owns `outbox/report.yaml`. The selector validates its
own choice of file and content too. The worker checks the physical path
and compares the file with the exact selected bytes. A rejected selection
has no verified result. An outbox belongs to one task.

### Conflict check

[Explicit limits](ordinary-interaction.md#explicit-limits-on-actions) apply
before an action can claim a resource. A limit on a whole category blocks
that effect directly. For a particular subject a separate model call checks
the concrete proposal. Only an unrelated effect may proceed. The managed
handoff checks for new instructions, even for a recovered action. The note
worker checks the actual content and rechecks the conversation before writing.
Speech review checks the final draft for restricted subjects. When a draft
fails, the writer receives a direction to drop the subject without repeating it.
Stopping an existing task remains possible.

[`resolve_conflicts`][workflows.main_cognition.phases.route.resolve_conflicts] runs after the ordering and prerequisite checks:

- A partner gets at most one public move per cycle across entity, self and workflow
  groups. Both a reply and a task with a public reply compete for that turn. A direct
  request for work takes priority over a spontaneous remark. The winner keeps its own
  answer targets. Losing candidates cannot close additional questions or start a task.
- A group can also have one accompanying inquiry or independent activity. Separate
  recipients can each receive a reply. Rejected actions have no forecasts. Sleep comes last.
- Two released actions cannot claim the same body lease. A start of `minecraft` or `minecraft_project`, directly or through `self_management`, claims the `minecraft` body ([`body_lease`][workflows.main_cognition.phases.route.body_lease]). An update, a stop, or a read-only observation claims nothing.

A rejected dispatch gets a reason. The host publishes an `action.receipt` with status `rejected` for it.

## Dialogue intent and partner

The host stores the released move in an `ActionSchemaRecord`. The
[`ActionRequest`][workflows.main_cognition.schemas.ActionRequest] identifies the partner,
stimuli, correlation and supporting context. Story and Assistant receive a short purpose
and permitted evidence through the [writer context](public-dialogue.md).
The full evidence remains available for checks.

For example, Jesse might ask how the morning is going while the companion wants to
start a roof. A live user message can support both a reply and an independent activity
when Minecraft is available and no Minecraft task or project is already active. The
selector proposes the activity separately. If routing accepts it, the body gets the roof
task under its own correlation. An intention to build still cannot support a claim that
the roof is finished.

The partner is the entity that the reply addresses ([`partner_key`][workflows.main_cognition.action_request.partner_key]).
A reply to a second companion addresses that companion: its name, its shard, and its dialogue tail.
The reply record stores the partner as `Feature.addressee_entity_id`.
So the next cycle puts the reply into the tail of the partner's shard ([`dialogue_partner`][workflows.main_cognition.host.dialogue_partner]).

## Expectations

[`workflows.main_cognition.expectations`][] ports three old functions. The store holds the expectations as [`ExpectationRecord`][pm.records.cognitive_records.ExpectationRecord] records. Main cognition records its own with the provenance reference `main_cognition`; the private loop records its own with `private_loop`. Main cognition checks both.

### Record

For each released dispatch, one story-framed anticipation call writes between 1 and `EXPECTATION_COUNT` expected reactions ([`anticipate`][workflows.main_cognition.expectations.anticipate]).
Each has a content, a wanted valence (-1..1), and an urgency.
The commit stores each with the action id, the group's stimuli, the entities whose reaction is expected, and the intention versions that governed the action as `goal_ids` ([`stage_expectations`][workflows.main_cognition.host.stage_expectations]).

A new expectation supersedes an open one when the cosine similarity of their embeddings is at least `EXPECTATION_SAME_SIMILARITY`.
The old record gets the status `superseded` and the new record as its observation.
The old code tested `similarity < threshold` and so closed the unrelated expectations. The port closes the similar ones.

### Check

**Implemented (B07), checked on a real store and in one real main turn.**
The host offers the newest `EXPECTATION_OPEN_LIMIT` pending expectations of the real, in-world reality, whichever loop recorded them ([`offered_expectations`][workflows.main_cognition.expectations.offered_expectations]).
An expectation in an imagined frame or another reality is not offered; one with an unknown producer raises.

Two rules keep one observation from counting twice.

- Only observed stimuli move an expectation ([`is_observed`][workflows.main_cognition.expectations.is_observed]): a person's message, the companion's delivered speech, a world observation, an executed runtime event, or a recorded internal state ([`OBSERVED_EVIDENCE_ROLES`][pm.memory.evidence.OBSERVED_EVIDENCE_ROLES]). A thought that restates an event, an interaction receipt, or a reconsideration marker moves nothing. The private store owner uses the same set.
- Each record keeps the observations it was already rated against (`counted_observation_ids`). The check rates an expectation only against the observed stimuli not in that list ([`uncounted_stimuli`][workflows.main_cognition.expectations.uncounted_stimuli]), and an expectation with none is not checked. A Critical requeue, a wait flush, or a restart that presents the same record again therefore costs no call and moves nothing.

The appraise phase selects the relevant ones ([`relevant_expectations`][workflows.main_cognition.expectations.relevant_expectations]): recency (`EXPECTATION_RELEVANCE_DECAY` per tick) and similarity to an uncounted observed stimulus, weighted by urgency and salience.
Expectations with the same remaining stimuli share one story-framed call that rates each for directness and fulfillment ([`check`][workflows.main_cognition.expectations.check]); in the normal case that is one call.

[`outcome_of`][workflows.main_cognition.expectations.outcome_of] then computes the outcome:

- `change = (fulfillment_score - previous) * directness`. The fulfillment moves only as far as the stimulus addressed the expectation.
- The valence impact is `change * wanted valence * EXPECTATION_VALENCE_MULT`. The sum becomes the `expectation_error` of the appraisal.
- The fear impact is the old anxiety impact. It adds to the fear delta of the appraisal.
- The status is `supported` at a fulfillment of `EXPECTATION_SUPPORTED`, `contradicted` for a direct stimulus that scores at or below `EXPECTATION_CONTRADICTED`, and else `pending`.

The appraisal prompt reads the outcomes in story words.
For each prediction still open at commit, [main cognition][workflows.main_cognition.host.apply_expectation_outcomes]
stores the fulfillment, status, check and rated stimulus IDs even when fulfillment stayed the same.

Jesse might send a clear answer while main cognition is still assessing her earlier hint. If private
thought has already resolved the prediction, [the host checks the resolution][workflows.main_cognition.expectations.concurrent_resolution]
before writing. An undecided assessment can coexist with the later answer. A definite assessment must
agree on the verdict and the observations. The private resolution stays authoritative and the original
appraisal keeps its own evidence. The commit journal records `retained_private_resolutions` and
`expectation_checks` so recovery preserves the accepted result and an investigator can inspect both readings.

A changed prediction, corrected observation, competing verdict or separate decision that still needs
the old prediction to be open requires a fresh cycle.

One limit remains: a task event that is sent again arrives as a new record with the same meaning, so the counted list does not recognize it.

### In the CSM

The retrieve phase puts each recent expectation that stays open into the CSM with the endorser `expectation` and `CSM_EXPECTATION_ACTIVATION`.
Attention can then move it into a shard. The entity requirement `interpersonal_expectations` selects expectations about the shard's entity.

## Inspect a real cycle

1. In the prompt logs, follow the group through decision, routing and anticipation.
2. In the checkpoint, compare the group's option count with the plans, selected index and dispatches.
3. Read the `StateUpdate` feature with the metadata operation `action_selection`: its `decisions` and `routes`.
4. Read the `ExpectationRecord` records and their `metadata.last_check`.

## Limits

- Every checked expectation is replaced by a successor to record its count. Every pending expectation is a governing source of a private grant, so an active private inquiry is closed after such a check and its question returns to private attention (see [private loop](private-loop.md#a-changed-grant-source)).
- In the B07 live gate the model moved an expectation from a real confirmation in three of three attempts, but completed the matching goal in none: it added a new goal instead.
- A dispatch that depends on another dispatch of the same cycle is possible only across groups. The route answer has no `depends_on` field.

## Departures from the base references

- A group has one primary move and at most one accompanying inquiry or independent activity.
- The expectation check is a model call with deterministic arithmetic, as in the old code. LIDA has no explicit expectation records.
